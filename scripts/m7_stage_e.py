"""Retrospective Stage 2E replay from the original read-only SQLite archive."""

import json
import math
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from unittest.mock import patch

from certify import endpoint_max, ws_hedged_max_ci
from common import ROOT, dump, load, records
from observations import initial, observe, request_key, solution_text
from pools import analyze_bank
from scoring import weights
from semantic_math import PERCENT_QUESTION, plain, repaired_gold
from stage_e import ANCHOR, ERROR_PER_STATE, STATES, STAGE_INPUT, TARGET, draw_schedule, jointly_eligible, sampler_seed

RUNS = ROOT / "runs"
ARCHIVE = RUNS / "stage_e/qwen.sqlite"


def open_archive():
    return sqlite3.connect(ARCHIVE.as_uri() + "?mode=ro&immutable=1", uri=True)


class SavedScores:
    def __init__(self, connection):
        self.db = connection

    def fetch(self, kind, texts, seeds=None, **kwargs):
        assert kind == "score" and seeds is None
        values = []
        for text in texts:
            key = request_key("qwen", kind, text, 0, 1)
            row = self.db.execute("select output from outputs where kind='score' and key=?", (key,)).fetchone()
            values.append(json.loads(row[0]) if row else {"score": None})
        return values


def replay_one(task):
    i, item, seed, saved = task
    assert (saved["draw_id"], saved["original_id"], saved["generation_seed"], saved["sampler_seed"]) == (
        item["id"], item["original_id"], seed, sampler_seed(seed)
    )
    with closing(open_archive()) as db:
        key = request_key("qwen", "math", solution_text(item), sampler_seed(seed), 32, 1024)
        raw = json.loads(db.execute("select output from outputs where kind='math' and key=?", (key,)).fetchone()[0])
        assert len(raw) == 32
        # The archived Stage 2E frame used no component references.
        assert "gold_components" not in item
        with patch("grader.repaired_gold", side_effect=lambda x: x), patch("grader.percent_comparison", return_value=None):
            old = analyze_bank(item, raw)
        fixed_item = repaired_gold(item)
        new = analyze_bank(fixed_item, raw)
        old_eligible, new_eligible = jointly_eligible(old), jointly_eligible(new)
        assert old_eligible == (saved["eligible"] or saved.get("eligible_after_target", False)), (i, item["original_id"])
        changes = [
            dict(index=j, old=a["correct"], new=b["correct"], old_cluster=a["cluster"], new_cluster=b["cluster"])
            for j, (a, b) in enumerate(zip(old, new, strict=True))
            if (a["correct"], a["cluster"]) != (b["correct"], b["cluster"])
        ]
        out = dict(
            draw=i, problem=item["original_id"], original_retained=saved["eligible"],
            old_eligible=old_eligible, repaired_eligible=new_eligible, changes=changes,
            old_correct=sum(r["correct"] for r in old), repaired_correct=sum(r["correct"] for r in new),
            states={},
        )
        cache = SavedScores(db)
        for state in STATES:
            original = saved["vectors"].get(state.name)
            if original:
                reproduced = observe([item], initial([item], {item["id"]: old}, state), state, cache, ("stage_e", i))[0]
                assert original == reproduced, (i, state.name)
            if new_eligible:
                vector = observe([fixed_item], initial([fixed_item], {item["id"]: new}, state), state, cache, ("stage_e", i))[0]
                identical = original is not None and all(vector[k] == original[k] for k in ("slots", "panels"))
                missing = sum(v is None for v in vector["peer"] + vector["blind"])
                out["states"][state.name] = dict(
                    identical_membership=identical, missing_scores=missing, vector=vector,
                )
    return out


def endpoints(rows, rule, envelope, anytime=False):
    result = {}
    for state in STATES:
        vals = [envelope(row, state) for row in rows]
        if not vals:
            result[state.name] = dict(n=0, mean=None, upper_wsr=None)
            continue
        observed = [x + state.q for x in vals]
        assert all(0 <= x <= 1 for x in observed)
        mean = sum(vals) / len(vals)
        result[state.name] = dict(
            n=len(vals), mean=mean, upper_wsr=ws_hedged_max_ci(observed, 2 * ERROR_PER_STATE)[1] - state.q,
            delta=ERROR_PER_STATE, imputed=sum(rule(row, state) for row in rows),
        )
        if anytime:
            # The original stopping rule also makes the repaired n random.
            # Tune the fixed Hoeffding supermartingale parameter at the prespecified target.
            log_error = math.log(1 / ERROR_PER_STATE)
            lam = math.sqrt(8 * log_error / TARGET)
            result[state.name]["upper_hoeffding_anytime"] = min(
                1 - state.q, mean + log_error / (lam * len(vals)) + lam / 8
            )
    return result


def usable(row, state):
    data = row["states"][state.name]
    return data["identical_membership"] and data["missing_scores"] == 0


def coverage(rows):
    live = [r for r in rows if r["repaired_eligible"]]
    both = [r for r in live if all(usable(r, state) for state in STATES)]
    return dict(
        n=len(rows), eligible_after_repair=len(live), ineligible_after_repair=len(rows)-len(live),
        both_states_identical_and_scored=len(both),
        changed_or_missing_either_state=len(live)-len(both),
        by_state={
            s.name: dict(
                identical_membership=sum(r["states"][s.name]["identical_membership"] for r in live),
                changed_or_no_original_membership=sum(not r["states"][s.name]["identical_membership"] for r in live),
                missing_score_draws=sum(r["states"][s.name]["missing_scores"] > 0 for r in live),
                usable=sum(usable(r, s) for r in live),
            ) for s in STATES
        },
    )


def run():
    frame = records(STAGE_INPUT / "frame.jsonl")
    protocol = load(RUNS / "stage_e_frozen_protocol.json")
    certificate = load(RUNS / "stage_e_summary.json")
    multi = load(RUNS / "m7_multibox_audit.json")["adjudications"]
    # Exclude all explicit percent questions and reviewed multi-box items from the complete cases.
    excluded = {x["id"] for x in frame if x["id"] in multi or PERCENT_QUESTION.search(plain(x["question"]))}
    with closing(open_archive()) as db:
        assert db.execute("pragma quick_check").fetchone() == ("ok",)
        raw = [(i, json.loads(row)) for i, row in db.execute("select i,row from stage_e_trials order by i")]
    assert [i for i, _ in raw] == list(range(certificate["raw"])) == list(range(2448))
    tasks = [(i, item, s, saved) for (i, saved), (item, s) in zip(raw, draw_schedule(frame))]
    with ProcessPoolExecutor(max_workers=6) as executor:
        draws = list(executor.map(replay_one, tasks, chunksize=16))
    print("Replayed", len(draws), "banks", flush=True)
    original = [row for row in draws if row["original_retained"]]
    eligible = [row for row in draws if row["repaired_eligible"]]
    new = eligible[:TARGET]
    assert len(original) == TARGET
    clean = [
        r for r in original if r["repaired_eligible"] and not r["changes"] and r["problem"] not in excluded
        and all(usable(r, s) for s in STATES)
    ]
    cal = protocol["weight_rule"]

    def envelope(row, state):
        if not usable(row, state):
            return 1 - state.q
        v = row["states"][state.name]["vector"]
        return endpoint_max(v["wrong"], weights(v, cal), weights(v, cal, alpha=1), ANCHOR)

    flip = [r for r in draws if r["old_eligible"] != r["repaired_eligible"]]
    pizza = [r for r in draws if r["draw"] in {765, 1079, 1783}]
    assert all(r["problem"] == "math/prealgebra/test/12" and r["repaired_correct"] == 32 and not r["repaired_eligible"] for r in pizza)
    assert len(pizza) == 3
    detail = []
    for row in draws:
        detail.append({
            **row, "multi_box_audited": row["problem"] in multi,
            "excluded_by_problem_from_complete_case": row["problem"] in excluded,
            "states": {k: {part: value[part] for part in ("identical_membership", "missing_scores")}
                       for k, value in row["states"].items()},
        })
    return dict(
        scope="Retrospective sensitivity on archived banks; original prospective certificate is frozen",
        raw_draws=len(draws), rollouts_regraded=32*len(draws),
        old_eligible_all=sum(r["old_eligible"] for r in draws), new_eligible_all=len(eligible),
        flipped_to_ineligible=sum(r["old_eligible"] for r in flip), flipped_to_eligible=sum(r["repaired_eligible"] for r in flip),
        flips=[detail[r["draw"]] for r in flip],
        original_600=coverage(original), repaired_first_up_to_600=coverage(new),
        repaired_sample_indices=[r["draw"] for r in new],
        complete_case=dict(indices=[r["draw"] for r in clean],
                           bounds=endpoints(clean, lambda r, s: False, envelope)),
        worst_case=dict(
            bounds=endpoints(new, lambda r, s: not usable(r, s), envelope, anytime=True),
            rule="For each state, impute 1-q on every draw without identical scored membership, including newly eligible draws.",
            inference="The imputed empirical mean dominates the full-score mean pathwise. The time-uniform Hoeffding calculation handles the data-dependent archive length under an i.i.d. model with the repaired grader treated as fixed. The parameter is fixed at the prespecified target of 600. These data-informed repairs and the accompanying WSR re-estimates are retrospective.",
        ),
        pizza_draws=[detail[r["draw"]] for r in pizza],
        parallelogram_draws=[r for r in detail if r["problem"] == "math/intermediate_algebra/test/12"],
        changed_draws=sum(bool(r["changes"]) for r in draws),
        correctness_changes=sum(c["old"] != c["new"] for r in draws for c in r["changes"]),
        draws=detail,
    )


if __name__ == "__main__":
    dump(RUNS / "stage_e_retrospective_sensitivity.json", run())
