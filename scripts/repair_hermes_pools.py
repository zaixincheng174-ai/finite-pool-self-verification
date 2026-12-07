"""Opt-in repair of M6-A Hermes/MATH Step-1 states and concentration rows."""

import argparse
import sqlite3
from collections import Counter
from pathlib import Path

from common import ROOT, dump, load, records, rng, write_rows
from heldout import concentration_block
from observations import initial, observe, request_key
from pools import State, analyze_bank, concentration, eligible
from certify import next_share, endpoint_max
from scoring import weights


def affected_scope(plan):
    controlled = {
        (problem, M, m, R, regime)
        for path, problem, M, m, R, regime in plan["controlled"]
        if "/natural_vectors.json" not in path and R and regime
    }
    cells = {(problem, cell) for _, cell, problem in plan["concentration"]}
    return sorted(controlled), sorted(cells)


def repair(cache, work, audit, inputs, dest):
    family = "hermes/math"
    states, cells = affected_scope(audit["optional_rebuild_plan"][family])
    needed = {v[0] for v in states + cells}
    questions = {}
    banks = {}
    rule = load(work / "heldout_manifest.json")["families"][family]["weight_rule"]
    for fold in ("test", "test_supplement"):
        questions.update(
            {
                x["id"]: x
                for x in records(inputs / f"math_{fold}.jsonl")
                if x["id"] in needed
            }
        )
        old = load(work / family / f"{fold}_banks.json")
        for i in needed & old.keys():
            completions = [
                {k: v[k] for k in ("text", "finish", "index", "seed", "tokens")}
                for v in old[i]
            ]
            banks[i] = analyze_bank(questions[i], completions)
    out = {"controlled": [], "concentration": []}
    assert set(banks) == set(questions) == needed
    for i, M, m, R, regime in states:
        st = State(M, m, R, regime)
        row = dict(problem=i, state=st.name, eligible=eligible(banks[i], st))
        if row["eligible"]:
            items = [questions[i]]
            vector = observe(
                items, initial(items, banks, st), st, cache, ("step", 0, 0)
            )[0]
            assert sum(vector["wrong"]) == m
            row["vector"] = vector
            row["drift"] = next_share(vector["wrong"], weights(vector, rule)) - st.q
            row["envelope_at_075"] = endpoint_max(
                vector["wrong"],
                weights(vector, rule),
                weights(vector, rule, alpha=1),
                0.75,
            )
        out["controlled"].append(row)
    for i, cell in cells:
        R, k = map(int, cell.split("/"))
        row = dict(problem=i, cell=cell, eligible=True)
        try:
            for correct in (True, False):
                concentration(
                    banks[i], R, k, rng("concentration", i, R, k, correct), correct
                )
        except ValueError:
            row["eligible"] = False
        else:
            row["result"] = concentration_block(
                [questions[i]], banks, cache, rule, R, k
            )
        out["concentration"].append(row)
    if dest is not None:
        witness = "math500/test/prealgebra/2086.json"
        grades = {row["id"]: row["correct"] for row in banks[witness]}
        out["witness"] = {
            f"{witness}#{i}": grades[f"{witness}#{i}"] for i in (11, 27, 28, 29)
        }
        assert all(out["witness"].values())
        dump(dest, out)
    return out


def trace_scope(work, audit, inputs):
    class KeyCounter:
        def __init__(self):
            self.keys = set()
            self.requests = 0

        def fetch(self, kind, texts, seeds=None, **_):
            if kind != "score" or seeds is not None:
                raise ValueError("repair planning cannot generate outputs")
            self.requests += len(texts)
            self.keys.update(request_key("hermes", kind, t, 0, 1) for t in texts)
            return [{"score": 0.0} for _ in texts]

    counter = KeyCounter()
    design = repair(counter, work, audit, inputs, None)
    scope = affected_scope(audit["optional_rebuild_plan"]["hermes/math"])
    stats = dict(
        controlled=dict(
            Counter(
                "eligible" if x["eligible"] else "ineligible"
                for x in design["controlled"]
            )
        ),
        cells=dict(
            Counter(
                "eligible" if x["eligible"] else "ineligible"
                for x in design["concentration"]
            )
        ),
        distinct_problem_ids=len({row[0] for group in scope for row in group}),
        score_requests=counter.requests,
        unique_score_keys=len(counter.keys),
        scope="Distinct repaired Step-1 state or matched concentration focal-panel experiment on previously affected Hermes/MATH Test IDs",
    )
    return stats, counter.keys


def cached_rows(db, keys):
    for key in sorted(keys):
        row = db.execute(
            "select key,kind,input,output from outputs where key=?", (key,)
        ).fetchone()
        if row:
            yield row


def price_scope(work, audit, inputs):
    stats, keys = trace_scope(work, audit, inputs)
    with sqlite3.connect(
        (work / "hermes.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        misses = len(keys) - sum(1 for _ in cached_rows(db, keys))
        sec_per_miss = db.execute(
            "select sum(seconds)/sum(requests) from usage where kind='score'"
        ).fetchone()[0]
    return dict(
        stats, new_score_keys=misses, historical_scoring_seconds=sec_per_miss * misses
    )


def bundle(work, audit, inputs, dest):
    from observations import Cache
    from types import SimpleNamespace

    plan = audit["optional_rebuild_plan"]["hermes/math"]
    needed = {row[0] for group in affected_scope(plan) for row in group}
    stats, keys = trace_scope(work, audit, inputs)
    if len(needed) != 37 or len(keys) != 1861:
        raise ValueError("Hermes repair scope differs from approved M6-A")
    dest.mkdir(parents=True, exist_ok=True)
    dump(
        dest / "semantic_grading_audit.json",
        dict(optional_rebuild_plan={"hermes/math": plan}),
    )
    family = load(work / "heldout_manifest.json")["families"]["hermes/math"]
    dump(dest / "heldout_manifest.json", dict(families={"hermes/math": family}))
    forms = load(ROOT / "scripts/semantic_answer_forms.json")
    dump(
        dest / "semantic_answer_forms.json",
        {key: forms[key] for key in needed & forms.keys()},
    )
    (dest / "inputs").mkdir(exist_ok=True)
    filtered = set()
    for fold in ("test", "test_supplement"):
        path = Path(f"math_{fold}.jsonl")
        rows = [item for item in records(inputs / path) if item["id"] in needed]
        write_rows(dest / "inputs" / path, rows)
        bank = load(work / "hermes/math" / f"{fold}_banks.json")
        part = {i: bank[i] for i in needed & bank.keys()}
        assert set(part) == {item["id"] for item in rows}
        filtered.update(part)
        dump(dest / "hermes/math" / f"{fold}_banks.json", part)
    assert filtered == needed
    cache = Cache(dest / "hermes.sqlite", SimpleNamespace(model="hermes"))
    try:
        with sqlite3.connect(
            (work / "hermes.sqlite").as_uri() + "?mode=ro", uri=True
        ) as src:
            hits = list(cached_rows(src, keys))
        if len(keys) - len(hits) != 1320:
            raise ValueError("Hermes repair cache misses differ from approved M6-A")
        with cache.db:
            cache.db.executemany("insert or replace into outputs values(?,?,?,?)", hits)
        assert cache.db.execute("pragma quick_check").fetchone() == ("ok",)
        assert cache.db.execute("select count(*) from outputs").fetchone() == (
            len(hits),
        )
    finally:
        cache.close()
    stats.update(
        cache_hits=len(hits), new_score_keys=len(keys) - len(hits), ids=sorted(needed)
    )
    dump(dest / "bundle.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prepare-bundle", type=Path)
    parser.add_argument("--score-approved", action="store_true")
    parser.add_argument("--plan-cache", action="store_true")
    args = parser.parse_args()
    audit = load(args.work / "semantic_grading_audit.json")
    if args.prepare_bundle:
        if args.plan_cache or args.score_approved:
            parser.error("bundle preparation is local")
        print(bundle(args.work.resolve(), audit, args.inputs, args.prepare_bundle))
        return
    states, cells = affected_scope(audit["optional_rebuild_plan"]["hermes/math"])
    if args.plan_cache:
        if not args.output or args.score_approved:
            parser.error("select --plan-cache with an output file")
        dump(args.output, price_scope(args.work.resolve(), audit, args.inputs))
        return
    if not args.score_approved:
        print(
            f"{len(states)} distinct controlled replacements and {len(cells)} prompt-cell replacements"
        )
        return
    import os
    from observations import Cache
    from scoring import Native

    marker = Path("/tmp/stage2-budget-guard")
    pod = os.environ.get("RUNPOD_POD_ID")
    if (
        not pod
        or not marker.is_file()
        or marker.read_text().strip() != pod
        or not os.environ.get("S2_REQUEST_NAME", "").startswith("jmlr4-s2e-")
        or not args.output
    ):
        parser.error("scoring expects the M6-B GPU job and a separate output path")
    if args.output.resolve().is_relative_to(args.work.resolve()):
        parser.error("write repair output separately from canonical runs")
    cache = Cache(args.cache or args.work / "hermes.sqlite", Native("hermes"))
    try:
        repair(cache, args.work, audit, args.inputs, args.output)
    finally:
        cache.close()


if __name__ == "__main__":
    main()
