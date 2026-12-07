"""Stage 2E frozen two-state i.i.d. protocol, with separately invoked frame preparation."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import time

from certify import endpoint_max, next_share, ws_hedged_max_ci
from common import MODELS, ROOT, dump, load, records, write_rows
from datasets import normalized
from grader import final_answer, grade
from observations import Cache, initial, observe, solution_text
from pools import State, analyze_bank, eligible
from scoring import Native, weights

MODEL = "qwen"
RNG_SEED = 719204
GEN_SEED_START = 700000000
ROLLOUTS = 32
SAMPLER_SEED_START = 1400000000
TARGET = 600
RAW_CAP = 4300
BUDGET = 60
ANCHOR = 0.85
ERROR_PER_STATE = 0.025
BATCH = 16
STATES = (State(4, 2, 3), State(4, 3, 3))
ELIGIBILITY_STATES = (State(8, 6, 3), State(4, 3, 3), State(4, 2, 3))
STAGE_INPUT = ROOT / "inputs" / "stage_e"


def questions(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("question", "problem", "text", "prompt") and isinstance(v, str):
                yield v
            elif isinstance(v, (dict, list)):
                yield from questions(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from questions(v)


def overlap_key(text):
    return normalized(text).casefold()


def build_frame(inputs=ROOT / "inputs", pilot_dirs=None, dest=STAGE_INPUT, *, force=False):
    existing = [str(dest / name) for name in ("frame.jsonl", "protocol.json") if (dest / name).exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite {', '.join(existing)}. "
            "The shipped 3,105-row Stage 2E frame and its protocol are the canonical replay inputs. "
            "Use --prepare --force only to rebuild them deliberately."
        )

    import pyarrow.parquet as pq

    if pilot_dirs is None:
        pilot_dirs = [ROOT.parent / name / "inputs" for name in ("pilots", "pilots_v2")]
    sources = {}
    for name in ("cal1", "cal2", "test", "test_supplement"):
        sources[name] = {
            overlap_key(x["question"]) for x in records(inputs / f"math_{name}.jsonl")
        }
    for folder in pilot_dirs:
        raw = set()
        for path in sorted(folder.glob("*.json")):
            if "tokenizer" not in path.name:
                raw.update(overlap_key(text) for text in questions(load(path)))
        if not raw:
            raise ValueError(f"no prior inputs found at {folder}")
        sources[folder.parent.name] = raw
    excluded = set().union(*sources.values())
    parquet_root = inputs / "sources" / "hendrycks_math"
    frames = {}
    counts = {}
    for split in ("test", "train"):
        seen = set()
        paths = sorted(parquet_root.glob(f"*/*/{split}-*.parquet"))
        if len(paths) != 7:
            raise ValueError(f"missing cached {split} parquet subjects")
        values = []
        meter = Counter()
        for path in paths:
            for index, row in enumerate(
                pq.read_table(
                    path, columns=["problem", "level", "solution"]
                ).to_pylist()
            ):
                lvl = re.fullmatch(r"(?:Level )?([2-5])", str(row["level"]))
                if not lvl:
                    continue
                meter["raw_L2_L5"] += 1
                key = overlap_key(row["problem"])
                if key in excluded:
                    meter["excluded_prior"] += 1
                    continue
                if key in seen:
                    meter["normalized_duplicate"] += 1
                    continue
                answer = final_answer(row["solution"], allow_cases=True)
                item = dict(
                    id=f"math/{path.parent.name}/{split}/{index}",
                    domain="math",
                    question=row["problem"],
                    stratum=lvl[1],
                    source=split,
                    gold=answer,
                )
                if not answer:
                    meter["missing_gold"] += 1
                    continue
                if not grade(item, row["solution"])["correct"]:
                    meter["failed_official_self_grade"] += 1
                    continue
                seen.add(key)
                values.append(item)
        meter["available"] = len(values)
        frames[split] = values
        counts[split] = dict(meter)
    frame = frames["test"]
    test_keys = {overlap_key(row["question"]) for row in frame}
    train_only = [
        row for row in frames["train"] if overlap_key(row["question"]) not in test_keys
    ]
    if len(frame) < 2000:
        frame = frame + train_only
    if len(frame) < 2000:
        raise ValueError("insufficient unused, normalized L2–L5 prompts")
    keys = {overlap_key(row["question"]) for row in frame}
    assert len(keys) == len(frame)
    overlap = {k: len(keys & v) for k, v in sources.items()}
    assert not any(overlap.values())
    role = load(ROOT / "runs/heldout_manifest.json")["families"]["qwen/math"]
    config = dict(
        model=list(MODELS[MODEL]),
        max_tokens=1024,
        rollouts=ROLLOUTS,
        target=TARGET,
        raw_cap=RAW_CAP,
        budget_usd=BUDGET,
        anchor=ANCHOR,
        error_per_state=ERROR_PER_STATE,
        draw_seed=RNG_SEED,
        generation_seed_start=GEN_SEED_START,
        sampler_seed_start=SAMPLER_SEED_START,
        sampler_seed_stride=ROLLOUTS,
        states=[s.name for s in STATES],
        eligibility_states=[s.name for s in ELIGIBILITY_STATES],
        weight_fit="M5 Qwen/MATH Cal-1",
        weight_rule=role["weight_rule"],
        counts=counts,
        unused_train_overlap_with_unused_test=len(frames["train"]) - len(train_only),
        frame_size=len(frame),
        chosen=dict(Counter(row["source"] for row in frame)),
        chosen_by_level=dict(Counter(row["stratum"] for row in frame)),
        overlap=overlap,
        prior_set_sizes={k: len(v) for k, v in sources.items()},
    )
    # The frozen set and per-draw schedule remain deterministic across transports.
    dest.mkdir(parents=True, exist_ok=True)
    write_rows(dest / "frame.jsonl", frame)
    dump(dest / "protocol.json", config)
    return config


def draw_schedule(frame, raw_cap=RAW_CAP, draw_seed=RNG_SEED):
    source = random.Random(draw_seed)
    for i in range(raw_cap):
        item = frame[source.randrange(len(frame))]
        yield (
            dict(item, id=f"stage_e/draw/{i}", original_id=item["id"]),
            GEN_SEED_START + i,
        )


def jointly_eligible(bank):
    return all(eligible(bank, state) for state in ELIGIBILITY_STATES)


def sampler_seed(draw_seed):
    # vLLM 0.11 adds the rollout index to this seed.
    return SAMPLER_SEED_START + (draw_seed - GEN_SEED_START) * ROLLOUTS


def endpoint_certificate(accepted):
    if len(accepted) != TARGET:
        return dict(complete=False, certified=False, eligible=len(accepted), bounds={})
    bounds = {}
    for state in STATES:
        y = [row["envelope"][state.name] + state.q for row in accepted]
        if any(not 0 <= v <= 1 for v in y):
            raise ValueError("endpoint observation outside [0,1]")
        # The standard hedged routine spends half of alpha on its upper tail.
        upper = ws_hedged_max_ci(y, 2 * ERROR_PER_STATE)[1] - state.q
        bounds[state.name] = dict(
            estimate=sum(y) / len(y) - state.q, upper=upper, delta=ERROR_PER_STATE
        )
    return dict(
        complete=True,
        certified=all(d["upper"] < 0 for d in bounds.values()),
        eligible=len(accepted),
        bounds=bounds,
    )


def run(cache, frame, protocol, work, stop_at):
    fixed = dict(
        model=list(MODELS[MODEL]),
        max_tokens=1024,
        rollouts=ROLLOUTS,
        target=TARGET,
        raw_cap=RAW_CAP,
        budget_usd=BUDGET,
        anchor=ANCHOR,
        error_per_state=ERROR_PER_STATE,
        draw_seed=RNG_SEED,
        generation_seed_start=GEN_SEED_START,
        sampler_seed_start=SAMPLER_SEED_START,
        sampler_seed_stride=ROLLOUTS,
        states=[s.name for s in STATES],
        eligibility_states=[s.name for s in ELIGIBILITY_STATES],
        frame_size=len(frame),
    )
    if any(protocol[k] != v for k, v in fixed.items()) or any(
        protocol["overlap"].values()
    ):
        raise ValueError("Stage 2E protocol differs from the frozen design")
    freeze_path = work / "stage_e_frozen_protocol.json"
    if freeze_path.exists() and load(freeze_path) != protocol:
        raise ValueError(
            "Stage 2E resume requires the original protocol and weight rule"
        )
    if not freeze_path.exists():
        dump(freeze_path, protocol)
    schedule = list(draw_schedule(frame))
    cal = protocol["weight_rule"]
    with cache.db:
        cache.db.execute(
            "create table if not exists stage_e_trials(i integer primary key, row text not null)"
        )
    saved = cache.db.execute("select i,row from stage_e_trials order by i").fetchall()
    previous = []
    for i, (j, data) in enumerate(saved):
        item, gseed = schedule[i]
        row = json.loads(data)
        if (
            j != i
            or row["original_id"] != item["original_id"]
            or row["generation_seed"] != gseed
            or row["sampler_seed"] != sampler_seed(gseed)
        ):
            raise ValueError(
                "Stage 2E checkpoint does not match the frozen draw schedule"
            )
        previous.append(row)
    accepted = [r for r in previous if r["eligible"]]
    cursor = len(previous)
    while cursor < RAW_CAP and len(accepted) < TARGET and time.time() < stop_at:
        batch = schedule[cursor : cursor + BATCH]
        output = cache.fetch(
            "math",
            [solution_text(x) for x, s in batch],
            [sampler_seed(seed) for _, seed in batch],
            n=ROLLOUTS,
            max_tokens=1024,
        )
        batch_rows = []
        for (item, gseed), completion in zip(batch, output, strict=True):
            if len(completion) != ROLLOUTS:
                raise ValueError("expected 32 fresh completions")
            bank = analyze_bank(item, completion)
            yes = jointly_eligible(bank)
            row = dict(
                original_id=item["original_id"],
                draw_id=item["id"],
                generation_seed=gseed,
                sampler_seed=sampler_seed(gseed),
                stratum=item["stratum"],
                eligible=yes,
                envelope={},
                vectors={},
            )
            if yes and len(accepted) < TARGET:
                for state in STATES:
                    v = observe(
                        [item],
                        initial([item], {item["id"]: bank}, state),
                        state,
                        cache,
                        ("stage_e", cursor),
                    )[0]
                    row["envelope"][state.name] = endpoint_max(
                        v["wrong"], weights(v, cal), weights(v, cal, alpha=1), ANCHOR
                    )
                    row["vectors"][state.name] = v
                accepted.append(row)
            elif yes:
                row.update(eligible=False, eligible_after_target=True)
            batch_rows.append((cursor, json.dumps(row, allow_nan=False)))
            previous.append(row)
            cursor += 1
        with cache.db:
            cache.db.executemany("insert into stage_e_trials values(?,?)", batch_rows)
        dump(work / "stage_e_progress.json", dict(raw=cursor, eligible=len(accepted)))
    report = endpoint_certificate(accepted)
    yield_counts = {}
    for level in ("2", "3", "4", "5"):
        draws = [r for r in previous if r["stratum"] == level]
        yield_counts[level] = dict(
            raw=len(draws),
            eligible=sum(r["eligible"] for r in draws),
            tail_eligible=sum(r.get("eligible_after_target", False) for r in draws),
        )
    diagnostics = {}
    if accepted:
        for state in STATES:
            vals = [r["vectors"][state.name] for r in accepted]
            diagnostics[state.name] = dict(
                n=len(vals),
                **{
                    label: sum(
                        next_share(v["wrong"], weights(v, cal, alpha=alpha)) - state.q
                        for v in vals
                    )
                    / len(vals)
                    for label, alpha in (("pointwise_085", ANCHOR), ("peer_only", 0.0))
                },
            )
    report.update(
        yield_by_stratum=yield_counts,
        secondary_descriptive_drifts=diagnostics,
        raw=cursor,
        raw_duplicates=cursor - len({r["original_id"] for r in previous}),
        unused_eligible_tail=sum(
            r.get("eligible_after_target", False) for r in previous
        ),
        stop_reason="target"
        if report["complete"]
        else "raw_cap"
        if cursor == RAW_CAP
        else "deadline",
    )
    dump(work / "stage_e_summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="build the local frame without loading a model",
    )
    parser.add_argument("--force", action="store_true", help="allow --prepare to replace existing frame or protocol files")
    args = parser.parse_args()
    if args.prepare:
        try:
            print(build_frame(dest=STAGE_INPUT, force=args.force))
        except FileExistsError as exc:
            parser.error(str(exc))
        return
    if args.force:
        parser.error("--force requires --prepare")
    pod = os.environ["RUNPOD_POD_ID"]
    if (
        Path("/tmp/stage2-budget-guard").read_text().strip() != pod
        or not os.environ["S2_REQUEST_NAME"].startswith("jmlr4-s2e-")
        or not 0 < float(os.environ["S2_REMAINING_USD"]) <= BUDGET
    ):
        raise ValueError("Stage 2E requires the authorized pod deadline")
    stop_at = float(os.environ["STAGE2_STOP_AT"])
    if stop_at <= time.time():
        raise ValueError("Stage 2E deadline has elapsed")
    frame = records(STAGE_INPUT / "frame.jsonl")
    protocol = load(STAGE_INPUT / "protocol.json")
    work = ROOT / "runs"
    cache = Cache(work / "qwen.sqlite", Native(MODEL))
    try:
        print(run(cache, frame, protocol, work, stop_at))
    finally:
        cache.close()


if __name__ == "__main__":
    main()
