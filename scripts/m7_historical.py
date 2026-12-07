"""Replay historical banks and measure the reach of the additional M7 repairs."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from common import ROOT, dump, load, records
from grader import grade
from semantic_audit import membership
from semantic_math import repaired_gold

RUNS = ROOT / "runs"
WITNESS = "math500/test/prealgebra/1233.json"


def bank_replay(path):
    model, domain, name = path.relative_to(RUNS).parts
    fold = name.removesuffix("_banks.json")
    scope = f"{model}/{domain}/{fold}"
    baseline = load(RUNS / "semantic_grading_audit.json")["banks"][scope]["affected"]
    prompts = {r["id"]: r for r in records(ROOT / "inputs" / f"{domain}_{fold}.jsonl")}
    changes, saved = {}, {}
    counts = Counter()
    witness = None
    for pid, bank in load(path).items():
        item = prompts[pid]
        tally = Counter()
        for row in bank:
            key = row["id"]
            saved[key] = row["correct"]
            prev = baseline.get(key, {}).get("new_correct", row["correct"])
            fixed = grade(item, row["text"], finished=row["finish"] == "stop")
            counts["completions"] += 1
            tally["M5_correct"] += row["correct"]
            tally["M6A_correct"] += prev
            tally["M7_correct"] += fixed["correct"]
            if fixed["correct"] != prev:
                changes[key] = dict(
                    problem=pid,
                    M5_correct=row["correct"],
                    M6A_correct=prev,
                    new_correct=fixed["correct"],
                    old_answer=row.get("answer"),
                    new_answer=fixed["answer"] or fixed.get("extracted"),
                    new_status=fixed["status"],
                    repaired_reference=repaired_gold(item)["gold"],
                )
                counts["to_correct" if fixed["correct"] else "to_wrong"] += 1
        if pid == WITNESS:
            witness = {**tally, "completions": len(bank)}
    return scope, dict(counts=dict(counts), affected=changes, witness=witness), saved


def run():
    banks, labels = {}, defaultdict(dict)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for scope, audit, saved in pool.map(bank_replay, sorted(RUNS.glob("*/*/*_banks.json"))):
            banks[scope] = audit
            labels[scope.rpartition("/")[0]].update(saved)
            print(scope, audit["counts"], flush=True)
    assert sum(r["counts"]["completions"] for r in banks.values()) == 152320
    assert banks["qwen/math/test"]["witness"]["M7_correct"] == 32
    reach, _ = membership(banks, labels)
    for fam, entry in reach.items():
        for scope, totals in entry["per_fold"].items():
            affected = set(banks[scope]["affected"])
            vectors = [r for r in entry["vectors"] if affected.intersection(r["changed_slots"])]
            panels = [r for r in entry["concentration"] if affected.intersection(r["changed"])]
            totals["impacted_controlled_vector_records"] = sum(
                not r["file"].rsplit("/", 1)[-1].startswith("natural_") for r in vectors
            )
            totals["impacted_concentration_population_cells"] = len({
                (r["file"], r["cell"]) for r in panels
            })
            totals["impacted_concentration_prompt_cells"] = len({
                (r["file"], r["cell"], r["problem"]) for r in panels
            })
    return dict(banks=banks, reach=reach, incremental_baseline="M6-A regraded labels",
                reach_basis="Saved M5 vectors and concentration panels, relabeled by M7 changes")


if __name__ == "__main__":
    dump(RUNS / "m7_historical_percent_sensitivity.json", run())
