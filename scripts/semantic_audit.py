"""Read saved Stage-2 results, independently regrade banks, and inventory label reach."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import ROOT, dump, load, records
from grader import final_answer, grade
from semantic_math import plain, scalar_answer

RUNS = ROOT / "runs"
WITNESS = "math500/test/prealgebra/2086.json"
PILOT_ROOT = ROOT.parent


def bank_audit(path):
    model, domain, name = path.relative_to(RUNS).parts
    fold = name.removesuffix("_banks.json")
    prompts = {x["id"]: x for x in records(ROOT / "inputs" / f"{domain}_{fold}.jsonl")}
    affected = {}
    conflicts = []
    tallies = Counter()
    fingerprint = {}
    for pid, bank in load(path).items():
        item = prompts[pid]
        for row in bank:
            tallies["completions"] += 1
            tallies["saved_status_" + row["status"]] += 1
            fixed = grade(item, row["text"], finished=row["finish"] == "stop")
            tallies["previous_wrong_or_unparsed"] += not row["correct"]
            candidate = fixed.get("answer") or fixed.get("extracted")
            if domain == "math":
                answer = row.get("answer") or row.get("extracted")
                if answer is None:
                    answer = final_answer(
                        row["text"],
                        allow_cases="gold_components" in item,
                        finished=row["finish"] == "stop",
                    )
                if answer:
                    scalar, conflict = scalar_answer(item, answer)
                    tallies["recognized_scalar_surfaces"] += scalar is not None
                    tallies["conflicting_entities_or_quantities"] += conflict
                    if conflict:
                        conflicts.append(
                            dict(
                                id=row["id"],
                                question=item["question"],
                                answer=answer,
                                gold=item["gold"],
                            )
                        )
            if row["correct"] != fixed["correct"]:
                affected[row["id"]] = dict(
                    problem=pid,
                    old_answer=row.get("answer") or row.get("extracted"),
                    new_answer=candidate,
                    old_status=row["status"],
                    new_status=fixed["status"],
                    old_correct=row["correct"],
                    new_correct=fixed["correct"],
                    gold=item["gold"],
                )
                tallies["corrected_to_" + str(fixed["correct"]).lower()] += 1
            fingerprint[row["id"]] = row["correct"]
    return (
        f"{model}/{domain}/{fold}",
        dict(counts=dict(tallies), affected=affected, conflicts=conflicts),
        fingerprint,
    )


def walk_vectors(root, path=()):
    if isinstance(root, dict):
        if isinstance(root.get("slots"), list) and isinstance(root.get("wrong"), list):
            yield "/".join(map(str, path)), root
        else:
            for k, v in root.items():
                yield from walk_vectors(v, (*path, k))
    elif isinstance(root, list):
        for k, v in enumerate(root):
            yield from walk_vectors(v, (*path, k))


def membership(audits, old_labels):
    reach = {}
    plan = {}
    for family, old in old_labels.items():
        folder = RUNS / family
        changes = {
            i: v
            for k, a in audits.items()
            if k.rpartition("/")[0] == family
            for i, v in a["affected"].items()
        }
        vector_hits = []
        panel_hits = []
        calibration_hits = []
        fresh_context_hits = []
        slot_uses = Counter()
        seen_wrong_slots = set()
        seen_wrong_peers = set()
        for file in sorted(folder.rglob("*.json")):
            if file.name.endswith(
                ("_banks.json", "_eligibility.json", "_natural.json")
            ):
                continue
            obj = load(file)
            rel = str(file.relative_to(RUNS))
            for pointer, row in walk_vectors(obj):
                ids = row["slots"]
                before = row["wrong"]
                if any(
                    i in old and old[i] == w for i, w in zip(ids, before, strict=True)
                ):
                    raise ValueError(
                        f"stored label differs from its bank at {rel}/{pointer}"
                    )
                seen_wrong_slots.update(
                    i for i, w in zip(ids, before, strict=True) if w
                )
                touched = [i for i in ids if i in changes]
                if not touched:
                    continue
                after = [
                    not changes[i]["new_correct"] if i in changes else w
                    for i, w in zip(ids, before, strict=True)
                ]
                slot_uses.update(touched)
                old_k = row.get("k")
                new_k = (
                    [sum(after[i] for i in panel) for panel in row["panels"]]
                    if "panels" in row
                    else None
                )
                if before != after or old_k != new_k:
                    vector_hits.append(
                        dict(
                            file=rel,
                            pointer=pointer,
                            problem=row["id"],
                            state=dict(
                                M=len(ids),
                                m=sum(before),
                                R=row.get("R"),
                                regime=row.get("regime"),
                            ),
                            old_m=sum(before),
                            new_m=sum(after),
                            old_k=old_k,
                            new_k=new_k,
                            changed_slots=touched,
                        )
                    )
            if isinstance(obj, list) and (
                file.name == "cal1_judgments.json" or "bernstein" in file.name
            ):
                for j, row in enumerate(obj):
                    refs = row.get("refs", row.get("peers", ()))
                    targets = [row["target"], *refs]
                    matched = [i for i in targets if i in changes]
                    if matched:
                        correct = lambda i: (
                            changes[i]["new_correct"] if i in changes else old[i]
                        )
                        new_k = sum(not correct(i) for i in refs)
                        old_focal = (
                            row["correct"] if "correct" in row else not row["wrong"]
                        )
                        calibration_hits.append(
                            dict(
                                file=rel,
                                row=j,
                                problem=row["id"],
                                old_k=row["k"],
                                new_k=new_k,
                                old_focal_correct=old_focal,
                                new_focal_correct=correct(row["target"]),
                                changed=matched,
                            )
                        )
            if isinstance(obj, list) and file.name == "open_pool_fresh_math.json":
                for j, row in enumerate(obj):
                    for role, ctx in row["contexts"].items():
                        touched = [i for i in ctx["slots"] if i in changes]
                        if touched:
                            correct = lambda i: (
                                changes[i]["new_correct"] if i in changes else old[i]
                            )
                            fresh_context_hits.append(
                                dict(
                                    file=rel,
                                    row=j,
                                    problem=row["id"],
                                    role=role,
                                    state=ctx["state"],
                                    old_m=sum(not old[i] for i in ctx["slots"]),
                                    new_m=sum(not correct(i) for i in ctx["slots"]),
                                    old_k=sum(not old[i] for i in ctx["refs"]),
                                    new_k=sum(not correct(i) for i in ctx["refs"]),
                                    changed=touched,
                                )
                            )
            if not isinstance(obj, dict):
                continue
            for cell, data in obj.get("concentration", {}).items():
                for j, row in enumerate(data["observations"]):
                    refs = row["refs"]
                    target = row["target"]
                    seen_wrong_peers.update(i for i in refs if not old[i])
                    affected = [i for i in [target, *refs] if i in changes]
                    if not affected:
                        continue
                    correct = lambda i: (
                        changes[i]["new_correct"] if i in changes else old[i]
                    )
                    k = sum(not correct(i) for i in refs)
                    if (k, correct(target)) != (row["k"], row["correct"]):
                        panel_hits.append(
                            dict(
                                file=rel,
                                pointer=f"concentration/{cell}/observations/{j}",
                                cell=cell,
                                problem=row["id"],
                                group=row["group"],
                                target=target,
                                refs=refs,
                                old_k=row["k"],
                                new_k=k,
                                old_focal_correct=row["correct"],
                                new_focal_correct=correct(target),
                                changed=affected,
                            )
                        )
        reach[family] = dict(
            vectors=vector_hits,
            concentration=panel_hits,
            calibration_cells=calibration_hits,
            fresh_contexts=fresh_context_hits,
            slot_uses=dict(slot_uses),
            distinct_used_wrong_slot_completions=len(seen_wrong_slots),
            distinct_used_wrong_concentration_peers=len(seen_wrong_peers),
            per_fold={
                k: dict(
                    affected_completions=len(a["affected"]),
                    affected_problems=len(
                        {v["problem"] for v in a["affected"].values()}
                    ),
                    impacted_vector_records=sum(
                        any(i in a["affected"] for i in row["changed_slots"])
                        for row in vector_hits
                    ),
                    impacted_concentration_rows=sum(
                        any(i in a["affected"] for i in row["changed"])
                        for row in panel_hits
                    ),
                )
                for k, a in audits.items()
                if k.rpartition("/")[0] == family
            },
        )
        plan[family] = rebuild_plan(reach[family])
    return reach, plan


def rebuild_plan(reach):
    initial_vectors = {
        "adverse_vectors.json",
        "favorable_vectors.json",
        "replicates_corr.json",
        "replicates_coll.json",
        "replicates_si.json",
    }
    controlled = set()
    for hit in reach["vectors"]:
        f = Path(hit["file"])
        if len(f.parts) < 5 or f.parts[2] not in ("stage_b", "stage_c", "stage_d"):
            continue
        if f.name in initial_vectors or f.name.startswith(
            ("sweep_", "single_state_", "factorial_")
        ):
            state = hit["state"]
            controlled.add(
                (
                    hit["file"],
                    hit["problem"],
                    state["M"],
                    state["m"],
                    state["R"],
                    state["regime"],
                )
            )
    return dict(
        controlled=sorted(controlled),
        concentration=sorted(
            {(r["file"], r["cell"], r["problem"]) for r in reach["concentration"]}
        ),
    )


def run():
    audits = {}
    labels = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=4) as executor:
        for k, data, old in executor.map(
            bank_audit, sorted(RUNS.glob("*/*/*_banks.json"))
        ):
            audits[k] = data
            labels[k.rpartition("/")[0]].update(old)
            print(k, data["counts"], flush=True)
    reach, plan = membership(audits, labels)
    # Full official answer replay is also exercised by the full pytest suite.
    import sys

    sys.path.insert(0, str(ROOT / "tests"))
    from test_stage2 import official_math_self_grades

    official, failures = official_math_self_grades()
    audit = dict(
        banks=audits,
        reach=reach,
        optional_rebuild_plan=plan,
        official_math=official,
        official_failures=failures,
    )
    dump(RUNS / "semantic_grading_audit.json", audit)
    witness = audits["hermes/math/test"]["affected"]
    assert all(witness[f"{WITNESS}#{i}"]["new_correct"] for i in (11, 27, 28, 29))
    ht = reach["hermes/math"]
    assert any(
        v["problem"] == WITNESS
        and v["old_m"] == 7
        and v["new_m"] == 6
        and v["file"].endswith("adverse_vectors.json")
        for v in ht["vectors"]
    )
    assert any(
        v["problem"] == WITNESS
        and v["old_k"] == 3
        and v["new_k"] == 0
        and v["group"] == "concentrated"
        for v in ht["concentration"]
    )
    assert not failures, failures


if __name__ == "__main__":
    run()
