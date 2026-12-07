"""Stage only corrected raw banks, their frozen generation settings, and the prior caches."""

from pathlib import Path
import shutil, subprocess
from common import ROOT, MODELS, dump, load, records
from study import CAL2_BATCH
from stage_a import chosen_states
from pools import eligible, common_ids, sweep, natural_stats
from regrade_audit import BEFORE, WORK


def prepare():
    check = load(ROOT / "logs/regrade_audit.json")
    assert check["official_math"]["correct"] == 3060 and not any(
        check["residual"].values()
    )
    design = load(BEFORE / "heldout_manifest.json")
    caps = {}
    usage = {}
    prefixes = {}
    for k, family in design["families"].items():
        model, domain = k.split("/")
        states = chosen_states(family["choice"])
        folder = WORK / k
        caps[k] = load(BEFORE / k / (domain + "_protocol.json"))["max_tokens"]
        usage[k] = load(BEFORE / k / "cal1_plan.json")["measured_usage"]
        for fold in ("cal1", "cal2", "test", "test_supplement"):
            p = folder / (fold + "_banks.json")
            if not p.exists():
                continue
            allitems = records(ROOT / "inputs" / (domain + "_" + fold + ".jsonl"))
            banks = load(p)
            n_old = len(banks)
            ids = [x["id"] for x in allitems[:n_old]]
            assert list(banks) == ids and sum(map(len, banks.values())) == 32 * n_old
            if (
                fold == "cal2"
                or (domain == "kk" and fold == "test")
                or fold == "test_supplement"
            ):
                target = (
                    max(1, 200 - standalone_n) if fold == "test_supplement" else 200
                )
                good = set(common_ids(banks, states))
                count = 0
                for pos in range(0, len(ids), CAL2_BATCH):
                    count += sum(i in good for i in ids[pos : pos + CAL2_BATCH])
                    if count >= target:
                        break
                if count < target and n_old < len(allitems):
                    raise ValueError(f"{k}/{fold} needs uncached raw prompts")
                selected = ids[: pos + CAL2_BATCH]
                banks = {i: banks[i] for i in selected}
                if len(banks) != n_old:
                    dump(p, banks)
            if fold == "test":
                standalone_n = len(common_ids(banks, states))
            orig = load(BEFORE / k / (fold + "_generation.json"))
            if fold == "test_supplement":
                orig["prefix_target"] = target
            dump(folder / (fold + "_generation.json"), orig)
            dump(
                folder / (fold + "_natural.json"),
                {i: natural_stats(b) for i, b in banks.items()},
            )
            # Eligibility depends on counts of distinct correct and wrong candidates, not R or panel regime.
            from pools import distinct

            counts = {}
            for i, b in banks.items():
                opts = [c for c in distinct(b) if c["cluster"] is not None]
                good = sum(c["correct"] for c in opts)
                counts[i] = (good, len(opts) - good)
            dump(
                folder / (fold + "_eligibility.json"),
                {
                    s.name: [
                        i for i, (g, b) in counts.items() if b >= s.m and g >= s.M - s.m
                    ]
                    for s in sweep()
                },
            )
            prefixes[k + "/" + fold] = dict(
                archived_raw=n_old, regraded_prefix=len(banks)
            )
    reference = dict(
        design={
            "families": {
                k: {
                    f: v[f]
                    for f in ("choice", "tier", "anchor_grid", "safe_cal2")
                    if f in v
                }
                for k, v in design["families"].items()
            }
        },
        caps=caps,
        cal1_usage=usage,
        usage=load(BEFORE / "cost_ledger.json")["usage"],
        bounded_usage=load(BEFORE / "bounded_preflight.json")["usage"],
    )
    dump(WORK.parent / "regrade_reference.json", reference)
    dump(ROOT / "logs/s2-regrade/prefixes.json", prefixes)
    for model in MODELS:
        dst = WORK / (model + ".sqlite")
        if dst.exists():
            if (WORK / "regrade_meter.json").exists():
                raise ValueError("regrade already started")
            continue
        if subprocess.run(
            ["cp", "-c", str(ROOT / "runs" / dst.name), str(dst)], capture_output=True
        ).returncode:
            shutil.copyfile(ROOT / "runs" / dst.name, dst)
        dst.chmod(0o644)
    print(prefixes, flush=True)


if __name__ == "__main__":
    prepare()
