"""Recompute the Hermes/MATH fixed-frame estimates with affected rows replaced."""

from collections import Counter
from pathlib import Path

from certify import endpoint_max
from common import ROOT, dump, load
from forecast_analysis import source_labels
from r1_diagnostics import ALLOCS, Frame, means
from scoring import weights


def headline(pop, population, repaired, cal, audit):
    folder = ROOT / "runs/hermes/math"
    bpath = folder / "stage_b" / pop
    dpath = folder / "stage_d" / pop
    b = load(bpath / "results.json")
    d = load(dpath / "results.json")
    frame = load(bpath / "frame.json")
    math500 = set(load(folder / "test_banks.json"))
    state_rows = {
        role: load(bpath / f"replicates_{role}.json")[0]
        if role in ("corr", "coll")
        else load(dpath / f"{role}_vectors.json")
        for role in ("corr", "coll", "adverse", "favorable")
    }
    design = load(ROOT / "runs/heldout_manifest.json")["families"]["hermes/math"]
    state_names = {k: design["choice"][k] for k in ("corr", "coll")}
    state_names.update(
        adverse=state_names["coll"], favorable=design["choice"]["second"]
    )
    states = {(r["problem"], r["state"]): r for r in repaired["controlled"]}
    effects = {role: {"replaced": [], "ineligible": []} for role in state_rows}
    new = {}
    reach = audit["reach"]["hermes/math"]["vectors"]
    for role, rows in state_rows.items():
        if role in ("corr", "coll"):
            old_file = f"hermes/math/stage_b/{pop}/replicates_{role}.json"
            # Only the first Step-1 replicate supplies the headline.
            affected = {
                r["problem"]
                for r in reach
                if r["file"] == old_file and r["pointer"].split("/")[0] == "0"
            }
        else:
            old_file = f"hermes/math/stage_d/{pop}/{role}_vectors.json"
            affected = {r["problem"] for r in reach if r["file"] == old_file}
        new[role] = {}
        for row in rows:
            pid = row["id"]
            if pid in affected:
                repair = states[pid, state_names[role]]
                if not repair["eligible"]:
                    effects[role]["ineligible"].append(pid)
                    continue
                row = repair["vector"]
                effects[role]["replaced"].append(pid)
            new[role][pid] = row

    def row_frame(*roles):
        drop = set().union(*(set(frame["selected_ids"]) - new[r].keys() for r in roles))
        return Frame(frame["selected_ids"], frame["population_weights"], math500, drop)

    sframe = row_frame("corr", "coll")
    size = sframe.paired(
        means(new["coll"].values(), cal), means(new["corr"].values(), cal)
    )
    anchor = d["safe_anchor"]
    reconstructed = dict(size_shift=size, pool_replacements=effects, concentration={})
    for role, reference in (("adverse", 0.0), ("favorable", 1.0)):
        fr = row_frame(role)
        rows = new[role].values()
        g = means(rows, cal, alpha=anchor)
        h = means(rows, cal, alpha=reference)
        envelope = {
            v["id"]: endpoint_max(
                v["wrong"], weights(v, cal), weights(v, cal, alpha=1), anchor
            )
            + v["q"]
            for v in rows
        }
        q = next(iter(rows))["q"]
        reconstructed[role] = dict(
            paired=fr.paired(g, h),
            drift=fr.ci(g, q),
            envelope=fr.ci(envelope, q),
            n=len(fr.ids),
        )

    replacement = {(r["problem"], r["cell"]): r for r in repaired["concentration"]}
    for cell, original in b["concentration"].items():
        old_file = f"hermes/math/stage_b/{pop}/results.json"
        affected = {
            r["problem"]
            for r in audit["reach"]["hermes/math"]["concentration"]
            if r["file"] == old_file and r["cell"] == cell
        }
        observations = [r for r in original["observations"] if r["id"] not in affected]
        include = []
        drop = []
        for pid in original["selected_ids"]:
            if pid not in affected:
                continue
            repair = replacement[pid, cell]
            if repair["eligible"]:
                observations.extend(repair["result"]["observations"])
                include.append(pid)
            else:
                drop.append(pid)
        source = (
            {"natural": 1.0}
            if pop == "standalone"
            else {"MATH-500": 1.0, "supplement": 1.0}
        )
        counts = Counter(
            source_labels(original["ordered_intersection"], math500, source).values()
        )
        mass = {k: v / sum(counts.values()) for k, v in counts.items()}
        fr = Frame(original["selected_ids"], mass, math500, drop)
        ci = {}
        for focal in (True, False):
            pairs = {
                group: {
                    r["id"]: r["acceptance"]
                    for r in observations
                    if r["correct"] == focal and r["group"] == group
                }
                for group in ("concentrated", "dispersed")
            }
            assert set(fr.ids) == set(pairs["concentrated"]) == set(pairs["dispersed"])
            ci[str(focal)] = {
                str(k): fr.paired(pairs["concentrated"], pairs["dispersed"], k)
                for k in ALLOCS
            }
        reconstructed["concentration"][cell] = dict(
            n=len(fr.ids), replaced=include, ineligible=drop, bounds=ci
        )
    ad = d["adverse"]["pareto"][str(anchor)]["vs_peer"]
    fav = d["favorable"]["pareto"][str(anchor)]["vs_blind"]
    assert (
        abs(
            population["post_M5"]["D"]["anchor_curves"]["adverse"][str(anchor)][
                "vs_peer"
            ]["drift"]
            - ad["drift"]
        )
        < 1e-10
    )
    assert (
        abs(
            population["post_M5"]["D"]["anchor_curves"]["favorable"][str(anchor)][
                "vs_blind"
            ]["drift"]
            - fav["drift"]
        )
        < 1e-10
    )
    return dict(
        n_M5=len(frame["selected_ids"]),
        n_M6A=population["exclusion"]["n"],
        anchor=anchor,
        M5=dict(
            size_shift=b["paired"]["P1_coll_minus_corr"],
            adverse=ad,
            favorable=fav,
            concentration=population["post_M5"]["B"]["concentration"],
        ),
        M6A_exclusion=dict(
            size_shift=population["exclusion"]["B"]["paired_size"],
            adverse=population["exclusion"]["D"]["anchor_curves"]["adverse"][
                str(anchor)
            ]["vs_peer"],
            favorable=population["exclusion"]["D"]["anchor_curves"]["favorable"][
                str(anchor)
            ]["vs_blind"],
            concentration=population["exclusion"]["B"]["concentration"],
        ),
        reconstructed=reconstructed,
    )


def run(repaired):
    result = {}
    cal = load(ROOT / "runs/heldout_manifest.json")["families"]["hermes/math"][
        "weight_rule"
    ]
    audit = load(ROOT / "runs/semantic_grading_audit.json")
    diag = load(ROOT / "runs/r1_diagnostics.json")["populations"]
    for pop in ("standalone", "combined"):
        result[pop] = headline(pop, diag[f"hermes/math/{pop}"], repaired, cal, audit)
    witness = "math500/test/prealgebra/2086.json"
    return dict(
        populations=result,
        witness=dict(
            grades=repaired["witness"],
            adverse=[
                r
                for r in repaired["controlled"]
                if r["problem"] == witness and r["state"] == "8-7-6-LOO-WR"
            ][0],
            concentration_R3_k3=[
                r
                for r in repaired["concentration"]
                if r["problem"] == witness and r["cell"] == "3/3"
            ][0],
        ),
        estimand="Deterministic Step-1 replacements on previously selected affected rows; ineligible replacements omitted without refill; original source weights and Cal-1 transform.",
    )


if __name__ == "__main__":
    dest = ROOT / "runs/stage_e"
    dump(
        dest / "hermes_reconstructed_headlines.json",
        run(load(dest / "hermes_repair_summary.json")),
    )
