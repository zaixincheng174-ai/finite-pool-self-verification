"""Freeze the v3 Test interventions from calibration records."""

from math import comb
from statistics import mean

from common import ROOT, dump, load
from certify import drift_ci, endpoint_max, head_to_head
from scoring import weights
from stage_a import chosen_states, bernstein_panel_audit

ORDER = ("qwen/math", "qwen/kk", "hermes/kk", "hermes/math")


def freeze_manifest(work, retained_manifest=None):
    frozen = load(work / "frozen_predictions.json")
    gate = load(work / "cal1_spending_gate.json")
    summary = load(work / "s2a_summary.json")
    if (
        any(v["fixture"] for v in (gate, frozen, summary))
        or set(frozen["families"]) != {"qwen/math"}
        or set(gate["families"]) != set(ORDER)
    ):
        raise ValueError(
            "v3 requires the completed four-family Stage 2A-v2 calibration"
        )
    families = {}
    for key in ORDER:
        folder = work / key
        plan = load(folder / "cal1_plan.json")
        choice = plan["choice"]
        cal = load(folder / "weight_rule.json")
        record = dict(
            choice=choice,
            weight_rule=cal,
            weight_fit_fold="cal1",
            anchor_grid=sorted({0, choice["fail"], choice["safe"], 1}),
            stage_a_cal1_passed=gate["families"][key]["passed"],
            P1=False,
            P2=False,
            P3=False,
        )
        if key == "qwen/math":
            result = frozen["families"][key]
            if result["choice"] != choice:
                raise ValueError("Qwen/MATH calibration arms differ")
            vectors = load(folder / "cal2_vectors.json")
            bounds = {}
            for role in ("coll", "second"):
                vs = vectors[choice[role]]
                q = vs[0]["q"]
                if [v["id"] for v in vs] != result["frame"]["selected_ids"] or len(
                    vs
                ) != 200:
                    raise ValueError("anchor replay requires the frozen 200 prompts")
                bounds[role] = drift_ci(
                    [
                        q
                        + endpoint_max(
                            v["wrong"], weights(v, cal), weights(v, cal, alpha=1), 0.85
                        )
                        for v in vs
                    ],
                    q,
                    6,
                )
                if retained_manifest is None and bounds[role]["ci"][1] >= 0:
                    raise ValueError("v3 anchor replay did not match the amendment")
            record.update(
                tier="primary_cal2",
                comparison=result["comparison"],
                frame=result["frame"],
                safe_cal2=0.85,
                anchor_replay=bounds,
                anchor_grid=sorted({*record["anchor_grid"], 0.85}),
                stage_a_cal2_passed=result["passed"],
            )
        else:
            vectors = load(folder / "cal1_vectors.json")
            ids = plan["frame"]["selected_ids"]
            comparisons = {}
            for state in chosen_states(choice):
                rows = {v["id"]: v for v in vectors[state.name]}
                prediction = head_to_head([rows[i] for i in ids], cal)
                prediction["missing_cells"] = [
                    list(cell) for cell in prediction["missing_cells"]
                ]
                comparisons[state.name] = prediction
            record.update(
                tier="cross_family_cal1",
                comparison=comparisons,
                calibration_ids=ids,
                stage_a_cal2_passed=None,
                interventional_forecast="Cal-1 Bernstein lattice on calibration_ids before Test",
            )
        if retained_manifest is not None:
            original = retained_manifest["families"][key]
            for field in ("choice", "tier", "anchor_grid", "safe_cal2"):
                if original.get(field) != record.get(field):
                    raise ValueError(f"regrade changed frozen {key} {field}")
            if key == "qwen/math":
                record["regrade_anchor_replay_passed"] = all(
                    b["ci"][1] < 0 for b in bounds.values()
                )
        families[key] = record
    manifest = dict(
        protocol_version=3,
        fixture=False,
        order=list(ORDER),
        families=families,
        paired_alpha=0.05 / 6,
        target=200,
        calibration_identity=load(work / "identity.json"),
    )
    path = work / "heldout_manifest.json"
    if path.exists():
        if load(path) != manifest:
            raise ValueError("existing held-out manifest differs")
    else:
        dump(path, manifest)
    return manifest


def complete_cal1_forecasts(study, manifest):
    path = study.work / "heldout_cal1_forecasts.json"
    if path.exists():
        return load(path)
    forecasts = {}
    for model in ("qwen", "hermes"):
        with study.session(model) as cache:
            for key in manifest["order"]:
                family = manifest["families"][key]
                if key.split("/")[0] != model or family["tier"] != "cross_family_cal1":
                    continue
                _, domain = key.split("/")
                folder = study.family(model, domain)
                ids = family["calibration_ids"]
                by_id = {x["id"]: x for x in study.rows(domain, "cal1")}
                states = chosen_states(family["choice"])
                R = states[0].R
                panels = bernstein_panel_audit(
                    [by_id[i] for i in ids],
                    load(folder / "cal1_banks.json"),
                    cache,
                    R,
                    family["weight_rule"],
                )
                dump(folder / "heldout_cal1_bernstein.json", panels)
                cells = {
                    (bad, k): mean(
                        v["weight"] for v in panels if v["wrong"] == bad and v["k"] == k
                    )
                    for bad in (False, True)
                    for k in range(R + 1)
                }
                forecasts[key] = {}
                for s in states:
                    q = s.q
                    c, w = [
                        sum(
                            comb(R, k) * q**k * (1 - q) ** (R - k) * cells[bad, k]
                            for k in range(R + 1)
                        )
                        for bad in (False, True)
                    ]
                    forecasts[key][s.name] = q * w / (q * w + (1 - q) * c) - q
    dump(path, forecasts)
    return forecasts


if __name__ == "__main__":
    freeze_manifest(ROOT / "runs")
