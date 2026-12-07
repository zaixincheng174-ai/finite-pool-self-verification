"""Read-only Round-1 replay over stored judgments, paired prompts and anchored trajectories."""

from collections import Counter, defaultdict
from statistics import mean
import math
import re

from certify import drift_ci, endpoint_max
from common import ROOT, dump, load, records
from forecast_analysis import ROLES, source_labels, state_of
from heldout import decision_ci, paired_contrast, frame_mean
from certify import next_share
from scoring import weights

RUNS = ROOT / "runs"
ALLOCS = (6, 18, 36)


class Frame:
    def __init__(self, ids, masses, standalone, drop=frozenset()):
        self.ids = [i for i in ids if i not in drop]
        self.src = source_labels(self.ids, standalone, masses)
        kept = {self.src[i] for i in self.ids}
        self.mass = {
            s: w / sum(masses[k] for k in kept) for s, w in masses.items() if s in kept
        }
        self.items = [
            dict(id=i, **({"source": self.src[i]} if "natural" not in masses else {}))
            for i in self.ids
        ]

    def avg(self, values):
        return (
            frame_mean([values[i] for i in self.ids], self.items, self.mass)
            if self.ids
            else None
        )

    def ci(self, values, q, K=6):
        return (
            decision_ci(
                [values[i] for i in self.ids],
                q,
                self.items,
                K=K,
                target_weights=self.mass,
            )
            if self.ids
            else None
        )

    def paired(self, left, right, K=6):
        return (
            paired_contrast(
                {i: left[i] for i in self.ids},
                {i: right[i] for i in self.ids},
                self.items,
                self.mass,
                K=K,
            )
            if self.ids
            else None
        )


def means(rows, cal, rule="soft", alpha=0):
    return {
        r["id"]: next_share(r["wrong"], weights(r, cal, rule, alpha=alpha))
        for r in rows
    }


def cov_replay(summary, frame):
    pools = {r["id"]: r for r in summary["pools"]}
    if set(pools) != set(frame.ids):
        values = [i for i in frame.ids if i in pools]
    else:
        values = frame.ids
    if not values:
        return None
    # Published theorem2 prints equal prompt weight per difficulty stratum.
    avg = lambda field: mean(pools[i][field] for i in values)
    Z = avg("Z")
    q = avg("q")
    a = avg("A")
    estimator = summary.get("cov_estimator")
    if estimator == "unbiased_sample":
        empirical = avg("empirical_cov_for_identity")
        unbiased = avg("within_cov")
    elif estimator is None:
        empirical = avg("within_cov")
        unbiased = 2 * empirical
    else:
        raise ValueError(f"Unknown covariance estimator {estimator}")
    return dict(
        n=len(values),
        old_within_empirical_cov=empirical,
        within_unbiased_two_draw_cov=unbiased,
        between_q_acceptance_cov=mean(
            (pools[i]["q"] - q) * (pools[i]["Z"] - Z) for i in values
        ),
        direct=avg("drift"),
        identity_reconstruction=avg("reconstructed"),
        identity_error=abs(avg("drift") - avg("reconstructed")),
        pooled_J=(Z - a) / (1 - q) - a / q if q not in (0, 1) else None,
    )


def trajectory(path, frame, bank):
    traj = []
    for rows in load(path):
        q = {}
        vote = {}
        wrong_only = {}
        for r in rows:
            i = r["id"]
            if i not in frame.src:
                continue
            q[i] = r["next_q"]
            wrong_only[i] = r["next_q"] == 1
            ns = Counter(
                bank[c]["cluster"] for c in r["new"] if bank[c]["cluster"] is not None
            )
            choice = min(ns, key=lambda x: (-ns[x], x)) if ns else None
            vote[i] = choice is not None and any(
                bank[c]["cluster"] == choice and bank[c]["correct"] for c in r["new"]
            )
        traj.append(
            dict(
                wrong=frame.avg(q),
                plurality_accuracy=frame.avg(vote),
                all_wrong=frame.avg(wrong_only),
                all_wrong_count=sum(wrong_only.values()),
                n=len(q),
            )
        )
    return traj


def anchors(d, dpath, frame, cal):
    out = {}
    for pool in ("adverse", "favorable", "natural"):
        rows = load(dpath / f"{pool}_vectors.json")
        baseline = means(rows, cal)
        blind = means(rows, cal, alpha=1)
        q = {r["id"]: r["q"] for r in rows}
        curves = {}
        for token in d[pool]["pareto"]:
            alpha = float(token)
            w = means(rows, cal, alpha=alpha)
            z = {i: max(v, blind[i]) for i, v in w.items()}
            fixed = pool != "natural"
            curves[token] = dict(
                drift=frame.ci(w, rows[0]["q"]) if fixed else frame.paired(w, q),
                envelope=frame.ci(z, rows[0]["q"]) if fixed else frame.paired(z, q),
                vs_peer=frame.paired(w, baseline),
                vs_blind=frame.paired(w, blind),
            )
        out[pool] = curves
    return out


def chronology():
    out = {}
    for label, root in (
        ("archived_Pre_M5", ROOT / "runs_pre_regrade"),
        ("post_M5", RUNS),
    ):
        raw = load(root / "frozen_predictions.json")["families"]["qwen/math"]
        design = load(root / "heldout_manifest.json")["families"]["qwen/math"]
        cal = design["weight_rule"]
        x = load(root / "qwen/math/cal2_vectors.json")
        subset = raw["frame"]["selected_ids"]
        role_to_state = design["choice"]
        f = Frame(subset, {"natural": 1.0}, set())
        roles = {r: means(x[role_to_state[r]], cal) for r in ROLES}
        out[label] = dict(
            gate={k: raw[k] for k in ("P1", "P2", "P3", "passed")},
            original_bounds=raw["bounds"],
            paired_size=f.paired(roles["coll"], roles["corr"]),
            paired_si=f.paired(roles["si"], roles["coll"]),
            anchor_085={},
        )
        for role in ("coll", "second"):
            state = state_of(role_to_state[role])
            data = x[state.name]
            point = means(data, cal, alpha=0.85)
            b = means(data, cal, alpha=1)
            envelope = {i: max(point[i], b[i]) for i in subset}
            out[label]["anchor_085"][role] = dict(
                pointwise=f.ci(point, state.q),
                endpoint_envelope=f.ci(envelope, state.q),
                pure_blind=f.ci(b, state.q),
            )
    out["amendment_v3"] = dict(
        chronology="after seeing Cal-2, before opening Test",
        paired_and_fine_grid="Exploratory Cal-2 replay used to authorize fixed held-out evaluation. Original gate stayed failed.",
        text_reported_fine_grid_pp={
            "coll": [-5.23, -10.41, -1.25],
            "second": [-7.72, -12.40, -2.70],
        },
        route="Pointwise 0.85 and endpoint maxima independently replayed below. Amendment's printed values differ from stored-vector replay.",
    )
    return out


def analyze(audit):
    summaries = load(RUNS / "s2b_summary.json")["populations"]
    rules = load(RUNS / "heldout_manifest.json")["families"]
    result = {}
    baseline_forecasts = load(RUNS / "forecast_analysis.json")["primary"]
    all_counts = defaultdict(Counter)
    fresh_changes = []
    from grader import grade
    from stage_e import overlap_key, questions as extract_questions

    questions = {
        r["id"]: r
        for fold in ("test", "test_supplement")
        for r in records(ROOT / "inputs" / f"math_{fold}.jsonl")
    }
    for key, entry in summaries.items():
        fam, _, population = key.rpartition("/")
        cal = rules[fam]["weight_rule"]
        folder = RUNS / fam
        standalone = set(load(folder / "test_banks.json"))
        banks = load(folder / "test_banks.json")
        if population == "combined":
            banks.update(load(folder / "test_supplement_banks.json"))
        flat = {c["id"]: c for b in banks.values() for c in b}
        bpath = (RUNS / entry["path"]).parent
        cpath = folder / "stage_c" / population
        dpath = folder / "stage_d" / population
        b = load(bpath / "results.json")
        c = load(cpath / "results.json")
        d = load(dpath / "results.json")
        f = load(bpath / "frame.json")
        bad = {
            v["problem"]
            for k, a in audit["banks"].items()
            if k.rpartition("/")[0] == fam
            for v in a["affected"].values()
        }
        fresh = (
            load(cpath / "open_pool_fresh_math.json")
            if (cpath / "open_pool_fresh_math.json").exists()
            else None
        )
        if fresh:
            for row in fresh:
                for role, context in row["contexts"].items():
                    for completion in context["responses"]:
                        new = grade(
                            questions[row["id"]],
                            completion["text"],
                            finished=completion["finish"] == "stop",
                        )
                        if bool(new["correct"]) != bool(completion["correct"]):
                            bad.add(row["id"])
                            fresh_changes.append(
                                dict(
                                    population=key,
                                    prompt=row["id"],
                                    role=role,
                                    completion=completion["id"],
                                    old=completion["correct"],
                                    new=new["correct"],
                                    answer=completion["answer"],
                                    regraded=new["answer"],
                                )
                            )
        results = {}
        for tag, drop in (("post_M5", set()), ("exclusion", bad)):
            frame = Frame(f["selected_ids"], f["population_weights"], standalone, drop)
            main = {
                r: means(load(bpath / f"replicates_{r}.json")[0], cal) for r in ROLES
            }
            vf = {
                r: {x["id"]: x["expected_q"] for x in load(cpath / f"{r}_vf.json")[0]}
                for r in ROLES[:2]
            }
            q = state_of(rules[fam]["choice"]["coll"]).q
            cov = {}
            for name, groups in b["theorem2_by_stratum"].items():
                cov[name] = {g: cov_replay(p, frame) for g, p in groups.items()}
            adj = {}
            concentration = {}
            for key_s, sweep in b["sweep"].items():
                if not sweep["ids"]:
                    continue
                # Every <=16 arm in a cell was evaluated on identical prompt IDs.
                names = sorted(sweep["states"], key=lambda n: state_of(n).M)
                if not names:
                    continue
                sample = Frame(
                    sweep["ids"],
                    sweep["states"][names[0]]["soft"]["population_weights"],
                    standalone,
                    drop,
                )
                cols = {
                    state_of(n).M: means(load(bpath / f"sweep_{n}.json"), cal)
                    for n in names
                }
                q_s = state_of(names[0]).q
                adj[key_s] = dict(
                    n=len(sample.ids),
                    marginal={M: sample.ci(v, q_s) for M, v in cols.items()},
                    adjacent={
                        f"{a} - {z}": sample.paired(cols[a], cols[z])
                        for a, z in ((4, 8), (8, 16))
                        if a in cols and z in cols
                    },
                )
            for cell, rec in b["concentration"].items():
                m = Counter(
                    source_labels(
                        rec["ordered_intersection"],
                        standalone,
                        {"natural": 1.0}
                        if population == "standalone"
                        else {"MATH-500": 1, "supplement": 1},
                    ).values()
                )
                mass = {s: v / sum(m.values()) for s, v in m.items()}
                sample = Frame(rec["selected_ids"], mass, standalone, drop)
                concentration[cell] = {}
                for correct in (False, True):
                    first = {
                        r["id"]: r["acceptance"]
                        for r in rec["observations"]
                        if r["correct"] == correct and r["group"] == "concentrated"
                    }
                    second = {
                        r["id"]: r["acceptance"]
                        for r in rec["observations"]
                        if r["correct"] == correct and r["group"] == "dispersed"
                    }
                    ci = {str(K): sample.paired(first, second, K) for K in ALLOCS}
                    concentration[cell][str(correct)] = ci
                    for K, value in ci.items():
                        stat = all_counts[f"{tag}/{correct}/{K}"]
                        stat["total"] += 1
                        if value:
                            stat["negative"] += value["ci"][1] < 0
                            stat["positive"] += value["ci"][0] > 0
            a = anchors(d, dpath, frame, cal)
            safe = str(d["safe_anchor"])
            mb = {r: frame.ci(y, q) for r, y in main.items()}
            vc = {r: frame.ci(y, q, K=2) for r, y in vf.items()}
            forecasts = {}
            if frame.ids:
                for method, field in (
                    ("direct", "finite_prediction"),
                    ("interventional_mf", "interventional_mf_prediction"),
                    ("observed_mf", "mean_field_prediction"),
                    ("zero", None),
                ):
                    e = [
                        (
                            mb[r]["drift"]
                            - (0 if field is None else b["confirmation"][r][field])
                        )
                        ** 2
                        for r in ROLES
                        if field is None or b["confirmation"][r][field] is not None
                    ]
                    forecasts[method] = dict(
                        arms=len(e), rmse=math.sqrt(mean(e)) if e else None
                    )
            if frame.ids:
                paired_structural = baseline_forecasts[key]["predictions"][
                    "same_cell_finite"
                ]
                forecasts["same_cell_finite"] = dict(
                    arms=3,
                    rmse=math.sqrt(
                        mean(
                            (mb[r]["drift"] - paired_structural[r]) ** 2 for r in ROLES
                        )
                    ),
                )
            factorial = {}
            for regime, value in b["factorial"].items():
                if regime == "LOO-WR":
                    factorial[regime] = mb["coll"]
                elif regime == "SI-WR":
                    factorial[regime] = mb["si"]
                elif (bpath / f"factorial_{regime}.json").is_file():
                    factorial[regime] = frame.ci(
                        means(load(bpath / f"factorial_{regime}.json"), cal), q
                    )
                else:
                    factorial[regime] = value
            for_safety = [a[x][safe]["envelope"] for x in ("adverse", "favorable")]
            results[tag] = dict(
                n=len(frame.ids),
                excluded=[i for i in f["selected_ids"] if i in drop],
                source_weights=frame.mass,
                B=dict(
                    marginal=mb,
                    paired_size=frame.paired(main["coll"], main["corr"]),
                    paired_si=frame.paired(main["si"], main["coll"]),
                    forecast_rmse=forecasts,
                    factorial=factorial,
                    theorem2=cov,
                    adjacent=adj,
                    concentration=concentration,
                    tracks={},
                ),
                C=dict(
                    marginal=vc,
                    paired=frame.paired(vf["coll"], vf["corr"], K=2),
                    tracks={},
                ),
                D=dict(
                    anchor_curves=a,
                    both_safe=all(x and x["ci"][1] < 0 for x in for_safety),
                    tracks={},
                ),
            )
            row = results[tag]
            for phase, root, headers in (
                ("B", bpath, b["tracks"]),
                ("C", cpath, c["tracks"]),
            ):
                for name, v in headers.items():
                    if name.endswith("_plurality"):
                        row[phase]["tracks"][name] = dict(
                            accuracy=frame.avg({i: x["correct"] for i, x in v.items()})
                        )
                    else:
                        row[phase]["tracks"][name] = trajectory(
                            root / (name + ".json"), frame, flat
                        )
            for pool in ("adverse", "favorable", "natural"):
                row["D"]["tracks"][pool] = {
                    alpha: trajectory(dpath / f"{pool}_{alpha}.json", frame, flat)
                    for alpha in d[pool]["tracks"]
                }
            row["D"]["tracks"]["repeat_safe"] = trajectory(
                dpath / "repeat_safe.json", frame, flat
            )
            natural = d["natural"]
            row["D"]["natural_baseline"] = dict(
                full_bank_wrong=frame.avg(
                    {i: v[0] for i, v in natural["raw_vs_initial_wrong_share"].items()}
                ),
                sample_wrong=frame.avg(
                    {i: v[1] for i, v in natural["raw_vs_initial_wrong_share"].items()}
                ),
                full_plurality=frame.avg(
                    {i: v["correct"] for i, v in natural["full_bank_plurality"].items()}
                ),
                pool_plurality=frame.avg(
                    {i: v["correct"] for i, v in natural["majority"].items()}
                ),
            )
            row["C"]["coverage"] = {
                r: frame.avg(
                    {
                        j["id"]: mean(
                            [x is not None for h in batches for x in h[i]["verdict"]]
                        )
                        for i, j in enumerate(batches[0])
                    }
                )
                for r in ROLES[:2]
                for batches in [load(cpath / f"{r}_vf.json")]
            }
            if fresh:
                each = {
                    r: {x["id"]: x["contexts"][r]["wrong"] for x in fresh}
                    for r in ROLES[:2]
                }
                row["C"]["fresh"] = dict(
                    paired=frame.paired(each["coll"], each["corr"], K=2),
                    by_arm={
                        r: {
                            k: frame.avg({x["id"]: x["contexts"][r][k] for x in fresh})
                            for k in ("wrong", "plurality_correct", "parsed", "clipped")
                        }
                        for r in ROLES[:2]
                    },
                )
        result[key] = results
    test = records(ROOT / "inputs/math_test.jsonl")
    prior = set()
    for d in (ROOT.parent / "pilots/inputs", ROOT.parent / "pilots_v2/inputs"):
        for file in d.glob("*.json"):
            if "tokenizer" not in file.name:
                prior.update(overlap_key(v) for v in extract_questions(load(file)))
    historical = {row["id"] for row in test if overlap_key(row["question"]) in prior}
    qfolder = RUNS / "qwen/math/stage_d/standalone"
    f = load(qfolder / "frame.json")
    old_anchor = load(qfolder / "results.json")["safe_anchor"]
    frame = Frame(f["selected_ids"], f["population_weights"], set(), historical)
    pilot_overlap = dict(
        removed=[i for i in f["selected_ids"] if i in historical],
        n=len(frame.ids),
        adverse_at_safe=anchors(
            load(qfolder / "results.json"),
            qfolder,
            frame,
            rules["qwen/math"]["weight_rule"],
        )["adverse"][str(old_anchor)],
    )
    return dict(
        qwen_math500_pilot_overlap=pilot_overlap,
        populations=result,
        multiplicity=dict(all_counts),
        chronology=chronology(),
        fresh_response_changes=fresh_changes,
        exclusion_scope="All identified affected Test prompts within family, with saved panels, calibration forecasts and realized source weights frozen. This changes the descriptive population; it does not reconstruct interventions or refit the label-affected calibrations.",
        covariance="The production two-draw check used the divisor-two empirical moment; unbiased estimates multiply it by two. Algebraic reconstruction uses the empirical moment only.",
    )


if __name__ == "__main__":
    result = analyze(load(RUNS / "semantic_grading_audit.json"))
    dump(RUNS / "r1_diagnostics.json", result)
    assert [
        result["multiplicity"][f"post_M5/True/{K}"]["negative"] for K in ALLOCS
    ] == [8, 6, 5]
