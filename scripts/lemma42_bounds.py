"""Hoeffding intervals for the prompt-level historical sampling designs."""

from collections import Counter, defaultdict
import math

from common import ROOT, dump, load, records
from forecast_analysis import source_labels, state_of
from grader import grade
from r1_diagnostics import ALLOCS, Frame, means

RUNS = ROOT / "runs"
PAIRED = (-1.0, 1.0)


def hoeffding(estimate, counts, weights, support, alpha):
    a, b = support
    if not (set(counts) == set(weights) and counts and min(counts.values()) > 0
            and min(weights.values()) >= 0 and math.isclose(sum(weights.values()), 1)
            and a < b and a - 1e-12 <= estimate <= b + 1e-12 and 0 < alpha < 1):
        raise ValueError("invalid fixed-weight bounded sample")
    sum_w2_n = sum(weights[h]**2 / counts[h] for h in counts)
    two = (b-a) * math.sqrt(math.log(2/alpha) * sum_w2_n / 2)
    one = (b-a) * math.sqrt(math.log(1/alpha) * sum_w2_n / 2)
    ci = [max(a, estimate-two), min(b, estimate+two)]
    return dict(
        alpha=alpha, ci=ci, half_width=two, one_sided_half_width=one,
        one_sided_lower=max(a, estimate-one), one_sided_upper=min(b, estimate+one),
        sign="negative" if ci[1]<0 else "positive" if ci[0]>0 else "includes_zero",
    )


def single(q):
    return (-q, 1-q)


def attach(wsr, frame, support, allocations=()):
    if not wsr:
        return None
    counts = dict(Counter(frame.src.values()))
    assert wsr["n"] == len(frame.ids), (wsr["n"], len(frame.ids))
    if "population_weights" in wsr:
        for src, w in frame.mass.items():
            assert math.isclose(wsr["population_weights"][src], w)
    return dict(
        n=wsr["n"], estimate=wsr["drift"], support=list(support), R=support[1]-support[0],
        source_counts=counts, source_weights=frame.mass,
        descriptive_wsr=dict(ci=wsr["ci"], alpha=wsr.get("alpha")),
        hoeffding={
            name: hoeffding(wsr["drift"], counts, frame.mass, support, alpha)
            for name, alpha in (
                [(str(k), .05/k) for k in allocations]
                if allocations else [("archived", wsr.get("alpha", .05/6))]
            )
        },
    )


def concentration(rec, standalone, masses, drop=()):
    if not rec["selected_ids"]:
        return {}, {}
    counts = Counter(source_labels(rec["ordered_intersection"], standalone, masses).values())
    mass = {k: n/sum(counts.values()) for k, n in counts.items()}
    frame = Frame(rec["selected_ids"], mass, standalone, drop)
    result = {}
    for focal in (True, False):
        arms = {
            group: {r["id"]:r["acceptance"] for r in rec["observations"]
                    if r["correct"] == focal and r["group"] == group}
            for group in ("concentrated", "dispersed")
        }
        result[str(focal)] = {
            str(k): attach(frame.paired(*arms.values(), K=k), frame, PAIRED, (k,))
            for k in ALLOCS
        }
    return mass, result


def bound_stage_b(b, bpath, frame, standalone, choice, cal, concentration_results):
    confirmation = {
        role: attach(row, frame, single(state_of(choice[role]).q))
        for role, row in b["confirmation"].items()
    }
    sweep = {}
    for cell, block in b["sweep"].items():
        state_arm = block["states"]
        out = dict(marginal={}, adjacent={}, adjacent_by_rule={}, unmatched_descriptive={})
        if state_arm:
            first = next(iter(state_arm.values()))["soft"]
            matched = Frame(block["ids"], first["population_weights"], standalone)
            columns = defaultdict(dict)
            for name, arms in state_arm.items():
                state = state_of(name)
                out["marginal"][name] = {
                    rule: attach(wsr, matched, single(state.q)) for rule, wsr in arms.items()
                }
                vectors = load(bpath/f"sweep_{name}.json")
                for rule in arms:
                    columns[rule][state.M] = means(vectors, cal, rule)
            out["adjacent_by_rule"] = {
                rule: {
                    f"{a}-{z}":attach(matched.paired(arms[a],arms[z]),matched,PAIRED,(6,1))
                    for a,z in ((4,8),(8,16)) if a in arms and z in arms
                } for rule,arms in columns.items()
            }
            out["adjacent"] = out["adjacent_by_rule"]["soft"]
        for name, entry in block["individual_frames"].items():
            wsr = entry.get("descriptive_only")
            if wsr:
                cohort = Frame(entry["selected_ids"],wsr["population_weights"],standalone)
                out["unmatched_descriptive"][name] = attach(wsr,cohort,single(state_of(name).q))
        sweep[cell] = out
    matched_p1 = {}
    for cell, rec in b["concentration"].items():
        cells = {}
        for role, entry in rec["p1_on_same_ids"].items():
            wsr = entry["bound"]
            if wsr:
                sample = Frame(entry["ids"],wsr["population_weights"],standalone)
                cells[role] = attach(wsr,sample,single(state_of(choice[role]).q))
        matched_p1[cell] = cells
    return dict(
        paired={key:attach(row,frame,PAIRED,(6,1)) for key,row in b["paired"].items()},
        confirmation=confirmation, sweep=sweep, concentration=concentration_results,
        concentration_matched_p1=matched_p1,
        factorial={
            k:attach(wsr,frame,single(state_of(choice["coll"]).q))
            for k,wsr in b["factorial"].items() if wsr.get("ci")
        },
    )


def bound_stage_c(c, frame, choice):
    qs = {r:state_of(choice[r]).q for r in ("corr","coll")}
    calibration = c["vf_calibration"]
    vf_frame = Frame(calibration["selected_ids"],{"natural":1.0},set())
    out = dict(
        marginal={r:attach(c[r],frame,single(qs[r])) for r in qs},
        paired=attach(c["paired"],frame,PAIRED),
        vf_calibration={
            "fold":calibration["fold"],
            "marginal":{r:attach(calibration[r],vf_frame,single(qs[r])) for r in qs},
            "paired":attach(calibration["paired"],vf_frame,PAIRED),
        },
    )
    if "open_pool_transfer" in c:
        fresh = c["open_pool_transfer"]
        out["open_pool_transfer"] = {
            "wrong_share":{r:attach(fresh[r]["wrong_share"],frame,(0,1)) for r in qs},
            "paired_wrong_share":attach(fresh["paired_wrong_share"],frame,PAIRED),
        }
    return out


def bound_stage_d(d, frame, choice):
    out = {}
    for arm, role in (("adverse","coll"),("favorable","second"),("natural","coll")):
        out[arm] = {
            alpha:{
                key:attach(wsr,frame,
                           single(state_of(choice[role]).q) if arm!="natural" and key in ("drift","envelope") else PAIRED,
                           (6,1))
                for key,wsr in curve.items()
            } for alpha,curve in d[arm]["pareto"].items()
        }
    return out


def cal2_bounds():
    result = {}
    for name, x in load(RUNS/"r1_diagnostics.json")["chronology"].items():
        if name == "amendment_v3":
            continue
        base = RUNS if name == "post_M5" else ROOT/"runs_pre_regrade"
        cert = load(base/"frozen_predictions.json")["families"]["qwen/math"]
        choice = load(base/"heldout_manifest.json")["families"]["qwen/math"]["choice"]
        frame = Frame(cert["frame"]["selected_ids"],{"natural":1.0},set())
        roles = ("coll","corr","si","coll","coll","second")
        keys = ("P1_coll","P1_corr","P2_si","P3_fail","P3_safe1","P3_safe2")
        result[name] = dict(
            paired={k:attach(x[k],frame,PAIRED,(6,1)) for k in ("paired_size","paired_si")},
            original={k:attach(x["original_bounds"][k],frame,single(state_of(choice[r]).q))
                      for k,r in zip(keys,roles,strict=True)},
            anchor_085={r:{k:attach(wsr,frame,single(state_of(choice[r]).q))
                           for k,wsr in curves.items()} for r,curves in x["anchor_085"].items()},
        )
    return result


def combined_exclusion(family, cpath, m6, m7):
    banks = (audit["banks"] for audit in (m6,m7))
    bad = {
        change["problem"] for bank in banks for scope,row in bank.items()
        if scope.rpartition("/")[0] == family and scope.rpartition("/")[2].startswith("test")
        for change in row["affected"].values()
    }
    fresh = cpath/"open_pool_fresh_math.json"
    if fresh.exists():
        questions = {x["id"]:x for fold in ("test","test_supplement")
                     for x in records(ROOT/"inputs"/f"math_{fold}.jsonl")}
        for row in load(fresh):
            if any(grade(questions[row["id"]],r["text"],finished=r["finish"]=="stop")["correct"] != r["correct"]
                   for ctx in row["contexts"].values() for r in ctx["responses"]):
                bad.add(row["id"])
    return bad


def headline_exclusion(bpath,dpath,frame,cal,anchor):
    b = {r:means(load(bpath/f"replicates_{r}.json")[0],cal) for r in ("corr","coll")}
    adverse = load(dpath/"adverse_vectors.json")
    favorable = load(dpath/"favorable_vectors.json")
    return dict(
        size_shift=attach(frame.paired(b["coll"],b["corr"]),frame,PAIRED,(6,1)),
        adverse=attach(frame.paired(means(adverse,cal,alpha=anchor),means(adverse,cal)),frame,PAIRED,(6,1)),
        favorable=attach(frame.paired(means(favorable,cal,alpha=anchor),means(favorable,cal,alpha=1)),frame,PAIRED,(6,1)),
        favorable_peer_only=attach(frame.paired(means(favorable,cal),means(favorable,cal,alpha=1)),frame,PAIRED,(6,1)),
    )


def run():
    m6 = load(RUNS/"semantic_grading_audit.json")
    m7 = load(RUNS/"m7_historical_percent_sensitivity.json")
    design = load(RUNS/"heldout_manifest.json")["families"]
    hrepair = load(RUNS/"hermes_reconstructed_headlines.json")["populations"]
    scopes = load(RUNS/"s2b_summary.json")["populations"]
    populations, sensitivities, meters = {}, {}, defaultdict(Counter)

    def meter(scenario, result):
        for focal, rows in result.items():
            for k, row in rows.items():
                if row:
                    c = meters[f"{scenario}/{focal}/{k}"]
                    c["total"] += 1
                    c[row["hoeffding"][k]["sign"]] += 1

    for key in scopes:
        fam, _, pop = key.rpartition("/")
        root = RUNS/fam
        bpath,cpath,dpath = (root/f"stage_{s}"/pop for s in "bcd")
        b,c,d = (load(path/"results.json") for path in (bpath,cpath,dpath))
        frame = load(bpath/"frame.json")
        standalone = set(load(root/"test_banks.json"))
        main = Frame(frame["selected_ids"],frame["population_weights"],standalone)
        choice,cal = (design[fam][field] for field in ("choice","weight_rule"))
        bad = combined_exclusion(fam,cpath,m6,m7)
        clean = Frame(frame["selected_ids"],frame["population_weights"],standalone,bad)
        anchor = d["safe_anchor"]
        original,exclusion,rebuilt = {},{},{}
        masses = {"natural":1.0} if pop=="standalone" else {"MATH-500":1, "supplement":1}
        for cell, rec in b["concentration"].items():
            mass, original[cell] = concentration(rec,standalone,masses)
            _, exclusion[cell] = concentration(rec,standalone,masses,bad)
            meter("M5", original[cell])
            meter("M6A_M7_exclusion", exclusion[cell])
            if fam=="hermes/math":
                r = hrepair[pop]["reconstructed"]["concentration"][cell]
                cohort = Frame(rec["selected_ids"],mass,standalone,r["ineligible"])
                rebuilt[cell] = {focal:{k:attach(wsr,cohort,PAIRED,(int(k),))
                                        for k,wsr in arms.items()} for focal,arms in r["bounds"].items()}
                meter("Hermes_reconstructed",rebuilt[cell])
            meter("M5_with_Hermes_reconstructed",rebuilt.get(cell,original[cell]))
        bd = bound_stage_d(d,main,choice)
        populations[key] = dict(
            stage_b=bound_stage_b(b,bpath,main,standalone,choice,cal,original),
            stage_c=bound_stage_c(c,main,choice), stage_d=bd,
            anchor=anchor, Hermes_reconstructed_concentration=rebuilt,
        )
        sensitivities[key] = dict(
            affected_test_ids=sorted(bad),
            main_selected_excluded=[x for x in main.ids if x in bad],
            n=len(clean.ids),
            **headline_exclusion(bpath,dpath,clean,cal,anchor),
            concentration=exclusion,
        )
    assert meters["M5/True/18"]["total"]==18
    assert meters["M5/True/18"]["negative"]==meters["M5/True/18"]["positive"]==0
    return dict(
        design="Lemma 4.2 bounds conditional on the saved eligible units, realized quota/source weights and frozen rules. Standalone and K&K give each prompt equal weight. The bounds describe the fixed frame; they do not make superpopulation claims. WSR intervals are descriptive.",
        populations=populations, cal2=cal2_bounds(), concentration_sign_counts=dict(meters),
    ), sensitivities


if __name__ == "__main__":
    bounds, exclusion = run()
    dump(RUNS/"lemma42_historical_bounds.json",bounds)
    path = RUNS/"m7_historical_percent_sensitivity.json"
    dump(path,{**load(path),"combined_M6A_M7_exclusion":exclusion})
