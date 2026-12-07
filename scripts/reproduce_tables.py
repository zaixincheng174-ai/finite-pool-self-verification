#!/usr/bin/env python3
"""Reproduce the paper's empirical tables and export the six JMLR online-appendix CSVs.

Reads only canonical JSON result files under runs/ and writes the six supplementary
CSV tables under online_appendix/. All units in percentage points (pp) match the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
ONLINE = ROOT / "online_appendix"

POP_ORDER = [
    ("qwen/math/standalone", "Qwen/MATH-500"),
    ("qwen/math/combined", "Qwen/MATH comb."),
    ("qwen/kk/standalone", "Qwen/K&K"),
    ("hermes/kk/standalone", "Hermes/K&K"),
    ("hermes/math/standalone", "Hermes/MATH-500"),
    ("hermes/math/combined", "Hermes/MATH comb."),
]

POP_ORDER_FORECAST = [
    ("qwen/math/standalone", "Qwen/MATH-500"),
    ("qwen/math/combined", "Qwen/MATH comb."),
    ("qwen/kk/standalone", "Qwen/K&K"),
    ("hermes/math/standalone", "Hermes/MATH-500"),
    ("hermes/math/combined", "Hermes/MATH comb."),
    ("hermes/kk/standalone", "Hermes/K&K"),
]

# Full 34-entry numerical verification ledger (matching Appendix B and theory_verification/t1.py..t14.py).
VERIFICATION_LEDGER = [
    ("Lemma 2.2(a)", "Laplace integral vs. exact convolution, 300 random cases", "max error 2.6e-14", "t1.py", "floating point"),
    ("Lemma 2.2(b,c)", "Sign under stochastic order (1000 cases); binary sign (2000 cases); binary closed form (300 cases)", "0 violations; max error 1.3e-15", "t1.py", "floating point"),
    ("Prop. 3.1, Thm. 1(a)", "Remainder against published bound, 400 random lattice laws, M<=40; expansion against separate remainder bound", "max ratio 0.0094", "t8.py, t1.py", "floating point"),
    ("Thm. 1(b)", "Delta^(1)_sigma at R=3, q=1/2, 3 kernels x 2 lattice weight types (binary and nonbinary) x 4 regimes; Richardson-extrapolated M(Delta_M - Delta_inf) at M=64, 256; 24 assertions tol 1e-4", "agreement <= 6.1e-5 (max 6.05e-5); curved kernel LOO-WOR binary -0.25234 vs -0.25240", "t2.py", "floating point (asserted)"),
    ("Cor. 3.1, Ex. 3.1(a)-(c)", "delta_sigma via -Delta^(1)/Delta'_inf", "all match", "--", "analytic"),
    ("Prop. 3.2", "Prop. 3.2 pilot-curve instance; boundary normalization term by exact finite summation (equal means 1/2, s0^2=0.09, s1^2=0.01)", "exact; n^2 mu_0^2 Delta = -0.064494, -0.076156, -0.079040, -0.079760 at M=10,40,160,640 -> s1^2-s0^2=-0.08", "t3.py", "floating point"),
    ("Prop. A.1", "Monte Carlo covariances and drift (Appendix A.3)", "M Delta_M within reported 2 s.e. of first order; Var(A_w)/M = 0.1640 at M=32 vs limit 0.16625", "t6.py", "Monte Carlo"),
    ("Ex. 2.1, Prop. 2.2(b)", "Counterexamples of items (1) and (2) and exact chain of Prop. 2.2(b) with T-round drift and phi_8(7); item (3) population comparison", "as stated", "t7.py", "floating point (asserted)"),
    ("Thm. 2, Ex. 3.2", "Identities; finite-M drift", "identities within 2e-16", "t4.py", "floating point"),
    ("Thm. 3(b)", "Exact alpha*_M vs. first-order formula", "error consistent with proved O(M^-2) rate", "t5.py", "floating point"),
    ("Thm. 3(b)(3) tied states", "Witness with G_M=0: exact rational drift; boundaries for M=4,8,16,32,64,128 vs 1/(4M); near-tie and separated-gap cases", "+1/60 at M=4; 0.05715 (M=4), 0.001949 (M=128); M^2|err| <= 0.086", "t11.py", "rational + floating point (asserted)"),
    ("Thm. 3(b)(3) binding state", "M=4, R=3, LOO-WOR, deterministic weights; strict-safety boundary per state", "exact: 1/2 at m=2 vs 1/6 at m=3=M-1; alpha*_4 = 1/2", "t10.py", "exact rational (asserted)"),
    ("Thm. 2(a) hypothesis", "Enumeration: two i.i.d. Bern(1/2) wrong slots, correct slots 1, 0", "next wrong share 5/12", "t9.py", "exact rational"),
    ("Thm. 3(d), Rem. 4.1", "Finite-pool counterexample, M=4, m=1", "0.1000 (peer) vs 0.09053 (blind); non-monotone in alpha", "t9.py", "floating point"),
    ("Lemma 4.1", "Endpoint-maximum identity, 20,000 random realizations (M<=32, u_min=0.02, random a), 401-point grid; finite-difference derivative sign tol 1e-15", "max excess 1.1e-16; 0 sign mismatches on 19,926 nonzero-derivative draws (74 zero-derivative draws skipped)", "t9.py", "floating point"),
    ("Lemma 2.2(d,e)", "Heterogeneous Laplace vs convolution (200 random cases); slotwise monotonicity (300 random shifts)", "max error 5.6e-16; 0 violations", "t12.py", "floating point (asserted)"),
    ("Prop. 2.1(b) (plus long-version kernel route)", "A2_c witness M=4, m=3, partition (2,1); correct-partition witness", "23/30, drift +1/60; Delta=0 vs -11/200", "t12.py", "exact rational (asserted)"),
    ("Prop. 3.1 zero branch", "Both class laws delta_0", "drift exactly 0", "t12.py", "exact rational (asserted)"),
    ("Cor. 3.1(5)", "delta_sigma=1 resonance witness, M in {6,8,10,12,50,51}", "exact zero at q=1/2+1/M, attainable for even M", "t12.py", "exact rational (asserted)"),
    ("Prop. 3.2(c,d)", "mu_0=0 limit; M=3 witness with G_inf(2/3)=5/576", "exact; SI-WR collapses", "t12.py", "exact rational (asserted)"),
    ("Prop. A.1(1) (plus long-version coincidence shifts)", "Composition witness (exact, M<=40000); repeated-index gap; SI-WOR self-hit", "M Cov -> 3t^2/4; t/(M-1); R/M", "t12.py, t14.py", "exact rational (asserted)"),
    ("Thm. 2, Rem. 3.2", "Within-slot variance witness; global-resampling witness", "drift 0 vs spurious -1/(4M); J=+1/10, drift +1/50", "t12.py", "exact rational (asserted)"),
    ("Thm. 3(b)(1), Prop. A.2", "M=2 threshold discontinuity at p=5/14; exact evaluation at p=5/14; certified brackets for Ex. 4.1 with round-off enclosure", "jump 0->1; Delta(1)=0, d_alpha Delta(1)=2/5; all 8 thresholds certified to +-1e-4; enclosure 1.32e-10 vs min margin 3.28e-7", "t12.py, t13.py, t14.py", "exact rational + enclosure (asserted)"),
    ("Thm. 3(b)(3) rate", "SI-WR vanishing-variance tie", "M^2 alpha_1 = 0.250 at M=8,16,32", "t12.py", "exact rational (asserted)"),
    ("Def. 2.1, Prop. 2.1(b)", "Increasing-index vs uniform presentation order, M=3, R=2", "2/15 vs -2/3; uniform -2/15 both", "t14.py", "exact rational (asserted)"),
    ("Long-version WR repeat shift", "Labels-fixed repeat shift: count-only rule and type-equality rule, exact LOO-WR enumeration", "r_0=0, mean p^2 exact; r_0=t, gap t/N exact", "t14.py", "exact rational (asserted)"),
    ("Cor. 3.1(4)", "Opposite LOO/SI signs near unselected crossing 1/3, M=3k+2", "SI gap < 0 < LOO gap for k=1,3,10,100", "t14.py", "exact rational (asserted)"),
    ("Rem. 3.2; Thm. 3(b)(3)", "Constant weights 1/4, 3/4; SI-WR tie safe without separation", "all mixed states negative; all q<=1/2 negative for alpha in {0.01,0.1,0.5,1}", "t14.py", "exact rational (asserted)"),
    ("Rem. 3.1", "Exact rational enumeration: Rem. 3.1 witness values; Delta_M=(q(1-q)D-C)/Z on 200 random pools (M<=4); expectations C_x and C_x/2", "exact", "t14.py", "exact rational (asserted)"),
    ("Long-version kernel route", "Anchored two-mean shortcut, M=2, alpha=1", "drift +1/15 with both mean orders favouring correct", "t14.py", "exact rational (asserted)"),
    ("Normalization term (§3.1)", "Drift sign of second-moment term, Ex. 3.1(a)", "-q(1-q)/w*^2 * (m_{2,0}-m_{2,1}) = -1/48", "t14.py", "exact rational (asserted)"),
    ("Thm. 3(b)(1) (plus long-version checks)", "Binary anchors at alpha=1; position-pair average R=3; final-cell endpoint M=2", "peer-band -1/2 vs exact 0; 1/N; 411/800, 189/400, 9/20, hold part 459/800", "t14.py", "exact rational (asserted)"),
    ("Thm. 3(b)(1,2), Thm. 2(c), Prop. A.1", "Left-limit endpoint condition M=2; normalization channel one prompt; zero conventions", "root 0.877628, Delta(1^-)=0, Delta(1)=-1/22; J_agg=1/16, drift 1/15, nu=49/510; hold drift 0", "t14.py", "exact rational (asserted)"),
    ("Thm. 4(ii)", "Uncertified fallback; discontinuity at alpha=0; envelope with exact bands", "+1/15; g(0)=1/2 vs 1/4; F^lo=delta_0", "t12.py", "exact rational (asserted)"),
]


def load_json(name: str):
    return json.loads((RUNS / name).read_text())


def pp(x: float) -> float:
    return 100.0 * x


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def export_fixed_frame_headline_contrasts() -> list[dict]:
    hb = load_json("lemma42_historical_bounds.json")["populations"]
    m7 = load_json("m7_historical_percent_sensitivity.json")["combined_M6A_M7_exclusion"]
    hr = load_json("hermes_reconstructed_headlines.json")["populations"]
    rows = []
    for pop_key, pop_label in POP_ORDER:
        hp = hb[pop_key]
        anchor = str(hp["anchor"])
        excl = m7[pop_key]

        # 1. size shift
        s_hb = hp["stage_b"]["paired"]["P1_coll_minus_corr"]
        s_ex = excl["size_shift"]
        rows.append({
            "population": pop_label,
            "variant": "regraded_frame",
            "contrast": "size_shift",
            "n": s_hb["n"],
            "point_pp": round(pp(s_hb["estimate"]), 2),
            "excluded_point_pp": round(pp(s_ex["estimate"]), 2),
            "excluded_n": s_ex["n"],
            "hoeffding_005_6_lo_pp": round(pp(s_hb["hoeffding"]["6"]["ci"][0]), 2),
            "hoeffding_005_6_hi_pp": round(pp(s_hb["hoeffding"]["6"]["ci"][1]), 2),
            "hoeffding_005_lo_pp": round(pp(s_hb["hoeffding"]["1"]["ci"][0]), 2),
            "hoeffding_005_hi_pp": round(pp(s_hb["hoeffding"]["1"]["ci"][1]), 2),
            "descriptive_wsr_005_6_lo_pp": round(pp(s_hb["descriptive_wsr"]["ci"][0]), 2),
            "descriptive_wsr_005_6_hi_pp": round(pp(s_hb["descriptive_wsr"]["ci"][1]), 2),
        })
        # 2. adverse rescue (anchored minus peer-only at adverse state)
        a_hb = hp["stage_d"]["adverse"][anchor]["vs_peer"]
        a_ex = excl["adverse"]
        rows.append({
            "population": pop_label,
            "variant": "regraded_frame",
            "contrast": "adverse_rescue",
            "n": a_hb["n"],
            "point_pp": round(pp(a_hb["estimate"]), 2),
            "excluded_point_pp": round(pp(a_ex["estimate"]), 2),
            "excluded_n": a_ex["n"],
            "hoeffding_005_6_lo_pp": round(pp(a_hb["hoeffding"]["6"]["ci"][0]), 2),
            "hoeffding_005_6_hi_pp": round(pp(a_hb["hoeffding"]["6"]["ci"][1]), 2),
            "hoeffding_005_lo_pp": round(pp(a_hb["hoeffding"]["1"]["ci"][0]), 2),
            "hoeffding_005_hi_pp": round(pp(a_hb["hoeffding"]["1"]["ci"][1]), 2),
            "descriptive_wsr_005_6_lo_pp": round(pp(a_hb["descriptive_wsr"]["ci"][0]), 2),
            "descriptive_wsr_005_6_hi_pp": round(pp(a_hb["descriptive_wsr"]["ci"][1]), 2),
        })
        # 3. favorable, 0 vs. 1 (peer-only minus blind at favorable state)
        f_hb = hp["stage_d"]["favorable"]["0.0"]["vs_blind"]
        f_ex = excl["favorable_peer_only"]
        rows.append({
            "population": pop_label,
            "variant": "regraded_frame",
            "contrast": "favorable_0_vs_1",
            "n": f_hb["n"],
            "point_pp": round(pp(f_hb["estimate"]), 2),
            "excluded_point_pp": round(pp(f_ex["estimate"]), 2),
            "excluded_n": f_ex["n"],
            "hoeffding_005_6_lo_pp": round(pp(f_hb["hoeffding"]["6"]["ci"][0]), 2),
            "hoeffding_005_6_hi_pp": round(pp(f_hb["hoeffding"]["6"]["ci"][1]), 2),
            "hoeffding_005_lo_pp": round(pp(f_hb["hoeffding"]["1"]["ci"][0]), 2),
            "hoeffding_005_hi_pp": round(pp(f_hb["hoeffding"]["1"]["ci"][1]), 2),
            "descriptive_wsr_005_6_lo_pp": round(pp(f_hb["descriptive_wsr"]["ci"][0]), 2),
            "descriptive_wsr_005_6_hi_pp": round(pp(f_hb["descriptive_wsr"]["ci"][1]), 2),
        })

    # Add the 6 reconstructed Hermes-MATH rows
    for sub, pop_label in [("standalone", "Hermes/MATH-500"), ("combined", "Hermes/MATH comb.")]:
        rec = hr[sub]["reconstructed"]
        for cname, obj in [
            ("size_shift", rec["size_shift"]),
            ("adverse_rescue", rec["adverse"]["paired"]),
            ("favorable_0_vs_1", rec["favorable"]["paired"]),
        ]:
            rows.append({
                "population": pop_label,
                "variant": "hermes_reconstructed",
                "contrast": cname,
                "n": obj["n"],
                "point_pp": round(pp(obj["drift"]), 2),
                "excluded_point_pp": "",
                "excluded_n": "",
                "hoeffding_005_6_lo_pp": "",
                "hoeffding_005_6_hi_pp": "",
                "hoeffding_005_lo_pp": "",
                "hoeffding_005_hi_pp": "",
                "descriptive_wsr_005_6_lo_pp": round(pp(obj["ci"][0]), 2),
                "descriptive_wsr_005_6_hi_pp": round(pp(obj["ci"][1]), 2),
            })
    return rows


def export_forecast_departure_diagnostics() -> list[dict]:
    fa = load_json("forecast_analysis.json")["primary"]
    rows = []
    for pop_key, pop_label in POP_ORDER_FORECAST:
        dep = fa[pop_key]["departure"]
        rows.append({
            "population": pop_label,
            "plugin_residual_larger_pp": round(pp(dep["corr"]["count_conditioned_residual"]), 2),
            "plugin_residual_smaller_pp": round(pp(dep["coll"]["count_conditioned_residual"]), 2),
            "plugin_residual_si_pp": round(pp(dep["si"]["count_conditioned_residual"]), 2),
            "residual_corr_larger": round(dep["corr"]["centered_residual_correlation"], 3),
            "residual_corr_smaller": round(dep["coll"]["centered_residual_correlation"], 3),
            "residual_corr_si": round(dep["si"]["centered_residual_correlation"], 3),
        })
    return rows


def export_within_pool_covariance() -> list[dict]:
    r1 = load_json("r1_diagnostics.json")["populations"]
    rows = []
    for pop_key, pop_label in POP_ORDER:
        t2 = r1[pop_key]["post_M5"]["B"]["theorem2"]
        n_total = r1[pop_key]["post_M5"]["n"]
        for state, strata in t2.items():
            # Prompt-weighted average over strata
            tot_n = sum(s["n"] for s in strata.values())
            mean_cov = sum(s["n"] * s["within_unbiased_two_draw_cov"] for s in strata.values()) / tot_n
            vals = [s["within_unbiased_two_draw_cov"] for s in strata.values()]
            max_err = max(abs(s["identity_error"]) for s in strata.values())
            strata_counts = ";".join(f"{k}:{strata[k]['n']}" for k in sorted(strata))
            rows.append({
                "population": pop_label,
                "n_total": n_total,
                "state": state,
                "mean_C_hat_x1e3": round(mean_cov * 1e3, 3),
                "stratum_min_x1e3": round(min(vals) * 1e3, 2),
                "stratum_max_x1e3": round(max(vals) * 1e3, 2),
                "max_identity_error": f"{max_err:.1e}" if max_err > 0 else "0",
                "stratum_counts": strata_counts,
            })
    return rows


def export_forecast_recalibration() -> list[dict]:
    fa = load_json("forecast_analysis.json")
    rows = []
    for pop_key, pop_label in POP_ORDER:
        ch = fa["chronology"][pop_key]
        orig = ch["archived_pre_M5"]
        recal = ch["post_M5_recalibrated"]
        zero_rmse = fa["primary"][pop_key]["rmse"]["zero"]
        rows.append({
            "population": pop_label,
            "size_forecast_orig_pp": round(pp(orig["size_forecast"]), 2),
            "size_forecast_recal_pp": round(pp(recal["size_forecast"]), 2),
            "size_shift_test_pp": round(pp(orig["test_size_shift"]), 2),
            "rmse_orig_direct_pp": round(pp(orig["rmse_on_regraded_test"]["direct"]), 2),
            "rmse_orig_mf_pp": round(pp(orig["rmse_on_regraded_test"]["mean_field"]), 2),
            "rmse_orig_finite_pp": round(pp(orig["rmse_on_regraded_test"]["same_cell_finite"]), 2),
            "rmse_recal_direct_pp": round(pp(recal["rmse_on_regraded_test"]["direct"]), 2),
            "rmse_recal_mf_pp": round(pp(recal["rmse_on_regraded_test"]["mean_field"]), 2),
            "rmse_recal_finite_pp": round(pp(recal["rmse_on_regraded_test"]["same_cell_finite"]), 2),
            "rmse_zero_pp": round(pp(zero_rmse), 2),
        })
    return rows


def export_concentration_cells() -> list[dict]:
    hb = load_json("lemma42_historical_bounds.json")["populations"]
    r1 = load_json("r1_diagnostics.json")["populations"]
    rows = []
    for pop_key, pop_label in POP_ORDER:
        conc_hb = hb[pop_key]["stage_b"]["concentration"]
        conc_ex = r1[pop_key]["exclusion"]["B"]["concentration"]
        for rk in ["3/3", "6/3", "6/6"]:
            for focal_flag, focal_label in [("True", "correct_focal"), ("False", "wrong_focal")]:
                for K in ["6", "18", "36"]:
                    h = conc_hb[rk][focal_flag][K]
                    ex = conc_ex[rk][focal_flag].get(K)
                    rows.append({
                        "population": pop_label,
                        "R_over_k": rk,
                        "focal_class": focal_label,
                        "multiplicity_K": int(K),
                        "n": h["n"],
                        "point_pp": round(pp(h["estimate"]), 2),
                        "hoeffding_lo_pp": round(pp(h["hoeffding"][K]["ci"][0]), 2),
                        "hoeffding_hi_pp": round(pp(h["hoeffding"][K]["ci"][1]), 2),
                        "descriptive_wsr_lo_pp": round(pp(h["descriptive_wsr"]["ci"][0]), 2),
                        "descriptive_wsr_hi_pp": round(pp(h["descriptive_wsr"]["ci"][1]), 2),
                        "excluded_n": ex["n"] if ex else "",
                        "excluded_point_pp": round(pp(ex["drift"]), 2) if ex else "",
                        "excluded_wsr_lo_pp": round(pp(ex["ci"][0]), 2) if ex else "",
                        "excluded_wsr_hi_pp": round(pp(ex["ci"][1]), 2) if ex else "",
                    })
    return rows


def export_verification_ledger() -> list[dict]:
    return [
        {"result": r, "check": c, "outcome": o, "script": s, "method": m}
        for (r, c, o, s, m) in VERIFICATION_LEDGER
    ]


def print_paper_tables():
    # Table 5.1: Prospective two-state certificate
    se = load_json("stage_e_summary.json")
    sr = load_json("stage_e_retrospective_sensitivity.json")
    print("\n=== Table 5.1: Prospective two-state certificate (Qwen2.5-7B-Instruct on MATH, pp) ===")
    print(f"{'State':16s} {'EnvMean':>8s} {'WSR_UB':>8s} {'a=0.85':>8s} {'a=0':>8s} {'CC590_m/ub':>15s} {'WC599_m/ub':>15s} {'WC_Hoef':>8s}")
    for st in ["4-2-3-LOO-WR", "4-3-3-LOO-WR"]:
        b = se["bounds"][st]
        desc = se["secondary_descriptive_drifts"][st]
        cc = sr["complete_case"]["bounds"][st]
        wc = sr["worst_case"]["bounds"][st]
        print(
            f"{st:16s} {pp(b['estimate']):+8.2f} {pp(b['upper']):+8.2f} "
            f"{pp(desc['pointwise_085']):+8.2f} {pp(desc['peer_only']):+8.2f} "
            f"{pp(cc['mean']):+7.2f}/{pp(cc['upper_wsr']):+7.2f} "
            f"{pp(wc['mean']):+7.2f}/{pp(wc['upper_wsr']):+7.2f} "
            f"{pp(wc['upper_hoeffding_anytime']):+8.2f}"
        )

    # Table 6.1: Forecast comparison
    fa = load_json("forecast_analysis.json")
    print("\n=== Table 6.1: Structural forecast RMSE (pp) and paired 95% bootstrap intervals ===")
    print(f"{'Population':20s} {'n/cal':>8s} {'Direct':>7s} {'MF':>7s} {'Finite':>7s} {'Zero':>7s} {'Finite-MF (95% CI)':>24s}")
    for pop_key, pop_label in POP_ORDER_FORECAST:
        p = fa["primary"][pop_key]
        r = p["rmse"]
        diff = p["paired_rmse_differences"]["same_cell_finite - mean_field"]
        print(
            f"{pop_label:20s} {p['n']:3d}/{p['calibration_n']:<4d} "
            f"{pp(r['direct']):7.2f} {pp(r['mean_field']):7.2f} {pp(r['same_cell_finite']):7.2f} {pp(r['zero']):7.2f} "
            f"{pp(diff['estimate']):+6.2f} [{pp(diff['ci'][0]):+6.2f}, {pp(diff['ci'][1]):+6.2f}]"
        )

    # Table 7.1: Compact fixed-frame headline contrasts
    hb = load_json("lemma42_historical_bounds.json")["populations"]
    print("\n=== Table 7.1: Fixed-frame headline contrasts (point [Hoeffding 0.05/6], pp) ===")
    print(f"{'Population':18s} {'n':>4s} {'Size shift':>24s} {'Adverse rescue':>24s} {'Fav 0 vs 1 (0.05/6)':>24s}")
    for pop_key, pop_label in POP_ORDER:
        hp = hb[pop_key]
        anchor = str(hp["anchor"])
        s = hp["stage_b"]["paired"]["P1_coll_minus_corr"]
        a = hp["stage_d"]["adverse"][anchor]["vs_peer"]
        f = hp["stage_d"]["favorable"]["0.0"]["vs_blind"]
        fmt = lambda obj: f"{pp(obj['estimate']):+6.2f} [{pp(obj['hoeffding']['6']['ci'][0]):+6.2f},{pp(obj['hoeffding']['6']['ci'][1]):+6.2f}]"
        print(f"{pop_label:18s} {s['n']:4d} {fmt(s):>24s} {fmt(a):>24s} {fmt(f):>24s}")

    # Table C.1: Fitted sigmoid parameters
    hm = load_json("heldout_manifest.json")["families"]
    print("\n=== Table C.1: Calibrated sigmoid parameters (Cal-1) ===")
    print(f"{'Family':14s} {'Peer tau':>9s} {'beta':>5s} {'out%':>7s} {'fb':>4s} | {'Blind tau':>9s} {'beta':>5s} {'out%':>7s} {'fb':>4s}")
    for fam in ["qwen/math", "qwen/kk", "hermes/kk", "hermes/math"]:
        wr = hm[fam]["weight_rule"]
        p_out = next(c["outside"] for c in wr["peer"]["choices"] if c["beta"] == wr["peer"]["beta"])
        b_out = next(c["outside"] for c in wr["blind"]["choices"] if c["beta"] == wr["blind"]["beta"])
        print(
            f"{fam:14s} {wr['peer']['tau']:9.4f} {wr['peer']['beta']:5.1f} {100*p_out:6.2f}% {'yes' if wr['peer']['saturation_fallback'] else 'no':>4s} | "
            f"{wr['blind']['tau']:9.4f} {wr['blind']['beta']:5.1f} {100*b_out:6.2f}% {'yes' if wr['blind']['saturation_fallback'] else 'no':>4s}"
        )

    # Appendix C.3: Prospective recruitment
    print("\n=== Appendix C.3: Prospective recruitment by MATH difficulty level ===")
    print(f"{'Level':>6s} {'Raw':>6s} {'Eligible':>9s} {'Yield':>8s} {'Retained':>9s}")
    for lvl, rec in sorted(se["yield_by_stratum"].items()):
        elig_tot = rec["eligible"] + rec["tail_eligible"]
        yld = 100.0 * elig_tot / rec["raw"]
        print(f"{lvl:>6s} {rec['raw']:6d} {elig_tot:9d} {yld:7.2f}% {rec['eligible']:9d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-online-appendix", action="store_true", help="Write the six CSVs under online_appendix/")
    args = ap.parse_args()

    print_paper_tables()

    if args.write_online_appendix:
        exports = [
            ("fixed_frame_headline_contrasts.csv", export_fixed_frame_headline_contrasts()),
            ("forecast_departure_diagnostics.csv", export_forecast_departure_diagnostics()),
            ("within_pool_covariance.csv", export_within_pool_covariance()),
            ("forecast_recalibration.csv", export_forecast_recalibration()),
            ("verification_ledger.csv", export_verification_ledger()),
            ("concentration_cells.csv", export_concentration_cells()),
        ]
        print("\n=== Exported online_appendix/ CSVs ===")
        for fname, rows in exports:
            write_csv(ONLINE / fname, list(rows[0].keys()), rows)
            print(f"  online_appendix/{fname:38s}: {len(rows):3d} rows")


if __name__ == "__main__":
    main()
