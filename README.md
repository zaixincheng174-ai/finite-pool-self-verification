# Finite-Pool Drift and Certified Peer-Blind Anchoring in Peer-Conditioned Self-Verification

This repository contains the theoretical verification suite, experimental and certification code, canonical result records, online-appendix data tables, and figure/table reproduction scripts for the paper:

> **Finite-Pool Drift and Certified Peer-Blind Anchoring in Peer-Conditioned Self-Verification**
> Zaixin Cheng (Western University)

## Overview

Many test-time reasoning methods generate a small pool of $M$ candidate answers (typically $M \in \{4, 8, 16\}$), score each candidate by prompting a verifier with a panel of $R$ peer candidates from the same pool, and resample candidates in proportion to their scores.

This project studies two questions:

1. **Finite-pool drift:** Why small peer-conditioned pools can collapse toward wrong answers even when the large-pool (mean-field) limit predicts self-correction. The theory derives an exact one-step drift formula for every pool size $M$, expands its $O(1/M)$ departure from mean field into three separately signed sources (leave-one-out exclusion, without-replacement panels, and random normalization), and characterizes boundary collapse when only one correct candidate remains.
2. **Certified peer-blind anchoring:** How mixing each candidate's peer-conditioned score $W_i$ with a peer-blind anchor score $U_i$ via $W_i^{(\alpha)} = (1-\alpha) W_i + \alpha U_i$ guarantees negative expected wrong-share drift. Using a pathwise endpoint-maximum identity, safety over an entire interval $\alpha \in [\alpha_0, 1]$ reduces to bounding a single bounded observation per draw, yielding a distribution-free certificate (with Waudby-Smith–Ramdas betting bounds or Hoeffding bounds) that requires no structural model of the verifier.

The repository lets you:
- **Verify every theorem, counterexample, and witness** numerically (`theory_verification/`).
- **Reproduce all empirical tables, online-appendix CSVs, and figures** from the saved canonical result records (`scripts/reproduce_tables.py`, `scripts/make_paper_figures.py`).
- **Run the offline unit and protocol test suite** (`pytest`).
- **Reuse the certification, pool-resampling, and grading modules** (`scripts/certify.py`, `scripts/pools.py`, `scripts/observations.py`, `scripts/grader.py`) on your own verifier scores or benchmarks.

---

## Installation

Tested on Python 3.12 with NumPy 2.5.5, SciPy 1.18.1, matplotlib 3.11.2, and pytest 9.2.0.

```bash
git clone https://github.com/zaixincheng174-ai/finite-pool-self-verification.git
cd finite-pool-self-verification

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For offline runs using the bundled tokenizers and datasets (no network calls required):

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
```

---

## Reproducing Paper Results

All offline verification, table, CSV, and figure commands below run on CPU in under two minutes using the canonical result files included in `runs/` and `inputs/`.

### 1. Numerical Verification of Theory (Appendix B)

Runs all 14 verification scripts (`t1.py` through `t14.py`) with Python warnings treated as errors:

```bash
bash theory_verification/run_all.sh
```

**Expected output:** All 14 scripts complete with exit code `0` and zero assertion failures or NaNs (including exact rational checks in `t10.py`, `t12.py`, `t14.py`, floating-point round-off enclosure $\le 1.4 \times 10^{-10}$ in `t13.py`, and 24 first-order coefficient assertions within $10^{-4}$ in `t2.py`, max discrepancy $6.05 \times 10^{-5}$).

### 2. Paper Tables and Online-Appendix CSVs (Tables 5.1, 6.1, 7.1, C.1, Appendix C.3 & `online_appendix/`)

Prints the headline tables matching the paper and deterministically exports all six supplementary CSVs under `online_appendix/`:

```bash
python scripts/reproduce_tables.py --write-online-appendix
```

**Expected output:** Prints formatted Tables 5.1, 6.1, 7.1 and C.1 and the Appendix C.3 recruitment counts, matching the summary tables below, and writes:
- `online_appendix/fixed_frame_headline_contrasts.csv` (24 rows)
- `online_appendix/forecast_departure_diagnostics.csv` (6 rows)
- `online_appendix/within_pool_covariance.csv` (24 rows)
- `online_appendix/forecast_recalibration.csv` (6 rows)
- `online_appendix/verification_ledger.csv` (34 rows)
- `online_appendix/concentration_cells.csv` (108 rows)

### 3. Empirical Figures (Figures 2–6)

Reproduces the five empirical paper figures as vector PDFs and 300-DPI PNGs in `figures/`:

```bash
python scripts/make_paper_figures.py
```

**Expected output:** Creates `fig_prospective_certificate.{pdf,png}` (Figure 2), `fig_forecast_comparison.{pdf,png}` (Figure 3), `fig_size_sweeps_and_trajectories.{pdf,png}` (Figure 4), `fig_anchoring_pareto.{pdf,png}` (Figure 5), and `fig_concentration_diagnostics.{pdf,png}` (Figure 6) in `figures/`.

### 4. Offline Unit and Protocol Test Suite

Runs the automated tests covering drift algebra, betting/Hoeffding certification, pool construction, MATH/K&K grading, frozen-frame protection, and covariance estimators:

```bash
HF_HUB_OFFLINE=1 pytest -q
```

**Expected output:** `151 passed, 2 skipped` (0 failures; the 2 skipped tests inspect the omitted >50 MB raw archives and exploratory pilot inputs). To run the prospective release-guard test explicitly:

```bash
HF_HUB_OFFLINE=1 pytest -q tests/test_m7.py -k prepare_protects
```

### 5. Regenerating Large Artifacts (> 50 MB, Excluded from GitHub)

To keep the repository under GitHub's file-size limits, four raw artifacts larger than 50 MB are omitted:
- `runs/stage_e/qwen.sqlite` (224 MB — raw prospective trial database of 2,448 draws / 78,336 completions)
- `runs/qwen.sqlite` (3.36 GB) and `runs/hermes.sqlite` (3.19 GB — raw benchmark completion and score caches)
- `runs/qwen/math/cal2_banks.json` (68 MB — raw Cal-2 completion banks)

All downstream summaries, certificate bounds, diagnostic records, and figure inputs derived from these databases are included in `runs/`. To regenerate the raw databases from scratch on a GPU machine with `vLLM` installed:

1. **Prospective study (`stage_e/qwen.sqlite`):** The frozen 3,105-problem frame (`inputs/stage_e/frame.jsonl`) and protocol (`inputs/stage_e/protocol.json`) are shipped in this repository. Run `python scripts/stage_e.py --run` with a local vLLM server serving `Qwen/Qwen2.5-7B-Instruct` (revision `a09a35458c702b33eeacc393d103063234e8bc28`). Note that `scripts/stage_e.py --prepare` refuses to overwrite the shipped frame unless `--force` is passed. Once `runs/stage_e/qwen.sqlite` is present, retrospective grading sensitivity can be replayed via `python scripts/m7_stage_e.py`.
2. **Historical benchmark caches (`qwen.sqlite`, `hermes.sqlite`, `cal2_banks.json`):** Serve `Qwen/Qwen2.5-7B-Instruct` and `NousResearch/Hermes-3-Llama-3.1-8B` (revision `896ea440e5a9e6070e3d8a2774daf2b481ab425b`) with vLLM and run `scripts/run_stage2a.py`, `scripts/run_stage2b.py`, `scripts/run_stage2c.py`, and `scripts/run_stage2d.py` in sequence.

---

## Main Results

All drift and error quantities are in percentage points (pp) of one-step wrong-share drift. Negative drift means self-correction; positive drift means error amplification.

### Prospective Two-State Certificate (Table 5.1, Qwen2.5-7B-Instruct on Hendrycks MATH, $M=4, R=3$, LOO-WR, $\alpha_0 = 0.85$)

One-sided Waudby-Smith–Ramdas (WSR) upper bounds at error $\delta = 0.025$ per state (FWER $\le 0.05$), holding simultaneously for all $\alpha \in [0.85, 1]$ on $n = 600$ fresh i.i.d. eligible draws:

| State | Endpoint Envelope Mean | Prospective WSR Upper Bound | Descriptive $\alpha = 0.85$ | Descriptive Peer-Only ($\alpha = 0$) | Retrospective Complete-Case ($n=590$) Mean / WSR UB | Retrospective Worst-Case ($n=599$) Mean / WSR UB | Worst-Case Anytime Hoeffding UB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4-2-3 ($q = 1/2$) | $-7.67$ | **$-5.67$** | $-10.98$ | $-30.15$ | $-7.73$ / $-5.71$ | $-6.87$ / $-4.69$ | $-1.32$ |
| 4-3-3 ($q = 3/4$) | $-6.16$ | **$-4.19$** | $-6.39$ | $+7.58$ | $-6.25$ / $-4.25$ | $-5.78$ / $-3.76$ | $-0.23$ |

### Structural Forecast Comparison (Table 6.1, Three-Arm RMSE in pp)

| Population | Test / Cal $n$ | Direct | Mean Field | Same-Cell Finite | Zero | Finite $-$ MF (95% Bootstrap CI) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen/MATH-500 | 119 / 200 | **2.67** | 7.25 | 7.36 | 7.05 | $+0.11\ [-4.26, +4.84]$ |
| Qwen/MATH comb. | 200 / 200 | **2.30** | 6.33 | 9.18 | 6.18 | $+2.85\ [-1.11, +5.78]$ |
| Qwen/K&K | 200 / 116 | **3.30** | 8.85 | 4.12 | 5.83 | $-4.73\ [-6.08, -1.84]$ |
| Hermes/MATH-500 | 109 / 26 | 2.27 | 3.07 | 2.33 | **1.50** | $-0.74\ [-1.69, +1.33]$ |
| Hermes/MATH comb. | 200 / 26 | 2.15 | 3.00 | 2.19 | **1.34** | $-0.81\ [-1.70, +1.24]$ |
| Hermes/K&K | 200 / 63 | 2.89 | 6.50 | 4.77 | **2.45** | $-1.73\ [-3.06, +1.56]$ |

### Fixed-Frame Headline Contrasts (Table 7.1, Point Estimate and Design-Valid Lemma 4.2 Hoeffding Interval at $0.05/6$, pp)

| Population | $n$ | Size Shift (Smaller $-$ Larger) | Adverse Rescue ($\alpha_0$ vs. Peer-Only) | Favorable Peer-Only vs. Blind ($0.05/6$) |
|---|---:|---:|---:|---:|
| Qwen/MATH-500 | 119 | $+12.60\ [-17.75, +42.95]$ | $-13.33\ [-43.68, +17.02]$ | $-20.65\ [-51.00, +9.70]$ |
| Qwen/MATH comb. | 200 | $+11.64\ [-11.77, +35.05]$ | $-13.13\ [-36.54, +10.28]$ | $-20.33\ [-43.74, +3.08]$ |
| Qwen/K&K | 200 | $+8.75\ [-14.66, +32.17]$ | $-9.72\ [-33.13, +13.69]$ | $-17.65\ [-41.06, +5.76]$ |
| Hermes/K&K | 200 | $+5.57\ [-17.84, +28.98]$ | $-2.36\ [-25.77, +21.05]$ | $-17.11\ [-40.52, +6.30]$ |
| Hermes/MATH-500 | 109 | $+3.00\ [-28.71, +34.71]$ | $-1.88\ [-33.59, +29.83]$ | $-21.71\ [-53.42, +10.00]$ |
| Hermes/MATH comb. | 200 | $+2.68\ [-20.73, +26.09]$ | $-1.72\ [-25.13, +21.69]$ | $-23.14\ [-46.55, +0.27]$ |

Full 18-contrast ledgers (including nominal $0.05$ intervals, grading-exclusion robustness, descriptive WSR intervals, and reconstructed Hermes/MATH rows) are provided in [`online_appendix/fixed_frame_headline_contrasts.csv`](online_appendix/fixed_frame_headline_contrasts.csv).

---

## Repository Layout

```text
.
├── CITATION.cff                  # Machine-readable citation metadata
├── LICENSE                       # MIT License
├── README.md                     # This file
├── pytest.ini                    # Offline pytest configuration
├── requirements.txt              # Python dependencies
├── theory_verification/          # Exact & numerical checks for Appendix B
│   ├── core.py                   # Exact lattice drift & panel-law primitives
│   ├── t1.py ... t14.py          # 14 theorem, expansion, and witness checks
│   ├── run_all.sh                # Strict runner (python -W error)
│   └── README.md                 # Per-script mapping to paper results
├── scripts/                      # Core method, experiment, grading & plotting code
│   ├── certify.py                # WSR betting & Hoeffding confidence bounds
│   ├── pools.py                  # LOO/SI, WR/WOR pool & panel construction
│   ├── observations.py           # Scoring and drift observation pipeline
│   ├── grader.py / semantic_math.py  # Frozen and audited MATH & K&K graders
│   ├── forecast_analysis.py      # Structural vs. direct forecast evaluation
│   ├── lemma42_bounds.py         # Design-valid fixed-frame & stratified bounds
│   ├── stage_e.py / m7_stage_e.py    # Prospective certification study & replay
│   ├── make_paper_figures.py     # Reproduces Figures 2–6 (PDF & PNG)
│   └── reproduce_tables.py       # Reproduces Tables 5.1–C.1, App. C.3 counts & online_appendix CSVs
├── tests/                        # Offline unit & protocol test suite (pytest)
├── inputs/                       # Frozen MATH & K&K frames, prospective 3,105-row frame & protocol
├── mock/                         # Lightweight offline test fixtures
├── runs/                         # Canonical JSON result summaries & audit logs (< 50 MB each)
├── online_appendix/              # Six JMLR online-appendix CSV data tables + README
└── figures/                      # Output directory for make_paper_figures.py
```

---

## Citation

If you use this code, theory verification suite, or data artifacts, please cite:

```bibtex
@article{cheng2026finitepool,
  title   = {Finite-Pool Drift and Certified Peer-Blind Anchoring in Peer-Conditioned Self-Verification},
  author  = {Cheng, Zaixin},
  journal = {Journal of Machine Learning Research (submitted)},
  year    = {2026},
  url     = {https://github.com/zaixincheng174-ai/finite-pool-self-verification}
}
```

## License

This repository is released under the [MIT License](LICENSE).
