# Online Appendix Data Tables

Machine-readable supplementary data tables accompanying *Finite-Pool Drift and Certified Peer-Blind Anchoring in Peer-Conditioned Self-Verification* (JMLR submission). Every proof of every theorem, lemma, proposition, and corollary remains in the main manuscript and its printed Appendix A; this directory provides the bulky per-cell, per-arm, and per-check tables as CSV data files.

All six files are generated deterministically from `runs/` by running:

```bash
python scripts/reproduce_tables.py --write-online-appendix
```

| File | Rows | Paper Reference | Contents |
|---|---:|---|---|
| `fixed_frame_headline_contrasts.csv` | 24 | Section 7, Table 7.1 | All 18 fixed-frame headline contrasts ($n$, point estimate, grading-exclusion point and $n$, Lemma 4.2 Hoeffding intervals at $0.05/6$ and $0.05$, and descriptive WSR intervals at $0.05/6$) plus the 6 reconstructed Hermes/MATH rows |
| `forecast_departure_diagnostics.csv` | 6 | Section 6.4 | Count-conditioned plug-in residuals (pp) and centered residual correlations across all 6 populations and 3 arms (Larger LOO, Smaller LOO, SI) |
| `within_pool_covariance.csv` | 24 | Appendix C.5 | Prompt-weighted unbiased two-draw covariance estimate $\hat C_x$ ($\times 10^{-3}$), stratum min/max, stratum counts, and maximum identity error across all 24 population-state cells |
| `forecast_recalibration.csv` | 6 | Appendix C.5 | Original vs. recalibrated historical size-shift forecasts and three-arm RMSE (Direct, Mean Field, Same-cell finite, Zero) evaluated on the regraded Test frames |
| `verification_ledger.csv` | 34 | Appendix B, Table B.1 | Complete 34-entry numerical verification ledger mapping every checked result, procedure, outcome, script (`t1.py`–`t14.py`), and numerical method |
| `concentration_cells.csv` | 108 | Section 7.4, Figure 6 | All 18 correct-focal and 18 wrong-focal concentration-vs.-dispersion contrasts across 3 multiplicity levels ($K \in \{6, 18, 36\}$), including Lemma 4.2 Hoeffding intervals, descriptive WSR intervals, and post-exclusion robustness values |
