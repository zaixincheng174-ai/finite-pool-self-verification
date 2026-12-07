# Numerical Theory Verification Suite

Exact and numerical checks accompanying the theoretical results of *Finite-Pool Drift and Certified Peer-Blind Anchoring in Peer-Conditioned Self-Verification* (Appendix B).

Requires Python 3 with `numpy` and `scipy`. Run all 14 scripts with warnings treated as errors from the repository root:

```bash
bash theory_verification/run_all.sh
```

Or run any script individually (runtime is under one minute per script):

```bash
python -W error theory_verification/t1.py
```

| Script | Results Checked |
|---|---|
| `core.py` | Shared exact finite-pool drift by lattice convolution, exact panel laws (binomial/hypergeometric), Bernstein polynomials and derivatives |
| `t1.py` | Lemma 2.2(a) Laplace integral representation; Prop. 3.1 remainder bound; Lemma 2.2(b,c) exact sign laws |
| `t2.py` | Theorem 1(b) first-order coefficient $\Delta^{(1)}_\sigma$ across all four regimes, binary and continuous weights (Richardson extrapolation; 24 assertions to absolute tolerance $10^{-4}$) |
| `t3.py` | Proposition 3.2 zero-witness boundary (pilot-curve instance) and boundary-state normalization term by exact finite summation |
| `t4.py` | Theorem 2 stratification identities and Example 3.2 finite-pool coexistence ($M=10$) |
| `t5.py` | Theorem 3(b) exact finite-pool anchoring threshold vs. first-order formula |
| `t6.py` | Proposition A.1 peer-sharing covariances under random text effects (Monte Carlo) |
| `t7.py` | Example 2.1 reduction failure modes; Proposition 2.2(b) exact Markov chain, $T$-round drift, and fixation probabilities |
| `t8.py` | Proposition 3.1 / Theorem 1(a) sharpened uniform remainder; binary closed form; opposing-sign example |
| `t9.py` | Theorem 2(a) hypothesis counterexample ($5/12$); Theorem 3(d) / Remark 4.1 finite-pool counterexample ($0.09053$); Lemma 4.1 endpoint-maximum identity ($20{,}000$ draws) |
| `t10.py` | Theorem 3(b)(3) binding anchoring state witness ($m=2$ vs. $m=M-1$ at $M=4, R=3$, LOO-WOR; exact rational) |
| `t11.py` | Theorem 3(b)(3) tied mean-gap witness ($+1/60$ at $M=4$; boundaries for $M=4,\dots,128$ vs. $1/(4M)$; near-tie and separated-gap cases) |
| `t12.py` | Exact checks of counterexamples and witnesses: A2$_c$ partition witness, Lemma 2.2(d,e), Prop. 3.1 zero branch, Cor. 3.1(5) resonance, Prop. 3.2(c,d), Prop. A.1(1) composition law, Thm. 2 / Rem. 3.2, Thm. 3(b)(1) discontinuity, Thm. 3(b)(3) tie rate, Thm. 4(ii) fallback (plus long-version coincidence-shift checks) |
| `t13.py` | Proposition A.2 certified brackets ($\pm 10^{-4}$) for Example 4.1 anchoring thresholds with explicit floating-point round-off enclosure ($\le 1.4\times 10^{-10}$) |
| `t14.py` | Exact rational checks of witnesses for Def. 2.1 / Prop. 2.1(b) presentation order, Cor. 3.1(4), Rem. 3.1 covariance identity & two-replicate estimator, Rem. 3.2, Thm. 3(b)(1,2), and the normalization drift sign (plus long-version kernel-route and WR-repeat checks) |
