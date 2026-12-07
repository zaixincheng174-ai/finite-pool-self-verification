"""Stage-2 prospective finite-pool certification and paired spending gates."""

import math
import random
import statistics
from collections import defaultdict
from fractions import Fraction

from common import CAPS
from scoring import weights


# Verbatim numerical interval from refine-logs/betting_power_audit.py.
def ws_hedged_max_ci(xs, alpha, c_cap=0.5, theta=0.5):
    """Exact two-sided (1-alpha) WSR (2024) weighted-max hedged betting CI on X_i in [0, 1]."""
    n = len(xs)
    lams = []
    mu_hat, var_hat = 0.5, 0.25
    s1 = s2 = 0.0
    for t, x in enumerate(xs):
        lam = math.sqrt(2.0 * math.log(2.0 / alpha) / (n * max(var_hat, 1e-4)))
        lams.append(lam)
        s1 += x
        s2 += x * x
        mu_hat = (0.5 + s1) / (t + 2.0)
        ss = s2 - 2.0 * mu_hat * s1 + (t + 1) * mu_hat * mu_hat
        var_hat = max(1e-4, (0.25 + ss) / (t + 2.0))
    log_thresh_p = math.log(1.0 / (alpha * theta))       # K_n^+(m) < 1/(alpha*theta)
    log_thresh_n = math.log(1.0 / (alpha * (1.0 - theta)))  # K_n^-(m) < 1/(alpha*(1-theta))

    def pass_pos(m):
        # K_n^+(m) is strictly decreasing in m -> yields lower bound lo
        if m <= 0.0: return False
        if m >= 1.0: return True
        cap = c_cap / m
        lp = 0.0
        for t, x in enumerate(xs):
            lp += math.log(1.0 + min(lams[t], cap) * (x - m))
        return lp < log_thresh_p

    def pass_neg(m):
        # K_n^-(m) is strictly increasing in m -> yields upper bound hi
        if m <= 0.0: return True
        if m >= 1.0: return False
        cap = c_cap / (1.0 - m)
        ln = 0.0
        for t, x in enumerate(xs):
            ln += math.log(1.0 - min(lams[t], cap) * (x - m))
        return ln < log_thresh_n

    # Exact monotone bisection for lower bound (pass_pos: False -> True)
    lo_a, lo_b = 1e-6, 1.0 - 1e-6
    if pass_pos(lo_a):
        lo = 0.0
    elif not pass_pos(lo_b):
        lo = 1.0
    else:
        for _ in range(20):
            mid = 0.5 * (lo_a + lo_b)
            if pass_pos(mid):
                lo_b = mid
            else:
                lo_a = mid
        lo = lo_a

    # Exact monotone bisection for upper bound (pass_neg: True -> False)
    hi_a, hi_b = 1e-6, 1.0 - 1e-6
    if pass_neg(hi_b):
        hi = 1.0
    elif not pass_neg(hi_a):
        hi = 0.0
    else:
        for _ in range(20):
            mid = 0.5 * (hi_a + hi_b)
            if pass_neg(mid):
                hi_a = mid
            else:
                hi_b = mid
        hi = hi_b

    return (lo, hi) if lo <= hi else (0.0, 1.0)


def next_share(wrong, w):
    if (
        not wrong
        or len(wrong) != len(w)
        or any(not math.isfinite(x) or x < 0 or x > 1 for x in w)
    ):
        raise ValueError("invalid slot vector")
    if any(x not in (False, True) for x in wrong):
        raise ValueError("invalid correctness label")
    total = sum(w)
    return (
        sum(x for x, b in zip(w, wrong) if b) / total
        if total
        else sum(wrong) / len(wrong)
    )


def endpoint_max(wrong, w, u, a):
    if not 0 < a <= 1 or min(u) <= 0 or len(w) != len(u):
        raise ValueError("endpoint theorem needs positive anchor and a>0")
    mixed = [(1 - a) * v + a * b for v, b in zip(w, u, strict=True)]
    return max(next_share(wrong, mixed), next_share(wrong, u)) - sum(wrong) / len(wrong)


def exact_operator(wrong, laws):
    """Exact theorem witness for discrete slot laws, including the hold atom."""
    if len(wrong) != len(laws) or not laws:
        raise ValueError("inconsistent slot laws")
    joint = {(Fraction(0), Fraction(0)): Fraction(1)}
    for y, law in zip(wrong, laws):
        if not math.isclose(sum(law.values()), 1) or any(
            p < 0 or not 0 <= w <= 1 for w, p in law.items()
        ):
            raise ValueError("invalid probability law")
        out = defaultdict(int)
        for (aw, total), prob in joint.items():
            for w, p in law.items():
                out[aw + y * w, total + w] += prob * p
        joint = out
    q = Fraction(sum(wrong), len(wrong))
    return sum(p * (aw / t if t else q) for (aw, t), p in joint.items()) - q


def drift_ci(ys, q, K):
    if not ys or not 0 <= q <= 1 or K < 1 or any(not 0 <= y <= 1 for y in ys):
        raise ValueError("invalid bounded prompt observations")
    lo, hi = ws_hedged_max_ci(ys, 0.05 / K)
    return dict(
        n=len(ys),
        drift=statistics.mean(ys) - q,
        ci=[lo - q, hi - q],
        K=K,
        alpha=0.05 / K,
    )


def spending_gate(
    rows,
    q_correcting,
    q_collapsing,
    costs,
    columns=("y_correcting", "y_collapsing"),
    trials=400,
    *,
    strata,
    population_weights,
    recruitment,
):
    if tuple(columns) != ("y_correcting", "y_collapsing"):
        raise ValueError("correcting arm must be column zero")
    if not math.isclose(q_correcting, q_collapsing, rel_tol=0, abs_tol=1e-12):
        raise ValueError("P1 requires common attainable q0")
    if not rows or any(
        len(pair) != 2 or not all(0 <= x <= 1 for x in pair) for pair in rows
    ):
        raise ValueError("requires complete paired prompt rows in [0,1]")
    if set(costs) != set(CAPS) or any(
        v is not None and (not math.isfinite(v) or v < 0) for v in costs.values()
    ):
        raise ValueError("missing stage cost")
    if len(strata) != len(rows):
        raise ValueError("one stratum per paired row required")
    rng = random.Random(20261203)
    passed = 0
    hw = [0.0, 0.0]
    for _ in range(trials):
        sample = [rng.choice(rows) for _ in range(200)]
        bounds = [
            drift_ci([row[j] for row in sample], q_correcting, 6)["ci"] for j in (0, 1)
        ]
        for j, (lo, hi) in enumerate(bounds):
            hw[j] += (hi - lo) / 2
        passed += bounds[0][1] < 0 < bounds[1][0]
    prob = passed / trials
    affordable = all(costs[k] is not None and costs[k] <= CAPS[k] for k in CAPS)
    return dict(
        joint_pass_prob=prob,
        n_source_prompts=len(rows),
        n_target=200,
        trials=trials,
        columns=list(columns),
        mean_hw_correcting_pp=100 * hw[0] / trials,
        mean_hw_collapsing_pp=100 * hw[1] / trials,
        q_correcting=q_correcting,
        q_collapsing=q_collapsing,
        recruitment=recruitment,
        projected_costs=costs,
        affordable=affordable,
        passed=prob >= 0.8 and len(rows) >= 20 and recruitment["passed"] and affordable,
    )


def stratification(replicates):
    """Repeated independent panel realizations of EACH identical pool, equal prompt weights."""
    pools = []
    for pool_id, draws in replicates.items():
        marks = draws[0]["wrong"]
        q = sum(marks) / len(marks)
        if any(
            r["wrong"] != marks or r.get("slots") != draws[0].get("slots")
            for r in draws
        ):
            raise ValueError("within-pool covariance requires a fixed pool")
        if len(draws) < 2:
            raise ValueError("within-pool covariance needs replicated panels")
        y = [next_share(marks, r["weights"]) for r in draws]
        t = [sum(r["weights"]) / len(marks) for r in draws]
        z = statistics.mean(t)
        a = statistics.mean(x * b for x, b in zip(y, t))
        empirical_cov = a - statistics.mean(y) * z
        # Bessel correction estimates panel-population covariance. The matching
        # empirical moment is used separately for the finite-sample identity.
        cov = statistics.covariance(y, t)
        pools.append(
            dict(
                id=pool_id,
                q=q,
                Z=z,
                A=a,
                within_cov=cov,
                empirical_cov_for_identity=empirical_cov,
                drift=statistics.mean(y) - q,
                reconstructed=(a - q * z - empirical_cov) / z if z else 0,
            )
        )
    mean = lambda k: statistics.mean(p[k] for p in pools)
    Q, Z, A = mean("q"), mean("Z"), mean("A")
    between = statistics.mean((p["q"] - Q) * (p["Z"] - Z) for p in pools)
    J = (Z - A) / (1 - Q) - A / Q if 0 < Q < 1 else None
    num = statistics.mean(p["A"] - p["q"] * p["Z"] for p in pools)
    return dict(
        cov_estimator="unbiased_sample",
        pools=pools,
        between_cov=between,
        within_cov=mean("within_cov"),
        J_agg=J,
        stratified_drift=mean("drift"),
        reconstructed_drift=mean("reconstructed"),
        pooled_numerator=num + between,
        pooled_lhs=None if J is None else -Q * (1 - Q) * J,
    )


def head_to_head(vectors, cal, rule="soft", alpha=0):
    """Both prescriptions use the same prompt IDs, slots, peer counts and weight observations."""
    cells = defaultdict(list)
    ys = []
    q = vectors[0]["q"]
    R = vectors[0]["R"]
    for v in vectors:
        if (v["q"], v["R"]) != (q, R):
            raise ValueError("inconsistent state")
        w = weights(v, cal, rule, alpha)
        ys.append(next_share(v["wrong"], w))
        for y, k, weight in zip(v["wrong"], v["k"], w, strict=True):
            cells[bool(y), k].append(weight)
    missing = [
        (wrong, k)
        for wrong in (False, True)
        for k in range(R + 1)
        if not cells[wrong, k] and math.comb(R, k) * q**k * (1 - q) ** (R - k) > 0
    ]
    mf = None
    if not missing:
        c, w = [
            sum(
                math.comb(R, k)
                * q**k
                * (1 - q) ** (R - k)
                * statistics.mean(cells[y, k])
                for k in range(R + 1)
            )
            for y in (False, True)
        ]
        z = q * w + (1 - q) * c
        mf = q * w / z - q if z else 0.0
    direct = statistics.mean(ys) - q
    return dict(
        ids=[v["id"] for v in vectors],
        finite=direct,
        mean_field=mf,
        missing_cells=missing,
        prescription="unidentified_mean_field"
        if mf is None
        else "agree"
        if (direct > 0) - (direct < 0) == (mf > 0) - (mf < 0)
        else "disagree",
    )


def stratified_ci(ys, q, strata, K, population_weights=None):
    """Fixed-quota target, splitting the family error across all declared strata."""
    if not ys or len(strata) != len(ys):
        raise ValueError("missing stratum observations")
    labels = sorted(set(strata))
    groups = {s: [y for y, t in zip(ys, strata) if t == s] for s in labels}
    weights = (
        population_weights
        if population_weights is not None
        else {s: len(g) / len(ys) for s, g in groups.items()}
    )
    if (
        set(weights) != set(groups)
        or min(weights.values()) <= 0
        or not math.isclose(sum(weights.values()), 1.0)
    ):
        raise ValueError("target population requires observations in every stratum")
    intervals = {s: drift_ci(v, q, K * len(weights)) for s, v in groups.items()}
    return dict(
        n=len(ys),
        K=K,
        alpha=0.05 / K,
        population_weights=weights,
        strata=intervals,
        ci=[
            sum(weights[s] * v["ci"][j] for s, v in intervals.items()) for j in range(2)
        ],
        drift=sum(weights[s] * v["drift"] for s, v in intervals.items()),
    )


def attainable_drift_bounds(q, quotas, K=6):
    """Endpoint observations give the strongest possible one-sided WSR certificates."""
    labels = [s for s, n in quotas.items() for _ in range(n)]
    n = len(labels)
    weights = {s: v / n for s, v in quotas.items()}
    upper = stratified_ci([0.0] * n, q, labels, K, weights)["ci"][1]
    lower = stratified_ci([1.0] * n, q, labels, K, weights)["ci"][0]
    return dict(
        q=q,
        quotas=quotas,
        K=K,
        best_correcting_upper=upper,
        best_collapsing_lower=lower,
        feasible=upper < 0 < lower,
    )


def certify_family(by_state, cal, choice, n=200, *, strata, population_weights):
    names = ["P1_corr", "P1_coll", "P2_si", "P3_fail", "P3_safe1", "P3_safe2"]
    states = [choice[k] for k in ("corr", "coll", "si", "coll", "coll", "second")]
    if not 0 <= choice["fail"] < choice["safe"] <= 1:
        raise ValueError("invalid anchor bracket")
    if any(not by_state.get(s) for s in states):
        raise ValueError("missing confirmatory rows")
    first = [by_state[s][0] for s in states[:3]]
    if (
        first[0]["q"] != first[1]["q"]
        or first[0]["M"] == first[1]["M"]
        or first[0]["R"] != first[1]["R"]
        or first[0]["regime"] != first[1]["regime"]
    ):
        raise ValueError("P1 must vary only pool size at common q")
    if any(first[1][k] != first[2][k] for k in ("M", "q", "R")) or first[2][
        "regime"
    ] != first[1]["regime"].replace("LOO", "SI"):
        raise ValueError("P2 must vary only self-inclusion")
    ids = [v["id"] for v in by_state[states[0]]]
    if (
        len(set(ids)) != n
        or len(ids) != n
        or any([v["id"] for v in by_state[s]] != ids for s in states)
    ):
        raise ValueError(
            "all confirmatory arms require the same ordered, eligible prompt rows"
        )
    bounds = {}
    for j, (name, state) in enumerate(zip(names, states)):
        data = by_state[state]
        q = data[0]["q"]
        ys = []
        for v in data:
            if v["q"] != q or sum(v["wrong"]) / len(v["wrong"]) != q:
                raise ValueError("state prevalence mismatch")
            if j >= 4:
                w = weights(v, cal)
                u = weights(v, cal, alpha=1)
                ys.append(endpoint_max(v["wrong"], w, u, choice["safe"]) + q)
            else:
                ys.append(
                    next_share(
                        v["wrong"],
                        weights(v, cal, alpha=choice["fail"] if j == 3 else 0),
                    )
                )
        bounds[name] = drift_ci(ys, q, 6)
        bounds[name]["level_diagnostics"] = {
            s: drift_ci([y for i, y in zip(ids, ys) if strata[i] == s], q, 6)
            for s in sorted({strata[i] for i in ids})
        }
    b = lambda name: bounds[name]["ci"]
    p1 = b("P1_corr")[1] < 0 < b("P1_coll")[0]
    p2 = b("P2_si")[1] < 0 < b("P1_coll")[0]
    p3 = b("P3_fail")[0] > 0 and max(b("P3_safe1")[1], b("P3_safe2")[1]) < 0
    return dict(
        bounds=bounds,
        si_minus_loo=dict(
            drift=bounds["P2_si"]["drift"] - bounds["P1_coll"]["drift"],
            ci=[b("P2_si")[0] - b("P1_coll")[1], b("P2_si")[1] - b("P1_coll")[0]],
        ),
        P1=p1,
        P2=p2,
        P3=p3,
        passed=(p1 or p2) and p3,
        comparison={s: head_to_head(by_state[s], cal) for s in dict.fromkeys(states)},
    )
