"""Paired forecast comparison on the archived and post-M5 empirical frames."""

from collections import Counter

import numpy as np
from scipy.integrate import simpson

from certify import next_share
from common import ROOT, dump, load
from pools import State, panel_law
from scoring import weights

ROLES = ("corr", "coll", "si")
LOSSES = (
    ("same_cell_finite", "mean_field"),
    ("direct", "mean_field"),
    ("direct", "zero"),
    ("same_cell_finite", "zero"),
    ("mean_field", "zero"),
)
BOOTSTRAPS = 1000


def state_of(name):
    M, m, R, regime = name.split("-", 3)
    return State(int(M), int(m), int(R), regime)


def parse_cells(rows):
    """One calibrated weight per prompt and (wrong, k) cell."""
    ids = list(dict.fromkeys(row["id"] for row in rows))
    R = max(row["k"] for row in rows)
    index = {pid: i for i, pid in enumerate(ids)}
    cells = np.full((len(ids), 2, R + 1), np.nan)
    for row in rows:
        ix = (index[row["id"]], int(row["wrong"]), row["k"])
        if np.isfinite(cells[ix]):
            raise ValueError("repeated calibration cell on one prompt")
        cells[ix] = row["weight"]
    if not np.isfinite(cells).all():
        raise ValueError("calibration lattice is incomplete")
    return ids, cells


def forecast(cells, counts, states, step=0.12):
    """Interventional MF and numerical Laplace evaluation of Lemma 2(a)."""
    # Integrate on log(t). The extreme grid points bound the omitted mass
    # by the observed support, even when sigmoid weights are near zero.
    positive = cells[cells > 0]
    end = np.log(40 / positive.min()) if len(positive) else 6.0
    x = np.linspace(-32.0, end, 1 + 2 * int(np.ceil((end + 32) / (2 * step))))
    t = np.exp(x)
    flat = cells.reshape(len(cells), -1)
    # A BLAS product reuses the same empirical transforms across all resamples.
    exp = np.exp(-flat[..., None] * t)
    phi = (counts @ exp.reshape(len(cells), -1)).reshape(-1, *cells.shape[1:], len(t))
    psi = (counts @ (flat[..., None] * exp).reshape(len(cells), -1)).reshape(phi.shape)
    mu = (counts @ flat).reshape(-1, *cells.shape[1:])
    mf, finite = [], []
    for s in states:
        q = s.q
        p = np.array(
            [
                q**k * (1 - q) ** (s.R - k) * __import__("math").comb(s.R, k)
                for k in range(s.R + 1)
            ]
        )
        c, w = (mu @ p).T
        z = (1 - q) * c + q * w
        mf.append(np.divide(q * w, z, out=np.full_like(z, q), where=z > 0) - q)
        lc, lw = (np.array(panel_law(s, y), dtype=float) for y in (False, True))
        pc, pw = (law @ a for law, a in ((lc, phi[:, 0]), (lw, phi[:, 1])))
        uc, uw = (law @ a for law, a in ((lc, psi[:, 0]), (lw, psi[:, 1])))
        kernel = pw ** (s.m - 1) * pc ** (s.M - s.m - 1) * (uw * pc - uc * pw) * t
        finite.append(s.m * (s.M - s.m) / s.M * simpson(kernel, x=x, axis=1))
    return {
        "mean_field": np.column_stack(mf),
        "same_cell_finite": np.column_stack(finite),
    }


def boot_counts(rng, n, B):
    return rng.multinomial(n, np.full(n, 1 / n), size=B) / n


def test_matrix(rows, cal, labels):
    ids = [r["id"] for r in rows[0]]
    if any(ids != [r["id"] for r in col] for col in rows):
        raise ValueError("Test arms do not share ordered IDs")
    if set(ids) != set(labels):
        raise ValueError("Test weights do not cover vectors")
    return ids, np.column_stack(
        [
            [next_share(r["wrong"], weights(r, cal)) - r["q"] for r in col]
            for col in rows
        ]
    )


def boot_test(rng, ids, values, mass, source, B):
    point = np.zeros(values.shape[1])
    boot = np.zeros((B, values.shape[1]))
    for k, w in mass.items():
        part = values[[source[i] == k for i in ids]]
        point += w * part.mean(axis=0)
        boot += w * (boot_counts(rng, len(part), B) @ part)
    return point, boot


def losses(pred, test, bs_pred, bs_test, names):
    residual = {k: v - test for k, v in pred.items()}
    rmse = lambda x: np.sqrt(np.mean(x * x, axis=-1))
    b = {k: rmse(v - bs_test) for k, v in bs_pred.items()}
    return dict(
        test=dict(zip(names, test.tolist())),
        predictions={k: dict(zip(names, v.tolist())) for k, v in pred.items()},
        absolute_errors={
            k: dict(zip(names, np.abs(v).tolist())) for k, v in residual.items()
        },
        rmse={k: float(rmse(v)) for k, v in residual.items()},
        paired_rmse_differences={
            a + " - " + z: dict(
                estimate=float(rmse(residual[a]) - rmse(residual[z])),
                ci=np.quantile(b[a] - b[z], [0.025, 0.975]).tolist(),
            )
            for a, z in LOSSES
            if a in b and z in b
        },
    )


def calibration(work, fam, design):
    primary = design["tier"] == "primary_cal2"
    folder = work / fam
    names = [design["choice"][r] for r in ROLES]
    states = list(map(state_of, names))
    lattice = folder / (
        "cal2_bernstein_R3.json" if primary else "heldout_cal1_bernstein.json"
    )
    ids, cells = parse_cells(load(lattice))
    raw = load(folder / ("cal2_vectors.json" if primary else "cal1_vectors.json"))
    arr = []
    for name in names:
        byid = {r["id"]: r for r in raw[name]}
        arr.append(
            [
                next_share(byid[i]["wrong"], weights(byid[i], design["weight_rule"]))
                - byid[i]["q"]
                for i in ids
            ]
        )
    return ids, cells, states, np.array(arr).T


def source_labels(ids, standalone, mass):
    return {
        i: (
            "natural"
            if "natural" in mass
            else "MATH-500"
            if i in standalone
            else "supplement"
        )
        for i in ids
    }


def departure_diagnostic(rows, cal, cells, mass, source):
    """Residuals relative to calibration class-count means on observed Test panels."""
    out = {}
    for arm, vs in zip(ROLES, rows, strict=True):
        s = state_of(
            f"{vs[0]['M']}-{round(vs[0]['M'] * vs[0]['q'])}-{vs[0]['R']}-{vs[0]['regime']}"
        )
        cellmu = cells.mean(axis=0)
        pw = np.array([weights(v, cal) for v in vs])
        marks = np.array([v["wrong"] for v in vs])
        ks = np.array([v["k"] for v in vs])
        mu = cellmu[marks.astype(int), ks]
        # Count-conditioned means isolate transport of class/count means.
        expected_wrong = (mu * marks).sum(axis=1) / mu.sum(axis=1) - s.q
        residual = pw - mu
        share = (pw * marks).sum(axis=1) / pw.sum(axis=1) - s.q
        # Compute off-diagonal residual products after centering each within-class slot
        # by its Test (y,k) mean. Slot positions within a class are exchangeable.
        eps = residual.copy()
        ns = Counter(source.values())
        ar = np.array([mass[source[v["id"]]] / ns[source[v["id"]]] for v in vs])
        cell_shifts = []
        for y in (0, 1):
            for k in range(s.R + 1):
                mask = (marks == y) & (ks == k)
                w = ar[:, None] * mask
                if w.sum():
                    shift = float((residual * w).sum() / w.sum())
                    eps[mask] -= shift
                    cell_shifts.append(
                        dict(
                            wrong=bool(y),
                            k=k,
                            slots=int(mask.sum()),
                            test_minus_calibration=shift,
                        )
                    )
        offdiag = ((eps.sum(axis=1) ** 2) - (eps**2).sum(axis=1)) / (s.M * (s.M - 1))
        denom = (eps**2).mean(axis=1)
        out[arm] = dict(
            effective_slots=int(pw.size),
            count_conditioned_plugin_drift=float(ar @ expected_wrong),
            realized_drift=float(ar @ share),
            count_conditioned_residual=float(ar @ (share - expected_wrong)),
            weighted_rms_slot_residual=float(np.sqrt(ar @ (residual**2).mean(axis=1))),
            centered_residual_covariance=float(ar @ offdiag),
            centered_residual_correlation=float((ar @ offdiag) / (ar @ denom)),
            per_cell_shifts=cell_shifts,
        )
    return out


def run(work=ROOT / "runs", archived=ROOT / "runs_pre_regrade", B=BOOTSTRAPS):
    design = load(work / "heldout_manifest.json")["families"]
    old_design = load(archived / "heldout_manifest.json")["families"]
    all_results = {}
    extra = {}
    chronology = {}
    for fi, (fam, f) in enumerate(design.items()):
        rng = np.random.default_rng(20261204 + fi)
        cal = f["weight_rule"]
        ids, cells, states, direct = calibration(work, fam, f)
        co = np.vstack([np.full(len(ids), 1 / len(ids)), boot_counts(rng, len(ids), B)])
        basis = forecast(cells, co, states)
        basis["direct"] = co @ direct
        basis["zero"] = np.zeros_like(basis["direct"])
        check = forecast(cells, co[:1], states, step=0.06)
        if (
            np.max(abs(basis["same_cell_finite"][0] - check["same_cell_finite"][0]))
            > 1e-7
        ):
            raise ValueError("Laplace quadrature refinement did not converge")
        _, old_cells, old_states, old_direct = calibration(
            archived, fam, old_design[fam]
        )
        old_basis = forecast(
            old_cells, np.full((1, len(old_cells)), 1 / len(old_cells)), old_states
        )
        old_basis["direct"] = old_direct.mean(axis=0, keepdims=True)
        root = work / fam / "stage_b"
        standalone = set(load(work / fam / "test_banks.json"))
        for folder in sorted(root.iterdir()):
            if not (folder / "results.json").is_file():
                continue
            key = fam + "/" + folder.name
            frame = load(folder / "frame.json")
            mass = frame["population_weights"]
            rows = [load(folder / f"replicates_{role}.json")[0] for role in ROLES]
            labels = source_labels(frame["selected_ids"], standalone, mass)
            x, X = test_matrix(rows, cal, labels)
            t, bt = boot_test(rng, x, X, mass, labels, B)
            all_results[key] = losses(
                {k: v[0] for k, v in basis.items()},
                t,
                {k: v[1:] for k, v in basis.items()},
                bt,
                ROLES,
            )
            all_results[key].update(
                n=len(x),
                calibration_n=len(ids),
                departure=departure_diagnostic(rows, cal, cells, mass, labels),
            )
            saved = load(folder / "results.json")["confirmation"]
            assert np.allclose(t, [saved[r]["drift"] for r in ROLES])
            assert np.allclose(
                basis["direct"][0], [saved[r]["finite_prediction"] for r in ROLES]
            )
            assert np.allclose(
                basis["mean_field"][0],
                [saved[r]["interventional_mf_prediction"] for r in ROLES],
            )
            chronology[key] = {}
            for label, which in (
                ("archived_pre_M5", old_basis),
                ("post_M5_recalibrated", basis),
            ):
                vals = {k: v[0] for k, v in which.items()}
                chronology[key][label] = dict(
                    size_forecast=float(vals["direct"][1] - vals["direct"][0]),
                    rmse_on_regraded_test={
                        m: float(np.sqrt(np.mean((v - t) ** 2)))
                        for m, v in vals.items()
                    },
                    direct_by_arm=dict(zip(ROLES, vals["direct"].tolist())),
                    test_size_shift=float(t[1] - t[0]),
                )
            extra[key] = {}
            for path in sorted(folder.glob("sweep_16-*.json")):
                name = path.stem.removeprefix("sweep_")
                if name in [f["choice"][r] for r in ROLES]:
                    extra[key][name] = {"arm_already_calibrated": True}
                    continue
                v = load(path)
                if not v:
                    continue
                mass16 = load(folder / "results.json")["sweep"][
                    f"{state_of(name).R}/{state_of(name).q}"
                ]["states"][name]["soft"]["population_weights"]
                labs = source_labels([z["id"] for z in v], standalone, mass16)
                a, av = test_matrix([v], cal, labs)
                t16, T16 = boot_test(rng, a, av, mass16, labs, B)
                p = forecast(cells, co, [state_of(name)])
                p["zero"] = np.zeros_like(p["mean_field"])
                extra[key][name] = losses(
                    {k: z[0] for k, z in p.items()},
                    t16,
                    {k: z[1:] for k, z in p.items()},
                    T16,
                    [name],
                )
                extra[key][name]["n"] = len(a)
    checkpoints = {
        "qwen/math/standalone": (2.67, 7.25, 7.36, 7.05),
        "qwen/math/combined": (2.30, 6.33, 9.18, 6.19),
        "qwen/kk/standalone": (3.30, 8.85, 4.12, 5.83),
        "hermes/kk/standalone": (2.89, 6.50, 4.77, 2.45),
        "hermes/math/standalone": (2.27, 3.07, 2.33, 1.50),
        "hermes/math/combined": (2.15, 3.00, 2.19, 1.33),
    }
    checkpoint_replay = {}
    for key, reference in checkpoints.items():
        measured = tuple(
            round(100 * all_results[key]["rmse"][m], 2)
            for m in ("direct", "mean_field", "same_cell_finite", "zero")
        )
        checkpoint_replay[key] = measured
        expected = (*reference[:3],{
            "qwen/math/combined":6.18,"hermes/math/combined":1.34,
        }.get(key,reference[-1]))
        if measured != expected:
            raise ValueError(f"Round-1 checkpoint differs for {key}: {measured}")
    return dict(
        reviewer_printed_checkpoints_pp=checkpoints,
        checkpoint_replay_pp=checkpoint_replay,
        bootstrap_replicates=B,
        loss="RMSE of three arm means; extrapolation uses absolute error of one mean",
        inference_scope="Paired nonparametric prompt bootstrap conditional on saved panels, frozen score transform and realized source weights; calibration and Test resampled independently within their frames.",
        primary=all_results,
        uncalibrated_M16=extra,
        chronology=chronology,
    )


if __name__ == "__main__":
    dump(ROOT / "runs/forecast_analysis.json", run())
