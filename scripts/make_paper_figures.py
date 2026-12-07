"""Render the five JMLR empirical figures from the canonical Stage 2 JSONs."""

from fractions import Fraction
from math import isclose

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
import numpy as np

from common import ROOT, load

RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"
WIDTH = 6
DPI = 300

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
DARK = "#30343B"
GRAY = "#737982"
GRID = "#AFB7C1"
METHODS = (
    ("direct", "Direct", BLUE, "o"),
    ("mean_field", "Interventional MF", ORANGE, "s"),
    ("same_cell_finite", "Same-cell finite", GREEN, "^"),
    ("zero", "Zero", GRAY, "D"),
)
POPULATIONS = {
    "qwen/math/standalone": ("Qwen", "MATH-500"),
    "qwen/math/combined": ("Qwen", "MATH comb."),
    "qwen/kk/standalone": ("Qwen", "K&K"),
    "hermes/math/standalone": ("Hermes", "MATH-500"),
    "hermes/math/combined": ("Hermes", "MATH comb."),
    "hermes/kk/standalone": ("Hermes", "K&K"),
}

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "text.color": DARK,
    "axes.linewidth": 0.65,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": DPI,
})


def paper_axis(ax, axis):
    ax.grid(axis=axis)
    ax.tick_params(length=3, width=0.65)


def panel(ax, letter, context=""):
    ax.text(
        0, 1.035, letter, transform=ax.transAxes, weight="bold",
        fontsize=11, va="bottom",
    )
    if context:
        ax.text(0.11, 1.035, context, transform=ax.transAxes, fontsize=10, va="bottom")


def signed_pp(value):
    return f"{100 * value:+.2f}".replace("-", "−")


def fraction_tex(value):
    return rf"\frac{{{value.numerator}}}{{{value.denominator}}}"


def marker(color, shape, label, **kwargs):
    return Line2D([], [], marker=shape, color=color, linestyle="none", label=label, **kwargs)


def horizontal_ci(ax, y, ci, color, linewidth, height, alpha=1):
    ax.hlines(y, *ci, colors=color, linewidth=linewidth, alpha=alpha)
    ax.vlines(ci, y-height, y+height, colors=color, linewidth=linewidth, alpha=alpha)


def stage2e():
    prospective = load(RUNS / "stage_e_summary.json")
    retrospective = load(RUNS / "stage_e_retrospective_sensitivity.json")
    protocol = load(RUNS / "stage_e_frozen_protocol.json")

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.38), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.245, right=0.985, bottom=0.25, top=0.87, wspace=0.14)
    first = protocol["states"][0]
    n_full = prospective["eligible"]
    n_clean = retrospective["complete_case"]["bounds"][first]["n"]
    n_imputed = retrospective["worst_case"]["bounds"][first]["n"]
    anchor = protocol["anchor"]
    labels = [
        "Peer only\n" + rf"$\alpha=0$",
        "Pointwise\n" + rf"$\alpha={anchor:g}$",
        f"Endpoint-envelope\nmean, $n={n_full}$",
        f"Complete case\nretrospective, $n={n_clean}$",
        f"Worst case $1-q$\nretrospective, $n={n_imputed}$",
    ]
    all_points = []
    for state in protocol["states"]:
        descriptive = prospective["secondary_descriptive_drifts"][state]
        all_points += [descriptive["peer_only"], descriptive["pointwise_085"]]
        all_points += [prospective["bounds"][state]["estimate"], prospective["bounds"][state]["upper"]]
        for cohort in ("complete_case", "worst_case"):
            row = retrospective[cohort]["bounds"][state]
            all_points += [row["mean"], row["upper_wsr"]]
    lo = 100 * min(all_points) - 3.5
    hi = 100 * max(all_points) + 3.5
    for letter, ax, state in zip("AB", axes, protocol["states"], strict=True):
        m_total, m_wrong, _ = map(int, state.split("-")[:3])
        q = Fraction(m_wrong, m_total)
        panel(ax, letter, rf"$q={fraction_tex(q)}$")
        paper_axis(ax, "x")
        ax.axvspan(lo, 0, color=GREEN, alpha=0.075, lw=0, zorder=0)
        ax.axvline(0, color=DARK, ls="--", lw=0.9)
        ax.set(xlim=(lo, hi), ylim=(-0.44, 4.65), xticks=np.arange(-30, 11, 10))
        ax.set_yticks(range(4, -1, -1), labels)
        ax.tick_params(axis="y", length=0, pad=6)
        desc = prospective["secondary_descriptive_drifts"][state]
        for pos, key in ((4, "peer_only"), (3, "pointwise_085")):
            v = desc[key]
            ax.scatter(100*v, pos, s=24, marker="o", facecolor="white", edgecolor=GRAY, zorder=3)
            near_left = 100*v < lo+10
            offset = 2 if near_left else 6 if v > 0 else -2
            ax.annotate(signed_pp(v), (100*v, pos), xytext=(offset, 6),
                        textcoords="offset points", ha="left" if near_left else "right",
                        va="bottom", color=GRAY, fontsize=9)

        p = prospective["bounds"][state]
        b = retrospective["complete_case"]["bounds"][state]
        w = retrospective["worst_case"]["bounds"][state]
        for y, mean, upper, color, anytime in (
            (2, p["estimate"], p["upper"], BLUE, None),
            (1, b["mean"], b["upper_wsr"], GREEN, None),
            (0, w["mean"], w["upper_wsr"], VERMILLION, w["upper_hoeffding_anytime"]),
        ):
            ax.hlines(y, 100*mean, 100*upper, color=color, lw=1.6)
            ax.vlines(100*upper, y-0.085, y+0.085, color=color, lw=1.4)
            ax.scatter(100*mean, y, color=color, s=22, zorder=4)
            label = signed_pp(upper)
            if anytime is not None:
                ax.hlines(y, 100*upper, 100*anytime, color=color, ls=":", lw=1.25)
                ax.scatter(
                    100*anytime, y, marker="D", facecolor="white", edgecolor=color, s=20, zorder=4,
                    path_effects=[withStroke(linewidth=2.7, foreground="white")],
                )
                label += " / " + signed_pp(anytime)
            ax.annotate(label, (100*upper, y), xytext=(-6, 7) if anytime is not None else (2, 6),
                        textcoords="offset points", ha="right", va="bottom", color=color, fontsize=9)
    axes[1].tick_params(labelleft=False)
    fig.text(0.63, 0.147, "One-step wrong-share drift (pp)", ha="center", fontsize=10)
    fig.legend(
        handles=[
            marker(GRAY, "o", "Descriptive", markersize=4, markerfacecolor="white"),
            marker(DARK, "o", "Endpoint mean", markersize=4),
            marker(DARK, "|", "WSR upper", markersize=9),
            marker(DARK, "D", "Anytime Hoeffding upper", markersize=4, markerfacecolor="white"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, columnspacing=1.0, handletextpad=0.38,
    )
    return fig


def forecast():
    data = load(RUNS / "forecast_analysis.json")
    primary = data["primary"]
    assert set(POPULATIONS) == set(primary) == set(data["uncalibrated_M16"])
    fig = plt.figure(figsize=(WIDTH, 5.52))
    left = 0.25
    upper = fig.add_gridspec(1, 1, left=left, right=0.98, bottom=0.56, top=0.89)
    lower = fig.add_gridspec(
        1, 2, left=left, right=0.98, bottom=0.14, top=0.42, width_ratios=(1.5, 1), wspace=0.24,
    )
    bars = fig.add_subplot(upper[0, 0])
    forest = fig.add_subplot(lower[0, 0])
    strip = fig.add_subplot(lower[0, 1], sharey=forest)
    panel(bars, "A")
    panel(forest, "B", "Paired differences (95% CI)")
    strip.text(0.02, 1.035, r"Uncalibrated $M=16$", transform=strip.transAxes, fontsize=9.5, va="bottom")
    paper_axis(bars, "y")
    paper_axis(forest, "x")
    paper_axis(strip, "x")

    pos = np.arange(len(POPULATIONS))
    width = 0.18
    for j, (key, name, color, _) in enumerate(METHODS):
        bars.bar(pos+(j-1.5)*width, [100*primary[p]["rmse"][key] for p in POPULATIONS],
                 width, color=color, label=name)
    bars.set_xticks(pos, ["\n".join((model, *dataset.split())) for model, dataset in POPULATIONS.values()])
    bars.set_ylabel("Three-arm RMSE (pp)")
    bars.set(ylim=(0, 10), yticks=range(0, 11, 2))
    bars.legend(
        loc="lower center", bbox_to_anchor=(0.35, 1.135), ncol=4, borderaxespad=0,
        columnspacing=1.15, handlelength=1.15,
    )

    forest.axvline(0, color=DARK, ls="--", lw=0.85, zorder=1)
    for y, pop in enumerate(POPULATIONS):
        row = primary[pop]
        for delta, method, color, shape in (
            (-0.16, "same_cell_finite", GREEN, "^"),
            (0.16, "direct", BLUE, "o"),
        ):
            result = row["paired_rmse_differences"][method + " - mean_field"]
            assert isclose(result["estimate"], row["rmse"][method]-row["rmse"]["mean_field"], abs_tol=1e-14)
            horizontal_ci(forest, y+delta, [100*x for x in result["ci"]], color, 1.45, 0.052)
            forest.scatter(100*result["estimate"], y+delta, color=color, marker=shape, s=25, zorder=4)

        [(state, uncal)] = [(k, v) for k, v in data["uncalibrated_M16"][pop].items()
                            if k.startswith("16-12-")]
        for j, (method, _, color, shape) in enumerate(METHODS[1:]):
            v = uncal["absolute_errors"][method][state]
            strip.scatter(100*v, y+(j-1)*0.27, color=color, marker=shape, s=22, zorder=4)

    forest.set_yticks(pos, ["/".join(p) for p in POPULATIONS.values()])
    forest.set_ylim(len(pos)-0.43, -0.57)
    forest.set_xlabel("RMSE difference (pp)")
    forest.set(xlim=(-10, 6), xticks=(-10, -6, 0, 6))
    strip.set_xlabel("Absolute error (pp)")
    strip.set(xlim=(-0.75, 16.3), xticks=range(0, 17, 4))
    for ax in (forest, strip):
        ax.tick_params(axis="y", length=0)
    strip.tick_params(labelleft=False)
    forest.legend(
        handles=[marker(GREEN, "^", "Finite − MF", markersize=5), marker(BLUE, "o", "Direct − MF", markersize=5)],
        loc="lower center", bbox_to_anchor=(0.5, -0.44), ncol=2, borderaxespad=0,
        columnspacing=0.8, handletextpad=0.4,
    )
    strip.legend(
        handles=[marker(ORANGE, "s", "MF", markersize=5), marker(GREEN, "^", "Finite", markersize=5),
                 marker(GRAY, "D", "Zero", markersize=5)],
        loc="lower center", bbox_to_anchor=(0.5, -0.44), ncol=3, borderaxespad=0,
        columnspacing=0.65, handletextpad=0.25, handlelength=0.8,
    )
    return fig


def size_trajectories():
    diagnostics = load(RUNS / "r1_diagnostics.json")["populations"]
    fig = plt.figure(figsize=(WIDTH, 4.55))
    gs = fig.add_gridspec(
        2, 2, left=0.11, right=0.975, top=0.89, bottom=0.345, wspace=0.45, hspace=0.23,
        width_ratios=(1.03, 1),
    )
    sizes = fig.add_subplot(gs[:, 0])
    wrong = fig.add_subplot(gs[0, 1])
    plurality = fig.add_subplot(gs[1, 1], sharex=wrong)
    panel(sizes, "A", r"Matched prompts, $q=3/4$")
    panel(wrong, "B", "Qwen/combined MATH")
    sizes.axhline(0, color=DARK, ls="--", lw=0.85)
    for pop, color, shape, pattern in (
        ("qwen/math/standalone", BLUE, "o", "-"),
        ("qwen/math/combined", BLUE, "s", "--"),
        ("qwen/kk/standalone", GREEN, "^", "-."),
        ("hermes/kk/standalone", PURPLE, "D", ":"),
        ("hermes/math/combined", VERMILLION, "v", "-"),
    ):
        [(cell, row)] = [(k, v) for k, v in diagnostics[pop]["post_M5"]["B"]["adjacent"].items()
                         if k.endswith("/0.75")]
        ms = sorted(map(int, row["marginal"]))
        assert ms == [4, 8, 16]
        sizes.plot(ms, [100*row["marginal"][str(m)]["drift"] for m in ms], color=color,
                   marker=shape, ms=4.6, ls=pattern, lw=1.35,
                   label=f'{"/".join(POPULATIONS[pop])}  ($n={row["n"]}$, $R={cell.split("/")[0]}$)')
    sizes.set(xlim=(3, 17), xticks=ms, xlabel="Pool size $M$", ylabel="One-step wrong-share drift (pp)")
    sizes.set(ylim=(-15, 15), yticks=range(-15, 16, 5))
    sizes.legend(loc="upper left", bbox_to_anchor=(0.05, 0.22), bbox_transform=fig.transFigure, handlelength=2.05,
                 labelspacing=0.4, borderaxespad=0)

    pop = "qwen/math/combined"
    entry = load(RUNS / "s2b_summary.json")["populations"][pop]
    table = (RUNS / entry["path"]).parent
    starting = load(table / "coll_soft.json")[0]
    p0 = starting[0]["q"]
    assert len(starting) == entry["n"] and all(row["q"] == p0 for row in starting)
    tracks = diagnostics[pop]["post_M5"]["B"]["tracks"]
    initial = {"wrong": p0, "plurality_accuracy": tracks["coll_plurality"]["accuracy"]}
    anchor = load(RUNS / "heldout_manifest.json")["families"]["qwen/math"]["safe_cal2"]
    for policy, color, shape, line, name in (
        ("coll_soft", VERMILLION, "o", "-", "Soft"),
        ("coll_neutral", GRAY, "s", "--", "Neutral"),
        ("coll_anchored", GREEN, "^", "-.", rf"Anchored $\alpha={anchor:g}$"),
    ):
        rows = [initial, *tracks[policy]]
        rounds = range(len(rows))
        assert len(rows) == 5 and all(row["n"] == entry["n"] for row in rows[1:])
        for ax, field in ((wrong, "wrong"), (plurality, "plurality_accuracy")):
            series = [100*r[field] for r in rows]
            ax.plot(rounds, series, marker=shape, ms=4.3, lw=1.35, ls=line, color=color, label=name)
            ax.annotate(f"{series[-1]:.1f}", (rounds[-1], series[-1]), xytext=(5, 0),
                        textcoords="offset points", color=color, va="center", fontsize=9)
    wrong.set_ylabel("Wrong share (%)", fontsize=9.5)
    plurality.set_ylabel("Plurality accuracy (%)", fontsize=9)
    reference, = wrong.plot(
        [rounds[0], rounds[-1]], [100*p0]*2, color=DARK, ls=":", lw=0.85, label="Initial wrong share",
    )
    wrong.set(ylim=(60, 85), yticks=range(60, 86, 5))
    plurality.set(ylim=(0, 40), yticks=range(0, 41, 10))
    wrong.tick_params(labelbottom=False)
    plurality.set(xlabel="Round", xticks=list(rounds), xlim=(-0.1, 4.92))
    for ax in (sizes, wrong, plurality):
        paper_axis(ax, "y")
    handles, _ = plurality.get_legend_handles_labels()
    plurality.legend(handles=[*handles, reference], loc="upper left", bbox_to_anchor=(0.61, 0.22),
                     bbox_transform=fig.transFigure,
                     borderaxespad=0, title=rf"$n={entry['n']}$ prompts", title_fontsize=9,
                     handlelength=2.05, labelspacing=0.42)
    return fig


def anchoring():
    diagnostics = load(RUNS / "r1_diagnostics.json")["populations"]
    recorded = load(RUNS / "s2d_summary.json")["populations"]
    abscissa = [0, 0.25, 0.75, 0.85, 1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.87), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.33, top=0.78, wspace=0.17)
    for letter, model, ax in zip("AB", ("qwen", "hermes"), axes, strict=True):
        panel(ax, letter, model.capitalize())
        paper_axis(ax, "y")
        ax.axhline(0, color=DARK, ls="--", lw=0.85)
        sizes = []
        for dataset, color, symbol in (("math/combined", BLUE, "o"), ("kk/standalone", VERMILLION, "s")):
            pop = f"{model}/{dataset}"
            stats = load(RUNS / recorded[pop]["path"])
            sizes.append(recorded[pop]["n"])
            for label, pattern in (("adverse", "-"), ("favorable", "--")):
                curve = {float(a): y["drift"]["drift"] for a, y in stats[label]["pareto"].items()}
                shown = [100*curve[x] if x in curve else np.nan for x in abscissa]
                ax.plot(abscissa, shown, color=color, marker=symbol, ms=4.6, lw=1.35,
                        ls=pattern, markerfacecolor=color if label=="adverse" else "white")
            if dataset == "math/combined":
                d = diagnostics[pop]["post_M5"]["D"]
                anchor = stats["safe_anchor"]
                baseline = d["natural_baseline"]["sample_wrong"]
                first = d["tracks"]["natural"]["0.0"][-1]["wrong"] - baseline
                final = d["tracks"]["natural"][str(anchor)][-1]["wrong"] - baseline
                ax.text(0.5, -0.49, "Natural pool, round 4",
                        transform=ax.transAxes, ha="center", va="top", fontsize=9)
                ax.text(0.5, -0.62, f"{signed_pp(first)} → {signed_pp(final)} pp   " + rf"($\alpha: 0\to {anchor:g}$)",
                        transform=ax.transAxes, ha="center", va="top", fontsize=9, color=BLUE)
                if all("0.25" not in stats[state]["pareto"] for state in ("adverse", "favorable")):
                    ax.text(0.5, 1.15, r"Combined MATH gap at $\alpha=0.25$",
                            transform=ax.transAxes, ha="center", va="bottom", color=BLUE, fontsize=8.5)
        ax.set_xticks(abscissa, ("0", "0.25", "0.75", "0.85", "1.0"))
        ax.get_xticklabels()[3].set_y(-0.095)
        ax.set(xlabel=r"Blind-anchor fraction $\alpha$", xlim=(-0.04, 1.055))
        assert len(set(sizes)) == 1
        ax.text(1, 1.035, f"$n={sizes[0]}$ each", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    axes[0].set_ylabel("One-step wrong-share drift (pp)")
    fig.legend(
        handles=[
            marker(BLUE, "o", "Combined MATH", markersize=4.8),
            marker(VERMILLION, "s", "K&K", markersize=4.8),
            Line2D([], [], color=DARK, lw=1.4, ls="-", label="Adverse"),
            Line2D([], [], color=DARK, lw=1.4, ls="--", label="Favorable"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=4, columnspacing=1.4,
    )
    return fig


def concentration():
    ledger = load(RUNS / "lemma42_historical_bounds.json")["populations"]
    diagnostics = load(RUNS / "r1_diagnostics.json")["populations"]
    fig, ax = plt.subplots(figsize=(WIDTH, 5.26))
    fig.subplots_adjust(left=0.258, right=0.907, bottom=0.22, top=0.87)
    paper_axis(ax, "x")
    ax.axvline(0, color=DARK, ls="--", lw=0.85)
    groups = (("3/3", BLUE, "o"), ("6/3", VERMILLION, "s"), ("6/6", GREEN, "^"))
    for i, (pop, label) in enumerate(POPULATIONS.items()):
        for j, (cell, color, shape) in enumerate(groups):
            y = i + (j-1)*0.23
            node = ledger[pop]["stage_b"]["concentration"][cell]["True"]["6"]
            wsr = node["descriptive_wsr"]
            hoeffding = node["hoeffding"]["6"]
            archived = diagnostics[pop]["post_M5"]["B"]["concentration"][cell]["True"]["6"]
            assert isclose(node["estimate"], archived["drift"], abs_tol=1e-13)
            assert np.allclose(wsr["ci"], archived["ci"], rtol=0, atol=1e-13)
            assert isclose(wsr["alpha"], hoeffding["alpha"])
            horizontal_ci(ax, y, [100*x for x in hoeffding["ci"]], color, 0.85, 0.08, alpha=0.38)
            horizontal_ci(ax, y, [100*x for x in wsr["ci"]], color, 1.7, 0.053)
            ax.scatter(100*node["estimate"], y, marker=shape, color=color, s=21, zorder=4)
            ax.text(1.035, y, str(node["n"]), transform=ax.get_yaxis_transform(),
                    va="center", ha="left", color=DARK, fontsize=9)
        if i:
            ax.axhline(i-0.5, color=GRID, lw=0.5, alpha=0.5)
    ax.text(1.035, 1.015, "$n$", transform=ax.transAxes, va="bottom", ha="left")
    ax.set_yticks(range(len(POPULATIONS)), ["/".join(p) for p in POPULATIONS.values()])
    ax.set_ylim(len(POPULATIONS)-0.52, -0.52)
    ax.set_xlabel("Correct-focal soft weight, concentrated − dispersed (pp)")
    ax.set_xlim(-105, 70)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[marker(color, shape, f"$R/k={cell}$", markersize=4.5)
                        for cell, color, shape in groups],
               loc="upper center", bbox_to_anchor=(0.57, 0.98), ncol=3)
    fig.legend(handles=[
        Line2D([], [], color=DARK, lw=1.7, label="Descriptive WSR"),
        Line2D([], [], color=DARK, lw=0.85, alpha=0.38, label="Lemma 4.2 Hoeffding"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=2, title=r"Two-sided intervals at $0.05/6$")
    return fig


def main():
    FIGURES.mkdir(exist_ok=True)
    for name, make in (
        ("fig_stage2e_certificate", stage2e),
        ("fig_forecast_comparison", forecast),
        ("fig_size_sweeps_and_trajectories", size_trajectories),
        ("fig_anchoring_pareto", anchoring),
        ("fig_concentration_diagnostics", concentration),
    ):
        fig = make()
        assert fig.get_figwidth() == WIDTH
        fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(FIGURES / f"{name}.png", dpi=DPI)
        plt.close(fig)
        print(name, flush=True)


if __name__ == "__main__":
    main()
