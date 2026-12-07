"""Price unique request identities on frozen operating choices; forecast data never enters certification."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import os

from common import CAPS, MODELS, load, seed
from observations import initial, observe, request_key


class Replay:
    def __init__(self, model, scores, known=None):
        self.model = model
        self.seen = set()
        self.counts = Counter()
        self.scores = scores
        self.known = known

    def fetch(self, kind, texts, seeds=None, n=1, **kwargs):
        out = []
        for t, s in zip(
            texts, [0] * len(texts) if seeds is None else seeds, strict=True
        ):
            key = request_key(self.model, kind, t, s, n, kwargs.get("max_tokens"))
            if key not in self.seen:
                self.seen.add(key)
                self.counts[kind] += n
            # Only panel/trajectory workload is simulated. Use a deterministic Cal-1 score
            # draw for unseen future judgments, so different anchors can generate different pools.
            actual = self.known(key) if self.known is not None else None
            if actual is not None:
                out.append(actual)
                continue
            score = self.scores[int(key[:12], 16) % len(self.scores)]
            if kind == "score":
                out.append({"score": score})
            else:
                out.append(
                    [
                        dict(
                            text="Verdict: VALID" if score >= 0 else "Verdict: INVALID",
                            finish="stop",
                        )
                        for _ in range(n)
                    ]
                )
        return out


def plan_misses(study, model, domain, plan):
    import sqlite3, json
    from functools import lru_cache
    from contextlib import closing

    with closing(
        sqlite3.connect(
            (study.work / (model + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:

        @lru_cache(maxsize=32768)
        def known(key):
            record = db.execute(
                "SELECT output FROM outputs WHERE key=?", (key,)
            ).fetchone()
            return json.loads(record[0]) if record else None

        return _plan_misses(study, model, domain, plan, known)


def _plan_misses(study, model, domain, plan, known):
    from stage_a import chosen_states, bernstein_panel_audit, theorem2, STATES
    from heldout import block_b, block_c, block_d

    folder = study.family(model, domain)
    choice = plan["choice"]
    cal = load(folder / "weight_rule.json")
    allbanks = load(folder / "cal1_banks.json")
    lookup = {x["id"]: x for x in study.rows(domain, "cal1")}
    ids = plan["frame"]["selected_ids"]
    items = [lookup[i] for i in sorted(ids, key=lambda i: seed("cost", i))[:12]]
    if not items:
        return None
    banks = {x["id"]: allbanks[x["id"]] for x in items}
    n = len(items)
    examples = load(folder / "cal1_judgments.json")
    dist = [r[f] for r in examples for f in ("peer", "blind")]
    calibration = Replay(model, dist, known)
    test = Replay(model, dist, known)
    tallies = {}
    states = chosen_states(choice)
    for s in states:
        observe(items, initial(items, banks, s), s, calibration, ("step", 0, 0))
    theorem2(items, banks, states, calibration, cal)
    for R in {s.R for s in states}:
        bernstein_panel_audit(items, banks, calibration, R, cal)
    tallies["a"] = dict(calibration.counts)
    prev = calibration.counts.copy()
    for role in ("corr", "coll"):
        s = STATES[choice[role]]
        observe(items, initial(items, banks, s), s, calibration, "vf_cal2", "vf")
    c_cal = calibration.counts - prev
    cert = dict(
        choice=choice,
        P1=False,
        P2=False,
        P3=False,
        comparison={
            s.name: dict(finite=0.0, mean_field=None, same_frame_interventional_mf=0.0)
            for s in states
        },
    )
    with TemporaryDirectory(dir=study.work.parent) as tmp:
        out = Path(tmp)
        block_b(items, banks, items, test, cal, cert, out, n, include32=False)
        theorem2(items, banks, states, test, cal)
        tallies["b"] = dict(test.counts)
        prev = test.counts.copy()
        before_c = set(test.seen)
        block_c(items, banks, items, test, cal, cert, out, {"passed": False}, n)
        tallies["c"] = dict(test.counts - prev)
        prev = test.counts.copy()
        block_d(items, banks, items, test, cal, cert, out, n)
        tallies["d"] = dict(test.counts - prev)
    test.seen = before_c
    test.counts.clear()
    # Price M=32 only on the observed eligible subset for each descriptive cell.
    from pools import sweep, eligible

    raw_test = 640 if domain == "kk" else 1500
    m32 = {}
    original = study.rows(domain, "cal1")
    for st in (s for s in sweep() if s.M == 32):
        ok = [x for x in original if eligible(allbanks[x["id"]], st)]
        sample = sorted(ok, key=lambda x: seed("cost", x["id"]))[:12]
        before = test.counts.copy()
        if sample:
            observe(sample, initial(sample, allbanks, st), st, test, ("step", 0, 0))
        misses = (test.counts - before)["score"]
        m32[st.name] = dict(
            cal1_eligible=len(ok),
            sample=len(sample),
            misses=misses,
            projected=min(
                2 * study.target - 1 if domain == "math" else study.target,
                raw_test * len(ok) / len(original),
            )
            * misses
            / max(1, len(sample)),
        )
    return dict(
        raw_cal2=sum(plan["recruitment"]["cal2_raw"].values()),
        eligible_fraction=len(plan["pairs"]) / len(original),
        measured_usage=plan.get("measured_usage", {}),
        descriptive32=m32,
        n=n,
        ids=[x["id"] for x in items],
        key_counts=tallies,
        cal2_vf_per_prompt={k: v / n for k, v in c_cal.items()},
        choice=choice,
        per_prompt={
            stage: {k: v / n for k, v in counts.items()}
            for stage, counts in tallies.items()
        },
    )


def price(usage, protocols, ledgers=None, target=200, rate=None, test_unions=None, *, include_wall=True):
    """Price Cal-1 to its gate, then the admitted families using their measured cache misses."""
    from stage_a import STATES
    from study import CAL2_BATCH
    import time

    hourly = rate or float(os.environ.get("STAGE2_RATE", 2.19 + 280 * 0.1 / 720))
    incurred = sum(t for model in usage.values() for n, t in model.values())
    if include_wall and os.environ.get("S2_REQUEST_START"):
        incurred = max(incurred, time.time() - float(os.environ["S2_REQUEST_START"]))
    if ledgers == {}:
        return dict(a=round(incurred * hourly / 3600, 4), b=0.0, c=0.0, d=0.0)
    seconds = {s: 1800.0 for s in CAPS}
    seconds["a"] += incurred
    for model, measured in usage.items():
        for domain in ("kk", "math"):
            key = model + "/" + domain
            if ledgers is not None and key not in ledgers:
                continue
            protocol = protocols[model][domain]
            cap = protocol["max_tokens"]

            def per(kind):
                n, sec = measured.get(kind, (0, 0))
                return sec / n if n else math.inf

            generate = per(domain + ":" + str(cap))
            seen = protocol["verifier_usage"]
            score_n, score_t = seen["score"]
            vf_n, vf_t = seen["vf"]
            if ledgers is not None:
                local = ledgers[key].get("measured_usage", {})
                dn, dt = local.get("score", (0, 0))
                score_n, score_t = score_n + dn, score_t + dt
            score = score_t / score_n if score_n else math.inf
            vf = vf_t / vf_n if vf_n else math.inf
            if ledgers is None:
                raw = 120 if domain == "kk" else 160
                seconds["a"] += 32 * (raw - len(protocol["ids"])) * generate
                seconds["a"] += raw * (sum(s.M for s in STATES.values()) + 64) * score
                continue
            v = ledgers[key]
            raw_n = min(
                v["raw_cal2"],
                CAL2_BATCH * math.ceil(target / v["eligible_fraction"] / CAL2_BATCH),
            )
            seconds["a"] += 32 * raw_n * generate
            seconds["b"] += 32 * (640 if domain == "kk" else 1500) * generate
            for stage, counts in v["per_prompt"].items():
                pop = target
                if stage != "a":
                    pop = (
                        test_unions[key]["distinct"]
                        if test_unions is not None
                        else (2 * target - 1 if domain == "math" else target)
                    )
                seconds[stage] += pop * (
                    counts.get("score", 0) * score
                    + counts.get("vf", 0) * vf
                    + counts.get("refinement", 0) * generate * 1024 / cap
                )
            counts = v["cal2_vf_per_prompt"]
            seconds["c"] += target * (
                counts.get("score", 0) * score + counts.get("vf", 0) * vf
            )
            seconds["b"] += (
                sum(x["projected"] for x in v["descriptive32"].values()) * score
            )
        if ledgers and any(k.startswith(model + "/") for k in ledgers):
            seconds["d"] += 256 * 0.35
    return {
        s: round(h * hourly / 3600, 4) if math.isfinite(h) else None
        for s, h in seconds.items()
        if ledgers is not None or s == "a"
    }


def known_test_price(work):
    """Reprice C/D from persisted B selection IDs, before another allocation."""
    from study import selected_union

    ledger = load(work / "cost_ledger.json")
    protocols = load(work / "bounded_preflight.json")["protocols"]
    pops = load(work / "s2b_summary.json")["populations"]
    unions = {}
    active = {
        k: v
        for k, v in ledger.get("family_replays", ledger["replay"]).items()
        if k + "/standalone" in pops
    }
    for family in active:

        def ids(pop):
            entry = pops.get(family + "/" + pop)
            if entry is None:
                return []
            return [
                {"id": i}
                for i in load((work / entry["path"]).parent / "frame.json")[
                    "selected_ids"
                ]
            ]

        unions[family] = selected_union(ids("standalone"), ids("combined"))
    costs = price(
        ledger["usage"],
        protocols,
        active,
        load(work / "identity.json")["target"],
        test_unions=unions,
    )
    return dict(test_unions=unions, projected_usd=costs)


def planning_cases(profile):
    """Capacity scenarios only. Paid gates always use measured per-backbone cache-miss rates."""
    rows = []
    for case, ledgers in profile["replays"].items():
        for cap in (512, 1024):
            for speed in (16.6, 50, 100, 150):
                usage = {}
                protocols = {}
                for model in MODELS:
                    count = profile["cal1_projected_score_misses"][model]
                    usage[model] = {
                        "kk:512": (1, 512 / 1800),
                        "kk:1024": (1, 1024 / 1800),
                        "math:512": (1, 512 / 1800),
                        "math:1024": (1, 1024 / 1800),
                        "score": (count, count / speed),
                        "vf": (512, 512 * 24 / 1800),
                    }
                    protocols[model] = {
                        d: dict(
                            max_tokens=cap,
                            ids=list(range(40)),
                            verifier_usage={
                                "score": (1, 1 / speed),
                                "vf": (1, 24 / 1800),
                            },
                        )
                        for d in ("kk", "math")
                    }
                scenario = {
                    k: dict(
                        v,
                        measured_usage={},
                        raw_cal2=(640 if k.endswith("/kk") else 1400),
                        eligible_fraction=v.get("eligible_fraction", 1),
                    )
                    for k, v in ledgers.items()
                }
                usd = price(
                    usage, protocols, scenario, 200, rate=2.19 + 280 * 0.1 / 720
                )
                rows.append(
                    dict(
                        operating_pair=case,
                        math_cap=cap,
                        generation_tokens_per_sec=1800,
                        complete_verdict_pairs_per_sec=speed,
                        usd=usd,
                        within_caps=all(usd[k] <= v for k, v in CAPS.items()),
                    )
                )
    return rows


if __name__ == "__main__":
    import argparse
    from common import dump
    from study import Study

    ap = argparse.ArgumentParser()
    ap.add_argument("fixture", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    work = args.fixture / "runs"
    if not load(work / "identity.json")["fixture"]:
        raise ValueError("offline planning example requires a fixture")
    study = Study(args.fixture / "inputs", work, fixture=True, target=200)
    base = load(work / "cost_ledger.json")["replay"]
    stress = {}
    count = {}
    for model in MODELS:
        total = 512  # bounded score timing workloads, prior to full Cal-1
        for d, raw in (("kk", 120), ("math", 160)):
            plan = load(study.family(model, d) / "cal1_plan.json")
            total += (
                raw
                * plan["unique_misses"]["score"]
                / sum(plan["frame"]["raw_strata"].values())
            )
            choice = dict(
                corr="8-7-6-LOO-WR",
                coll="16-14-6-LOO-WR",
                si="16-14-6-SI-WR",
                second="16-8-6-LOO-WR",
                safe=0.5,
                fail=0.125,
            )
            if not any(
                choice["coll"] in p["arms"] for p in plan["arm_screen"]["feasible"]
            ):
                choice = plan["choice"]
            from stage_a import chosen_states

            banks = load(study.family(model, d) / "cal1_banks.json")
            _, frame = study.frame(study.rows(d, "cal1"), banks, chosen_states(choice))
            stress[model + "/" + d] = plan_misses(
                study,
                model,
                d,
                dict(plan, choice=choice, frame=frame, pairs=frame["selected_ids"]),
            )
        count[model] = math.ceil(total)
    profile = dict(
        fixture=True,
        cal1_projected_score_misses=count,
        replays={"fixture_choice": base, "larger_primary": stress},
    )
    dump(args.destination, dict(profile=profile, scenarios=planning_cases(profile)))
