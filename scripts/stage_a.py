"""Cal-1 operating-point selection and spending decision, followed by disjoint Cal-2 certification."""

import statistics
from dataclasses import replace
from common import CAPS, MODELS, dump, load, rng
from study import DOMAINS
from observations import calibration_rows, initial, observe, generate_banks
from pools import State, distinct, common_ids
from scoring import freeze, weights, judge_text, sigmoid
from certify import next_share, endpoint_max, spending_gate, certify_family

PAIRS = (
    (State(4, 3, 3), State(8, 6, 3)),
    (State(4, 3, 6), State(8, 6, 6)),
    (State(8, 7, 6), State(16, 14, 6)),
)
STATES = {
    s.name: s
    for pair in PAIRS
    for s0 in pair
    for s in (s0, replace(s0, regime="SI-WR"), replace(s0, m=s0.M // 2))
}


def chosen_states(choice):
    return list(
        dict.fromkeys(STATES[choice[k]] for k in ("corr", "coll", "si", "second"))
    )


def quota_yield(raw_counts, eligible, cal2_raw, n_target):
    n = sum(eligible.values())
    projected = sum(cal2_raw.values()) * n / sum(raw_counts.values())
    return dict(
        raw=raw_counts,
        eligible=eligible,
        cal2_raw=cal2_raw,
        n_source=n,
        min_source=20,
        projected_total=projected,
        target=n_target,
        passed=n >= 20 and projected >= n_target,
    )


def calibrate_length(study, model, cache, domain="math"):
    from collections import Counter

    folder = study.family(model, domain)
    path = folder / (domain + "_protocol.json")
    if path.exists():
        return load(path)
    items = [
        x
        for x in study.rows(domain, "cal1")
        if domain == "kk" or x["stratum"] in ("4", "5")
    ][:40]
    if not items:
        raise ValueError("empty bounded preflight")
    detail = {}
    for cap in (512, 1024):
        banks = generate_banks(items, cache, 32, max_tokens=cap)
        detail[cap] = {}
        for level in sorted({x["stratum"] for x in items}):
            ids = [x["id"] for x in items if x["stratum"] == level]
            group = {i: banks[i] for i in ids}
            rows = [r for bank in group.values() for r in bank]
            detail[cap][level] = dict(
                ids=ids,
                draws=len(rows),
                output_tokens=sum(r["tokens"] for r in rows),
                finish=dict(Counter(r["finish"] for r in rows)),
                clipped=sum(r["finish"] == "length" for r in rows) / len(rows),
                complete_answer=sum(r["cluster"] is not None for r in rows) / len(rows),
                stopped_complete=sum(
                    r["finish"] == "stop" and r["cluster"] is not None for r in rows
                )
                / len(rows),
                joint_eligibility={
                    a.name + " / " + b.name: common_ids(group, [a, b]) for a, b in PAIRS
                },
            )
    cap = 1024 if any(v["clipped"] > 0.15 for v in detail[512].values()) else 512
    result = dict(max_tokens=cap, ids=[x["id"] for x in items], by_length_level=detail)
    dump(path, result)
    return result


def bounded_pilot(study, model, cache):
    protocols = {}
    for domain in DOMAINS:
        protocol = calibrate_length(study, model, cache, domain)
        items = [
            x for x in study.rows(domain, "cal1") if x["id"] in set(protocol["ids"])
        ][:8]
        banks = generate_banks(items, cache, 32, max_tokens=protocol["max_tokens"])
        texts = [
            judge_text(x, c, banks[x["id"]][:6]) for x in items for c in banks[x["id"]]
        ]
        cache.fetch("score", texts, meter="score:" + domain)
        cache.fetch(
            "vf",
            [t + "\nGive the verdict first." for t in texts],
            [0] * len(texts),
            meter="vf:" + domain,
        )
        after = measured_usage(cache)
        protocol["verifier_usage"] = {
            k: after[k + ":" + domain] for k in ("score", "vf")
        }
        protocols[domain] = protocol
    return protocols


def measured_usage(cache):
    return {
        k: (n, t)
        for k, n, t in cache.db.execute(
            "SELECT kind,SUM(requests),SUM(seconds) FROM usage GROUP BY kind"
        )
    }


def screen_pairs(study, domain):
    from certify import attainable_drift_bounds

    quotas = {"natural": study.target}
    screened = {"feasible": [], "excluded": []}
    for a, b in PAIRS:
        extrema = attainable_drift_bounds(a.q, quotas, 6)
        screened["feasible" if extrema["feasible"] else "excluded"].append(
            dict(arms=[a.name, b.name], **extrema)
        )
    return screened


def cal1(study, model, domain, cache, fixed_choice=None):
    out = study.family(model, domain)
    screen = screen_pairs(study, domain)
    feasible = [tuple(STATES[n] for n in pair["arms"]) for pair in screen["feasible"]]
    if not feasible:
        return dict(ready=False, reason="no attainable P1 arm", arm_screen=screen)
    items, banks = study.banks(domain, "cal1", model, cache)
    examples = calibration_rows(items, banks, cache)
    dump(out / "cal1_judgments.json", examples)
    if not examples:
        return dict(
            ready=False,
            reason="no eligible calibration target pairs",
            arm_screen=screen,
        )
    cal = freeze(examples)
    dump(out / "weight_rule.json", cal)
    tables = {}
    frames = {}
    for s in dict.fromkeys(
        st
        for pair in feasible
        for x in pair
        for st in (x, replace(x, regime="SI-WR"), replace(x, m=x.M // 2))
    ):
        wanted, frames[s.name] = study.frame(items, banks, [s])
        tables[s.name] = observe(
            wanted, initial(wanted, banks, s), s, cache, ("step", 0, 0)
        )
    dump(out / "cal1_vectors.json", tables)
    dump(out / "cal1_frames.json", frames)
    by = {k: {v["id"]: v for v in table} for k, table in tables.items()}
    candidates = []
    y = lambda v, a=0: next_share(v["wrong"], weights(v, cal, alpha=a))
    for pair in feasible:
        for corr, coll in (pair, pair[::-1]):
            if fixed_choice and (corr.name, coll.name) != (
                fixed_choice["corr"],
                fixed_choice["coll"],
            ):
                continue
            si = replace(coll, regime="SI-WR")
            second = replace(coll, m=coll.M // 2)
            wanted, frame = study.frame(items, banks, [corr, coll, si, second])
            ids = frame["selected_ids"]
            if not ids:
                continue
            pairs = [[y(by[corr.name][i]), y(by[coll.name][i])] for i in ids]
            mean = statistics.mean
            margin = min(
                corr.q - mean(p[0] for p in pairs), mean(p[1] for p in pairs) - coll.q
            )
            fail = max(
                (
                    a
                    for a in (0.0, 0.125, 0.25)
                    if mean(y(by[coll.name][i], a) for i in ids) > coll.q
                ),
                default=0.0,
            )
            if fixed_choice:
                fail = fixed_choice["fail"]
            safe = None
            for a in [fixed_choice["safe"]] if fixed_choice else (0.25, 0.5, 0.75, 1.0):

                def envelope(state):
                    data = [by[state.name][i] for i in ids]
                    return mean(
                        endpoint_max(
                            v["wrong"], weights(v, cal), weights(v, cal, alpha=1), a
                        )
                        for v in data
                    )

                if a > fail and max(envelope(coll), envelope(second)) < 0:
                    safe = a
                    break
            choice = dict(
                corr=corr.name,
                coll=coll.name,
                si=si.name,
                second=second.name,
                fail=fail,
                safe=safe if safe is not None else 1.0,
            )
            if fixed_choice:
                choice = dict(fixed_choice)
            recruit = quota_yield(
                frame["raw_strata"],
                frame["eligible_strata"],
                study.manifest["folds"][domain + "_cal2.jsonl"]["strata"],
                study.target,
            )
            candidates.append(
                (
                    recruit["passed"],
                    safe is not None,
                    margin,
                    len(ids),
                    choice,
                    frame,
                    pairs,
                    recruit,
                )
            )
    if not candidates:
        return dict(
            ready=False,
            reason="no joint Cal-1 comparison",
            frames=frames,
            arm_screen=screen,
        )
    _, safe, margin, count, choice, frame, pairs, recruit = max(
        candidates, key=lambda t: t[:4]
    )
    selected = [x for x in items if x["id"] in set(frame["selected_ids"])]
    dump(
        out / "cal1_theorem2.json",
        theorem2(selected, banks, chosen_states(choice), cache, cal),
    )
    return dict(
        ready=True,
        arm_screen=screen,
        cal1_safe_candidate=safe,
        margin=margin,
        choice=choice,
        frame=frame,
        pairs=pairs,
        strata=[x["stratum"] for x in items if x["id"] in set(frame["selected_ids"])],
        recruitment=recruit,
        population_weights={"natural": 1.0},
        q_correcting=STATES[choice["corr"]].q,
        q_collapsing=STATES[choice["coll"]].q,
        columns=["y_correcting", "y_collapsing"],
    )


def theorem2(items, banks, states, cache, cal):
    from certify import stratification
    from collections import defaultdict

    diagnostics = {}
    for state in states:
        fixed = initial(items, banks, state)
        draws = [
            observe(items, fixed, state, cache, tag)
            for tag in (("step", 0, 0), ("diagnostic", 1))
        ]
        groups = defaultdict(dict)
        for x, v, w in zip(items, *draws, strict=True):
            levels = x.get("level", x["stratum"])
            groups[levels][x["id"]] = [dict(r, weights=weights(r, cal)) for r in (v, w)]
        diagnostics[state.name] = {
            k: stratification(group) for k, group in groups.items()
        }
    return diagnostics


def bernstein_panel_audit(items, banks, cache, R, cal):
    """Complete the mean-field intervention lattice on the identical Cal-2 prompt frame."""
    jobs = []
    for item in items:
        options = [c for c in distinct(banks[item["id"]]) if c["cluster"] is not None]
        for wrong in (False, True):
            draw = rng("mean-field-target", item["id"], wrong, R)
            focal = draw.choice([c for c in options if (not c["correct"]) == wrong])
            for k in range(R + 1):
                draw = rng("mean-field-panel", item["id"], wrong, R, k)
                panel = []
                for bad, count in ((True, k), (False, R - k)):
                    # Independent population draws from each empirical answer class; self-copy is possible.
                    panel += draw.choices(
                        [c for c in options if (not c["correct"]) == bad], k=count
                    )
                draw.shuffle(panel)
                jobs.append((item, wrong, k, focal, panel))
    scores = cache.fetch("score", [judge_text(x, t, p) for x, _, _, t, p in jobs])
    return [
        dict(
            id=x["id"],
            wrong=wrong,
            k=k,
            target=t["id"],
            peers=[c["id"] for c in p],
            score=s["score"],
            weight=sigmoid(cal["peer"]["beta"] * (s["score"] - cal["peer"]["tau"])),
        )
        for (x, wrong, k, t, p), s in zip(jobs, scores, strict=True)
    ]


def run(study):
    final = study.work / "s2a_summary.json"
    if final.exists():
        return load(final)
    saved = study.work / "cal1_spending_gate.json"
    if saved.exists():
        gate = load(saved)
        if gate.get("phase") == "bounded_cost_stop":
            dump(study.work / "frozen_predictions.json", gate)
            dump(final, gate)
            return gate
        plans = {
            key: load(study.family(*key.split("/")) / "cal1_plan.json")
            for key in gate["families"]
        }
        return complete_cal2(study, gate["families"], plans, gate["projected_usd"])
    from costing import price, plan_misses

    plans = {}
    usage = {}
    protocols = {}
    ledgers = {}
    for m in MODELS:
        with study.session(m) as cache:
            protocols[m] = bounded_pilot(study, m, cache)
            usage[m] = measured_usage(cache)
    early = price(usage, protocols)
    dump(
        study.work / "bounded_preflight.json",
        dict(usage=usage, projected=early, protocols=protocols),
    )
    if early["a"] is None or early["a"] > CAPS["a"]:
        summary = dict(
            stage="a",
            fixture=study.fixture,
            passed=False,
            cal1_passed=False,
            cal2_opened=False,
            phase="bounded_cost_stop",
            arm_screens={d: screen_pairs(study, d) for d in DOMAINS},
            projected_usd=early,
        )
        for name in ("cal1_spending_gate", "frozen_predictions", "s2a_summary"):
            dump(study.work / (name + ".json"), summary)
        return summary
    for m in MODELS:
        with study.session(m) as cache:
            for d in DOMAINS:
                import os, time

                before = measured_usage(cache)
                started = time.monotonic()
                plan = cal1(study, m, d, cache)
                plan["unique_misses"] = {
                    k: n - before.get(k, (0, 0))[0]
                    for k, (n, t) in measured_usage(cache).items()
                }
                sec = time.monotonic() - started
                hourly = float(os.environ.get("STAGE2_RATE", 2.19 + 280 * 0.1 / 720))
                observed = sec * hourly / 3600
                plan["runtime_seconds"] = sec
                plan["eligible_per_estimated_dollar"] = (
                    len(plan.get("pairs", [])) / observed
                    if observed and not study.fixture
                    else None
                )
                after = measured_usage(cache)
                plan["measured_usage"] = {
                    k: [n - before.get(k, (0, 0))[0], t - before.get(k, (0, 0))[1]]
                    for k, (n, t) in after.items()
                }
                plans[m + "/" + d] = plan
                dump(study.family(m, d) / "cal1_plan.json", plan)
                ledgers[m + "/" + d] = (
                    plan_misses(study, m, d, plan) if plan["ready"] else None
                )
            usage[m] = {
                k: (n, t)
                for k, n, t in cache.db.execute(
                    "SELECT kind,SUM(requests),SUM(seconds) FROM usage GROUP BY kind"
                )
            }
    import itertools

    gates = {}
    for key, p in plans.items():
        individual = (
            price(usage, protocols, {key: ledgers[key]}, study.target)
            if p["ready"]
            else None
        )
        if p["ready"]:
            g = spending_gate(
                p["pairs"],
                p["q_correcting"],
                p["q_collapsing"],
                individual,
                p["columns"],
                study.trials,
                strata=p["strata"],
                population_weights=p["population_weights"],
                recruitment=p["recruitment"],
            )
            g["cal1_safe_candidate"] = p["cal1_safe_candidate"]
        else:
            g = dict(
                passed=False,
                reason=p["reason"],
                n_source_prompts=0,
                joint_pass_prob=None,
            )
        g["arm_screen"] = p["arm_screen"]
        gates[key] = g
    candidates = [key for key, g in gates.items() if g["passed"]]
    # Maximize admitted families under shared stage caps, with registration order breaking ties.
    for count in range(len(candidates), -1, -1):
        for subset in itertools.combinations(candidates, count):
            costs = price(
                usage, protocols, {k: ledgers[k] for k in subset}, study.target
            )
            if not count or all(costs[s] <= CAPS[s] for s in CAPS):
                break
        else:
            continue
        break
    for key in candidates:
        if key not in subset:
            gates[key].update(passed=False, reason="combined stage budget")
    dump(
        study.work / "cost_ledger.json",
        dict(
            replay={k: ledgers[k] for k in subset},
            family_replays=ledgers,
            usage=usage,
            usd=costs,
            admitted=list(subset),
        ),
    )
    dump(
        study.work / "cal1_spending_gate.json",
        dict(
            fixture=study.fixture,
            passed=bool(subset),
            families=gates,
            admitted=list(subset),
            measured_usage=usage,
            projected_usd=costs,
        ),
    )
    return complete_cal2(study, gates, plans, costs)


def complete_cal2(study, gates, plans, costs):
    approved = any(g["passed"] for g in gates.values())
    frozen = dict(
        fixture=study.fixture,
        passed=False,
        families={},
        phase="cal1_gate_failed",
        cal2_opened=False,
    )
    if approved:
        frozen.update(phase="cal2", cal2_opened=True)
        for m in MODELS:
            if not any(gates[m + "/" + d]["passed"] for d in DOMAINS):
                continue
            with study.session(m) as cache:
                for d in DOMAINS:
                    key = m + "/" + d
                    folder = study.family(m, d)
                    if not gates[key]["passed"]:
                        continue
                    choice = plans[key]["choice"]
                    states = chosen_states(choice)
                    items, banks = study.banks(d, "cal2", m, cache, states)
                    wanted, frame = study.frame(items, banks, states, study.target)
                    frame["raw_pool_size"] = study.manifest["folds"][d + "_cal2.jsonl"][
                        "n"
                    ]
                    frame_file = folder / "cal2_frame.json"
                    if frame_file.exists() and load(frame_file) != frame:
                        raise ValueError("Cal-2 prefix differs from frozen frame")
                    dump(frame_file, frame)
                    result = dict(passed=False, choice=choice, frame=frame)
                    if len(wanted) == study.target:
                        vectors = {
                            s.name: observe(
                                wanted,
                                initial(wanted, banks, s),
                                s,
                                cache,
                                ("step", 0, 0),
                            )
                            for s in states
                        }
                        dump(folder / "cal2_vectors.json", vectors)
                        cal = load(folder / "weight_rule.json")
                        dump(
                            folder / "cal2_theorem2.json",
                            theorem2(wanted, banks, states, cache, cal),
                        )
                        result.update(
                            certify_family(
                                vectors,
                                cal,
                                choice,
                                n=study.target,
                                population_weights=frame["population_weights"],
                                strata={x["id"]: x["stratum"] for x in wanted},
                            )
                        )
                        from math import comb

                        for R in sorted({s.R for s in states}):
                            panels = bernstein_panel_audit(wanted, banks, cache, R, cal)
                            dump(folder / f"cal2_bernstein_R{R}.json", panels)
                            cells = {
                                (y, k): statistics.mean(
                                    row["weight"]
                                    for row in panels
                                    if row["wrong"] == y and row["k"] == k
                                )
                                for y in (False, True)
                                for k in range(R + 1)
                            }
                            for s in [state for state in states if state.R == R]:
                                q = s.q
                                c, w = [
                                    sum(
                                        comb(R, k)
                                        * q**k
                                        * (1 - q) ** (R - k)
                                        * cells[y, k]
                                        for k in range(R + 1)
                                    )
                                    for y in (False, True)
                                ]
                                mf = q * w / (q * w + (1 - q) * c) - q
                                row = result["comparison"][s.name]
                                row["same_frame_interventional_mf"] = mf
                                row["interventional_prescription"] = (
                                    "agree"
                                    if (mf > 0) - (mf < 0)
                                    == (row["finite"] > 0) - (row["finite"] < 0)
                                    else "disagree"
                                )
                    else:
                        result["reason"] = (
                            "raw pool exhausted before 200 jointly eligible prompts"
                        )
                    frozen["families"][key] = result
        frozen["passed"] = any(v["passed"] for v in frozen["families"].values())
    dump(study.work / "frozen_predictions.json", frozen)
    summary = dict(
        stage="a",
        fixture=study.fixture,
        passed=frozen["passed"],
        cal1_passed=approved,
        cal2_opened=frozen["cal2_opened"],
        projected_usd=costs,
        n_target=study.target,
        families=list(plans),
    )
    dump(study.work / "s2a_summary.json", summary)
    return summary
