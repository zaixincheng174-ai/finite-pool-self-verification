"""Frozen Test evaluation with shared prompt populations and reusable Step-1 score vectors."""

from statistics import mean
from dataclasses import replace
from common import MODELS, dump, load, rng, seed, require_predecessors, heldout_families
from study import DOMAINS, source_level_sample
from pools import common_ids, sweep, plurality, concentration, eligible, natural_pool
from scoring import weights, judge_text, sigmoid
from pools import analyze_bank, distinct, panel_indices
from certify import next_share, stratification, stratified_ci
from observations import initial, observe, trajectory
from stage_a import chosen_states, STATES, theorem2


def baseline(items, pools):
    return {
        x["id"]: dict(
            answer=plurality(pools[x["id"]]),
            correct=plurality(pools[x["id"]]) == x["gold"],
        )
        for x in items
    }


def endpoints(history):
    first, last = history[0], history[-1]
    return dict(
        ids=[r["id"] for r in first],
        one_step=mean(r["expected_q"] - r["q"] for r in first),
        four_round_drift=mean(
            t["next_q"] - s["q"] for s, t in zip(first, last, strict=True)
        ),
        all_wrong=mean(r["next_q"] == 1 for r in last),
        final_q={r["id"]: r["next_q"] for r in last},
        empty_mixed=sum(r["empty"] == "mixed" for batch in history for r in batch),
        empty_homogeneous=sum(
            r["empty"] == "homogeneous" for batch in history for r in batch
        ),
    )


def run_track(items, start, s, cache, cal, folder, label, rule="soft", alpha=0, rep=0):
    hist = trajectory(items, start, s, cache, cal, rule, alpha, repeat=rep)
    dump(folder / (label + ".json"), hist)
    return endpoints(hist)


def concentration_frame(items, banks, states, R, k, target):
    valid = set(common_ids(banks, states))
    frame = []
    for x in items:
        if x["id"] not in valid:
            continue
        try:
            for label in (True, False):
                concentration(
                    banks[x["id"]],
                    R,
                    k,
                    rng("concentration", x["id"], R, k, label),
                    label,
                )
        except ValueError:
            continue
        frame.append(x)
    if frame and "source" in frame[0]:
        selected, _ = source_level_sample(frame, target)
    else:
        selected = frame[:target]
    return frame, selected


def concentration_block(items, banks, cache, cal, R, k, target_weights=None):
    qs = []
    ids = []
    for x in items:
        matched = [
            concentration(
                banks[x["id"]], R, k, rng("concentration", x["id"], R, k, y), y
            )
            for y in (True, False)
        ]
        ids.append(x["id"])
        for target, panels in matched:
            for group, panel in zip(("concentrated", "dispersed"), panels):
                qs.append((x, target, group, panel))
    scores = cache.fetch("score", [judge_text(x, t, p) for x, t, _, p in qs])
    data = [
        dict(
            id=x["id"],
            target=t["id"],
            correct=t["correct"],
            group=g,
            refs=[c["id"] for c in p],
            peer_answers=[c["cluster"] for c in p],
            k=k,
            R=R,
            score=v["score"],
            acceptance=sigmoid(cal["peer"]["beta"] * (v["score"] - cal["peer"]["tau"])),
        )
        for (x, t, g, p), v in zip(qs, scores, strict=True)
    ]
    class_effect = {}
    for correct in (False, True):
        part = [r for r in data if r["correct"] == correct]
        if part:
            pairs = list(zip(part[::2], part[1::2]))
            ci = decision_ci(
                [(0.5 + 0.5 * (a["acceptance"] - b["acceptance"])) for a, b in pairs],
                0.5,
                items,
                target_weights=target_weights,
            )
            class_effect[str(correct)] = dict(
                n=len(pairs), difference=2 * ci["drift"], ci=[2 * x for x in ci["ci"]]
            )
    return dict(
        raw=len(items),
        jointly_eligible=ids,
        observations=data,
        paired_acceptance_by_target=class_effect,
        paired_score_difference=mean(
            a["score"] - b["score"] for a, b in zip(data[::2], data[1::2])
        )
        if data
        else None,
    )


def decision_ci(ys, q, items, K=6, target_weights=None):
    if "source" in items[0]:
        if target_weights is None:
            raise ValueError("combined Test requires frozen eligible-source weights")
        return stratified_ci(ys, q, [x["source"] for x in items], K, target_weights)
    return stratified_ci(ys, q, ["natural"] * len(ys), K, {"natural": 1.0})


def paired_contrast(left, right, selected, target_weights=None, K=6):
    ids = [x["id"] for x in selected]
    if list(left) != ids or list(right) != ids or len(set(ids)) != len(ids):
        raise ValueError("contrast requires identical ordered prompt IDs")
    scaled = [(1 + (left[i] - right[i])) / 2 for i in ids]
    ci = decision_ci(scaled, 0.5, selected, K=K, target_weights=target_weights)
    return dict(
        n=ci["n"],
        alpha=ci["alpha"],
        drift=2 * ci["drift"],
        ci=[2 * x for x in ci["ci"]],
        population_weights=ci["population_weights"],
    )


def forecast_errors(bound, prediction):
    """Predictive discrepancies use the same estimand as the confirmation interval."""
    observed = bound["drift"]
    result = {}
    for method, field in (
        ("finite", "finite"),
        ("mean_field", "mean_field"),
        ("interventional_mf", "same_frame_interventional_mf"),
    ):
        value = prediction[field]
        result[method + "_prediction"] = value
        result[method + "_error"] = abs(value - observed) if value is not None else None
    return result


def block_b(
    items,
    banks,
    selected,
    cache,
    cal,
    cert,
    folder,
    target,
    include32=True,
    target_weights=None,
):
    result = {"sweep": {}, "tracks": {}, "joint_target": len(selected) == target}
    grid = sweep()
    collapsing = STATES[cert["choice"]["coll"]]
    if "tier" in cert:
        prevalences = {collapsing.q}
        if collapsing.q == 0.875:
            prevalences.add(0.75)
        grid = [
            s
            for s in grid
            if s.R == collapsing.R and s.q in prevalences and s.regime == "LOO-WR"
        ]
    for R, q in sorted({(s.R, s.q) for s in grid}):
        group = [s for s in grid if (s.R, s.q) == (R, q)]
        subset = [
            x
            for x in items
            if all(eligible(banks[x["id"]], s) for s in group if s.M <= 16)
        ]
        # A common eligible population for every cell at this fixed prevalence and panel size.
        batch, batch_weights = (
            source_level_sample(subset, target)
            if subset and "source" in subset[0]
            else (subset[:target], None)
        )
        states_out = {}
        own_frames = {}
        for s in group:
            if s.M == 32 and not include32:
                continue
            own = [x for x in items if eligible(banks[x["id"]], s)]
            sampled, own_weights = (
                source_level_sample(own, target)
                if own and "source" in own[0]
                else (own[:target], None)
            )
            own_frames[s.name] = {
                "eligible_ids": [x["id"] for x in own],
                "selected_ids": [x["id"] for x in sampled],
            }
            if sampled and (s.M == 32 or sampled != batch):
                own_v = observe(
                    sampled, initial(sampled, banks, s), s, cache, ("step", 0, 0)
                )
                dump(folder / ("single_state_" + s.name + ".json"), own_v)
                own_frames[s.name]["descriptive_only"] = decision_ci(
                    [next_share(v["wrong"], weights(v, cal)) for v in own_v],
                    q,
                    sampled,
                    target_weights=own_weights,
                )
            if not batch or s.M == 32:
                continue
            vectors = observe(batch, initial(batch, banks, s), s, cache, ("step", 0, 0))
            dump(folder / ("sweep_" + s.name + ".json"), vectors)
            states_out[s.name] = {}
            for rule in ("soft", "hard", "uncal_zero"):
                ws = [weights(v, cal, rule) for v in vectors]
                states_out[s.name][rule] = dict(
                    **decision_ci(
                        [next_share(v["wrong"], w) for v, w in zip(vectors, ws)],
                        q,
                        batch,
                        target_weights=batch_weights,
                    ),
                    empty_mixed=sum(
                        not any(w) and 0 < v["q"] < 1 for w, v in zip(ws, vectors)
                    ),
                    empty_homogeneous=sum(
                        not any(w) and v["q"] in (0, 1) for w, v in zip(ws, vectors)
                    ),
                )
        result["sweep"][f"{R}/{q}"] = dict(
            eligible=[x["id"] for x in subset],
            ids=[x["id"] for x in batch],
            states=states_out,
            individual_frames=own_frames,
        )
    result["concentration"] = {}
    for R, k in ((3, 3), (6, 3), (6, 6)):
        full, joint = concentration_frame(
            items, banks, chosen_states(cert["choice"]), R, k, target
        )
        joint_weights = (
            {
                key: sum(x["stratum"] == key for x in full) / len(full)
                for key in {x["stratum"] for x in full}
            }
            if full and "source" in full[0]
            else None
        )
        cell = concentration_block(
            joint, banks, cache, cal, R, k, target_weights=joint_weights
        )
        cell["ordered_intersection"] = [x["id"] for x in full]
        cell["selected_ids"] = [x["id"] for x in joint]
        cell["p1_on_same_ids"] = {}
        for role in ("corr", "coll"):
            st = STATES[cert["choice"][role]]
            vs = observe(joint, initial(joint, banks, st), st, cache, ("step", 0, 0))
            cell["p1_on_same_ids"][role] = {
                "ids": [v["id"] for v in vs],
                "bound": decision_ci(
                    [next_share(v["wrong"], weights(v, cal)) for v in vs],
                    st.q,
                    joint,
                    target_weights=joint_weights,
                )
                if vs
                else None,
            }
        result["concentration"][f"{R}/{k}"] = cell
    if not selected:
        return result
    confirm = {}
    outcomes = {}
    copies = []
    for role in ("corr", "coll", "si"):
        state = STATES[cert["choice"][role]]
        start = initial(selected, banks, state)
        rep0 = observe(selected, start, state, cache, ("step", 0, 0))
        rep1 = observe(selected, start, state, cache, ("diagnostic", 1))
        dump(folder / ("replicates_" + role + ".json"), [rep0, rep1])
        replicates = {}
        for v, v1 in zip(rep0, rep1):
            pair = [dict(r, weights=weights(r, cal)) for r in (v, v1)]
            replicates[v["id"]] = pair
            for r in pair:
                for i, panel in enumerate(r["panels"]):
                    copies.append(
                        dict(
                            state=state.name,
                            id=r["id"],
                            wrong=r["wrong"][i],
                            self_copy=any(
                                r["slots"][j] == r["slots"][i] for j in panel
                            ),
                            weight=r["weights"][i],
                        )
                    )
        ys = [next_share(v["wrong"], weights(v, cal)) for v in rep0]
        outcomes[role] = {v["id"]: y for v, y in zip(rep0, ys, strict=True)}
        ref = cert["comparison"][state.name]
        bound = decision_ci(ys, state.q, selected, K=6, target_weights=target_weights)
        confirm[role] = dict(
            **bound,
            stratification=stratification(replicates),
            **forecast_errors(bound, ref),
        )
        for rule in ("soft", "neutral"):
            result["tracks"][role + "_" + rule] = run_track(
                selected, start, state, cache, cal, folder, role + "_" + rule, rule
            )
        if role == "coll" and "safe_cal2" in cert:
            result["tracks"]["coll_anchored"] = run_track(
                selected,
                start,
                state,
                cache,
                cal,
                folder,
                "coll_anchored",
                alpha=cert["safe_cal2"],
            )
        result["tracks"][role + "_plurality"] = baseline(selected, start)
        history = load(folder / (role + "_soft.json"))
        sample = sorted(selected, key=lambda x: seed("diagnostic-subsample", x["id"]))[
            :32
        ]
        lookup = {x["id"]: {c["id"]: c for c in banks[x["id"]]} for x in sample}
        later = {}
        for t, batch_rows in enumerate(history[1:], 1):
            actual = {v["id"]: v for v in batch_rows}
            fixed = {
                x["id"]: [lookup[x["id"]][i] for i in actual[x["id"]]["slots"]]
                for x in sample
            }
            repeated = observe(sample, fixed, state, cache, ("diagnostic", 1, t))
            dump(folder / (role + f"_repeat_round{t + 1}.json"), repeated)
            pairs = {}
            for v in repeated:
                primary = actual[v["id"]]
                pairs[v["id"]] = [
                    dict(r, weights=weights(r, cal)) for r in (primary, v)
                ]
                for i, idx in enumerate(v["panels"]):
                    copies.append(
                        dict(
                            round=t + 1,
                            state=state.name,
                            id=v["id"],
                            wrong=v["wrong"][i],
                            self_copy=any(v["slots"][i] == v["slots"][j] for j in idx),
                            weight=pairs[v["id"]][1]["weights"][i],
                        )
                    )
            later[t + 1] = stratification(pairs)
        confirm[role]["evolved_stratification"] = later
    dump(folder / "self_copy.json", copies)
    forecast = {}
    for method, field in (
        ("finite", "finite_prediction"),
        ("same_vector_mf", "mean_field_prediction"),
        ("same_frame_mf", "interventional_mf_prediction"),
    ):
        cells = [c for c in confirm.values() if c[field] is not None]
        forecast[method] = dict(
            n=len(cells),
            rmse=(mean((c[field] - c["drift"]) ** 2 for c in cells) ** 0.5)
            if cells
            else None,
            sign_match=mean(
                (c[field] > 0) - (c[field] < 0) == (c["drift"] > 0) - (c["drift"] < 0)
                for c in cells
            )
            if cells
            else None,
        )
    result["forecast_accuracy"] = forecast
    result["confirmation"] = confirm
    result["paired"] = {
        "P1_coll_minus_corr": paired_contrast(
            outcomes["coll"], outcomes["corr"], selected, target_weights
        ),
        "P2_si_minus_loo": paired_contrast(
            outcomes["si"], outcomes["coll"], selected, target_weights
        ),
    }
    if "tier" in cert:
        result["tier"] = cert["tier"]
        factorial = {}
        for regime in ("LOO-WR", "SI-WR", "LOO-WOR", "SI-WOR"):
            if regime.endswith("WOR") and collapsing.R > collapsing.M - int(
                regime.startswith("LOO")
            ):
                factorial[regime] = {
                    "n": 0,
                    "reason": "R exceeds the number of distinct peer slots",
                }
            elif regime.endswith("-WR"):
                role = "si" if regime == "SI-WR" else "coll"
                factorial[regime] = {k: confirm[role][k] for k in ("n", "drift", "ci")}
            else:
                state = replace(collapsing, regime=regime)
                v = observe(
                    selected,
                    initial(selected, banks, state),
                    state,
                    cache,
                    ("step", 0, 0),
                )
                dump(folder / ("factorial_" + regime + ".json"), v)
                factorial[regime] = decision_ci(
                    [next_share(x["wrong"], weights(x, cal)) for x in v],
                    state.q,
                    selected,
                    target_weights=target_weights,
                )
        result["factorial"] = factorial
    marginal_p1 = confirm["corr"]["ci"][1] < 0 < confirm["coll"]["ci"][0]
    marginal_p2 = confirm["si"]["ci"][1] < 0 < confirm["coll"]["ci"][0]
    result["test_marginal_signs"] = {"P1": marginal_p1, "P2": marginal_p2}
    result["P1"] = (
        result["joint_target"]
        and ("tier" in cert or cert["P1"])
        and confirm["corr"]["ci"][1] < 0 < confirm["coll"]["ci"][0]
    )
    result["P2"] = (
        result["joint_target"]
        and ("tier" in cert or cert["P2"])
        and confirm["si"]["ci"][1] < 0 < confirm["coll"]["ci"][0]
    )
    return result


def vf_cal(study, m, d, cache, cert):
    folder = study.family(m, d)
    tier = cert.get("tier", "primary_cal2")
    fold = "cal1" if tier == "cross_family_cal1" else "cal2"
    ids = cert["calibration_ids"] if fold == "cal1" else cert["frame"]["selected_ids"]
    lookup = {x["id"]: x for x in study.rows(d, fold)}
    items = [lookup[i] for i in ids]
    banks = load(folder / (fold + "_banks.json"))
    out = dict(tier=tier, fold=fold, selected_ids=ids)
    cal = cert.get("weight_rule") or load(folder / "weight_rule.json")
    outcomes = {}
    for role in ("corr", "coll"):
        state = STATES[cert["choice"][role]]
        rows = observe(
            items, initial(items, banks, state), state, cache, "vf_" + fold, "vf"
        )
        dump(folder / "stage_c" / "calibration" / (role + ".json"), rows)
        outcomes[role] = {
            v["id"]: next_share(v["wrong"], weights(v, cal, "vf")) for v in rows
        }
        out[role] = decision_ci(list(outcomes[role].values()), state.q, items, K=2)
        out[role]["coverage"] = mean(z is not None for v in rows for z in v["verdict"])
    out["paired"] = paired_contrast(outcomes["coll"], outcomes["corr"], items, K=2)
    out["passed"] = (
        out["corr"]["ci"][1] < 0 < out["coll"]["ci"][0]
        and min(out[k]["coverage"] for k in ("corr", "coll")) >= 0.9
    )
    return out


def frame_mean(values, items, masses):
    if "source" not in items[0]:
        return mean(values)
    return sum(
        mass
        * mean(v for v, x in zip(values, items, strict=True) if x["source"] == source)
        for source, mass in masses.items()
    )


def fresh_transfer(items, banks, cache, choice, folder, masses):
    states = {role: STATES[choice[role]] for role in ("corr", "coll")}
    if states["corr"].q != states["coll"].q:
        raise ValueError("paired peer contexts require the same initial prevalence")
    rows = []
    prompts = []
    seeds = []
    for x in items:
        bank = banks[x["id"]]
        gen = rng("fresh-paired-pool", x["id"])
        options = [c for c in distinct(bank) if c["cluster"] is not None]
        good = [c for c in options if c["correct"]]
        bad = [c for c in options if not c["correct"]]
        gen.shuffle(good)
        gen.shuffle(bad)
        focal_wrong = gen.random() < states["coll"].q
        focal = (bad if focal_wrong else good)[0]
        match = dict(
            id=x["id"],
            draft=focal["id"],
            draft_wrong=focal_wrong,
            natural_wrong=mean(not c["correct"] for c in bank),
            natural_plurality_correct=plurality(bank) == x["gold"],
            contexts={},
        )
        for role, state in states.items():
            slots = bad[: state.m] + good[: state.M - state.m]
            draw = rng("fresh-display", x["id"], state.name)
            draw.shuffle(slots)
            idx = panel_indices(state, slots.index(focal), draw)
            refs = [slots[j] for j in idx]
            prompts.append(
                x["question"]
                + "\nDraft:\n"
                + focal["text"]
                + "\nPeer attempts:\n"
                + "\n".join(c["text"] for c in refs)
                + "\n"
                + r"Give a fresh solution and end with \boxed{answer}."
            )
            seeds.append(seed("fresh-responses", x["id"]))
            match["contexts"][role] = dict(
                state=state.name,
                slots=[c["id"] for c in slots],
                refs=[c["id"] for c in refs],
            )
        rows.append(match)
    outputs = iter(cache.fetch("refinement", prompts, seeds, n=3))
    wrong = {role: {} for role in states}
    for x, row in zip(items, rows, strict=True):
        for role in states:
            generated = next(outputs)
            if len(generated) != 3:
                raise ValueError("three fresh generations per peer context required")
            responses = analyze_bank(x, generated)
            context = row["contexts"][role]
            context["responses"] = responses
            pred = plurality(responses)
            context.update(
                plurality=pred,
                plurality_correct=pred == x["gold"],
                wrong=mean(not v["correct"] for v in responses),
                parsed=mean(v["status"] == "graded" for v in responses),
                clipped=mean(v["finish"] == "length" for v in responses),
            )
            wrong[role][x["id"]] = context["wrong"]
    dump(folder / "open_pool_fresh_math.json", rows)
    avg = lambda vals: frame_mean(vals, items, masses)
    draft = avg([r["draft_wrong"] for r in rows])
    natural = avg([r["natural_wrong"] for r in rows])
    result = dict(
        n=len(items),
        draws_per_context=3,
        draft_wrong=draft,
        natural_wrong=natural,
        natural_plurality_accuracy=avg([r["natural_plurality_correct"] for r in rows]),
    )
    for role in states:
        vals = [r["contexts"][role] for r in rows]
        bound = decision_ci(
            list(wrong[role].values()), 0, items, K=2, target_weights=masses
        )
        result[role] = dict(
            wrong_share=bound,
            individual_accuracy=1 - bound["drift"],
            change_from_draft=bound["drift"] - draft,
            change_from_natural=bound["drift"] - natural,
            plurality_accuracy=avg([v["plurality_correct"] for v in vals]),
            parsed=avg([v["parsed"] for v in vals]),
            clipped=avg([v["clipped"] for v in vals]),
        )
    result["paired_wrong_share"] = paired_contrast(
        wrong["coll"], wrong["corr"], items, masses, K=2
    )
    return result


def block_c(
    items, banks, selected, cache, cal, cert, folder, vf, target, target_weights=None
):
    result = {
        "vf_calibration": vf,
        "tier": cert.get("tier", "primary_cal2"),
        "tracks": {},
    }
    outcomes = {}
    if not selected:
        return result
    for role in ("corr", "coll"):
        s = STATES[cert["choice"][role]]
        start = initial(selected, banks, s)
        for rule in ("vf", "soft", "hard", "neutral"):
            label = role + "_" + rule
            result["tracks"][label] = run_track(
                selected, start, s, cache, cal, folder, label, rule
            )
        raw = load(folder / (role + "_vf.json"))
        first = raw[0]
        outcomes[role] = {r["id"]: r["expected_q"] for r in first}
        result[role] = decision_ci(
            list(outcomes[role].values()),
            s.q,
            selected,
            K=2,
            target_weights=target_weights,
        )
        coverage = []
        for rr in raw:
            rates = [mean(z is not None for z in row["verdict"]) for row in rr]
            coverage.append(frame_mean(rates, selected, target_weights))
        result[role]["coverage_by_round"] = coverage
        result[role]["coverage"] = mean(coverage)
        result["tracks"][role + "_plurality"] = baseline(selected, start)
    result["paired"] = paired_contrast(
        outcomes["coll"], outcomes["corr"], selected, target_weights, K=2
    )
    result["vf_confirmed"] = (
        len(selected) == target
        and vf["passed"]
        and result["corr"]["ci"][1] < 0 < result["coll"]["ci"][0]
        and min(result[k]["coverage"] for k in ("corr", "coll")) >= 0.9
    )
    if selected[0]["domain"] == "math":
        result["open_pool_transfer"] = fresh_transfer(
            selected, banks, cache, cert["choice"], folder, target_weights
        )
    return result


def block_d(
    items, banks, selected, cache, cal, cert, folder, target, target_weights=None
):
    if not selected:
        return dict(n=0, confirmed=False)
    choice = cert["choice"]
    safe = cert.get("safe_cal2", choice["safe"])
    fail = choice["fail"]
    out = {}
    for label, state in (
        ("adverse", STATES[choice["coll"]]),
        ("favorable", STATES[choice["second"]]),
        ("natural", STATES[choice["coll"]]),
    ):
        if label == "natural":
            start = {}
            for x in selected:
                start[x["id"]] = natural_pool(
                    banks[x["id"]], state.M, rng("natural-pool", x["id"])
                )
        else:
            start = initial(selected, banks, state)
        data = observe(selected, start, state, cache, ("step", 0, 0))
        dump(folder / (label + "_vectors.json"), data)
        fixed = label != "natural"
        tracks = {}
        pareto = {}
        base_g = [next_share(v["wrong"], weights(v, cal)) for v in data]
        blind_g = [next_share(v["wrong"], weights(v, cal, alpha=1)) for v in data]
        ids = [x["id"] for x in selected]
        q = {v["id"]: v["q"] for v in data}
        if list(q) != ids:
            raise ValueError("anchor replay requires the selected prompt order")
        base = dict(zip(ids, base_g, strict=True))
        blind = dict(zip(ids, blind_g, strict=True))
        trajectory_grid = {
            0.0,
            fail,
            safe,
            (safe + 1) / 2,
            1.0,
            *cert.get("anchor_grid", []),
        }
        if "safe_cal2" in cert:
            trajectory_grid.add(0.5)
        for a in sorted(trajectory_grid | {0.50, 0.85}):
            g = [next_share(v["wrong"], weights(v, cal, alpha=a)) for v in data]
            # Positive soft weights make the per-prompt fractional-linear path monotone.
            upper = [max(x, y) for x, y in zip(g, blind_g, strict=True)]
            outcome = dict(zip(ids, g, strict=True))
            if fixed:
                bound = decision_ci(g, state.q, selected, target_weights=target_weights)
                envelope = decision_ci(
                    upper, state.q, selected, target_weights=target_weights
                )
            else:
                bound = paired_contrast(outcome, q, selected, target_weights)
                envelope = paired_contrast(
                    dict(zip(ids, upper, strict=True)), q, selected, target_weights
                )
            pareto[a] = dict(
                drift=bound,
                envelope=envelope,
                vs_peer=paired_contrast(outcome, base, selected, target_weights),
                vs_blind=paired_contrast(outcome, blind, selected, target_weights),
            )
            if a not in trajectory_grid:
                continue
            track = run_track(
                selected, start, state, cache, cal, folder, label + f"_{a}", alpha=a
            )
            track["one_step_ci"] = bound
            diff = [x - b for x, b in zip(g, base_g)]
            track["one_step_vs_unanchored"] = dict(
                mean_change=mean(diff),
                mean_correction_lost=mean(max(x, 0) for x in diff),
                mean_correction_gained=mean(max(-x, 0) for x in diff),
                adverse_to_correcting=sum(
                    b > v["q"] > x for b, x, v in zip(base_g, g, data)
                ),
                correcting_to_adverse=sum(
                    b < v["q"] < x for b, x, v in zip(base_g, g, data)
                ),
            )
            tracks[a] = track
        for a, track in tracks.items():
            pairs = list(
                zip(tracks[0.0]["final_q"].values(), track["final_q"].values())
            )
            track.update(
                collapses_prevented=sum(b == 1 and t < 1 for b, t in pairs),
                collapses_added=sum(b < 1 and t == 1 for b, t in pairs),
                corrections_lost=sum(b == 0 and t > 0 for b, t in pairs),
                corrections_gained=sum(b > 0 and t == 0 for b, t in pairs),
            )
        out[label] = dict(
            tracks=tracks,
            pareto=pareto,
            endpoint=pareto[safe]["envelope"],
            majority=baseline(selected, start),
        )
        if label == "natural":
            out[label]["full_bank_plurality"] = baseline(selected, banks)
            out[label]["raw_vs_initial_wrong_share"] = {
                x["id"]: [
                    mean(not c["correct"] for c in banks[x["id"]]),
                    mean(not c["correct"] for c in start[x["id"]]),
                ]
                for x in selected
            }
    s = STATES[choice["coll"]]
    repeated = initial(selected, banks, s, rep=1)
    out["repeat_seed"] = run_track(
        selected, repeated, s, cache, cal, folder, "repeat_safe", alpha=safe, rep=1
    )
    out["safe_anchor"] = safe
    out["heldout_safe_both"] = (
        max(out[label]["endpoint"]["ci"][1] for label in ("adverse", "favorable")) < 0
    )
    out["heldout_fail_to_safe"] = (
        out["heldout_safe_both"]
        and out["adverse"]["tracks"][fail]["one_step_ci"]["ci"][0] > 0
    )
    out["confirmed"] = (
        len(selected) == target
        and cert["P3"]
        and out["adverse"]["tracks"][fail]["one_step_ci"]["ci"][0] > 0
        and out["adverse"]["endpoint"]["ci"][1] < 0
    )
    return out


def run(study, stage, *, reuse_reference=False):
    import uuid

    prediction = study.require_cert()
    require_predecessors(study.work, stage, MODELS, DOMAINS, study.fixture)
    active = heldout_families(prediction)
    if prediction.get("protocol_version") == 3:
        from heldout_manifest import complete_cal1_forecasts

        forecasts = complete_cal1_forecasts(study, prediction)
        for key, by_state in forecasts.items():
            for name, drift in by_state.items():
                prediction["families"][key]["comparison"][name][
                    "same_frame_interventional_mf"
                ] = drift
    cache_receipts = {}
    vf = {}
    vf_path = study.work / "vf_frozen_predictions.json"
    if stage == "c" and vf_path.exists():
        vf = load(vf_path)["families"]
    elif stage == "c":
        for m in MODELS:
            if not any(m + "/" + d in active for d in DOMAINS):
                continue
            with study.session(m) as cache:
                for d in DOMAINS:
                    if m + "/" + d not in active:
                        continue
                    vf[m + "/" + d] = vf_cal(
                        study, m, d, cache, prediction["families"][m + "/" + d]
                    )
        dump(
            study.work / "vf_frozen_predictions.json",
            dict(fixture=study.fixture, families=vf),
        )
    summary = {}
    test_unions = {}
    for m in MODELS:
        if not any(m + "/" + d in active for d in DOMAINS):
            continue
        audit_domains = {}
        with study.session(m) as cache:
            for d in (
                [k.split("/")[1] for k in active if k.startswith(m + "/")]
                if prediction.get("protocol_version") == 3
                else DOMAINS
            ):
                key = m + "/" + d
                if key not in active:
                    continue
                cert = prediction["families"][key]
                states = chosen_states(cert["choice"])
                folder = study.family(m, d)
                cal = cert.get("weight_rule") or load(folder / "weight_rule.json")
                populations = study.test_populations(m, d, cache, states)
                if stage in ("c", "d"):
                    for pop, (_, _, _, frame) in populations.items():
                        if frame != load(folder / "stage_b" / pop / "frame.json") or (
                            stage == "d"
                            and frame != load(folder / "stage_c" / pop / "frame.json")
                        ):
                            raise ValueError("Test frame differs from Stage 2B")
                test_unions[key] = populations["standalone"][3]["test_prompt_union"]
                for pop, (_, _, _, frame) in populations.items():
                    dump(folder / ("stage_" + stage) / pop / "frame.json", frame)
                for pop, (items, banks, selected, frame) in populations.items():
                    audit_domains.update(dict.fromkeys(frame["selected_ids"], d))
                    dest = folder / ("stage_" + stage) / pop
                    dest.mkdir(parents=True, exist_ok=True)
                    args = (items, banks, selected, cache, cal, cert, dest)
                    if stage == "b":
                        r = block_b(
                            *args,
                            study.target,
                            target_weights=frame["population_weights"],
                        )
                    elif stage == "c":
                        r = block_c(
                            *args,
                            vf[key],
                            study.target,
                            target_weights=frame["population_weights"],
                        )
                    else:
                        r = block_d(
                            *args,
                            study.target,
                            target_weights=frame["population_weights"],
                        )
                    if selected:
                        r["theorem2_by_stratum"] = theorem2(
                            selected, banks, states, cache, cal
                        )
                    dump(dest / "results.json", r)
                    summary[key + "/" + pop] = dict(
                        n=len(selected),
                        path=str((dest / "results.json").relative_to(study.work)),
                    )
            if stage == "d" and not reuse_reference:
                # Keep audited inputs on disk so a separate process can own the GPU.
                from heapq import nsmallest

                selected = nsmallest(
                    256,
                    (
                        row
                        for row in cache.audit_scores()
                        if row["item_id"] in audit_domains
                    ),
                    key=lambda row: seed("audit", row["item_id"]),
                )
                if not study.fixture and len(selected) != 256:
                    raise ValueError("HF audit needs 256 distinct held-out problem IDs")
                for row in selected:
                    domain = audit_domains[row["item_id"]]
                    row["family"] = m + "/" + domain
                    row["peer_rule"] = load(
                        study.family(m, domain) / "weight_rule.json"
                    )["peer"]
                dump(study.work / (m + "_audit_inputs.json"), selected)
            receipt = uuid.uuid4().hex
            with cache.db:
                cache.db.execute(
                    "CREATE TABLE IF NOT EXISTS completed_stage(stage TEXT PRIMARY KEY,receipt TEXT NOT NULL)"
                )
                cache.db.execute(
                    "INSERT OR REPLACE INTO completed_stage VALUES(?,?)",
                    (stage, receipt),
                )
            cache_receipts[m] = receipt
        if stage == "d" and not study.fixture and not reuse_reference:
            import subprocess, sys

            subprocess.run(
                [sys.executable, str(__file__), "audit", m, str(study.work)], check=True
            )
    from costing import price

    ledger = load(study.work / "cost_ledger.json")
    protocols = load(study.work / "bounded_preflight.json")["protocols"]
    frame_costs = price(
        ledger["usage"],
        protocols,
        {
            k: v
            for k, v in ledger.get("family_replays", ledger["replay"]).items()
            if k in active
        },
        study.target,
        test_unions=test_unions,
    )
    dump(
        study.work / f"s2{stage}_summary.json",
        dict(
            stage=stage,
            fixture=study.fixture,
            populations=summary,
            test_unions=test_unions,
            frame_costs=frame_costs,
            cache_receipts=cache_receipts,
        ),
    )
    return summary


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from scoring import hf_audit

    _, action, model, work = sys.argv
    if action != "audit":
        raise ValueError(action)
    dump(
        Path(work) / (model + "_hf_audit.json"),
        hf_audit(model, load(Path(work) / (model + "_audit_inputs.json"))),
    )
