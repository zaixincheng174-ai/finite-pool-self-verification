"""Recompute from repaired banks and existing request-key caches under the M5 freeze."""

from collections import Counter
from contextlib import contextmanager
import gc
import time

from common import ROOT, MODELS, dump, load
from observations import Cache
from scoring import Native
from study import Study, DOMAINS
from stage_a import bounded_pilot, cal1, complete_cal2, spending_gate
from costing import price, plan_misses
from heldout_manifest import freeze_manifest
import heldout


class DeltaBackend:
    def __init__(self, model, study):
        self.model = model
        self.study = study

    def scores(self, texts):
        return self.study.engine(self.model).scores(texts)

    def generate(self, texts, seeds, kind, n=1, **kwargs):
        if kind in ("kk", "math"):
            raise RuntimeError("Missing original 32-rollout request: " + kind)
        return self.study.engine(self.model).generate(texts, seeds, kind, n=n, **kwargs)


class DeltaCache(Cache):
    def fetch(self, kind, texts, seeds=None, n=1, **kwargs):
        self.requested[kind] += len(texts) * n
        return super().fetch(kind, texts, seeds, n, **kwargs)


class RegradeStudy(Study):
    phase = "a"
    native = None

    def engine(self, model):
        if self.native is None or self.native.model != model:
            self.release()
            self.native = Native(model)
        return self.native

    def release(self):
        if self.native is not None:
            self.native.engine.llm_engine.engine_core.shutdown()
            del self.native.engine
            self.native = None
            gc.collect()
            import torch

            torch.cuda.empty_cache()

    @contextmanager
    def session(self, model):
        cache = DeltaCache(self.work / (model + ".sqlite"), DeltaBackend(model, self))
        first = cache.db.execute("select coalesce(max(rowid),0) from usage").fetchone()[
            0
        ]
        cache.requested = Counter()
        start = time.time()
        try:
            yield cache
        finally:
            rows = cache.db.execute(
                "select kind,sum(requests),sum(seconds) from usage where rowid>? group by kind",
                (first,),
            ).fetchall()
            path = self.work / "regrade_meter.json"
            ledger = load(path) if path.exists() else []
            ledger.append(
                dict(
                    stage=self.phase,
                    model=model,
                    requested=dict(cache.requested),
                    misses={k: int(n) for k, n, t in rows},
                    backend_seconds={k: t for k, n, t in rows},
                    wall_seconds=time.time() - start,
                )
            )
            dump(path, ledger)
            cache.close()


def calibration(study, ref):
    plans = {}
    protocols = {}
    ledgers = {}
    for model in MODELS:
        with study.session(model) as c:
            protocols[model] = bounded_pilot(study, model, c)
            for d in DOMAINS:
                key = model + "/" + d
                locked = ref["design"]["families"][key]["choice"]
                assert protocols[model][d]["max_tokens"] == ref["caps"][key]
                p = cal1(study, model, d, c, fixed_choice=locked)
                if not p["ready"] or p["choice"] != locked:
                    raise ValueError("frozen Cal-1 comparison unavailable: " + key)
                p["measured_usage"] = ref["cal1_usage"][key]
                p["rate_source"] = "original Cal-1 timing, before Test"
                plans[key] = p
                dump(study.family(model, d) / "cal1_plan.json", p)
                ledgers[key] = plan_misses(study, model, d, p)
    old = ref["bounded_usage"]
    dump(
        study.work / "bounded_preflight.json",
        dict(usage=old, projected=price(old, protocols, include_wall=False), protocols=protocols),
    )
    usage = ref["usage"]
    decisions = {}
    for k, p in plans.items():
        estimate = price(usage, protocols, {k: ledgers[k]}, study.target, include_wall=False)
        decisions[k] = spending_gate(
            p["pairs"],
            p["q_correcting"],
            p["q_collapsing"],
            estimate,
            p["columns"],
            study.trials,
            strata=p["strata"],
            population_weights=p["population_weights"],
            recruitment=p["recruitment"],
        )
        decisions[k].update(
            arm_screen=p["arm_screen"], cal1_safe_candidate=p["cal1_safe_candidate"]
        )
    admitted = [k for k, g in decisions.items() if g["passed"]]
    # M5 fixes the original Cal-2 route even if recalculated Cal-1 power changes.
    route = ["qwen/math"]
    price_set = {k: ledgers[k] for k in route}
    costs = price(usage, protocols, price_set, study.target, include_wall=False)
    dump(
        study.work / "cost_ledger.json",
        dict(
            replay=price_set,
            family_replays=ledgers,
            usage=usage,
            usd=costs,
            admitted=route,
        ),
    )
    dump(
        study.work / "cal1_spending_gate.json",
        dict(
            fixture=False,
            passed=bool(admitted),
            families=decisions,
            admitted=admitted,
            m5_fixed_cal2_route=route,
            measured_usage=usage,
            projected_usd=costs,
        ),
    )
    summary = complete_cal2(
        study, {k: dict(passed=k in route) for k in plans}, plans, costs
    )
    summary.update(cal1_passed=bool(admitted), regrade=True, fixed_cal2_route=route)
    dump(study.work / "s2a_summary.json", summary)
    freeze_manifest(study.work, retained_manifest=ref["design"])


def main():
    study = RegradeStudy()
    ref = load(ROOT / "regrade_reference.json")
    try:
        calibration(study, ref)
        for phase in "bcd":
            study.phase = phase
            heldout.run(study, phase, reuse_reference=phase == "d")
    finally:
        study.release()
    meter = load(study.work / "regrade_meter.json")
    assert not any(
        k.startswith(("kk:", "math:")) for session in meter for k in session["misses"]
    )
    dump(
        study.work / "s2regrade_summary.json",
        dict(
            complete=True,
            stages=list("abcd"),
            raw_generation_misses=0,
            families=list(ref["design"]["families"]),
            test_populations=list(load(study.work / "s2d_summary.json")["populations"]),
            audit_reference="Original 256 HF and vLLM log odds per model; downstream transforms refreshed locally.",
        ),
    )


if __name__ == "__main__":
    main()
