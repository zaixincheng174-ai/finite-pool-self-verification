"""Enumerate exact cache identities for fixed pools before trajectory-dependent scores exist."""

from collections import Counter
from pathlib import Path
import sqlite3

from common import ROOT, load, dump
from observations import calibration_rows, initial, observe, request_key
from stage_a import STATES, chosen_states
from study import Study
from regrade_audit import WORK, BEFORE


class FixedKeys:
    def __init__(self, model):
        self.model = model
        with sqlite3.connect(
            (BEFORE / (model + ".sqlite")).as_uri() + "?mode=ro&immutable=1", uri=True
        ) as c:
            self.existing = {r[0] for r in c.execute("SELECT key FROM outputs")}
        self.seen = set()
        self.requests = Counter()
        self.misses = Counter()

    def fetch(self, kind, texts, seeds=None, n=1, **kwargs):
        seeds = seeds if seeds is not None else [0] * len(texts)
        tally = (self.phase, kind)
        for t, s in zip(texts, seeds, strict=True):
            self.requests[tally] += n
            k = request_key(self.model, kind, t, s, n, kwargs.get("max_tokens"))
            if k not in self.existing and k not in self.seen:
                self.misses[tally] += n
            self.seen.add(k)
        # Callers below only enumerate predetermined targets and panels; no scores are persisted.
        dummy = {"score": 0.0} if kind == "score" else [{"text": ""}]
        return [dummy] * len(texts)


def preflight():
    from pools import natural_pool
    from common import rng, records

    ref = load(WORK.parent / "regrade_reference.json")
    study = Study(work=WORK)
    result = {}
    for model in ("qwen", "hermes"):
        keys = FixedKeys(model)
        for domain in ("kk", "math"):
            fam = model + "/" + domain
            choice = ref["design"]["families"][fam]["choice"]
            states = chosen_states(choice)
            folder = WORK / fam
            for fold in ("cal1", "cal2", "test", "test_supplement"):
                path = folder / (fold + "_banks.json")
                if not path.exists():
                    continue
                banks = load(path)
                items = study.rows(domain, fold)[: len(banks)]
                if fold == "cal1":
                    keys.phase = "a"
                    calibration_rows(items, banks, keys)
                    for st in STATES.values():
                        xs, _ = study.frame(items, banks, [st])
                        observe(xs, initial(xs, banks, st), st, keys, ("step", 0, 0))
                if fold == "cal2":
                    xs, _ = study.frame(items, banks, states, study.target)
                    keys.phase = "a"
                    for st in states:
                        observe(xs, initial(xs, banks, st), st, keys, ("step", 0, 0))
            fold = "cal2" if fam == "qwen/math" else "cal1"
            banks = load(folder / (fold + "_banks.json"))
            xs, _ = study.frame(
                study.rows(domain, fold)[: len(banks)],
                banks,
                states,
                study.target if fold == "cal2" else None,
            )
            keys.phase = "c"
            for role in ("corr", "coll"):
                st = STATES[choice[role]]
                observe(xs, initial(xs, banks, st), st, keys, "vf_" + fold, "vf")
            banks = load(folder / "test_banks.json")
            items = study.rows(domain, "test")[: len(banks)]
            one, _ = study.frame(items, banks, states, study.target)
            pops = [one]
            if domain == "math":
                from study import source_level_rows

                extra = load(folder / "test_supplement_banks.json")
                both = source_level_rows(
                    items, study.rows(domain, "test_supplement")[: len(extra)]
                )
                banks.update(extra)
                xs, _ = study.frame(
                    both, banks, states, study.target, proportional=True
                )
                pops.append(xs)
            for xs in pops:
                keys.phase = "b"
                for role in ("corr", "coll", "si"):
                    st = STATES[choice[role]]
                    for tag in (("step", 0, 0), ("diagnostic", 1)):
                        observe(xs, initial(xs, banks, st), st, keys, tag)
                keys.phase = "c"
                for role in ("corr", "coll"):
                    st = STATES[choice[role]]
                    observe(xs, initial(xs, banks, st), st, keys, ("step", 0, 0), "vf")
                keys.phase = "d"
                st = STATES[choice["coll"]]
                draw = {
                    x["id"]: natural_pool(
                        banks[x["id"]], st.M, rng("natural-pool", x["id"])
                    )
                    for x in xs
                }
                observe(xs, draw, st, keys, ("step", 0, 0))
        with sqlite3.connect((BEFORE/(model+".sqlite")).as_uri()+"?mode=ro&immutable=1",uri=True) as con:
            rate=dict(con.execute("select kind,sum(seconds)/sum(requests) from usage group by kind"))
        result[model] = {
            f"{p}/{k}": dict(requested=n, unique_new=keys.misses[p, k], historical_seconds_per_miss=rate[k], estimated_backend_usd=keys.misses[p,k]*rate[k]*(2.19+280*.1/720)/3600)
            for (p, k), n in keys.requests.items()
        }
    dump(
        ROOT / "logs/s2-regrade/preflight-keys.json",
        dict(
            fixed_subset=result,
            interpretation="Exact keys on the enumerated predetermined panels. New trajectory parents, verdicts and backend time are observed only during execution.",
            hard_cap_usd=20,
        ),
    )


if __name__ == "__main__":
    preflight()
