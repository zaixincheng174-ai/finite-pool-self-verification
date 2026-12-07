"""Experiment state shared by the four milestone entry points."""

import argparse
import contextlib
import gc
from collections import Counter
from pathlib import Path

from common import (
    MODELS,
    ROOT,
    digest,
    dump,
    load,
    records,
    heldout_design,
    heldout_families,
)
from observations import Cache, generate_banks
from pools import common_ids, natural_stats, sweep, eligible
from scoring import Native

DOMAINS = ("kk", "math")
TARGET = 200
CAL2_BATCH = 160
N_ROLL = 32


def source_level_sample(ok, limit):
    """Represent every eligible source and retain its pre-judgment mass."""
    counts = Counter(x["stratum"] for x in ok)
    weights = {k: v / len(ok) for k, v in counts.items()}
    n = min(limit, len(ok))
    if n < len(counts):
        raise ValueError("target cannot represent every eligible source-level stratum")
    quotas = dict.fromkeys(counts, 1)
    while sum(quotas.values()) < n:
        label = max(
            (k for k in counts if quotas[k] < counts[k]),
            key=lambda k: (n * weights[k] - quotas[k], k),
        )
        quotas[label] += 1
    selected = []
    used = Counter()
    for x in ok:
        label = x["stratum"]
        if used[label] < quotas[label]:
            selected.append(x)
            used[label] += 1

    return selected, weights


def source_level_rows(standalone, supplement):
    return [
        dict(x, level=x["stratum"], source=src, stratum=src)
        for src, rows in (("MATH-500", standalone), ("supplement", supplement))
        for x in rows
    ]


def selected_union(standalone, combined):
    first = {x["id"] for x in standalone}
    second = {x["id"] for x in combined}
    return dict(
        standalone=len(first),
        combined=len(second),
        overlap=len(first & second),
        distinct=len(first | second),
    )


class Study:
    def __init__(
        self,
        inputs=None,
        work=None,
        backend=Native,
        fixture=False,
        target=TARGET,
        trials=400,
    ):
        self.inputs = Path(inputs or ROOT / "inputs")
        self.work = Path(work or ROOT / "runs")
        self.work.mkdir(exist_ok=True, parents=True)
        self.backend = backend
        self.fixture = fixture
        self.target = target
        self.trials = trials
        if not fixture and (backend is not Native or target != TARGET or trials != 400):
            raise ValueError(
                "production uses the registered sample size, backend and power procedure"
            )
        self.manifest = load(self.inputs / "splits_manifest.json")
        identity = dict(
            fixture=fixture,
            protocol_version=2,
            manifest=self.manifest.get("full_manifest_sha256")
            or digest((self.inputs / "splits_manifest.json").read_bytes()),
            models={k: list(m) for k, m in MODELS.items()},
            rollouts=N_ROLL,
            target=target,
        )
        p = self.work / "identity.json"
        if p.exists() and load(p) != identity:
            raise ValueError("workspace belongs to a different study or fixture")
        if not p.exists():
            dump(p, identity)

    def rows(self, domain, fold):
        path = self.inputs / f"{domain}_{fold}.jsonl"
        if digest(path.read_bytes()) != self.manifest["folds"][path.name]["sha256"]:
            raise ValueError("split changed since freeze")
        return records(path)

    @contextlib.contextmanager
    def session(self, model):
        backend = self.backend(model)
        c = Cache(self.work / (model + ".sqlite"), backend)
        try:
            yield c
        finally:
            c.close()
            if hasattr(backend, "engine"):
                backend.engine.llm_engine.engine_core.shutdown()
                del backend.engine
                gc.collect()
                import torch

                torch.cuda.empty_cache()

    def family(self, model, domain):
        out = self.work / model / domain
        out.mkdir(exist_ok=True, parents=True)
        return out

    def banks(self, domain, fold, model, cache, states=None, prefix_target=None):
        items = self.rows(domain, fold)
        folder = self.family(model, domain)
        path = folder / (fold + "_banks.json")
        cap_file = folder / (domain + "_protocol.json")
        cap = (
            512
            if self.fixture and not cap_file.exists()
            else load(cap_file)["max_tokens"]
        )
        protocol = folder / (fold + "_generation.json")
        settings = {"max_tokens": cap, "rollouts": N_ROLL}
        if fold == "cal2" or prefix_target is not None:
            if not states:
                raise ValueError("Cal-2 recruitment needs frozen arms")
            settings["frozen_states"] = [s.name for s in states]
        if prefix_target is not None:
            settings["prefix_target"] = prefix_target
        if path.exists() and protocol.exists() and load(protocol) == settings:
            banks = load(path)
            if fold == "cal2" or prefix_target is not None:
                items = items[: len(banks)]
        else:
            if fold == "cal2" or prefix_target is not None:
                banks = {}
                eligible_n = 0
                # The manifest already shuffles the raw fold independently of scores.
                for start in range(0, len(items), CAL2_BATCH):
                    batch = items[start : start + CAL2_BATCH]
                    new = generate_banks(batch, cache, N_ROLL, max_tokens=cap)
                    banks.update(new)
                    eligible_n += len(common_ids(new, states))
                    if eligible_n >= (
                        self.target if prefix_target is None else prefix_target
                    ):
                        break
                items = items[: len(banks)]
            else:
                banks = generate_banks(items, cache, N_ROLL, max_tokens=cap)
            dump(path, banks)
            dump(
                folder / (fold + "_eligibility.json"),
                {
                    s.name: [i for i, b in banks.items() if eligible(b, s)]
                    for s in sweep()
                },
            )
            dump(
                folder / (fold + "_natural.json"),
                {i: natural_stats(b) for i, b in banks.items()},
            )
            dump(protocol, settings)
        if set(banks) != {x["id"] for x in items}:
            raise ValueError("bank/manifest prompt mismatch")
        return items, banks

    def frame(
        self, items, banks, states, limit=None, balance=False, proportional=False
    ):
        eligible = set(common_ids(banks, states))
        ok = [x for x in items if x["id"] in eligible]
        if proportional and ok:
            selected, weights = source_level_sample(ok, limit)
        elif balance and limit is not None:
            strata = sorted({x["stratum"] for x in items})
            if limit % len(strata):
                raise ValueError("target not divisible by number of strata")
            quota = limit // len(strata)
            used = Counter()
            selected = []
            for x in ok:
                if used[x["stratum"]] < quota:
                    selected.append(x)
                    used[x["stratum"]] += 1
        else:
            selected = ok if limit is None else ok[:limit]
        return selected, dict(
            raw=len(items),
            raw_strata=dict(Counter(x["stratum"] for x in items)),
            eligible_strata=dict(Counter(x["stratum"] for x in ok)),
            population_weights=weights if proportional and ok else {"natural": 1.0},
            available=len(ok),
            eligible_ids=[x["id"] for x in ok],
            selected_ids=[x["id"] for x in selected],
            strata=dict(Counter(x["stratum"] for x in selected)),
        )

    def require_cert(self):
        return heldout_design(self.work, self.fixture)

    def test_populations(self, model, domain, cache, states):
        cert = self.require_cert()
        if model + "/" + domain not in heldout_families(cert):
            raise ValueError("this family has no Cal-2 certificate")
        v3 = cert.get("protocol_version") == 3
        if v3 and domain == "kk":
            items, banks = self.banks(domain, "test", model, cache, states, self.target)
        else:
            items, banks = self.banks(domain, "test", model, cache)
        selected, frame = self.frame(items, banks, states, self.target)
        pops = {"standalone": (items, banks, selected, frame)}
        if domain == "math" and (v3 or frame["available"] < self.target):
            if v3:
                # A combined frame needs supplement representation even when standalone fills.
                extra, eb = self.banks(
                    domain,
                    "test_supplement",
                    model,
                    cache,
                    states,
                    max(1, self.target - frame["available"]),
                )
            else:
                extra, eb = self.banks(domain, "test_supplement", model, cache)
            both = source_level_rows(items, extra)
            allbanks = banks | eb
            common, combined = self.frame(
                both, allbanks, states, self.target, proportional=True
            )
            pops["combined"] = (both, allbanks, common, combined)
        union = selected_union(
            selected, pops["combined"][2] if "combined" in pops else []
        )
        for _, _, _, pop_frame in pops.values():
            pop_frame["test_prompt_union"] = union
        return pops


def cli(stage):
    parser = argparse.ArgumentParser(
        description=f"Run Stage 2{stage.upper()} on its allocated worker"
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--work", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    study = Study(args.inputs, args.work)
    if stage == "a":
        from stage_a import run
    else:
        from heldout import run
    return run(study) if stage == "a" else run(study, stage)
