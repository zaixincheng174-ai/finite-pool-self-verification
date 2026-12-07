"""Shared paths, immutable model revisions and deterministic experiment records."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "hermes": (
        "NousResearch/Hermes-3-Llama-3.1-8B",
        "896ea440e5a9e6070e3d8a2774daf2b481ab425b",
    ),
}
CAPS = {"a": 28, "b": 45, "c": 25, "d": 20}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    )
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seed(*parts):
    # Stable across interpreters and independent of filtering or resuming another prompt.
    return int(digest(json.dumps(parts, sort_keys=True).encode())[:15], 16)


def rng(*parts):
    return random.Random(seed(*parts))


def records(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".part")
    with tmp.open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    tmp.replace(path)


def heldout_design(work, fixture=False):
    path = work / "heldout_manifest.json"
    if path.exists():
        m = load(path)
        expected = ["qwen/math", "qwen/kk", "hermes/kk", "hermes/math"]
        if (
            m.get("protocol_version") != 3
            or m.get("fixture") is not fixture
            or m.get("order") != expected
            or set(m["families"]) != set(expected)
            or m["calibration_identity"] != load(work / "identity.json")
        ):
            raise ValueError("incompatible held-out evaluation manifest")
        return m
    pred = load(work / "frozen_predictions.json")
    if pred.get("fixture") is not fixture or not pred.get("passed"):
        raise ValueError("prospective calibration gate did not pass")
    return pred


def heldout_families(design):
    if design.get("protocol_version") == 3:
        return design["order"]
    return [k for k, v in design["families"].items() if v["passed"]]


def require_predecessors(
    work, stage, models=MODELS, domains=("kk", "math"), fixture=False
):
    """Check the persisted population artifacts and the cache that earned the reuse price."""
    import sqlite3
    from contextlib import closing

    work = Path(work)
    for before in {"c": ("b",), "d": ("b", "c")}.get(stage, ()):
        path = work / f"s2{before}_summary.json"
        if not path.is_file():
            raise ValueError(
                f"Stage {before.upper()} artifacts required for Stage {stage.upper()} pricing"
            )
        summary = load(path)
        if summary.get("stage") != before or summary.get("fixture") is not fixture:
            raise ValueError("predecessor summary identity mismatch")
        manifest = work / "heldout_manifest.json"
        design = (
            heldout_design(work, fixture)
            if manifest.exists()
            else load(work / "frozen_predictions.json")
        )
        active = heldout_families(design)
        for m in models:
            if not any(f"{m}/{d}" in active for d in domains):
                continue
            stamp = summary.get("cache_receipts", {}).get(m)
            db = work / (m + ".sqlite")
            if not stamp or not db.is_file():
                raise ValueError("missing predecessor score cache")
            with closing(
                sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
            ) as con:
                try:
                    row = con.execute(
                        "SELECT receipt FROM completed_stage WHERE stage=?", (before,)
                    ).fetchone()
                except sqlite3.Error as exc:
                    raise ValueError("incomplete predecessor cache") from exc
                if (
                    row != (stamp,)
                    or not con.execute(
                        "SELECT 1 FROM outputs WHERE kind='score' LIMIT 1"
                    ).fetchone()
                ):
                    raise ValueError("predecessor cache does not match summary")
            for domain in domains:
                if f"{m}/{domain}" not in active:
                    continue
                family = work / m / domain
                needs_supplement = False
                for population in ("standalone", "combined"):
                    key = f"{m}/{domain}/{population}"
                    entry = summary["populations"].get(key)
                    if (
                        entry is None
                        and population == "combined"
                        and not needs_supplement
                    ):
                        continue
                    dest = family / f"stage_{before}" / population
                    if (
                        not entry
                        or work / entry["path"] != dest / "results.json"
                        or not (dest / "results.json").is_file()
                        or not (dest / "frame.json").is_file()
                    ):
                        raise ValueError(
                            f"missing predecessor Test artifacts for {key}"
                        )
                    frame = load(dest / "frame.json")
                    if (
                        frame["available"] < len(frame["selected_ids"])
                        or len(frame["selected_ids"]) != entry["n"]
                    ):
                        raise ValueError("predecessor frame does not match summary")
                    if population == "standalone":
                        standalone_available = frame["available"]
                    if domain == "math" and population == "standalone":
                        needs_supplement = (
                            manifest.exists()
                            or frame["available"]
                            < load(work / "identity.json")["target"]
                        )
                    fold = "test" if population == "standalone" else "test_supplement"
                    bank = family / (fold + "_banks.json")
                    gen = family / (fold + "_generation.json")
                    limit = load(family / (domain + "_protocol.json"))["max_tokens"]
                    expected = {"max_tokens": limit, "rollouts": 32}
                    if manifest.exists() and (
                        domain == "kk" or population == "combined"
                    ):
                        choice = design["families"][f"{m}/{domain}"]["choice"]
                        expected["frozen_states"] = list(
                            dict.fromkeys(
                                choice[k] for k in ("corr", "coll", "si", "second")
                            )
                        )
                        target = design["target"]
                        expected["prefix_target"] = (
                            target
                            if domain == "kk"
                            else max(1, target - standalone_available)
                        )
                    if (
                        not bank.is_file()
                        or bank.stat().st_size == 0
                        or not gen.is_file()
                        or load(gen) != expected
                    ):
                        raise ValueError(
                            f"missing reusable Test bank or generation settings for {key}"
                        )
