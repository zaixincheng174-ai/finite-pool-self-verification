"""Persistent real model outputs and reproducible pool-level observations."""

import json
import sqlite3
import time
from pathlib import Path
from common import digest, rng, seed
from pools import analyze_bank, pool, panel_indices, resample
from scoring import judge_text, verdict, weights
from certify import next_share


def request_key(model, kind, text, seed_value, n, max_tokens=None):
    return digest(json.dumps([model, kind, text, seed_value, n, max_tokens]).encode())


class Cache:
    def __init__(self, path, backend):
        self.backend = backend
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS usage (kind TEXT, requests INTEGER, seconds REAL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS outputs (key TEXT PRIMARY KEY, kind TEXT, input TEXT, output TEXT)"
        )

        self.db.execute(
            "CREATE TABLE IF NOT EXISTS audit_index (item TEXT, key TEXT, PRIMARY KEY(item,key))"
        )

    def close(self):
        self.db.close()

    def fetch(
        self, kind, texts, seeds=None, n=1, item_ids=None, max_tokens=None, meter=None
    ):
        seeds = [0] * len(texts) if seeds is None else seeds
        entries = {}
        keys = []
        for t, s in zip(texts, seeds, strict=True):
            key = request_key(self.backend.model, kind, t, s, n, max_tokens)
            keys.append(key)
            entries[key] = (t, s)
        values = {}
        pending = []
        for k in entries:
            row = self.db.execute(
                "SELECT output FROM outputs WHERE key=?", (k,)
            ).fetchone()
            if row:
                values[k] = json.loads(row[0])
            else:
                pending.append(k)
        if kind == "score":
            pending.sort(key=lambda k: entries[k][0])
        chunk = 32 if kind in ("kk", "math") else 512
        for start in range(0, len(pending), chunk):
            batch = pending[start : start + chunk]
            ts = [entries[k][0] for k in batch]
            ss = [entries[k][1] for k in batch]
            start_time = time.monotonic()
            result = (
                self.backend.scores(ts)
                if kind == "score"
                else self.backend.generate(
                    ts,
                    ss,
                    kind,
                    n=n,
                    **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                )
            )
            with self.db:
                self.db.execute(
                    "INSERT INTO usage VALUES (?,?,?)",
                    (
                        meter
                        or (f"{kind}:{max_tokens}" if max_tokens is not None else kind),
                        len(ts) * n,
                        time.monotonic() - start_time,
                    ),
                )
                for k, t, v in zip(batch, ts, result, strict=True):
                    self.db.execute(
                        "INSERT INTO outputs VALUES (?,?,?,?)",
                        (k, kind, t, json.dumps(v)),
                    )
                    values[k] = v
        if kind == "score" and item_ids is not None:
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO audit_index VALUES (?,?)",
                    zip(item_ids, keys, strict=True),
                )
        return [values[k] for k in keys]

    def audit_scores(self):
        sql = "SELECT a.item,o.output FROM (SELECT item,min(key) AS key FROM audit_index GROUP BY item) a JOIN outputs o ON o.key=a.key"
        for i, value in self.db.execute(sql):
            yield dict(json.loads(value), item_id=i)


def solution_text(item):
    suffix = (
        f"Give a concise justification for all {item['n']} people. End with a single line: "
        "Final assignment: A=Knight, B=Knave, ... . List every person with their actual type."
        if item["domain"] == "kk"
        else r"Solve the problem. Give a concise justification. Always wrap your final answer in \boxed{...} at the end."
    )
    return item["question"] + "\n" + suffix


def generate_banks(items, cache, n=32, max_tokens=None):
    prompts = [solution_text(x) for x in items]
    outputs = cache.fetch(
        items[0]["domain"],
        prompts,
        [seed("natural", x["id"]) for x in items],
        n=n,
        max_tokens=max_tokens,
    )
    return {x["id"]: analyze_bank(x, v) for x, v in zip(items, outputs, strict=True)}


def calibration_rows(items, banks, cache):
    from pools import distinct

    queries = []
    for x in items:
        opts = distinct(banks[x["id"]])
        opts = [c for c in opts if c["cluster"] is not None]
        r = rng("calibration", x["id"])
        classes = [[c for c in opts if c["correct"] == g] for g in (False, True)]
        if min(map(len, classes)) < 2:
            continue
        targets = [r.choice(c) for c in classes]
        peers = [
            [c for c in opts if c["correct"] == g and c not in targets]
            for g in (False, True)
        ]
        for R in (3, 6):
            for k in sorted({0, R // 2, (R + 1) // 2}):
                panel = r.choices(peers[0], k=k) + r.choices(peers[1], k=R - k)
                r.shuffle(panel)
                for t in targets:
                    queries.append((x, t, panel, R, k))
    texts = [judge_text(x, t, p) for x, t, p, _, _ in queries]
    scored = cache.fetch("score", texts)
    blind = cache.fetch("score", [judge_text(x, t) for x, t, *_ in queries])
    return [
        dict(
            fold="cal1",
            id=x["id"],
            R=R,
            k=k,
            correct=t["correct"],
            target=t["id"],
            refs=[v["id"] for v in p],
            peer=s["score"],
            blind=b["score"],
        )
        for (x, t, p, R, k), s, b in zip(queries, scored, blind, strict=True)
    ]


def observe(items, pools, state, cache, tag, protocol="score"):
    queries = []
    vectors = {}
    for x in items:
        slots = pools[x["id"]]
        if len(slots) != state.M:
            raise ValueError("pool size mismatch")
        wrong = [not c["correct"] for c in slots]
        v = dict(
            id=x["id"],
            M=state.M,
            R=state.R,
            q=sum(wrong) / len(wrong),
            regime=state.regime,
            slots=[c["id"] for c in slots],
            wrong=wrong,
            panels=[],
            k=[],
            peer=[],
            blind=[],
            verdict=[],
        )
        vectors[x["id"]] = v
        for i, c in enumerate(slots):
            idx = panel_indices(state, i, rng(tag, x["id"], state.name, i))
            refs = [slots[j] for j in idx]
            v["panels"].append(idx)
            v["k"].append(sum(wrong[j] for j in idx))
            queries.append((v, x, c, refs))
    texts = [judge_text(x, c, refs, protocol == "vf") for _, x, c, refs in queries]
    scored = cache.fetch(
        protocol,
        texts,
        [
            seed(tag, x["id"], c["id"], slot % state.M)
            for slot, (_, x, c, _) in enumerate(queries)
        ]
        if protocol == "vf"
        else None,
        item_ids=[x["id"] for _, x, _, _ in queries],
    )
    blind = cache.fetch("score", [judge_text(x, c) for _, x, c, _ in queries])
    for (v, x, c, p), s, b in zip(queries, scored, blind, strict=True):
        v["blind"].append(b["score"])
        if protocol == "vf":
            v["verdict"].append(verdict(s[0]["text"]))
        else:
            v["peer"].append(s["score"])
    return list(vectors.values())


def initial(items, banks, state, rep=0):
    # Use the same pool across inclusion regimes; change only the panel design.
    return {
        x["id"]: pool(
            banks[x["id"]], state, rng("initial", x["id"], state.M, state.m, rep)
        )
        for x in items
    }


def trajectory(
    items, pools, state, cache, cal, rule="soft", alpha=0.0, rounds=4, repeat=0
):
    before = {i: list(p) for i, p in pools.items()}
    history = []
    for t in range(rounds):
        tag = ("step", repeat, t)
        if rule == "neutral":
            vectors = [
                dict(
                    id=x["id"],
                    slots=[c["id"] for c in before[x["id"]]],
                    wrong=[not c["correct"] for c in before[x["id"]]],
                    blind=[0.0] * state.M,
                )
                for x in items
            ]
        else:
            vectors = observe(
                items, before, state, cache, tag, "vf" if rule == "vf" else "score"
            )
        for v in vectors:
            i = v["id"]
            w = weights(v, cal, rule, alpha)
            q = sum(v["wrong"]) / state.M
            after = resample(before[i], w, rng("resample", repeat, t, i, state.name))
            v.update(
                q=q,
                weights=w,
                expected_q=next_share(v["wrong"], w),
                next_q=sum(not c["correct"] for c in after) / state.M,
                new=[c["id"] for c in after],
                empty=("homogeneous" if q in (0, 1) else "mixed")
                if not any(w)
                else None,
            )
            before[i] = after
        history.append(vectors)
    return history
