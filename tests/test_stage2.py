"""CPU-only regression tests for the scientific implementation and execution boundaries."""

import ast
import itertools
import json
import random
import re
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import certify
import datasets as data
import grader
import heldout
import pools
import scoring
import stage_a
from common import digest, dump, load, records, write_rows
from observations import Cache, observe, initial, trajectory
from pod_stage2 import Pod, stage_name
from study import Study


@pytest.mark.parametrize("domain", ["kk", "math"])
def test_materialized_splits(domain):
    manifest = load(ROOT / "inputs/splits_manifest.json")
    sets = []
    for i, fold in enumerate(data.FOLDS):
        p = ROOT / "inputs" / f"{domain}_{fold}.jsonl"
        rows = records(p)
        meta = manifest["folds"][p.name]
        assert len(rows) == meta["n"] == data.SIZES[domain][i]
        assert digest(p.read_bytes()) == meta["sha256"]
        assert Counter(x["stratum"] for x in rows) == meta["strata"]
        keys = {data.normalized(x["question"]) for x in rows}
        assert len(keys) == len(rows)
        sets.append(keys)
        if domain == "kk":
            assert all(data.solve(x["rules"]) == [x["gold"]] for x in rows)
            assert all(
                len(data.solve(x["rules"])) == 1 and len(x["gold"]) == x["n"]
                for x in rows
            )
        elif fold in ("cal1", "cal2", "test_supplement"):
            assert len(set(meta["strata"].values())) == 1 and set(
                meta["strata"]
            ) == set("2345")
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(sets, 2))


def test_pilot_formula_exclusion_and_rebuild():
    if not (ROOT.parent / "pilots" / "inputs" / "c5_cal.json").exists():
        pytest.skip("requires exploratory pilot inputs omitted from public release")
    folds, n = data.logic_folds()
    manifest = load(ROOT / "inputs/splits_manifest.json")
    assert manifest["excluded_pilot_formula_classes"] == n
    assert all(
        {r["formula_sha256"] for r in group}
        == {r["formula_sha256"] for r in records(ROOT / "inputs" / f"kk_{fold}.jsonl")}
        for fold, group in folds.items()
    )
    old = set()
    for s in ("cal", "test"):
        old.update(
            digest(repr(data.formula(x["rules"])).encode())
            for x in load(ROOT.parent / "pilots" / "inputs" / f"c5_{s}.json")
        )
    formulas = [r["formula_sha256"] for fold in folds.values() for r in fold]
    assert len(set(formulas)) == 1400 and n == 545 and set(formulas).isdisjoint(old)


def test_reference_provenance_and_intact_math500():
    manifest = load(ROOT / "inputs/splits_manifest.json")
    for path, sha in manifest["source_sha256"].items():
        assert digest((ROOT / path).read_bytes()) == sha
    originals = records(next((ROOT / "inputs/sources/MATH-500").glob("*/test.jsonl")))
    rows = records(ROOT / "inputs/math_test.jsonl")
    assert {(x["unique_id"], x["problem"], x["answer"]) for x in originals} == {
        (x["source_id"], x["question"], x["gold"]) for x in rows
    }
    assert manifest["prior_c7_math500_exact_text_overlap"] == 80
    computed, _ = data.math_folds()
    for fold, part in computed.items():
        frozen = records(ROOT / "inputs" / f"math_{fold}.jsonl")
        assert {r["id"]: r["gold"] for r in part} == {
            r["id"]: r["gold"] for r in frozen
        }


@pytest.mark.parametrize(
    "gold,answer,ok",
    [
        ("3", r"scratch \boxed{2}; final \boxed{3}", True),
        (r"\frac{1}{2}", r"\boxed{0.5}", True),
        (r"\sqrt{8}", r"\boxed{2\sqrt{2}}", True),
        ("3", r"\boxed{-3}", False),
        ("3", r"\boxed{3", False),
        ("3", "Consider 3 possibilities", False),
        ("80", "Final: 80", True),
        ("(2,3)", r"\boxed{(3,2)}", False),
    ],
)
def test_math_grader(gold, answer, ok):
    assert grader.grade(dict(domain="math", gold=gold), answer)["correct"] is ok


def test_timeout_audited(monkeypatch):
    def timeout(*args):
        raise grader.TimeoutException("timed out")

    monkeypatch.setattr(grader, "equivalent", timeout)
    r = grader.grade(dict(domain="math", gold="1"), r"\boxed{2^{10^{40}}}")
    assert not r["correct"] and r["status"] == "timeout" and r["extracted"]


@pytest.mark.parametrize(
    "text",
    [
        "KNNK",
        "(K, N, N, K)",
        "knight knave knave knight",
        "D=knight,C=knave,A=knight,B=knave",
    ],
)
def test_tuple_equivalence(text):
    assert grader.tuple_answer(text, 4) == tuple("KNNK")
    assert grader.tuple_answer(text, 5) is None
    assert grader.tuple_answer("A=K,A=N,C=N,D=K", 4) is None


@pytest.mark.parametrize("regime", ["LOO-WR", "SI-WR", "LOO-WOR", "SI-WOR"])
@pytest.mark.parametrize("focal", [0, 3])
def test_panel_law(regime, focal):
    s = pools.State(4, 2, 3, regime)
    wrong = [True, True, False, False]
    support = (
        range(4) if regime.startswith("SI") else [i for i in range(4) if i != focal]
    )
    law = list(
        itertools.permutations(support, 3)
        if regime.endswith("WOR")
        else itertools.product(support, repeat=3)
    )
    counts = Counter(sum(wrong[i] for i in panel) for panel in law)
    assert pools.panel_law(s, wrong[focal]) == [
        F(counts[k], len(law)) for k in range(4)
    ]
    for seed in range(20):
        assert tuple(pools.panel_indices(s, focal, random.Random(seed))) in law


def test_impossible_panels():
    for regime, R in [("LOO-WOR", 4), ("SI-WOR", 5)]:
        with pytest.raises(ValueError):
            pools.State(4, 2, R, regime)
    assert pools.State(4, 2, 6, "LOO-WR").R == 6
    assert {s.M for s in pools.sweep()} == {4, 8, 16, 32}


def candidates():
    return [
        dict(
            id=str(i),
            text=f"trace {i}",
            correct=i < 8,
            cluster="right" if i < 8 else "mode" if i < 17 else str(i),
        )
        for i in range(25)
    ]


def test_displayed_concentration_and_eligibility():
    bank = candidates()
    gen = random.Random(55)
    for k, R in [(3, 3), (3, 6), (6, 6)]:
        for y in (True, False):
            t, (c, d) = pools.concentration(bank, R, k, gen, y)
            assert t not in c + d and all(
                len({v["text"] for v in panel}) == R for panel in (c, d)
            )
            assert {v["id"] for v in c if v["correct"]} == {
                v["id"] for v in d if v["correct"]
            }
            assert len({v["cluster"] for v in c if not v["correct"]}) == 1
            assert len({v["cluster"] for v in d if not v["correct"]}) == k
    small = pools.State(4, 3, 3)
    large = pools.State(16, 12, 3)
    assert pools.common_ids({"a": bank, "b": bank[:12]}, [small, large]) == ["a"]
    assert not pools.eligible(bank[:2] * 10, pools.State(4, 0, 3))
    with pytest.raises(ValueError):
        pools.concentration(bank[:12], 6, 6, gen)


def test_natural_counts_equivalence_and_plurality():
    item = dict(id="i", domain="math", gold="1")
    b = pools.analyze_bank(
        item,
        [
            {"text": s}
            for s in [r"\boxed{0.5}", r"\boxed{\frac{1}{2}}", "Final: 1", "no answer"]
        ],
    )
    r = pools.natural_stats(b)
    assert (
        r["q0_nat"],
        r["distinct_wrong_answers"],
        r["modal_wrong_share"],
        r["unclassified_wrong"],
    ) == (0.75, 1, 2 / 3, 1)
    assert b[0]["cluster"] == b[1]["cluster"] == pools.plurality(b)
    assert pools.plurality([dict(cluster="b"), dict(cluster="a")]) == "a"


def test_exact_witness_and_absorbing_states():
    laws = [{F(1, 2): 1}] * 2 + [{F(1, 4): F(1, 2), F(3, 4): F(1, 2)}] * 2
    assert certify.exact_operator([1, 1, 0, 0], laws) == F(1, 60)
    assert certify.exact_operator(
        [1, 1, 0, 0], [{0: F(1, 2), 1: F(1, 2)}] * 2 + [{1: 1}, {0: 1}]
    ) == -F(1, 12)
    assert certify.next_share([1, 0], [0, 0]) == 0.5
    assert certify.exact_operator([1, 1], [{0: 1}] * 2) == 0
    bank = candidates()[:4]
    assert pools.resample(bank, [0] * 4, random.Random(1)) == bank
    assert pools.resample(bank, [1, 0, 0, 0], random.Random(1)) == [bank[0]] * 4


def test_mobius_endpoint_and_covariance():
    rng = random.Random(135)
    for _ in range(80):
        y = [True, True, False, False]
        w = [rng.random() for _ in y]
        u = [max(0.02, rng.random()) for _ in y]
        a = rng.uniform(0.01, 0.99)
        endpoint = certify.endpoint_max(y, w, u, a)
        exact = max(
            certify.next_share(y, [(1 - t) * p + t * b for p, b in zip(w, u)]) - 0.5
            for t in np.linspace(a, 1, 101)
        )
        assert abs(endpoint - exact) < 1e-15
    s = certify.stratification(
        {
            "A": [
                dict(wrong=[1, 1, 0, 0], weights=[0.5, 0.5, a, b])
                for a, b in itertools.product([0.25, 0.75], repeat=2)
            ],
            "B": [
                dict(wrong=[1, 0, 0, 0], weights=[0, 0, 0, 0]),
                dict(wrong=[1, 0, 0, 0], weights=[0.8, 0.9, 0.1, 0.3]),
            ],
        }
    )
    assert (
        abs(s["stratified_drift"] - s["reconstructed_drift"]) < 1e-15
        and abs(s["pooled_lhs"] - s["pooled_numerator"]) < 1e-15
    )
    assert s["within_cov"] != 0 and s["between_cov"] != 0


def cal_rows(z=1, balance=0):
    return [
        dict(
            id=i,
            fold="cal1",
            k=k,
            R=6,
            correct=c,
            peer=(balance if k else z * (2 * c - 1)),
            blind=(balance if k else z * (2 * c - 1)),
        )
        for i in range(8)
        for c in (False, True)
        for k in (0, 3)
    ]


def test_freeze_and_transforms():
    a = scoring.freeze(cal_rows())
    assert a["peer"]["tau"] == 0 and a["peer"]["beta"] == 2
    assert scoring.fit(cal_rows(0), "peer")["beta"] == 0.5
    fallback = scoring.fit(cal_rows(100), "peer")
    assert fallback["saturation_fallback"] and fallback["beta"] == 0.5
    with pytest.raises(ValueError):
        scoring.fit(cal_rows() + [dict(cal_rows()[0], fold="test")], "peer")
    with pytest.raises(ValueError):
        scoring.fit([r for r in cal_rows() if r["correct"] or r["k"]], "peer")
    v = dict(
        wrong=[True, False], peer=[-2.0, 3.0], blind=[-1000.0, 1.0], verdict=[None, 1]
    )
    w = scoring.weights(v, a)
    u = scoring.weights(v, a, alpha=1)
    assert u[0] == 0.02 and all(0 < j < 1 for j in w)
    assert scoring.weights(v, a, "vf") == [0, 1] and scoring.weights(v, a, "hard") == [
        0,
        1,
    ]
    assert scoring.weights(v, a, alpha=0.25) == [
        0.75 * x + 0.25 * y for x, y in zip(w, u)
    ]
    assert "Peer proposals" not in scoring.judge_text({"question": "q"}, {"text": "c"})
    assert (
        scoring.verdict("Verdict: INVALID\nwhy") == 0
        and scoring.verdict("reason\nVerdict: VALID") is None
    )


def test_weighted_max_literal_and_spending_order():
    if len(ROOT.parents) > 4 and (ROOT.parents[4] / "refine-logs" / "betting_power_audit.py").exists():
        source = (ROOT.parents[4] / "refine-logs" / "betting_power_audit.py").read_text()
        file = Path(certify.__file__).read_text()
        fn = lambda s: ast.get_source_segment(
            s,
            next(
                n
                for n in ast.parse(s).body
                if isinstance(n, ast.FunctionDef) and n.name == "ws_hedged_max_ci"
            ),
        )
        assert fn(source) == fn(file)
    xs = [0.1, 0.4, 0.9, 0.3] * 60
    lo, hi = certify.ws_hedged_max_ci(xs, 0.05 / 6)
    assert 0 < lo < np.mean(xs) < hi < 1
    costs = dict(a=20, b=35, c=15, d=12)
    rows = [[0.1, 0.99], [0.12, 0.96]] * 12
    design = dict(
        strata=["s"] * len(rows),
        population_weights={"s": 1.0},
        recruitment={"passed": True},
    )
    assert certify.spending_gate(rows, 0.75, 0.75, costs, trials=3, **design)["passed"]
    assert not certify.spending_gate(
        [r[::-1] for r in rows], 0.75, 0.75, costs, trials=3, **design
    )["passed"]
    assert not certify.spending_gate(
        rows, 0.75, 0.75, costs | {"a": 31}, trials=3, **design
    )["passed"]
    with pytest.raises(ValueError):
        certify.spending_gate(rows, 0.5, 0.75, costs, **design)
    with pytest.raises(ValueError):
        certify.spending_gate(
            rows, 0.75, 0.75, costs, columns=("y_collapsing", "y_correcting"), **design
        )


class CPUFixture:
    """A deterministic test instrument. Only the integration test passes it into Study."""

    neutral = False

    def __init__(self, model):
        self.model = model

    def scores(self, texts):
        out = []
        for t in texts:
            target = t.split("Candidate solution:\n")[1].split("\n")[0]
            good = "GOOD" in target
            peers = re.findall(r"Peer \d+: ([^\n]+)", t)
            s = 0.0 if self.neutral else (1.6 if good else -1.6)
            if good and peers and all("BAD" in p for p in peers):
                s = -3.0
            if self.neutral:
                s = 0.0
            out.append(dict(prompt=t, score=s))
        return out

    def generate(self, texts, seeds, kind, n=1, max_tokens=None):
        grouped = []
        for text in texts:
            wrongkk = ["NNNN", "NKNN", "NNKN", "NNNK", "KNNN", "KKNK", "NKKK", "KNKK"]

            def completion(i):
                if kind == "vf":
                    return (
                        "Verdict: VALID"
                        if "GOOD" in text.rsplit("Candidate solution:", 1)[-1]
                        else "Verdict: INVALID"
                    )
                if kind == "refinement":
                    return r"Fresh answer: \boxed{17}"
                good = i < 12
                if kind == "math":
                    ans = "17" if good else str(33 if i < 20 else 70 + i)
                else:
                    ans = "KKNN" if good else wrongkk[0 if i < 20 else i % len(wrongkk)]
                    if "all 5 people" in text:
                        ans += "N"
                return (
                    "GOOD" if good else "BAD"
                ) + f" distinct rationale {i}\nFinal: {ans}"

            grouped.append(
                [
                    dict(text=completion(i), finish="stop", tokens=14, index=i)
                    for i in range(n)
                ]
            )
        return grouped


def fixture_study(root, neutral=False, n=12, backend=None, cal1_n=None, test_n=None):
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    files = {}
    for domain in ("kk", "math"):
        for fold in data.FOLDS:
            count = 0 if fold == "test_supplement" and domain == "kk" else n
            if fold == "cal1" and cal1_n is not None:
                count = cal1_n
            if fold == "test" and test_n is not None:
                count = test_n
            rows = []
            for i in range(count):
                arity = 4 + i % 2
                row = dict(
                    domain=domain,
                    id=f"{domain}/{fold}/{i}",
                    question=f"Fixture {domain} {fold} {i}",
                    stratum=str(arity if domain == "kk" else 2 + i % 4),
                    gold="17" if domain == "math" else "KKNN" + "N" * (arity - 4),
                )
                if domain == "kk":
                    row["n"] = arity
                rows.append(row)
            path = inputs / f"{domain}_{fold}.jsonl"
            write_rows(path, rows)
            files[path.name] = dict(
                sha256=digest(path.read_bytes()),
                n=len(rows),
                strata=dict(Counter(r["stratum"] for r in rows)),
            )
    dump(inputs / "splits_manifest.json", dict(folds=files))

    class Fixture(CPUFixture):
        pass

    Fixture.neutral = neutral
    return Study(
        inputs,
        root / "runs",
        backend=backend or Fixture,
        fixture=True,
        target=n,
        trials=4,
    )


def test_stopped_e2e_never_opens_cal2_or_test(tmp_path):
    s = fixture_study(tmp_path, neutral=True)
    old = s.rows

    def protected(d, f):
        assert f == "cal1"
        return old(d, f)

    s.rows = protected
    r = stage_a.run(s)
    assert not r["passed"] and not r["cal2_opened"]
    assert load(s.work / "cal1_spending_gate.json")["fixture"]
    assert load(s.work / "frozen_predictions.json")["phase"] == "cal1_gate_failed"
    with pytest.raises(ValueError):
        s.require_cert()


def test_score_suffix_cache_and_verdict_stop(tmp_path):
    class Tok:
        def encode(self, s, add_special_tokens=False):
            return list(s.encode())

    class Engine:
        def generate(self, jobs, params, use_tqdm=False):
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            token_ids=p["allowed_token_ids"],
                            logprobs=[
                                {
                                    p["allowed_token_ids"][0]: SimpleNamespace(
                                        logprob=-0.25
                                    )
                                }
                            ],
                        )
                    ]
                )
                for p in params
            ]

    result = scoring.complete_strings(
        Engine(), Tok(), ["native chat\n"], lambda **kw: kw
    )[0]
    assert result["valid"]["total"] == -1.25 and result["score"] == 0.5
    c = Cache(tmp_path / "c.sqlite", CPUFixture("qwen"))
    p = scoring.judge_text({"question": "q"}, {"text": "GOOD"})
    assert c.fetch("score", [p, p]) == c.fetch("score", [p, p])
    assert c.db.execute("select count(*) from outputs").fetchone()[0] == 1
    c.close()


def test_pod_identity_and_no_network_plan(tmp_path, monkeypatch):
    for stage, cap in {"a": 28, "b": 45, "c": 25, "d": 20}.items():
        assert (
            stage_name(stage) == "jmlr4-s2" + stage + ("-v2" if stage == "a" else "")
            and certify.CAPS[stage] == cap
        )
    with pytest.raises(ValueError):
        stage_name("unrelated")
    p = Pod("a", tmp_path / "attempt", tmp_path)
    dump(p.folder / "pod.json", dict(id="own", stage="a", name=p.name, start=0, rate=1))
    monkeypatch.setattr(p, "cli", lambda *args: {"id": "own", "name": "unrelated"})
    with pytest.raises(ValueError):
        p.owned()
    monkeypatch.setattr(p, "inventory", lambda: [dict(id="own", name=p.name)])
    with pytest.raises(ValueError):
        p.remove()
    assert not (p.folder / "terminated.json").exists()


def test_natural_zero_and_endpoint_zero_weights():
    bank = [dict(text="a", correct=False, cluster="1", id="a", status="graded")]
    assert (
        pools.natural_stats(bank)["all_wrong"]
        and pools.natural_stats(bank)["q0_nat"] == 1
    )
    assert certify.endpoint_max(
        [True, False], [0, 0], [0.2, 0.8], 0.5
    ) == pytest.approx(-0.3)
    with pytest.raises(ValueError):
        certify.endpoint_max([True, False], [0, 0], [0.2, 0], 0.5)


def test_exact_head_to_head_complete_and_missing_cells():
    cal = scoring.freeze(cal_rows())
    data = [
        dict(
            id=str(i),
            M=4,
            R=1,
            q=0.5,
            wrong=[True, True, False, False],
            peer=[2, 2, -2, -2],
            blind=[0] * 4,
            k=[0, 1, 0, 1],
        )
        for i in range(6)
    ]
    r = certify.head_to_head(data, cal)
    assert (
        r["finite"] == pytest.approx(r["mean_field"]) and r["prescription"] == "agree"
    )
    data[0]["k"] = [0] * 4
    u = certify.head_to_head(data[:1], cal)
    assert u["mean_field"] is None and u["prescription"] == "unidentified_mean_field"


def test_repeated_panels_hold_and_resampling(tmp_path):
    s = fixture_study(tmp_path)
    with s.session("hermes") as c:
        items, banks = s.banks("kk", "cal1", "hermes", c)
        state = pools.State(4, 3, 3)
        start = initial(items, banks, state)
        v = observe(items, start, state, c, ("step", 0, 0))
        cal = scoring.freeze(cal_rows())
        cal["peer"]["tau"] = 999
        h = trajectory(items, start, state, c, cal, rule="hard")
        assert len(h) == 4 and all(
            r["empty"] == "mixed" and r["new"] == r["slots"] for step in h for r in step
        )
        assert all(
            a["peer"] == b["peer"] and a["panels"] == b["panels"]
            for a, b in zip(v, h[0])
        )


def test_cal2_positive_fixture_and_all_downstream_workers(tmp_path, monkeypatch):
    # One isolated model-family route suffices for exercising the same worker entry points.
    monkeypatch.setattr(stage_a, "MODELS", {"qwen": None})
    monkeypatch.setattr(heldout, "MODELS", {"qwen": None})
    s = fixture_study(tmp_path, n=200, cal1_n=80, test_n=8)
    r = stage_a.run(s)
    assert r["passed"] and r["cal2_opened"]
    frozen = load(s.work / "frozen_predictions.json")
    assert set(frozen["families"]) == {"qwen/kk", "qwen/math"}
    for result in frozen["families"].values():
        assert (
            len(result["bounds"]) == 6
            and result["P3"]
            and (result["P1"] or result["P2"])
        )
        for comp in result["comparison"].values():
            assert comp["same_frame_interventional_mf"] is not None
    for phase in ("b", "c", "d"):
        outputs = heldout.run(s, phase)
        assert {
            "qwen/kk/standalone",
            "qwen/math/standalone",
            "qwen/math/combined",
        } == set(outputs)
        assert (
            outputs["qwen/math/standalone"]["n"] == 8
            and outputs["qwen/math/combined"]["n"] == 200
        )
    cf = load(s.work / "vf_frozen_predictions.json")
    assert cf["families"]["qwen/math"]["corr"]["K"] == 2
    b = load(s.family("qwen", "math") / "stage_b" / "combined" / "results.json")
    c = load(s.family("qwen", "math") / "stage_c" / "combined" / "results.json")
    d = load(s.family("qwen", "math") / "stage_d" / "combined" / "results.json")
    assert b["joint_target"] and "confirmation" in b and "6/6" in b["concentration"]
    for role in ("corr", "coll", "si"):
        row = b["confirmation"][role]
        for method in ("finite", "mean_field", "interventional_mf"):
            prediction = row[method + "_prediction"]
            assert row[method + "_error"] == (
                pytest.approx(abs(prediction - row["drift"]))
                if prediction is not None
                else None
            )
    for cell in b["concentration"].values():
        ids = cell["selected_ids"]
        assert (
            ids == cell["jointly_eligible"]
            and set(ids) <= set(cell["ordered_intersection"])
            and len(ids) == min(200, len(cell["ordered_intersection"]))
        )
        assert (
            ids
            == cell["p1_on_same_ids"]["corr"]["ids"]
            == cell["p1_on_same_ids"]["coll"]["ids"]
        )
    for bound in [
        b["confirmation"]["corr"],
        b["confirmation"]["si"],
        c["coll"],
        d["adverse"]["endpoint"],
    ]:
        frame = load(s.family("qwen", "math") / "stage_b" / "combined" / "frame.json")
        assert bound["population_weights"] == frame["population_weights"]
        assert set(bound["strata"]) == {"MATH-500", "supplement"}
        assert all(x["K"] == 2 * bound["K"] for x in bound["strata"].values())
    assert cf["families"]["qwen/math"]["corr"]["population_weights"] == {"natural": 1.0}
    assert all(
        "arm_screen" in g
        for g in load(s.work / "cal1_spending_gate.json")["families"].values()
    )
    assert c["open_pool_transfer"]["n"] == 200 and "corr_neutral" in c["tracks"]
    assert (
        "corrections_lost" in d["natural"]["tracks"]["1.0"]
        and d["adverse"]["endpoint"]["K"] == 6
    )


def test_mock_cleanup_order_and_receipt(tmp_path, monkeypatch):
    import time

    p = Pod("b", tmp_path / "logs" / "s2b" / "attempt-001", tmp_path)
    now = time.time()
    dump(
        p.folder / "pod.json",
        dict(
            id="unit", stage="b", name=p.name, start=now - 1, rate=2, delete_by=now + 60
        ),
    )
    dump(p.folder / "ssh.json", dict(id="unit", ip="unused", port=22, key="/unused"))
    calls = []
    monkeypatch.setattr(p, "rsync", lambda *a, **k: calls.append("sync"))
    monkeypatch.setattr(p, "checkpoint", lambda deadline: calls.append("sync"))
    monkeypatch.setattr(p, "remove", lambda: calls.append("terminate"))
    rec = p.finish()
    assert calls == ["sync", "sync", "terminate"] and rec["absent"] and rec["synced"]
    assert load(tmp_path / "logs" / "terminated.json") == rec


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-dir", required=True, type=Path)
    options = parser.parse_args()
    root = options.dry_run_dir.resolve()
    s = fixture_study(root, n=200, cal1_n=80, test_n=8)
    s.trials = 400
    result = stage_a.run(s)
    assert result["passed"] and result["fixture"] and result["n_target"] == 200
    print(json.dumps(result, indent=2))


@pytest.mark.parametrize("model", ["qwen", "hermes"])
def test_pinned_real_chat_template_and_suffix_boundary(model):
    from transformers import AutoTokenizer

    folder = ROOT / "inputs" / "tokenizers" / model
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    manifest = load(ROOT / "inputs" / "splits_manifest.json")
    assert manifest["model_revisions"][model] == list(scoring.MODELS[model])
    for f in folder.iterdir():
        assert (
            digest(f.read_bytes())
            == manifest["tokenizer_sha256"][str(f.relative_to(ROOT))]
        )
    for item in ({"question": "Solve 1+1."}, {"question": "Find A, B, C, D."}):
        t = {"text": "Candidate answer: 2"}
        for peers in (None, [t]):
            text = scoring.judge_text(item, t, peers)
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prefix = tok.encode(prompt, add_special_tokens=False)
            assert text in prompt and ("Peer proposals" in prompt) == (
                peers is not None
            )
            for label in ("VALID", "INVALID"):
                both = tok.encode(prompt + label, add_special_tokens=False)
                assert (
                    both[: len(prefix)] == prefix
                    and tok.decode(both[len(prefix) :]) == label
                )


def test_actual_verdict_generation_arguments():
    cfg = []

    class Fake:
        def generate(self, prompts, params, use_tqdm):
            cfg.extend(params)
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text="Verdict: INVALID",
                            token_ids=[1, 2],
                            finish_reason="stop",
                            index=0,
                        )
                    ]
                )
            ]

    runner = scoring.Native.__new__(scoring.Native)
    runner.engine = Fake()
    runner.params = lambda **kwargs: kwargs
    runner.tokenizer = SimpleNamespace(
        encode=lambda t, add_special_tokens: list(t.encode())
    )
    runner.chat = lambda t: t
    out = runner.generate(["question"], [123], "vf")
    assert out[0][0]["text"] == "Verdict: INVALID" and cfg[0]["max_tokens"] == 24
    assert "Verdict: VALID" in cfg[0]["stop"] and cfg[0]["include_stop_str_in_output"]
    assert scoring.verdict("\nVerdict: VALID") is None


def test_real_narrative_grading_timeout_boundary():
    item = dict(domain="math", gold="13")
    assert grader.grade(item, "Therefore, he needs 13 years.")["correct"]
    assert not grader.grade(item, "Therefore, he needs 13 years.", finished=False)[
        "correct"
    ]
    assert not grader.grade(item, r"Thus, the answer is \sqrt{13}.")["correct"]


def test_singular_and_saturated_predictions_and_strata():
    rule = scoring.freeze([dict(r, blind=r["blind"] + 10) for r in cal_rows()])
    assert rule["blind"]["tau"] == 10 and rule["peer"]["tau"] == 0
    assert 0 < scoring.sigmoid(-10000) < 1 and 0 < scoring.sigmoid(10000) < 1
    interval = certify.stratified_ci(
        [0.1] * 20 + [0.9] * 20, 0.5, ["a"] * 20 + ["b"] * 20, 6
    )
    assert interval["strata"]["a"]["K"] == 12 and interval["drift"] == pytest.approx(0)


def test_guarded_planner_does_not_touch_provider(monkeypatch, capsys):
    import pod_stage2

    def offline(*a, **k):
        raise AssertionError("provider call in offline plan")

    monkeypatch.setattr(Pod, "cli", offline)
    for stage in ("a", "b", "c", "d"):
        monkeypatch.setattr(sys, "argv", ["pod_stage2.py", stage])
        pod_stage2.main()
        result = json.loads(capsys.readouterr().out)
        assert result == dict(
            stage=stage,
            name=stage_name(stage),
            cap_usd={"a": 28, "b": 48, "c": 15, "d": 18}[stage],
            action="plan only",
        )


def test_exact_pod_deletion_scope(tmp_path, monkeypatch):
    p = Pod("a", tmp_path / "logs" / "s2a" / "attempt-001", tmp_path)
    dump(
        p.folder / "pod.json", dict(id="unit", name=p.name, stage="a", rate=2, start=0)
    )
    seen = []
    deleted = []

    def cli(*args):
        seen.append(args)
        if args[:2] == ("pod", "list"):
            assert args == ("pod", "list", "--all")
            return [] if deleted else [{"name": p.name, "id": "unit"}]
        assert args == ("pod", "get", "unit")
        if deleted:
            from pod_stage2 import PodNotFound

            raise PodNotFound("unit")
        return {"name": p.name, "id": "unit"}

    monkeypatch.setattr(p, "cli", cli)
    monkeypatch.setattr(p, "command", lambda a, **kw: deleted.append(a))
    p.remove()
    assert deleted == [["runpodctl", "pod", "delete", "unit"]] and seen[-1][:2] == (
        "pod",
        "list",
    )


def test_standalone_test_keeps_supplement_sealed(tmp_path):
    s = fixture_study(tmp_path, n=12)
    dump(
        s.work / "frozen_predictions.json",
        dict(fixture=True, passed=True, families={"qwen/math": {"passed": True}}),
    )
    original = s.rows

    def only_test(d, f):
        assert f == "test", "standalone frame is already sufficient"
        return original(d, f)

    s.rows = only_test
    with s.session("qwen") as cache:
        result = s.test_populations(
            "qwen", "math", cache, [pools.State(4, 3, 3), pools.State(8, 6, 3)]
        )
    assert list(result) == ["standalone"] and len(result["standalone"][2]) == 12


def test_refuse_exhausted_stage_budget_before_create(tmp_path, monkeypatch):
    p = Pod("a", tmp_path / "attempt", tmp_path)
    called = []
    monkeypatch.setattr(p, "inventory", lambda: [])

    def catalog(*args):
        called.append(args)
        assert args == ("gpu", "list")
        return [
            {
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "stockStatus": "High",
                "securePricePerHr": 2.19,
            }
        ]

    monkeypatch.setattr(p, "cli", catalog)
    with pytest.raises(ValueError):
        p.create(0.01)
    assert (
        called == [("gpu", "list")]
        and not (p.folder / "create_requested.json").exists()
    )


def test_stage4_audit_uses_distinct_problem_ids(tmp_path):
    c = Cache(tmp_path / "test.sqlite", CPUFixture("qwen"))
    texts = [
        scoring.judge_text(
            {"question": q}, {"text": "GOOD"}, [{"text": "BAD " + str(i)}]
        )
        for q in ("q1", "q2")
        for i in range(4)
    ]
    c.fetch("score", texts, item_ids=["i1"] * 4 + ["i2"] * 4)
    unique = list(c.audit_scores())
    assert len(unique) == 2 and {r["item_id"] for r in unique} == {"i1", "i2"}
    c.close()


@pytest.mark.parametrize(
    "fold,index,complete,partial",
    [
        ("cal1", "math/intermediate_algebra/train/75", "-2x-1, 2x+1", "-2x-1"),
        ("cal2", "math/precalculus/train/471", r"\pm 4", "4"),
        (
            "test_supplement",
            "math/precalculus/test/108",
            r"105^\circ,30^\circ,45^\circ",
            r"105^\circ",
        ),
        (
            "test_supplement",
            "math/intermediate_algebra/test/409",
            r"-\frac34,-\frac32",
            r"-\frac34",
        ),
        (
            "test_supplement",
            "math/intermediate_algebra/test/516",
            "10879,-10879",
            "10879",
        ),
    ],
)
def test_actual_multicomponent_references(fold, index, complete, partial):
    x = next(
        x for x in records(ROOT / "inputs" / f"math_{fold}.jsonl") if x["id"] == index
    )
    assert len(x["gold_components"]) >= 2
    assert grader.grade(x, r"\boxed{" + complete + "}")["correct"]
    assert not grader.grade(x, r"\boxed{" + partial + "}")["correct"]
    assert not grader.grade(x, "Final: " + complete + ", 999")["correct"]


def test_complete_multibox_audit():
    audit = load(ROOT / "inputs/multibox_audit.json")
    assert (
        len(audit) == 53
        and sum(x["classification"] == "required answer components" for x in audit) == 7
    )
    assert len({x["id"] for x in audit}) == len(audit)
    for r in audit:
        item = next(
            x
            for x in records(ROOT / "inputs" / ("math_" + r["fold"] + ".jsonl"))
            if x["id"] == r["id"]
        )
        assert item["gold"] == r["gold"]
    x = records(ROOT / "inputs/math_cal1.jsonl")[21]
    assert (
        grader.grade(x, r"\boxed{12}")["correct"]
        and not grader.grade(x, r"\boxed{144}")["correct"]
    )


@pytest.mark.parametrize(
    "gold,text,ok",
    [
        ("17", "Thus, fewer than 17 are possible", False),
        ("1", "Thus, 1 + 1", False),
        ("5", "Work: " + r"\boxed{5}" + "\nFinal: 7", False),
        ("7", r"\boxed{5}" + "\nFinal: 7", True),
        ("22", r"\boxed{2²}", False),
        ("4", r"\boxed{2²}", True),
        ("22", r"\boxed{22}", True),
    ],
)
def test_reviewer_grader_reproductions(gold, text, ok):
    assert grader.grade({"domain": "math", "gold": gold}, text)["correct"] is ok


def test_stratified_certificate_controls_decisions(monkeypatch):
    levels = [
        (str(j), x) for j, x in enumerate((0.70, 0.72, 0.73, 0.74)) for _ in range(60)
    ]
    random.Random(0).shuffle(levels)
    labels = [s for s, _ in levels]
    ys = [x for _, x in levels]
    weights = {s: 0.25 for s in labels}
    bound = certify.stratified_ci(ys, 0.75, labels, 6, weights)
    assert bound["ci"][1] == pytest.approx(0.0278, abs=0.0001)
    assert certify.drift_ci(ys, 0.75, 6)["ci"][1] == pytest.approx(-0.0147, abs=0.0001)
    assert not bound["ci"][1] < 0

    def vec(M, q, regime, y, i):
        wrong = [True] * int(M * q) + [False] * (M - int(M * q))
        return dict(
            id=str(i),
            M=M,
            R=3,
            q=q,
            regime=regime,
            wrong=wrong,
            peer=[y / sum(wrong) if b else (1 - y) / wrong.count(False) for b in wrong],
            blind=[0.5] * M,
            k=[0] * M,
        )

    by = {
        k: [vec(M, q, r, v if k == "c" else 0.98, i) for i, v in enumerate(ys)]
        for k, M, q, r in [
            ("c", 8, 0.75, "LOO-WR"),
            ("w", 4, 0.75, "LOO-WR"),
            ("si", 4, 0.75, "SI-WR"),
            ("s", 4, 0.5, "LOO-WR"),
        ]
    }
    monkeypatch.setattr(
        certify,
        "weights",
        lambda v, cal, rule="soft", alpha=0: v["peer"] if alpha == 0 else v["blind"],
    )
    output = certify.certify_family(
        by,
        {},
        dict(corr="c", coll="w", si="si", second="s", fail=0, safe=0.5),
        n=len(labels),
        strata={str(i): s for i, s in enumerate(labels)},
        population_weights=weights,
    )
    assert output["P1"] and output["bounds"]["P1_corr"]["ci"] == pytest.approx(
        certify.drift_ci(ys, 0.75, 6)["ci"]
    )
    assert all(
        set(b["level_diagnostics"]) == set(weights) for b in output["bounds"].values()
    )


def test_stratified_power_preserves_pairs_quotas_and_recruitment():
    costs = dict(a=2, b=2, c=2, d=2)
    vals = [(0.70, 0.98), (0.72, 0.98), (0.73, 0.98), (0.74, 0.98)]
    rows = [p for p in vals for _ in range(15)]
    labels = [str(j) for j in range(4) for _ in range(15)]
    weights = dict.fromkeys(labels, 0.25)
    ok = dict(passed=True)
    result = certify.spending_gate(
        rows,
        0.75,
        0.75,
        costs,
        trials=3,
        strata=labels,
        population_weights=weights,
        recruitment=ok,
    )
    assert result["joint_pass_prob"] == 1 and result["n_target"] == 200
    y = stage_a.quota_yield(
        {"4": 60, "5": 60}, {"4": 1, "5": 1}, {"4": 160, "5": 160}, 240
    )
    assert not y["passed"] and y["projected_total"] < 6
    r = certify.spending_gate(
        [(0.05, 1)] * 2,
        0.75,
        0.75,
        costs,
        trials=2,
        strata=["4", "5"],
        population_weights={"4": 0.5, "5": 0.5},
        recruitment=y,
    )
    assert r["joint_pass_prob"] == 1 and not r["passed"]
    assert stage_a.quota_yield(
        {"a": 40, "b": 40}, {"a": 40, "b": 15}, {"a": 160, "b": 160}, 200
    )["passed"]


@pytest.mark.parametrize("model", ["qwen", "hermes"])
def test_native_engine_inputs_all_paths(model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        ROOT / "inputs" / "tokenizers" / model, local_files_only=True
    )
    runner = scoring.Native.__new__(scoring.Native)
    runner.tokenizer = tok
    runner.params = lambda **k: k
    runner.model = model
    calls = []

    class Recorder:
        def generate(self, ps, opts, use_tqdm):
            calls.extend(zip(ps, opts))
            out = []
            for req, o in zip(ps, opts):
                assert set(req) == {"prompt_token_ids"} and isinstance(
                    req["prompt_token_ids"], list
                )
                t = o.get("allowed_token_ids", [9])[0]
                out.append(
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                token_ids=[t],
                                text="test",
                                finish_reason="stop",
                                index=0,
                                logprobs=[{t: SimpleNamespace(logprob=-2.0)}],
                            )
                        ]
                    )
                )
            return out

    runner.engine = Recorder()
    p = "Peer problem example"
    canonical = tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True
    )
    for kind in ("kk", "math", "vf", "refinement"):
        runner.generate([p], [7], kind)
        assert calls[-1][0]["prompt_token_ids"] == canonical
    before = len(calls)
    r = runner.scores([p])[0]
    for req, opt in calls[before:]:
        assert req["prompt_token_ids"][: len(canonical)] == canonical
        assert opt["logprobs"] == 0
    if model == "hermes":
        assert canonical[:2] == [128000, 128039] and canonical.count(128000) == 1
    assert r["valid"]["total"] == -2 * len(r["valid"]["token_ids"])


def test_shared_p1_panel_frame_before_truncation():
    states = [pools.State(4, 3, 3), pools.State(8, 6, 3)]
    bank = candidates()
    items = [dict(id=str(i), domain="math", stratum="4") for i in range(6)]
    banks = {i["id"]: bank for i in items}
    banks["0"] = [dict(c, cluster="same") for c in bank]
    banks["2"] = bank[:12]
    frame, selected = heldout.concentration_frame(items, banks, states, 6, 6, 2)
    assert [x["id"] for x in frame] == ["1", "3", "4", "5"] and [
        x["id"] for x in selected
    ] == ["1", "3"]
    bank = [dict(c, cluster=None) if c["id"] == "24" else c for c in bank]
    patterns = []
    for i in range(20):
        t, (a, b) = pools.concentration(bank, 6, 3, random.Random(i), False)
        assert t["cluster"] is not None and {v["id"] for v in a if v["correct"]} == {
            v["id"] for v in b if v["correct"]
        }
        patterns.append([v["correct"] for v in a] != [v["correct"] for v in b])
    assert any(patterns)


def test_natural_pool_preserves_multiplicity():
    bank = [
        dict(
            id=str(i),
            text="same" if i < 7 else "other",
            cluster="a" if i < 7 else "b",
            correct=i == 7,
        )
        for i in range(8)
    ]
    result = pools.natural_pool(bank, 8, random.Random(9))
    assert len({c["id"] for c in result}) == 8 and len(pools.distinct(result)) == 2
    assert (
        sum(not c["correct"] for c in result) / 8 == 7 / 8
        and pools.plurality(result) == "a"
    )


def test_ambiguous_create_reconciles_original_token_without_reissue(
    tmp_path, monkeypatch
):
    import shutil, subprocess
    import pod_stage2 as pods

    root = tmp_path
    (root / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "pod_deadline.py", root / "scripts")
    p = Pod("a", root / "logs" / "s2a" / "attempt-001", root)
    inventory = [{"name": "other", "id": "preexisting"}]
    creates = []
    monkeypatch.setattr(p, "inventory", lambda: list(inventory))
    monkeypatch.setattr(p, "arm_watchdog", lambda: None)

    def provider(*args):
        if args == ("gpu", "list"):
            return [dict(gpuId=pods.GPU, securePricePerHr=2.19, stockStatus="High")]
        assert args[:2] == ("pod", "create")
        intent = load(p.folder / "create_requested.json")
        assert (
            intent["before_ids"] == ["preexisting"]
            and intent["token"] in intent["name"]
        )
        assert (
            json.loads(args[args.index("--env") + 1])["S2_REQUEST_NAME"]
            == intent["name"]
        )
        assert (
            "/start.sh" in json.loads(args[args.index("--docker-args") + 1])["cmd"][-1]
        )
        creates.append(args)
        inventory.extend(
            [
                dict(id="not-ours", name="jmlr4-s2a-unrelated"),
                dict(id="created-id", name=intent["name"], costPerHr=2.19),
            ]
        )
        raise subprocess.TimeoutExpired("mock create", 60)

    monkeypatch.setattr(p, "cli", provider)
    meta = p.create(30)
    assert meta["id"] == "created-id" and meta["stop_at"] < meta["delete_by"]
    assert p.create(30)["id"] == "created-id" and len(creates) == 1
    inventory[:] = [
        dict(id="preexisting", name=meta["name"]),
        dict(id="different", name="jmlr4-s2a-unrelated"),
    ]
    assert p.reconcile() is None
    with pytest.raises(RuntimeError, match="unresolved"):
        p.create(30)
    assert len(creates) == 1


def test_deletion_verifies_both_id_not_found_and_full_inventory(tmp_path, monkeypatch):
    import pod_stage2 as pods

    p = Pod("b", tmp_path / "a", tmp_path)
    dump(p.folder / "pod.json", dict(name=p.name, id="unit", stage="b"))
    calls = []
    seen = iter(
        [{"name": p.name, "id": "unit"}, {"name": "renamed", "id": "unit"}, None, None]
    )

    def get(*args):
        calls.append(args)
        assert args == ("pod", "get", "unit")
        obj = next(seen)
        if obj is None:
            raise pods.PodNotFound("unit")
        return obj

    inventory = iter([[dict(id="unit", name="renamed")], []])
    monkeypatch.setattr(p, "cli", get)
    monkeypatch.setattr(p, "inventory", lambda: next(inventory))
    monkeypatch.setattr(p, "command", lambda args, **kw: calls.append(tuple(args)))
    monkeypatch.setattr(pods.time, "sleep", lambda n: None)
    p.remove()
    assert calls.count(("pod", "get", "unit")) == 4
    assert ("runpodctl", "pod", "delete", "unit") in calls


def test_boot_guard_survives_client_loss_and_remote_timeout(tmp_path, monkeypatch):
    import io
    import pod_deadline as guard

    for k, v in {
        "RUNPOD_POD_ID": "own",
        "RUNPOD_API_KEY": "fixture",
        "S2_REQUEST_NAME": "jmlr4-s2a-unit",
        "S2_DELETE_BY": "110",
        "S2_REQUEST_START": "100",
        "S2_REMAINING_USD": "2",
        "S2_RATE_CEILING": "3",
        "S2_DISK_HOURLY": ".04",
    }.items():
        monkeypatch.setenv(k, v)
    now = [100.0]
    requests = []
    monkeypatch.setattr(guard.time, "time", lambda: now[0])
    monkeypatch.setattr(guard.time, "sleep", lambda n: now.__setitem__(0, now[0] + n))

    class Reply(io.BytesIO):
        status = 204

    def api(req, timeout):
        assert req.full_url.endswith("/own")
        requests.append((req.get_method(), now[0]))
        return Reply(b'{"id":"own","name":"jmlr4-s2a-unit","cost":2.19}')

    monkeypatch.setattr(guard, "urlopen", api)
    (tmp_path / "stage2-delete-by").write_text("107")
    guard.main(tmp_path)
    assert (
        requests == [("GET", 100.0), ("GET", 107.0), ("DELETE", 107.0)]
        and (tmp_path / "stage2-budget-guard").read_text() == "own"
    )
    import subprocess

    d = tmp_path / "remote-logs"
    d.mkdir(exist_ok=True)
    # Expired setup exercises the real shell deadline without loading any GPU environment.
    script = (
        (ROOT / "scripts" / "remote.sh")
        .read_text()
        .replace('cd "/workspace/jmlr4-s2$stage"', 'cd "$MOCK_STAGE_ROOT"')
    )
    import os

    result = subprocess.run(
        ["bash", "-c", script, "remote.sh", "a", "2", "1"],
        cwd=tmp_path,
        env=dict(os.environ, MOCK_STAGE_ROOT=str(tmp_path)),
    )
    assert (
        result.returncode == 124 and (d / "stage_a.exit").read_text().strip() == "124"
    )


def test_poll_recovers_and_snapshots(tmp_path, monkeypatch):
    import pod_stage2 as pods

    p = Pod("a", tmp_path / "attempt", tmp_path)
    now = [0]
    calls = [0]
    snap = []
    monkeypatch.setattr(pods.time, "time", lambda: now[0])
    monkeypatch.setattr(pods.time, "sleep", lambda n: now.__setitem__(0, now[0] + n))

    def ssh(*args, **kwargs):
        calls[0] += 1
        if calls[0] in (1, 2, 10):
            raise RuntimeError("disconnected")
        return "0" if now[0] > 325 else ""

    monkeypatch.setattr(p, "ssh", ssh)
    monkeypatch.setattr(p, "checkpoint", lambda end: snap.append(now[0]))
    assert p.monitor({"stop_at": 400}) == "0" and len(snap) == 1 and snap[0] >= 300


@pytest.mark.parametrize("failed_transfer", [False, True])
def test_failed_kill_still_fetches_artifacts_before_delete(
    tmp_path, monkeypatch, failed_transfer
):
    import time

    p = Pod("c", tmp_path / "logs" / "s2c" / "attempt-1", tmp_path)
    dump(
        p.folder / "pod.json",
        dict(
            name=p.name,
            id="self",
            start=time.time(),
            rate=2,
            delete_by=time.time() + 120,
            stage="c",
        ),
    )
    dump(p.folder / "ssh.json", dict(id="self", ip="unused", port=22, key="unused"))
    events = []

    def kill(*a, **k):
        events.append("kill")
        raise RuntimeError("lost SSH")

    def pull(*a, **k):
        events.append("runs")
        if failed_transfer:
            raise RuntimeError("final transfer unavailable")

    monkeypatch.setattr(p, "ssh", kill)
    monkeypatch.setattr(p, "rsync", lambda *a, **k: events.append("logs"))
    monkeypatch.setattr(p, "checkpoint", pull)
    monkeypatch.setattr(p, "remove", lambda: events.append("delete"))
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda n: now.__setitem__(0, now[0] + n))
    r = p.finish(timed_out=True)
    assert (
        events[:3] == ["kill", "logs", "runs"]
        and events[-1] == "delete"
        and events.count("logs") == 1
        and events.count("runs") >= (2 if failed_transfer else 1)
        and r["synced"] == (not failed_transfer)
        and "kill:" in r["error"]
    )


def test_online_sqlite_snapshot_excludes_uncommitted_work(tmp_path):
    import sqlite3, checkpoint

    src = tmp_path / "runs"
    src.mkdir()
    dest = tmp_path / "copy"
    conn = sqlite3.connect(src / "qwen.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE rows(i)")
    conn.execute("INSERT INTO rows VALUES (1)")
    conn.commit()
    conn.execute("INSERT INTO rows VALUES (2)")
    checkpoint.backup(src, dest)
    with sqlite3.connect(dest / "qwen.sqlite") as reader:
        assert reader.execute("SELECT * FROM rows").fetchall() == [(1,)]
    conn.commit()
    checkpoint.backup(src, dest)
    conn.close()
    with sqlite3.connect(dest / "qwen.sqlite") as reader:
        assert reader.execute("SELECT * FROM rows").fetchall() == [(1,), (2,)]


def test_truncation_preflight_freezes_and_reuses_length(tmp_path):
    class Clipped(CPUFixture):
        def generate(self, ts, seeds, kind, n=1, max_tokens=None):
            groups = super().generate(ts, seeds, kind, n=n, max_tokens=max_tokens)
            if kind == "math" and max_tokens == 512:
                for rows in groups:
                    for c in rows[:8]:
                        c.update(finish="length", text="unfinished")
            return groups

    s = fixture_study(tmp_path, n=64, cal1_n=80, backend=Clipped)
    with s.session("qwen") as cache:
        frozen = stage_a.calibrate_length(s, "qwen", cache)
        assert frozen["max_tokens"] == 1024 and len(frozen["ids"]) == 40
        for lev, short in frozen["by_length_level"][512].items():
            long = frozen["by_length_level"][1024][lev]
            assert (
                short["ids"] == long["ids"]
                and short["clipped"] == 0.25
                and long["clipped"] == 0
            )
            assert short["complete_answer"] == 0.75 and long["complete_answer"] == 1
            assert short["joint_eligibility"].keys() == long["joint_eligibility"].keys()
        items, b = s.banks("math", "cal1", "qwen", cache)
        use = stage_a.measured_usage(cache)
        assert use["math:512"][0] == 40 * 32 and use["math:1024"][0] == 80 * 32
        assert all(r["finish"] == "stop" for x in items for r in b[x["id"]])


def test_cost_replay_counts_unique_keys_across_rules_and_stages():
    from costing import Replay

    c = Replay("qwen", [-1.0, 1.0])
    assert c.fetch("score", ["same", "same"]) == c.fetch("score", ["same", "same"])
    assert c.counts["score"] == 1
    cal = scoring.freeze(cal_rows())
    v = dict(wrong=[1, 0], peer=[1, 2], blind=[2, 3])
    for a in [0, 0.25, 0.75, 1]:
        for rule in ["soft", "hard", "uncal_zero"]:
            scoring.weights(v, cal, rule, a)
    c.fetch("score", ["new", "same"])
    assert c.counts == {"score": 2}


def test_prefix_cached_backend_configuration_without_gpu(monkeypatch):
    cfg = {}

    class Engine:
        def __init__(self, **kwargs):
            cfg.update(kwargs)

        def get_tokenizer(self):
            return object()

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=dict)
    )
    scoring.Native("hermes")
    assert (
        cfg["enable_prefix_caching"]
        and cfg["max_num_seqs"] == 256
        and cfg["logprobs_mode"] == "raw_logprobs"
    )


def test_bounded_rate_failure_stops_before_full_banks(tmp_path, monkeypatch):
    s = fixture_study(tmp_path)
    monitored = []

    def probe(study, model, cache):
        monitored.append(model)
        return {
            d: dict(
                ids=list(range(40)),
                max_tokens=1024,
                verifier_usage={"score": (1, 900), "vf": (1, 900)},
            )
            for d in ("kk", "math")
        }

    monkeypatch.setattr(stage_a, "bounded_pilot", probe)
    monkeypatch.setattr(
        stage_a,
        "measured_usage",
        lambda cache: {
            k: (1, 900.0)
            for k in ["kk:512", "kk:1024", "math:512", "math:1024", "score", "vf"]
        },
    )

    def forbid(*args):
        raise AssertionError("full banks opened after failed preflight")

    monkeypatch.setattr(s, "banks", forbid)
    out = stage_a.run(s)
    assert (
        set(monitored) == {"qwen", "hermes"}
        and not out["cal2_opened"]
        and out["phase"] == "bounded_cost_stop"
    )


def test_middle_scenarios_apply_production_cost_function_and_caps():
    from costing import planning_cases

    data = load(ROOT / "mock" / "throughput_scenarios.json")
    rows = planning_cases(data["profile"])
    assert len(rows) == 16
    middle = [r for r in rows if r["complete_verdict_pairs_per_sec"] == 100]
    assert len(middle) == 4
    assert all(
        r["within_caps"] == all(r["usd"][s] <= cap for s, cap in certify.CAPS.items())
        for r in rows
    )
    for v in data["profile"]["replays"].values():
        for family in v.values():
            assert (
                max(
                    int(family["choice"][k].split("-")[0])
                    for k in ["corr", "coll", "second"]
                )
                <= 16
            )
            assert all(
                c["projected"] == 0
                for c in family["descriptive32"].values()
                if c["cal1_eligible"] == 0
            )


def test_failed_snapshot_still_attempts_jsonl_transfer(tmp_path, monkeypatch):
    import time

    p = Pod("a", tmp_path / "attempt", tmp_path)
    events = []
    dump(p.folder / "pod.json", dict(id="own", stage="a", name=p.name))
    dump(p.folder / "ssh.json", dict(id="own", ip="unused", port=22, key="unused"))

    def broken(*a, **kw):
        raise RuntimeError("sqlite transfer")

    monkeypatch.setattr(p, "ssh", broken)
    monkeypatch.setattr(p, "rsync", lambda *a: events.append(a[-1]))
    with pytest.raises(RuntimeError, match="sqlite transfer"):
        p.checkpoint(time.time() + 30)
    assert len(events) == 1 and "*.jsonl" in events[0]


def test_resume_uses_sealed_spending_decision(tmp_path, monkeypatch):
    s = fixture_study(tmp_path, neutral=True)
    stopped = stage_a.run(s)
    gate_path = s.work / "cal1_spending_gate.json"
    snapshot = gate_path.read_bytes()
    (s.work / "s2a_summary.json").unlink()

    def forbid(*a, **kw):
        raise AssertionError("reopened Cal-1 after freeze")

    monkeypatch.setattr(stage_a, "bounded_pilot", forbid)
    monkeypatch.setattr(stage_a, "cal1", forbid)
    assert stage_a.run(s) == stopped and gate_path.read_bytes() == snapshot


def test_original_complete_worked_solutions_with_separate_case_boxes():
    import pyarrow.parquet as pq

    audit = load(ROOT / "inputs/multibox_audit.json")
    for row in audit:
        if row["classification"] != "required answer components":
            continue
        item = next(
            x
            for x in records(ROOT / "inputs" / f"math_{row['fold']}.jsonl")
            if x["id"] == row["id"]
        )
        _, subject, split, i = row["id"].split("/")
        path = next(
            (ROOT / "inputs/sources/hendrycks_math").glob(
                f"*/{subject}/{split}-*.parquet"
            )
        )
        solution = (
            pq.read_table(path, columns=["solution"]).column("solution")[int(i)].as_py()
        )
        assert grader.grade(item, solution)["correct"], row["id"]
        assert not grader.grade(
            item, solution + "\nFinal: " + r"\boxed{" + row["boxes"][-1] + "}"
        )["correct"]


def test_r2_combined_math_freezes_source_level_bound_before_scores(tmp_path):
    # Within one difficulty level there is a source boundary. The same outcomes
    # in their design order give different coverage under the two designs.
    s = fixture_study(tmp_path, n=60, test_n=30)
    dump(
        s.work / "frozen_predictions.json",
        dict(fixture=True, passed=True, families={"qwen/math": {"passed": True}}),
    )
    original = s.rows
    s.rows = lambda d, f: [dict(x, stratum="4") for x in original(d, f)]
    with s.session("qwen") as cache:
        pops = s.test_populations("qwen", "math", cache, [pools.State(4, 3, 3)])
    solo = pops["standalone"][3]
    items = pops["combined"][2]
    frame = pops["combined"][3]
    assert solo["population_weights"] == {"natural": 1.0}
    assert frame["population_weights"] == {"MATH-500": 1 / 3, "supplement": 2 / 3}
    # Equal source counts isolate the review's within-level distribution shift.
    same = [
        dict(
            id=str(i),
            domain="math",
            source=("MATH-500" if i < 40 else "supplement"),
        )
        for i in range(80)
    ]
    ys = [0.6] * 40 + [0.8] * 40
    weighted = heldout.decision_ci(
        ys, 0.75, same, target_weights={"MATH-500": 0.5, "supplement": 0.5}
    )
    assert (
        heldout.decision_ci(ys, 0.75, [dict(domain="math", stratum="4") for x in same])[
            "ci"
        ][1]
        < 0
        < weighted["ci"][1]
    )
    assert all(x["stratum"] == x["source"] and x["level"] == "4" for x in items)


@pytest.mark.parametrize("actual,expected", [(2.0, 1850.0), (4.0, 100.0)])
def test_r2_independent_rate_deadline_without_ssh(
    tmp_path, monkeypatch, actual, expected
):
    import io
    import pod_deadline as guard

    now = [100.0]
    calls = []
    for k, v in dict(
        RUNPOD_POD_ID="self",
        RUNPOD_API_KEY="fixture",
        S2_REQUEST_NAME="jmlr4-s2a-x",
        S2_REQUEST_START="100",
        S2_REMAINING_USD="1",
        S2_RATE_CEILING="2.2",
        S2_DISK_HOURLY="0",
        S2_DELETE_BY="3600",
    ).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(guard.time, "time", lambda: now[0])
    monkeypatch.setattr(guard.time, "sleep", lambda t: now.__setitem__(0, now[0] + t))

    class Response(io.BytesIO):
        status = 204

    def api(req, timeout):
        assert req.full_url.endswith("/self")
        calls.append((req.get_method(), now[0]))
        return Response(
            json.dumps(dict(id="self", name="jmlr4-s2a-x", cost=actual)).encode()
        )

    monkeypatch.setattr(guard, "urlopen", api)
    guard.main(tmp_path)
    assert calls[-1] == ("DELETE", expected) and (expected - 100) * actual / 3600 <= 1
    assert not (tmp_path / "stage2-delete-by").exists()


def test_r2_ceiling_rejects_high_quote_and_receipt(tmp_path, monkeypatch):
    import pod_stage2 as pods

    p = Pod("a", tmp_path / "attempt", tmp_path)
    calls = []

    def quote(*args):
        assert args == ("gpu", "list")
        calls.append(args)
        return [dict(gpuId=pods.GPU, securePricePerHr=2.50, stockStatus="High")]

    monkeypatch.setattr(p, "cli", quote)
    with pytest.raises(ValueError, match="ceiling"):
        p.create(30)
    assert calls == [("gpu", "list")]
    intent = dict(
        name=p.name,
        before_ids=[],
        quote=1.8,
        created=100.0,
        budget=30.0,
        delete_by=60000.0,
        rate_ceiling=2.2,
    )
    meta = p.remember(dict(name=p.name, id="self", costPerHr=3.3), intent)
    monkeypatch.setattr(
        p,
        "finish",
        lambda timed_out: calls.append(("delete", load(p.folder / "pod.json")["id"])),
    )
    with pytest.raises(ValueError, match="ceiling"):
        p.accept_rate(meta)
    assert not meta["rate_approved"] and calls[-1] == ("delete", "self")


def test_r2_later_inline_final_assertion():
    text = r"Initial result: \boxed{5}. Final: 7"
    assert grader.final_answer(text) == "7"
    assert not grader.grade(dict(domain="math", gold="5"), text)["correct"]
    assert grader.grade(dict(domain="math", gold="7"), text)["correct"]


def test_r2_transient_final_transfer_recovers_in_reserve(tmp_path, monkeypatch):
    import time

    now = [1000.0]
    events = []
    counts = Counter()
    p = Pod("b", tmp_path / "attempt", tmp_path)
    dump(
        p.folder / "pod.json",
        dict(stage="b", name=p.name, id="own", rate=2, start=0, delete_by=now[0] + 420),
    )
    dump(p.folder / "ssh.json", dict(id="own", ip="unused", port=1, key="unused"))
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))

    def checkpoint(deadline):
        counts["data"] += 1
        events.append(("data", now[0], deadline))
        if counts["data"] == 1:
            raise RuntimeError("transient EOF")

    monkeypatch.setattr(p, "checkpoint", checkpoint)
    monkeypatch.setattr(p, "rsync", lambda *a, **k: counts.update(["logs"]))
    monkeypatch.setattr(p, "remove", lambda: events.append(("delete", now[0], 0)))
    r = p.finish()
    assert r["synced"] and not r["error"] and counts == dict(logs=1, data=2)
    assert [e[0] for e in events] == ["data", "data", "delete"] and events[0][
        1
    ] < events[1][1] < 1345


@pytest.mark.parametrize("stage", ["c", "d"])
def test_r2_no_allocation_without_stage_b_artifacts(tmp_path, monkeypatch, stage):
    import pod_stage2 as pods

    dump(tmp_path / "runs/identity.json", dict(fixture=False))
    dump(tmp_path / "runs/frozen_predictions.json", dict(passed=True, fixture=False))
    monkeypatch.setattr(pods, "ROOT", tmp_path)
    monkeypatch.setattr(
        pods.Pod, "create", lambda *a: pytest.fail("allocation reached")
    )
    with pytest.raises(ValueError, match="Stage B artifacts"):
        pods.execute(stage)


@pytest.mark.parametrize(
    "text,components,ok",
    [
        (
            r"We rule out \boxed{4}. The only possible value is \boxed{-4}",
            ["4", "-4"],
            False,
        ),
        (r"We discard \boxed{4}, then obtain \boxed{-4}.", ["4", "-4"], False),
        (r"\boxed{\pm 2x+1}", ["2x+1", "-2x-1"], False),
        (r"\boxed{\pm 2x+1}", ["2x+1", "-2x+1"], True),
        (r"\boxed{4, -4}", ["4", "-4"], True),
        (
            r"We discard a spurious root. Hence \boxed{4} and \boxed{-4}.",
            ["4", "-4"],
            True,
        ),
        (r"We exclude \boxed{4} and \boxed{-4}.", ["4", "-4"], False),
        (
            r"If A then x=\boxed{4}, which does not satisfy the equation. If B then x=\boxed{-4}.",
            ["4", "-4"],
            False,
        ),
        (r"We eliminate \boxed{4} and \boxed{-4}.", ["4", "-4"], False),
        (r"\boxed{4} \text{ and } \boxed{-4}", ["4", "-4"], True),
        (r"\boxed{\pm(2x+1)}", ["2x+1", "-2x-1"], True),
    ],
)
def test_r2_solution_assertion_and_pm_scope(text, components, ok):
    assert (
        grader.grade(
            dict(domain="math", gold=",".join(components), gold_components=components),
            text,
        )["correct"]
        is ok
    )
    if "only possible" in text:
        assert grader.final_answer(text, allow_cases=True) == "-4"


def test_r2_arm_screen_precedes_empirical_ranking(tmp_path, monkeypatch):
    s = fixture_study(tmp_path, n=200, cal1_n=80)
    screen = stage_a.screen_pairs(s, "math")
    assert screen["excluded"] == []
    assert [r["q"] for r in screen["feasible"]] == [0.75, 0.75, 0.875]
    assert all(
        p["quotas"] == {"natural": 200} and p["best_collapsing_lower"] > 0
        for p in screen["feasible"]
    )
    with s.session("qwen") as cache:
        plan = stage_a.cal1(s, "qwen", "math", cache)
    assert (
        plan["ready"]
        and plan["arm_screen"] == screen
        and "4-3-6-LOO-WR" in load(s.family("qwen", "math") / "cal1_vectors.json")
    )


def test_r2_entire_stage_a_payload_excludes_heldout_labels(tmp_path, monkeypatch):
    import shutil

    root = tmp_path / "project"
    shutil.copytree(ROOT / "scripts", root / "scripts")
    shutil.copytree(ROOT / "inputs", root / "inputs")
    # A canary in each possible contamination source must stay local, including source code and B's shared cache.
    secret = b"heldout_regression_question_93 / heldout_regression_gold_73"
    for rel in [
        "inputs/multibox_audit.json",
        "inputs/not_named_test.json",
        "scripts/datasets.py",
        "runs/qwen.sqlite",
        "runs/qwen/math/test_banks.json",
        "tests/test_stage2.py",
    ]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secret)
    p = Pod("a", root / "logs" / "s2a" / "attempt-001", root)
    resume = p.checkpoint_root
    resume.mkdir(parents=True)
    dump(p.folder / "pod.json", dict(stage="a", id="owned-stage-a", name=p.name))
    p.record_calibration_checkpoint()
    (resume / "test_history.json").write_bytes(secret)
    dump(resume / "identity.json", dict(fixture=False, checkpoint="calibration"))
    dest = tmp_path / "bundle"
    files = p.calibration_bundle(dest)
    assert set(files) == {
        str(f.relative_to(dest)) for f in dest.rglob("*") if f.is_file()
    }
    assert {f for f in files if f.startswith("inputs/")} == {
        "inputs/splits_manifest.json",
        *[f"inputs/{d}_{s}.jsonl" for d in ("kk", "math") for s in ("cal1", "cal2")],
    }
    payload = b"\n".join((dest / f).read_bytes() for f in files)
    assert (
        secret not in payload
        and "runs/identity.json" in files
        and "runs/qwen.sqlite" not in files
    )
    testrows = [
        x
        for d in ("kk", "math")
        for fold in ("test", "test_supplement")
        for x in records(ROOT / "inputs" / f"{d}_{fold}.jsonl")
    ]
    assert all(x["id"].encode() not in payload for x in testrows)
    # Ordinary numerical answers are shared between folds; verify every shipped labeled record by provenance.
    for d in ("kk", "math"):
        for fold in ("cal1", "cal2"):
            name = f"{d}_{fold}.jsonl"
            assert records(dest / "inputs" / name) == records(ROOT / "inputs" / name)
    assert set(load(dest / "inputs/splits_manifest.json")["folds"]) == {
        f"{d}_{s}.jsonl" for d in ("kk", "math") for s in ("cal1", "cal2")
    }

    # Inspect the bytes handed to the transport by deploy(), not just its manifest builder.
    dump(
        p.folder / "pod.json",
        dict(
            stage="a",
            id="owned-stage-a",
            name=p.name,
            delete_by=500.0,
            stop_at=100.0,
            rate=2.0,
        ),
    )
    monkeypatch.setattr(p, "connect", lambda: None)
    monkeypatch.setattr(p, "ssh", lambda *args, **kw: None)
    monkeypatch.setattr(p, "host", lambda: "offline")
    transfers = []

    def inspect(src, dst, *args):
        directory = Path(src)
        transfers.append(
            sorted(
                str(f.relative_to(directory))
                for f in directory.rglob("*")
                if f.is_file()
            )
        )
        assert all(
            (directory / f).read_bytes() == (dest / f).read_bytes()
            for f in transfers[-1]
        )

    monkeypatch.setattr(p, "rsync", inspect)
    p.deploy()
    assert transfers == [files] == [load(p.folder / "upload_manifest.json")]


def test_r2_predecessor_cache_receipt_and_banks_must_survive(tmp_path):
    from common import require_predecessors
    import sqlite3

    work = tmp_path / "runs"
    fam = work / "qwen/math"
    dest = fam / "stage_b/standalone"
    dump(
        work / "frozen_predictions.json", {"families": {"qwen/math": {"passed": True}}}
    )
    dump(work / "identity.json", {"target": 1})
    dump(dest / "results.json", {"completed": True})
    dump(dest / "frame.json", {"available": 1, "selected_ids": ["item"]})
    dump(fam / "test_banks.json", {"item": ["rollout"]})
    dump(fam / "math_protocol.json", {"max_tokens": 1024})
    dump(fam / "test_generation.json", {"max_tokens": 1024, "rollouts": 32})
    dump(
        work / "s2b_summary.json",
        dict(
            stage="b",
            fixture=False,
            cache_receipts={"qwen": "finished-B"},
            populations={
                "qwen/math/standalone": {
                    "n": 1,
                    "path": "qwen/math/stage_b/standalone/results.json",
                }
            },
        ),
    )
    with sqlite3.connect(work / "qwen.sqlite") as con:
        con.executescript(
            "CREATE TABLE outputs(kind TEXT); INSERT INTO outputs VALUES ('score'); CREATE TABLE completed_stage(stage TEXT,receipt TEXT); INSERT INTO completed_stage VALUES ('b','finished-B');"
        )
    require_predecessors(work, "c", ["qwen"], ["math"])
    (fam / "test_generation.json").unlink()
    with pytest.raises(ValueError, match="Test bank"):
        require_predecessors(work, "c", ["qwen"], ["math"])
    with sqlite3.connect(work / "qwen.sqlite") as con:
        con.execute("DELETE FROM completed_stage")
    with pytest.raises(ValueError, match="cache does not match"):
        require_predecessors(work, "c", ["qwen"], ["math"])


def official_math_self_grades():
    """Join official worked solutions by pinned source identity, independent of the response parser."""
    import pyarrow.parquet as pq

    source_root = ROOT / "inputs/sources"
    benchmark = {
        r["unique_id"]: r
        for r in records(next((source_root / "MATH-500").glob("*/test.jsonl")))
    }
    tables = {}
    report = {}
    failures = []
    for fold in data.FOLDS:
        tally = {"total": 0, "parsed": 0, "correct": 0}
        for row, item in enumerate(records(ROOT / "inputs" / f"math_{fold}.jsonl"), 1):
            if fold == "test":
                source = benchmark[item["source_id"]]
            else:
                _, subject, split, index = item["id"].split("/")
                if (subject, split) not in tables:
                    path = next(
                        (source_root / "hendrycks_math").glob(
                            f"*/{subject}/{split}-*.parquet"
                        )
                    )
                    tables[subject, split] = pq.read_table(
                        path, columns=["problem", "solution"]
                    ).to_pylist()
                source = tables[subject, split][int(index)]
            assert item["question"] == source["problem"]
            score = grader.grade(item, source["solution"])
            tally["total"] += 1
            tally["parsed"] += score["status"] == "graded"
            tally["correct"] += score["correct"]
            if not score["correct"]:
                failures.append(
                    dict(
                        fold=fold,
                        row=row,
                        id=item["id"],
                        gold=item["gold"],
                        extracted=score,
                        end=source["solution"][-400:],
                    )
                )
        report[fold] = tally
    return report, failures


def test_r3_all_3060_official_math_solutions():
    report, failures = official_math_self_grades()
    assert {f: r["total"] for f, r in report.items()} == dict(
        cal1=160, cal2=1400, test=500, test_supplement=1000
    )
    assert not failures, failures
    assert all(r["total"] == r["parsed"] == r["correct"] for r in report.values())


@pytest.mark.parametrize(
    "conclusion", ["Answer: 7", "Final: 7", "Thus, the answer is 7.", "Hence, 7."]
)
def test_r3_assertions_ordered_by_text_position(conclusion):
    text = r"Initially \boxed{5}. " + conclusion
    assert grader.final_answer(text) == "7"
    assert grader.grade({"gold": "7", "domain": "math"}, text)["correct"]
    assert not grader.grade({"gold": "5", "domain": "math"}, text)["correct"]
    assert grader.final_answer(r"Answer: 7. Recomputing gives \boxed{5}.") == "5"


@pytest.mark.parametrize(
    "text",
    [
        r"Eliminating the variable on both sides gives $x=\boxed{\frac{1}{2}}$.",
        r"Since the denominator is not zero, the answer is $\boxed{\frac{1}{2}}$.",
        r"The probability of not rolling a prime is $\boxed{\frac{1}{2}}$.",
    ],
)
def test_r3_rejection_governs_candidate_not_reasoning(text):
    assert grader.grade({"domain": "math", "gold": r"\frac12"}, text)["correct"]
    assert not grader.grade(
        {"domain": "math", "gold": r"\frac12"}, r"We rule out $\boxed{\frac12}$."
    )["correct"]
    assert not grader.grade(
        {"domain": "math", "gold": "4,-4", "gold_components": ["4", "-4"]},
        r"We rule out \boxed{4}. The only possible value is \boxed{-4}",
    )["correct"]


@pytest.mark.parametrize(
    "left,right", [("", ""), ("$", "$"), ("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)")]
)
def test_m1_rejected_box_with_math_delimiters(left, right):
    item = {"domain": "math", "gold": "4"}
    box = left + r"\boxed{4}" + right
    for candidate in (
        f"We reject {box}.",
        f"{box} is not correct.",
        f"{box} is incorrect.",
    ):
        assert not grader.grade(item, candidate)["correct"], candidate
    assert grader.grade(item, f"We reject the trial value, so {box} is correct.")[
        "correct"
    ]


def test_m1_final_preserves_factorial():
    for expression in ("5! + 1", "(2+3)! + 1", "{5}! + 1", "5!"):
        assert grader.final_answer("Final: " + expression) == expression
    assert grader.grade({"domain": "math", "gold": "121"}, "Final: 5! + 1")["correct"]
    assert not grader.grade({"domain": "math", "gold": "5"}, "Final: 5! + 1")["correct"]


def test_r3_costs_distinct_union_of_200_eligible_per_source(tmp_path, monkeypatch):
    from costing import price

    s = fixture_study(tmp_path, n=240, test_n=200)
    dump(
        s.work / "frozen_predictions.json",
        dict(passed=True, fixture=True, families={"qwen/math": {"passed": True}}),
    )

    def banks(domain, fold, model, cache):
        xs = s.rows(domain, fold)[:200]
        return xs, {x["id"]: candidates() for x in xs}

    monkeypatch.setattr(s, "banks", banks)
    pops = s.test_populations("qwen", "math", None, [pools.State(4, 3, 3)])
    one = {x["id"] for x in pops["standalone"][2]}
    two = {x["id"] for x in pops["combined"][2]}
    union = pops["combined"][3]["test_prompt_union"]
    assert (len(one), len(two), len(one | two)) == (200, 240, 320)
    assert union == {
        "standalone": 200,
        "combined": 240,
        "overlap": 120,
        "distinct": 320,
    }
    u = {
        "qwen": {
            k: (1, 1.0)
            for k in ("kk:512", "kk:1024", "math:512", "math:1024", "vf", "score")
        }
    }
    proto = {
        "qwen": {
            d: dict(
                max_tokens=512, ids=[], verifier_usage={"score": (1, 1), "vf": (1, 1)}
            )
            for d in ("kk", "math")
        }
    }
    # Isolate one unit-cost cache miss per Test prompt per stage, plus a separate Cal-2 VF miss.
    ledgers = {
        "qwen/" + d: dict(
            per_prompt={phase: {"score": int(d == "math")} for phase in "abcd"},
            raw_cal2=640,
            eligible_fraction=1,
            descriptive32={},
            cal2_vf_per_prompt={"vf": int(d == "math")},
        )
        for d in ("kk", "math")
    }
    unions = {"qwen/math": union, "qwen/kk": {"distinct": 240}}
    result = price(u, proto, ledgers, rate=3600, test_unions=unions)
    assert result["b"] == 1800 + 32 * (640 + 1500) + 320
    assert result["c"] == 1800 + 200 + 320
    assert result["d"] == pytest.approx(1800 + 256 * 0.35 + 320)
    upper = price(u, proto, ledgers, rate=3600)
    assert upper["a"] == result["a"] and upper["b"] - result["b"] == 399 - 320


def test_r3_forecast_error_uses_weighted_confirmation():
    rows = [
        dict(domain="math", source=k, stratum=k)
        for k in ["MATH-500", "supplement", "supplement"]
    ]
    y = [0.2, 0.8, 0.8]
    bound = heldout.decision_ci(
        y, 0.5, rows, target_weights={"MATH-500": 0.9, "supplement": 0.1}
    )
    assert bound["drift"] == pytest.approx(-0.24) and np.mean(y) - 0.5 == pytest.approx(
        0.1
    )
    errs = heldout.forecast_errors(
        bound, dict(finite=0.1, mean_field=-0.3, same_frame_interventional_mf=0.02)
    )
    for kind, pred in [
        ("finite", 0.1),
        ("mean_field", -0.3),
        ("interventional_mf", 0.02),
    ]:
        assert errs[kind + "_error"] == pytest.approx(abs(pred - bound["drift"]))


@pytest.mark.parametrize("terminated", [False, True])
def test_r3_completed_stage_a_checkpoint_is_published_without_allocating(
    tmp_path, monkeypatch, terminated
):
    import pod_stage2 as pods

    monkeypatch.setattr(pods, "ROOT", tmp_path)
    folder = tmp_path / "logs/s2a-v2"
    attempt = folder / "attempt-001"
    source = folder / "calibration-checkpoint"
    own = dict(stage="a", name="jmlr4-s2a-v2-" + 32 * "a", id="unit-id")
    import time

    dump(attempt / "pod.json", dict(**own, start=time.time(), rate=1))
    dump(attempt / "create_requested.json", dict(name=own["name"]))
    if terminated:
        dump(attempt / "terminated.json", dict(**own, absent=True, synced=True))
    cleaned = []
    monkeypatch.setattr(pods.Pod, "remove", lambda self: cleaned.append(self.name))
    dump(folder / "calibration-origin.json", dict(**own, attempt=attempt.name))
    (attempt / "remote").mkdir()
    (attempt / "remote/stage_a.exit").write_text("0\n")
    manifest = tmp_path / "inputs/splits_manifest.json"
    dump(manifest, {"folds": {}})
    dump(
        source / "identity.json",
        dict(fixture=False, manifest=digest(manifest.read_bytes())),
    )
    families = {
        m + "/" + d: dict(passed=True) for m in scoring.MODELS for d in ("kk", "math")
    }
    for k in families:
        for name in ("weight_rule", "cal1_plan", "cal2_banks", "cal2_vectors"):
            dump(source / k / (name + ".json"), {"item": "fixture evidence"})
    for name in ("cost_ledger", "bounded_preflight"):
        dump(source / (name + ".json"), {"fixture_timing": 1})
    import sqlite3

    for m in scoring.MODELS:
        with sqlite3.connect(source / (m + ".sqlite")) as db:
            db.execute("CREATE TABLE outputs(key TEXT)")
    gate = dict(passed=True, fixture=False, families=families)
    frozen = dict(**gate, cal2_opened=True)
    summary = dict(
        stage="a",
        fixture=False,
        passed=True,
        cal1_passed=True,
        cal2_opened=True,
        families=list(families),
    )
    for name, obj in [
        ("cal1_spending_gate", gate),
        ("frozen_predictions", frozen),
        ("s2a_summary", summary),
    ]:
        dump(source / (name + ".json"), obj)
    dump(
        attempt / "final_sync.json",
        dict(id=own["id"], summary=digest((source / "s2a_summary.json").read_bytes())),
    )
    monkeypatch.setattr(
        pods.Pod, "create", lambda *a: pytest.fail("duplicate billable allocation")
    )
    monkeypatch.setattr(
        pods.Pod, "cli", lambda *a: pytest.fail("unnecessary provider contact")
    )
    assert not (tmp_path / "runs/s2a_summary.json").exists()
    pods.execute("a", retry=True)
    assert (
        load(tmp_path / "runs/frozen_predictions.json") == frozen
        and load(tmp_path / "runs/s2a_summary.json") == summary
    )
    assert list(folder.glob("attempt-*")) == [attempt]
    assert len(cleaned) == int(not terminated)
    (tmp_path / "runs/frozen_predictions.json").unlink()  # torn earlier publication
    pods.execute("a")
    assert load(tmp_path / "runs/frozen_predictions.json") == frozen
    pods.execute("a")  # idempotent reentry preserves the already published results


def test_v2_prompts_match_final_assignment_parser():
    from observations import solution_text

    item = dict(question="example", n=4, domain="kk", gold="KNKN")
    assert "Final assignment:" in solution_text(item)
    assert grader.grade(
        item, "After reasoning.\nFinal assignment: A=Knight, B=Knave, C=Knight, D=Knave"
    )["correct"]
    assert r"Always wrap your final answer in \boxed{...} at the end." in solution_text(
        dict(question="example", domain="math")
    )


def test_v2_kk_cap_saved_and_reused(tmp_path):
    class Clipped(CPUFixture):
        def generate(self, texts, seeds, kind, n=1, max_tokens=None):
            groups = super().generate(texts, seeds, kind, n=n, max_tokens=max_tokens)
            if kind == "kk" and max_tokens == 512:
                for group in groups:
                    for v in group[:8]:
                        v["finish"] = "length"
            return groups

    s = fixture_study(tmp_path, n=64, backend=Clipped)
    with s.session("qwen") as cache:
        p = stage_a.calibrate_length(s, "qwen", cache, "kk")
        assert len(p["ids"]) == 40 and p["max_tokens"] == 1024
        s.banks("kk", "cal1", "qwen", cache)
        u = stage_a.measured_usage(cache)
        assert u["kk:512"][0] == 40 * 32 and u["kk:1024"][0] == 64 * 32


def test_v2_cal2_prefix_stops_before_scoring(tmp_path, monkeypatch):
    import study as module

    s = fixture_study(tmp_path, n=400)
    s.target = 200
    allrows = s.rows("math", "cal2")
    seen = []

    def generate(xs, cache, n, max_tokens):
        seen.extend(x["id"] for x in xs)
        return {x["id"]: [dict(c, status="graded") for c in candidates()] for x in xs}

    monkeypatch.setattr(module, "generate_banks", generate)
    states = [pools.State(4, 3, 6), pools.State(8, 6, 6)]
    xs, b = s.banks("math", "cal2", "qwen", None, states)
    assert seen == [x["id"] for x in allrows[:320]] and len(xs) == 320
    selected, _ = s.frame(xs, b, states, s.target)
    assert [x["id"] for x in selected] == seen[:200]
    s.banks("math", "cal2", "qwen", None, states)
    assert len(seen) == 320


def test_v2_only_admitted_family_can_open_cal2_or_test(tmp_path, monkeypatch):
    s = fixture_study(tmp_path, n=24)
    gates = {
        m + "/" + d: {"passed": (m, d) == ("qwen", "math")}
        for m in scoring.MODELS
        for d in ("kk", "math")
    }
    choice = dict(
        corr="8-6-3-LOO-WR",
        coll="4-3-3-LOO-WR",
        si="4-3-3-SI-WR",
        second="4-2-3-LOO-WR",
    )
    plans = {"qwen/math": {"choice": choice}}
    opened = []

    def banks(d, fold, m, cache, states):
        opened.append((m, d, fold))
        return [], {}

    monkeypatch.setattr(s, "banks", banks)
    result = stage_a.complete_cal2(s, gates, plans, {})
    assert (
        opened == [("qwen", "math", "cal2")]
        and result["cal2_opened"]
        and not result["passed"]
    )
    dump(
        s.work / "frozen_predictions.json",
        dict(fixture=True, passed=True, families={"qwen/math": {"passed": True}}),
    )
    with pytest.raises(ValueError, match="this family"):
        s.test_populations("qwen", "kk", None, [])


def test_v2_independent_spending_gate_reaches_cal2_with_one_failed_family(
    tmp_path, monkeypatch
):
    import costing

    s = fixture_study(tmp_path, n=200, cal1_n=20)
    monkeypatch.setattr(stage_a, "MODELS", {"qwen": None})
    monkeypatch.setattr(stage_a, "bounded_pilot", lambda *args: {})

    def plan(study, model, domain, cache):
        if domain == "kk":
            return dict(
                ready=False,
                reason="no eligible calibration target pairs",
                arm_screen={},
            )
        return dict(
            ready=True,
            pairs=[[0.05, 0.99]] * 20,
            strata=["4"] * 20,
            columns=["y_correcting", "y_collapsing"],
            q_correcting=0.75,
            q_collapsing=0.75,
            population_weights={"natural": 1.0},
            recruitment=dict(passed=True, projected_total=200),
            cal1_safe_candidate=True,
            arm_screen={},
        )

    monkeypatch.setattr(stage_a, "cal1", plan)
    monkeypatch.setattr(costing, "plan_misses", lambda *args: {"recorded": True})

    def price(u, p, ledgers=None, target=None):
        if ledgers is None:
            return {"a": 2.0}
        assert set(ledgers) <= {"qwen/math"}
        return dict(a=3.0, b=4.0, c=5.0, d=6.0)

    monkeypatch.setattr(costing, "price", price)
    monkeypatch.setattr(
        stage_a, "complete_cal2", lambda study, gates, plans, costs: gates
    )
    g = stage_a.run(s)
    assert not g["qwen/kk"]["passed"] and g["qwen/math"]["passed"]
    assert (
        g["qwen/math"]["n_source_prompts"] == 20
        and g["qwen/math"]["joint_pass_prob"] == 1
    )
    assert load(s.work / "cal1_spending_gate.json")["admitted"] == ["qwen/math"]


def test_v3_heldout_manifest_freezes_tiers_without_changing_stage_a(tmp_path):
    import shutil
    from heldout_manifest import ORDER, freeze_manifest
    from common import heldout_design
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "runs"
    protected = [
        "s2a_summary.json",
        "cal1_spending_gate.json",
        "frozen_predictions.json",
    ]
    for name in [*protected, "identity.json"]:
        shutil.copyfile(root / name, tmp_path / name)
    before = {
        name: ((tmp_path / name).read_bytes(), (tmp_path / name).stat().st_mtime_ns)
        for name in protected
    }
    for key in ORDER:
        dest = tmp_path / key
        dest.mkdir(parents=True)
        names = [
            "cal1_plan.json",
            "weight_rule.json",
            "cal2_vectors.json" if key == "qwen/math" else "cal1_vectors.json",
        ]
        for name in names:
            shutil.copyfile(root / key / name, dest / name)
    m = freeze_manifest(tmp_path)
    assert heldout_design(tmp_path) == m == freeze_manifest(tmp_path)
    assert m["order"] == list(ORDER)
    assert [m["families"][k]["tier"] for k in ORDER] == ["primary_cal2"] + [
        "cross_family_cal1"
    ] * 3
    assert m["families"]["qwen/math"]["safe_cal2"] == 0.85
    assert all(
        v["ci"][1] < 0 for v in m["families"]["qwen/math"]["anchor_replay"].values()
    )
    assert not m["families"]["qwen/math"]["stage_a_cal2_passed"]
    assert before == {
        name: ((tmp_path / name).read_bytes(), (tmp_path / name).stat().st_mtime_ns)
        for name in protected
    }


@pytest.mark.parametrize("combined", [False, True])
def test_v3_paired_prompt_wsr(combined):
    from heldout import paired_contrast

    xs = [{"id": str(i)} for i in range(80)]
    left = {x["id"]: (0.8 if i % 2 else 0.3) for i, x in enumerate(xs)}
    right = {x["id"]: (0.7 if i % 2 else 0.2) for i, x in enumerate(xs)}
    if combined:
        for i, x in enumerate(xs):
            x["source"] = "supplement" if i < 50 else "MATH-500"
            if i < 50:
                right[x["id"]] -= 0.1
    mass = {"MATH-500": 0.35, "supplement": 0.65} if combined else None
    r = paired_contrast(left, right, xs, mass)
    groups = mass or {"all": 1}
    ci = [0.0, 0.0]
    for source, w in groups.items():
        us = [
            (1 + left[x["id"]] - right[x["id"]]) / 2
            for x in xs
            if x.get("source", "all") == source
        ]
        interval = certify.ws_hedged_max_ci(us, 0.05 / (6 * len(groups)))
        for j in (0, 1):
            ci[j] += w * (2 * interval[j] - 1)
    assert r["ci"] == pytest.approx(ci)
    assert r["drift"] == pytest.approx(0.165 if combined else 0.1)
    with pytest.raises(ValueError, match="ordered"):
        paired_contrast(left, dict(reversed(list(right.items()))), xs, mass)


def test_v3_live_entry_four_families_two_math_frames_and_prefix(tmp_path, monkeypatch):
    import study as runtime
    from common import ROOT, require_predecessors

    study = fixture_study(tmp_path, n=6, test_n=12)
    m = load(ROOT / "runs/heldout_manifest.json")
    m.update(
        fixture=True,
        target=study.target,
        calibration_identity=load(study.work / "identity.json"),
    )
    monkeypatch.setattr(runtime, "CAL2_BATCH", 4)
    for key, family in m["families"].items():
        model, domain = key.split("/")
        dump(
            study.family(model, domain) / (domain + "_protocol.json"),
            {"max_tokens": 512},
        )
        with study.session(model) as cache:
            items, banks = study.banks(domain, "cal1", model, cache)
            if family["tier"] == "cross_family_cal1":
                family["calibration_ids"] = [x["id"] for x in items]
            dump(
                study.family(model, domain) / "weight_rule.json", family["weight_rule"]
            )
            if family["tier"] == "primary_cal2":
                states = stage_a.chosen_states(family["choice"])
                xs, bs = study.banks(domain, "cal2", model, cache, states)
                _, family["frame"] = study.frame(xs, bs, states, study.target)
    dump(study.work / "heldout_manifest.json", m)
    dump(study.work / "bounded_preflight.json", {"protocols": {}})
    dump(study.work / "cost_ledger.json", {"usage": {}, "replay": {}})
    import costing

    monkeypatch.setattr(costing, "price", lambda *a, **k: {})
    out = heldout.run(study, "b")
    assert list(out) == [
        "qwen/math/standalone",
        "qwen/math/combined",
        "qwen/kk/standalone",
        "hermes/kk/standalone",
        "hermes/math/standalone",
        "hermes/math/combined",
    ]
    assert set(load(study.work / "heldout_cal1_forecasts.json")) == set(m["order"][1:])
    for key, pop in (
        (key, pop)
        for key in m["order"]
        for pop in (
            ("standalone", "combined") if key.endswith("math") else ("standalone",)
        )
    ):
        folder = study.work / key / "stage_b" / pop
        result = load(folder / "results.json")
        frame = load(folder / "frame.json")
        assert result["tier"] == m["families"][key]["tier"]
        assert frame["raw"] == (
            16 if pop == "combined" else 12 if key.endswith("math") else 8
        )
        assert set(result["paired"]) == {"P1_coll_minus_corr", "P2_si_minus_loo"}
        assert set(result["factorial"]) == {"LOO-WR", "SI-WR", "LOO-WOR", "SI-WOR"}
        if key == "hermes/kk":
            assert result["factorial"]["LOO-WOR"]["n"] == 0
        if key == "qwen/math":
            assert "coll_anchored" in result["tracks"]
        if pop == "combined":
            assert frame["population_weights"] == {"MATH-500": 0.75, "supplement": 0.25}
    require_predecessors(study.work, "c", fixture=True)
    prior = {p: p.read_bytes() for p in study.work.glob("*/*/stage_b/*/results.json")}
    orig_populations = study.test_populations

    def frozen_before_test(*args):
        assert set(load(study.work / "vf_frozen_predictions.json")["families"]) == set(
            m["order"]
        )
        return orig_populations(*args)

    monkeypatch.setattr(study, "test_populations", frozen_before_test)
    c_out = heldout.run(study, "c")
    assert list(c_out) == list(out) and all(
        p.read_bytes() == v for p, v in prior.items()
    )
    for key, entry in c_out.items():
        model, domain, pop = key.split("/")
        folder = study.work / model / domain / "stage_c" / pop
        data = load(folder / "results.json")
        vf = data["vf_calibration"]
        assert vf["fold"] == ("cal2" if key.startswith("qwen/math/") else "cal1")
        assert all("/" + vf["fold"] + "/" in item for item in vf["selected_ids"])
        assert data["paired"]["alpha"] == vf["paired"]["alpha"] == 0.025
        assert data["corr"]["K"] == data["coll"]["K"] == 2
        if domain == "math":
            rows = load(folder / "open_pool_fresh_math.json")
            for row in rows:
                for context in row["contexts"].values():
                    assert (
                        row["draft"] in context["slots"]
                        and row["draft"] not in context["refs"]
                    )
                    assert set(context["refs"]) <= set(context["slots"])
                    assert len(context["responses"]) == 3
            assert (
                data["open_pool_transfer"]["paired_wrong_share"]["population_weights"]
                == data["paired"]["population_weights"]
            )
    prior_c = {p: p.read_bytes() for p in study.work.glob("*/*/stage_c/*/results.json")}
    d_out = heldout.run(study, "d")
    assert list(d_out) == list(out)
    assert all(p.read_bytes() == v for p, v in (prior | prior_c).items())
    for key, entry in d_out.items():
        f = (study.work / entry["path"]).parent
        r = load(f / "results.json")
        frame = load(f / "frame.json")
        for lab in ("adverse", "favorable", "natural"):
            rows = load(f / (lab + "_vectors.json"))
            assert [v["id"] for v in rows] == frame["selected_ids"]
            for alpha, cell in r[lab]["pareto"].items():
                assert cell["envelope"]["drift"] >= cell["drift"]["drift"] - 1e-10
                assert all(
                    b["n"] == entry["n"]
                    and b["population_weights"] == frame["population_weights"]
                    for b in cell.values()
                )
            assert r[lab]["pareto"]["0.0"]["vs_peer"]["drift"] == pytest.approx(0)
            assert r[lab]["pareto"]["1.0"]["vs_blind"]["drift"] == pytest.approx(0)
            assert {"0.5", "0.85"} <= r[lab]["pareto"].keys()
            if key.startswith("qwen/math"):
                assert {"0.25", "0.5", "0.75", "0.85", "1.0"} <= r[lab]["tracks"].keys()
    path = study.work / "qwen/math/test_supplement_generation.json"
    settings = load(path)
    dump(path, dict(settings, prefix_target=999))
    with pytest.raises(ValueError, match="generation settings"):
        require_predecessors(study.work, "c", fixture=True)


def test_v3_closed_stage_b_db_transfers_without_full_backup(tmp_path):
    import checkpoint
    import sqlite3

    src = tmp_path / "runs"
    src.mkdir()
    db = src / "qwen.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE runs (value INTEGER)")
        c.execute("INSERT INTO runs VALUES (7)")
    c.close()
    marker = tmp_path / "remote-logs/stage_b.exit"
    marker.parent.mkdir()
    marker.write_text("0\n")
    dest = tmp_path / "checkpoint-db"
    checkpoint.backup(src, dest)
    assert db.samefile(dest / db.name)
    with sqlite3.connect(dest / db.name) as c:
        assert c.execute("select value from runs").fetchone() == (7,)
    c.close()


def test_m4_audit_statistics_uses_ties_and_frozen_decisions():
    rows = [
        dict(
            item_id=str(i),
            vllm=x,
            hf=y,
            difference=y - x,
            vllm_weight=0.5,
            hf_weight=0.5 + d,
            hard_match=i != 0,
            zero_threshold_match=True,
        )
        for i, (x, y, d) in enumerate(
            [(0.0, 1.0, 0.02), (0.0, 1.0, 0.0), (2.0, 3.0, 0.001)]
        )
    ]
    s = scoring.audit_statistics(rows)
    assert s["distinct_items"] == 3 and s["log_odds_abs"] == dict(
        median=1, p95=1, maximum=1
    )
    assert s["pearson"] == pytest.approx(1) and s["spearman"] == pytest.approx(1)
    assert s["hard_agreement"] == s["weight_within_001"] == pytest.approx(2 / 3)


def test_regrade_explicit_final_conclusions():
    item = {"domain": "kk", "n": 4, "gold": "KKKK"}
    final = "A=Knight, B=Knight, C=Knight, D=Knight."
    assert grader.grade(item, "Final assignment:\n" + final)["correct"]
    conflict=grader.grade(item,"Final assignment: A=Knight, B=Knight, C=Knight, D=Knight. Or A=Knave, B=Knave, C=Knave, D=Knave.")
    assert conflict["status"]=="ambiguous" and conflict["alternatives"]==["KKKK","NNNN"]
    pre_kk = ROOT / "runs_pre_regrade/hermes/kk/test_banks.json"
    if pre_kk.exists():
        case = load(pre_kk)["kk/test/4/76"][14]
        assert case["answer"] == "KKNN" and not case["correct"]
        assert grader.grade(item, case["text"])["answer"] == "KKKK"
    assert grader.grade(
        {"domain": "math", "gold": "1"}, "The only possible value is $1.$"
    )["correct"]
    boxed_prose=r"\boxed{The probability is $\frac{1}{2}$.}"
    assert grader.grade({"domain":"math","gold":r"\frac{1}{2}"},boxed_prose)["correct"]
    item={"domain":"math","gold":r"(5,\infty)"}
    pre_math = ROOT / "runs_pre_regrade/hermes/math/test_banks.json"
    if pre_math.exists():
        case=load(pre_math)["math500/test/intermediate_algebra/1714.json"][24]
        assert not case["correct"] and grader.grade(item,case["text"])["correct"]
    for gold, ok in (("1.5", True), ("1", False)):
        assert (
            grader.grade(
                {"domain": "math", "gold": gold}, "The only possible value is $1.5.$"
            )["correct"]
            is ok
        )


def test_m5_cached_natural_outputs_and_frozen_design(tmp_path):
    from run_stage2regrade import DeltaBackend, DeltaCache
    from observations import request_key
    from collections import Counter
    from pod_stage2 import CAPS as RATES

    backend = DeltaBackend("qwen", None)
    cache = DeltaCache(tmp_path / "cache.sqlite", backend)
    cache.requested = Counter()
    inp = "stored calibration prompt"
    raw = [dict(text="exact cached response", finish="stop")] * 32
    key = request_key("qwen", "math", inp, 7, 32, 1024)
    with cache.db:
        cache.db.execute(
            "insert into outputs values (?,?,?,?)", (key, "math", inp, json.dumps(raw))
        )
    assert cache.fetch("math", [inp], [7], n=32, max_tokens=1024) == [raw]
    with pytest.raises(RuntimeError, match="Missing original"):
        cache.fetch("kk", [inp], [7], n=32, max_tokens=1024)
    cache.close()
    assert RATES["regrade"] == 20 and stage_name("regrade") == "jmlr4-s2-regrade"
    assert (
        Pod("regrade", tmp_path / "testpod", tmp_path).checkpoint_root
        != tmp_path / "runs"
    )
