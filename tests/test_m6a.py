"""M6-A regressions for assertion parsing, forecast law, covariance and prospective design."""

from fractions import Fraction
import json
import random

import numpy as np
import pytest

from common import ROOT, load, records
from certify import exact_operator, stratification
from forecast_analysis import forecast
from grader import grade
from pools import State
from stage_e import (
    draw_schedule,
    endpoint_certificate,
    overlap_key,
    questions,
    STAGE_INPUT,
    STATES,
    TARGET,
)


def test_daps_entity_and_rhs():
    item = next(
        x for x in records(ROOT / "inputs/math_test.jsonl") if "2086.json" in x["id"]
    )
    for a in ("40 daps", "40 daps equal 42 baps", r"\text{40 daps}", "40"):
        assert grade(item, rf"\boxed{{{a}}}")["correct"]
    for a in (
        "39 daps",
        "40 baps",
        "42 baps",
        "40 daps equal 43 baps",
        "40 daps equal 42 yaps",
        "40.5 daps",
        "40 daps or 42 baps",
        "40 daps and 99 daps",
        "40/3 daps",
    ):
        assert not grade(item, rf"\boxed{{{a}}}")["correct"]


def test_scoped_units_and_variables():
    item = dict(domain="math", gold="5", question="How many apples are in the box?")
    for answer, correct in [
        ("5 apples", True),
        ("5 oranges", False),
        ("4 apples", False),
        ("5 apples, 6 oranges", False),
    ]:
        assert grade(item, rf"\boxed{{{answer}}}")["correct"] is correct
    v = dict(domain="math", gold="12", question="Find $x$ if $x+2=y$.")
    assert grade(v, r"\boxed{\text{x = 12}}")["correct"]
    assert not grade(v, r"\boxed{\text{y = 12}}")["correct"]
    assert not grade(v, r"\boxed{x=12 \text{ or } x=13}")["correct"]
    s = dict(
        domain="math",
        gold=r"\sqrt{2}",
        question="Compute the principal square root of 2.",
    )
    assert grade(s, r"\boxed{\text{The answer is $\sqrt{2}$.}}")["correct"]
    assert not grade(s, r"\boxed{\text{The answer is $-\sqrt{2}$.}}")["correct"]


def test_same_cells_laplace_against_exact_joint_witness():
    s = State(4, 3, 3)
    cells = np.array([[[0.25] * 4, [0.5] * 4], [[0.75] * 4, [1.0] * 4]])
    out = forecast(cells, np.array([[0.5, 0.5]]), [s])
    correct = {Fraction(1, 4): Fraction(1, 2), Fraction(3, 4): Fraction(1, 2)}
    wrong = {Fraction(1, 2): Fraction(1, 2), Fraction(1): Fraction(1, 2)}
    drift = exact_operator([True, True, True, False], [wrong] * 3 + [correct])
    assert out["same_cell_finite"][0][0] == pytest.approx(float(drift), abs=1e-9)
    assert out["mean_field"][0][0] == pytest.approx(
        (0.75 * 0.75) / (0.75 * 0.75 + 0.25 * 0.5) - 0.75
    )


def test_unbiased_covariance_and_algebra_have_distinct_roles():
    rows = [
        dict(wrong=[True, False], weights=[0.75, 0.25]),
        dict(wrong=[True, False], weights=[0.1, 0.4]),
    ]
    result = stratification({"p": rows})
    assert result["within_cov"] == pytest.approx((0.75 - 0.2) * (0.5 - 0.25) / 2)
    assert result["pools"][0]["empirical_cov_for_identity"] == pytest.approx(
        result["within_cov"] / 2
    )
    assert result["reconstructed_drift"] == pytest.approx(result["stratified_drift"])


def test_stage_e_disjoint():
    frame = records(STAGE_INPUT / "frame.jsonl")
    ids = {overlap_key(x["question"]) for x in frame}
    assert len(ids) == len(frame) == load(STAGE_INPUT / "protocol.json")["frame_size"]
    assert len(ids) >= 2000 and {x["stratum"] for x in frame} == {"2", "3", "4", "5"}
    for fold in ("cal1", "cal2", "test", "test_supplement"):
        assert ids.isdisjoint(
            overlap_key(x["question"])
            for x in records(ROOT / "inputs" / f"math_{fold}.jsonl")
        )
    for p in (ROOT.parent / "pilots", ROOT.parent / "pilots_v2"):
        for f in (p / "inputs").glob("*.json"):
            if "tokenizer" not in f.name:
                assert ids.isdisjoint(
                    overlap_key(q) for q in questions(json.loads(f.read_text()))
                )


def test_stage_e_iid_draw_seeding_and_bounds():
    from stage_e import RAW_CAP, ROLLOUTS, sampler_seed

    items = [dict(id="a", question="repeat"), dict(id="b", question="another")]
    draws = list(draw_schedule(items, 20))
    assert draws == list(draw_schedule(items, 20))
    assert len({x["original_id"] for x, s in draws}) == 2
    assert len({x["id"] for x, s in draws}) == len({s % 2**31 for x, s in draws}) == 20
    assert [x["original_id"] for x, s in draws] != sorted(
        x["original_id"] for x, s in draws
    )
    sampler_ranges = {
        sampler_seed(s) + index
        for _, s in draw_schedule(items, RAW_CAP)
        for index in range(ROLLOUTS)
    }
    assert len(sampler_ranges) == RAW_CAP * ROLLOUTS and max(sampler_ranges) < 2**31
    bank = [dict(envelope={s.name: -0.2 for s in STATES}) for _ in range(TARGET)]
    assert endpoint_certificate(bank)["certified"]
    assert not endpoint_certificate(bank[:-1])["certified"]
    assert all(
        y["delta"] == 0.025 for y in endpoint_certificate(bank)["bounds"].values()
    )


def test_extremum_and_compound_unit_grammar():
    item = dict(domain="math", gold="8", question="Find the maximum possible value.")
    assert grade(item, r"\boxed{\text{The maximum value is 8.}}")["correct"]
    assert not grade(item, r"\boxed{\text{The minimum value is 8.}}")["correct"]
    item = dict(
        domain="math",
        gold="18",
        question="What is the area of the triangle, in square units?",
    )
    assert grade(item, r"\boxed{18 \text{ square units}}")["correct"]
    assert not grade(item, r"\boxed{18 \text{ cubic units}}")["correct"]


def test_stage_e_batch_checkpoint_resume(tmp_path, monkeypatch):
    from copy import deepcopy
    import stage_e
    from observations import Cache
    from test_stage2 import CPUFixture

    class Recorder(CPUFixture):
        calls = []

        def generate(self, texts, seeds, kind, n=1, max_tokens=None):
            self.calls.extend(zip(texts, seeds))
            return super().generate(texts, seeds, kind, n, max_tokens)

    monkeypatch.setattr(stage_e, "TARGET", 3)
    monkeypatch.setattr(stage_e, "RAW_CAP", 5)
    monkeypatch.setattr(stage_e, "BATCH", 2)
    frame = [
        dict(
            id="prior-unused",
            domain="math",
            question="Example question",
            gold="17",
            stratum="3",
        )
    ]
    protocol = deepcopy(load(STAGE_INPUT / "protocol.json"))
    protocol.update(target=3, raw_cap=5, frame_size=1)
    first_timer = iter((0.0, 100.0))
    monkeypatch.setattr(
        stage_e, "time", type("Clock", (), {"time": lambda: next(first_timer)})
    )
    backend = Recorder("qwen")
    cache = Cache(tmp_path / "qwen.sqlite", backend)
    try:
        first = stage_e.run(cache, frame, protocol, tmp_path, 50)
        assert (first["raw"], first["eligible"], first["certified"]) == (2, 2, False)
        monkeypatch.setattr(stage_e, "time", type("Clock", (), {"time": lambda: 0.0}))
        completed = stage_e.run(cache, frame, protocol, tmp_path, 50)
        assert (
            completed["raw"],
            completed["eligible"],
            completed["unused_eligible_tail"],
        ) == (4, 3, 1)
        assert len({p for p, s in backend.calls}) == 1
        assert [s for _, s in backend.calls] == [
            stage_e.sampler_seed(stage_e.GEN_SEED_START + i) for i in range(4)
        ]
        assert stage_e.run(cache, frame, protocol, tmp_path, 50) == completed
        assert len(backend.calls) == 4
    finally:
        cache.close()


def test_stage_e_original_joint_eligibility():
    from stage_e import ELIGIBILITY_STATES, jointly_eligible

    def bank(correct, wrong):
        return [
            dict(
                text=f"completion {i}",
                correct=i < correct,
                cluster="gold" if i < correct else str(i),
            )
            for i in range(correct + wrong)
        ]

    assert ELIGIBILITY_STATES == (State(8, 6, 3), State(4, 3, 3), State(4, 2, 3))
    assert not jointly_eligible(bank(2, 5))
    assert not jointly_eligible(bank(1, 6))
    assert jointly_eligible(bank(2, 6))
    duplicate = bank(2, 6)
    duplicate[-1]["text"] = duplicate[-2]["text"]
    assert not jointly_eligible(duplicate)
    unclassified = bank(2, 6)
    unclassified[-1]["cluster"] = None
    assert not jointly_eligible(unclassified)
