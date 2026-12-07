"""M7 reference-grading, sample-design and covariance regressions."""

import json
import math

import pytest

from certify import stratification
from common import ROOT, load, records
from grader import grade
from lemma42_bounds import hoeffding
from m7_stage_e import open_archive
from observations import request_key, solution_text
from r1_diagnostics import Frame, cov_replay
from scoring import weights
from stage_e import STAGE_INPUT, draw_schedule, sampler_seed

RUNS = ROOT/"runs"


@pytest.mark.parametrize("existing", ["frame.jsonl", "protocol.json"])
def test_stage_e_prepare_protects_existing_release_inputs(tmp_path, monkeypatch, capsys, existing):
    import sys
    import stage_e

    (tmp_path / existing).write_text("frozen input\n")
    monkeypatch.setattr(stage_e, "STAGE_INPUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["stage_e.py", "--prepare"])
    with pytest.raises(SystemExit) as exc:
        stage_e.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert existing in error and "3,105-row" in error and "--force" in error
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {existing: "frozen input\n"}


def test_percent_units_are_bound_to_the_question():
    p = dict(domain="math", question="By what percent did the area decrease?", gold="25")
    for answer in ("25%",r"25\%",r"25\text{ percent}",r"\text{Answer = }25\%",r".25=25\%",r"25\%=\frac14"):
        assert grade(p, rf"\boxed{{{answer}}}")["correct"], answer
    assert grade(dict(p,gold=r"25\%"),r"\boxed{25}")["correct"]
    for answer in ("20%",".25","0.25",r"\frac{1}{4}",r"0.2=25\%",r"20\%=0.25",r"20\%=\frac14"):
        assert not grade(dict(p,gold=r"25\%"),rf"\boxed{{{answer}}}")["correct"], answer
    nonpercent = dict(p,question="With a 5 percent discount, how many dollars do you pay?")
    assert not grade(nonpercent,r"\boxed{25\%}")["correct"]
    assert grade(nonpercent,r"\boxed{25}")["correct"]
    compound = dict(p,gold=r"0.56=56\%")
    assert grade(compound,r"\boxed{56}")["correct"]
    assert not grade(compound,r"\boxed{0.56}")["correct"]


def test_archived_percent_witness_banks():
    if not (RUNS / "qwen/math/test_banks.json").exists() or not (RUNS / "stage_e/qwen.sqlite").exists():
        pytest.skip("requires raw completion banks / >50 MB trial database omitted from public repo")
    pid = "math500/test/prealgebra/1233.json"
    item = next(x for x in records(ROOT/"inputs/math_test.jsonl") if x["id"]==pid)
    bank = load(RUNS/"qwen/math/test_banks.json")[pid]
    assert len(bank)==32 and all(grade(item,r["text"],finished=r["finish"]=="stop")["correct"] for r in bank)

    frame = records(STAGE_INPUT/"frame.jsonl")
    schedule = list(draw_schedule(frame))
    with open_archive() as db:
        for i in (765, 1079, 1783):
            x, seed = schedule[i]
            assert x["original_id"]=="math/prealgebra/test/12"
            key = request_key("qwen","math",solution_text(x),sampler_seed(seed),32,1024)
            rows = json.loads(db.execute("select output from outputs where key=?",(key,)).fetchone()[0])
            assert len(rows)==32 and all(grade(x,r["text"],finished=r["finish"]=="stop")["correct"] for r in rows)


def test_parallelogram_requires_all_three_vertices():
    item = next(x for x in records(STAGE_INPUT/"frame.jsonl") if x["id"]=="math/intermediate_algebra/test/12")
    for text in (
        r"\boxed{5-10i, 11, -3+6i}",
        r"\boxed{-3+6i}, \boxed{5-10i}, and \boxed{11}",
        "\\begin{align*}\na &= 4 = \\boxed{5-10i}, \\\\\n"
        "b &= 5 = \\boxed{11}, \\\\\nc &= 6 = \\boxed{-3+6i}.\n\\end{align*}",
    ):
        assert grade(item,text)["correct"], text
    for text in (r"\boxed{-3+6i}",r"\boxed{5-10i,11}",r"\boxed{5-10i, 11, -3+6i, 4}"):
        assert not grade(item,text)["correct"]


def test_lemma42_exact_fixed_and_stratified_widths():
    for lower,upper in ((-.75,.25),(-1,1)):
        out = hoeffding(.01,{"natural":123},{"natural":1},(lower,upper),.05)
        assert out["half_width"] == pytest.approx((upper-lower)*math.sqrt(math.log(40)/246))
        assert out["one_sided_upper"] == pytest.approx(.01+(upper-lower)*math.sqrt(math.log(20)/246))
        assert out["one_sided_lower"] == pytest.approx(.01-(upper-lower)*math.sqrt(math.log(20)/246))
    out = hoeffding(.1,{"a":35,"b":92},{"a":.7,"b":.3},(-1,1),.05/18)
    var = .7**2/35+.3**2/92
    assert out["half_width"] == pytest.approx(2*math.sqrt(math.log(720)*var/2))
    assert out["ci"] == pytest.approx([.1-out["half_width"],.1+out["half_width"]])


def test_fresh_unbiased_covariance_and_archived_population_states():
    pid = "math500/test/geometry/434.json"
    r = RUNS/"qwen/math/stage_b/standalone"
    cal = load(RUNS/"heldout_manifest.json")["families"]["qwen/math"]["weight_rule"]
    rows = [next(x for x in batch if x["id"]==pid) for batch in load(r/"replicates_coll.json")]
    summary = stratification({pid:[dict(x,weights=weights(x,cal)) for x in rows]})
    measured = cov_replay(summary,Frame([pid],{"natural":1},set()))
    assert measured["within_unbiased_two_draw_cov"] == pytest.approx(0.000024445105481483, abs=1e-15)
    assert measured["within_unbiased_two_draw_cov"] == summary["within_cov"]
    assert measured["old_within_empirical_cov"] == summary["pools"][0]["empirical_cov_for_identity"]

    checked = 0
    for key, entry in load(RUNS/"r1_diagnostics.json")["populations"].items():
        folder = RUNS/key.rpartition("/")[0]/"stage_b"/key.rpartition("/")[2]
        saved = load(folder/"frame.json")
        frame = Frame(saved["selected_ids"],{"natural":1},set())
        for state, groups in load(folder/"results.json")["theorem2_by_stratum"].items():
            for stratum, archive in groups.items():
                before = entry["post_M5"]["B"]["theorem2"][state][stratum]
                assert cov_replay(archive,frame) == before
            checked += 1
    assert checked == 24
