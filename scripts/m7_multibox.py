"""Adjudicate distinct boxes against the official MATH solution and question."""

from collections import Counter

from common import ROOT, dump, load, records
from datasets import SOURCE, cached
from grader import box_events
from semantic_math import repaired_gold
from stage_e import STAGE_INPUT, draw_schedule

STAGE_E = {
    "algebra/333": ("nonanswer box", "105d + 105 = -210 gives d = -3. The editorial +3 is incorrect."),
    "algebra/405": ("equivalent repeated derivation", "Both forms express the same hypotenuse."),
    "algebra/414": ("required components", "Both -2 and 1 satisfy the original radical equation."),
    "geometry/62": ("equivalent repeated derivation", "Both solutions give a rise of 0.25 cm."),
    "geometry/323": ("equivalent repeated derivation", "25/13 equals the mixed number 1 and 12/13."),
    "geometry/376": ("equivalent repeated derivation", "Both forms express the same tangent 3/2."),
    "intermediate_algebra/12": ("required components", "Each of a, b and c can be opposite d. The diagonal midpoints give b+c-a, a+c-b and a+b-c."),
    "intermediate_algebra/52": ("equivalent repeated derivation", "The two expressions for b differ only in TeX spacing."),
    "intermediate_algebra/563": ("required components", "Both 3 and 2/5 satisfy the original equation and domain."),
    "intermediate_algebra/576": ("either answer", "The question accepts one of the foci (0,0) and (10,0)."),
    "intermediate_algebra/772": ("either answer", "The question accepts one of the two vertices."),
    "intermediate_algebra/796": ("nonanswer box", "Oddness implies (3,-5). The origin requires that 0 belong to the domain, which is unstated."),
    "prealgebra/45": ("equivalent repeated derivation", "Both forms are x + 11."),
    "prealgebra/254": ("intermediate box", "The phantom boxes are placeholders. The required number is 4."),
    "prealgebra/477": ("intermediate box", "Boxes denote the divisor-count operator. The unboxed final answer is 6."),
    "prealgebra/675": ("equivalent repeated derivation", "Both forms are 12x - 34."),
    "precalculus/105": ("required components", "Both signs of the projected coordinate yield distinct valid values of a."),
    "precalculus/406": ("required components", "Both boxed angles satisfy the original trigonometric equation."),
}


def audit():
    import pyarrow.parquet as pq

    frame = records(STAGE_INPUT / "frame.jsonl")
    items = {x["id"]: ("stage_e", x) for x in frame}
    for fold in ("cal1", "cal2", "test", "test_supplement"):
        for item in records(ROOT / "inputs" / f"math_{fold}.jsonl"):
            assert item["id"] not in items
            items[item["id"]] = (fold, item)
    solutions = {}
    for row in records(cached(list(SOURCE)[1], "test.jsonl")):
        key = f"math500/{row['unique_id']}"
        assert items[key][1]["question"] == row["problem"]
        solutions[key] = row["solution"]
    for file in (ROOT / "inputs/sources/hendrycks_math").glob("*/*/*.parquet"):
        split = file.name.split("-")[0]
        for index, row in enumerate(pq.read_table(file, columns=["problem", "solution"]).to_pylist()):
            key = f"math/{file.parent.name}/{split}/{index}"
            if key in items:
                assert items[key][1]["question"] == row["problem"]
                solutions[key] = row["solution"]
    assert solutions.keys() == items.keys()
    archived = {row["id"]: row for row in load(ROOT / "inputs/multibox_audit.json")}
    seen = Counter(x["original_id"] for x, _ in list(draw_schedule(frame))[:2448])
    adjudications = {}
    for key, (fold, item) in items.items():
        boxes = [x[2] for x in box_events(solutions[key]) if x[2]]
        if len(set(boxes)) < 2:
            continue
        if fold == "stage_e":
            _, subject, _, index = key.split("/")
            category, reason = STAGE_E[f"{subject}/{index}"]
        else:
            row = archived[key]
            assert row["boxes"] == boxes
            category = reason = row["classification"]
        gold = repaired_gold(item)
        adjudications[key] = dict(
            fold=fold, boxes=boxes, original_gold=item["gold"], repaired_gold=gold["gold"],
            components=gold.get("gold_components"), alternatives=gold.get("gold_alternatives"),
            category=category, reason=reason, prospective_draws=seen[key],
        )
    counts = Counter(v["fold"] for v in adjudications.values())
    assert counts["stage_e"] == len(STAGE_E) and len(adjudications) == 32
    return dict(scanned=dict(Counter(fold for fold, _ in items.values())),
                distinct_box_counts=dict(counts), adjudications=adjudications)


if __name__ == "__main__":
    dump(ROOT / "runs/m7_multibox_audit.json", audit())
