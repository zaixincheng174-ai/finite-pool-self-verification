"""Build the immutable Stage-2 folds. Only this offline preparation reads all populations."""

import os
import itertools
import json
import random
import re
from collections import Counter

import requests
from common import ROOT, MODELS, digest, dump, load, records, write_rows
from grader import box_events, normalize_math_unicode

SOURCE = {
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
}
SUBJECTS = "algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus".split()
FOLDS = ("cal1", "cal2", "test", "test_supplement")
KK_SEEDS = {
    f: {n: 2026120400 + 10 * j + n for n in (4, 5)} for j, f in enumerate(FOLDS[:3])
}
SIZES = {"kk": [120, 640, 640, 0], "math": [160, 1400, 500, 1000]}


def normalized(text):
    return re.sub(r"\s+", "", normalize_math_unicode(text)).strip()


def solve(rules):
    result = []
    for bits in itertools.product((False, True), repeat=len(rules)):

        def truth(rule):
            op, i, j = rule
            a, b = bits[i], bits[j]
            return {
                "knight": a,
                "knave": not a,
                "both": a and b,
                "either": a or b,
                "neither": not (a or b),
                "same": a == b,
                "opposite": a != b,
            }[op]

        if all(bits[i] == truth(r) for i, r in enumerate(rules)):
            result.append("".join("K" if v else "N" for v in bits))
    return result


def formula(rules):
    """Identify formulas up to renaming speakers and permuting symmetric operands."""
    encodings = []
    for perm in itertools.permutations(range(len(rules))):
        ordered = [None] * len(perm)
        for i, (op, a, b) in enumerate(rules):
            x, y = sorted((perm[a], perm[b]))
            ordered[perm[i]] = (op, x, y)
        encodings.append(tuple(ordered))
    return min(encodings)


def statement(rule):
    op, i, j = rule
    a, b = chr(65 + i), chr(65 + j)
    return {
        "knight": f"{a} is a knight.",
        "knave": f"{a} is a knave.",
        "both": f"Both {a} and {b} are knights.",
        "either": f"At least one of {a} and {b} is a knight.",
        "neither": f"Neither {a} nor {b} is a knight.",
        "same": f"{a} and {b} are of the same kind.",
        "opposite": f"{a} and {b} are of different kinds.",
    }[op]


def logic_folds():
    pilots = ROOT.parent / "pilots" / "inputs"
    excluded = {
        formula(x["rules"])
        for s in ("cal", "test")
        for x in load(pilots / f"c5_{s}.json")
    }
    seen = set(excluded)
    folds = {f: [] for f in FOLDS}
    for fold, total in zip(FOLDS, SIZES["kk"]):
        for n in (4, 5):
            if not total:
                continue
            gen = random.Random(KK_SEEDS[fold][n])
            selected = 0
            while selected < total // 2:
                rules = []
                for speaker in range(n):
                    a, b = gen.sample([i for i in range(n) if i != speaker], 2)
                    op = gen.choice(
                        [
                            "knight",
                            "knave",
                            "both",
                            "either",
                            "neither",
                            "same",
                            "opposite",
                        ]
                    )
                    a, b = (
                        (a, a) if op in ("knight", "knave") else tuple(sorted((a, b)))
                    )
                    rules.append((op, a, b))
                gold = solve(rules)
                if len(gold) != 1:
                    continue
                form = formula(rules)
                if form in seen:
                    continue
                seen.add(form)
                names = "ABCDE"[:n]
                question = (
                    "Each person is either a knight who always tells the truth or a knave who always lies. "
                    + " ".join(
                        f'{names[i]} says "{statement(r)}"' for i, r in enumerate(rules)
                    )
                    + f" Give all types in {names} order."
                )
                folds[fold].append(
                    dict(
                        id=f"kk/{fold}/{n}/{selected}",
                        domain="kk",
                        n=n,
                        stratum=str(n),
                        rules=rules,
                        question=question,
                        gold=gold[0],
                        formula_sha256=digest(repr(form).encode()),
                    )
                )
                selected += 1
    return folds, len(excluded)


def cached(repo, file):
    dest = ROOT / "inputs" / "sources" / repo.split("/")[-1] / SOURCE[repo] / file
    if not dest.exists():
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise FileNotFoundError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(
            f"https://huggingface.co/datasets/{repo}/resolve/{SOURCE[repo]}/{file}",
            timeout=90,
        )
        r.raise_for_status()
        tmp = dest.with_suffix(".download")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
    return dest


COMPONENT_ANSWERS = {
    "math/intermediate_algebra/train/75",
    "math/precalculus/train/471",
    "math/precalculus/test/108",
    "math/intermediate_algebra/test/409",
    "math/intermediate_algebra/test/516",
}
EXPLICIT_COMPONENTS = {
    "math/precalculus/train/89": [r"30^\circ", r"150^\circ"],
    "math/precalculus/train/567": [r"30^\circ", r"75^\circ", r"75^\circ"],
}
INTERMEDIATE_BOXES = {
    "math/number_theory/train/590": "intermediate exponent congruence",
    "math/algebra/test/91": "intermediate radical before requested parameter sum",
    "math/geometry/train/811": "intermediate trapezoid area",
    "math/counting_and_probability/train/745": "diagram annotation",
    "math/intermediate_algebra/train/178": "factorization placeholders",
    "math500/test/number_theory/459.json": "equivalent mixed number and improper fraction",
}


def math_folds(audit=None):
    import pyarrow.parquet as pq

    multiple = {}
    full, bench = SOURCE
    benchfile = cached(bench, "test.jsonl")
    folds = {f: [] for f in FOLDS}
    keys = set()
    sources = {str(benchfile.relative_to(ROOT)): digest(benchfile.read_bytes())}
    for x in records(benchfile):
        key = normalized(x["problem"])
        if key in keys:
            raise ValueError("duplicate within MATH-500")
        keys.add(key)
        boxes = [b[2] for b in box_events(x["solution"])]
        if len(boxes) > 1:
            multiple["math500/" + x["unique_id"]] = boxes
        folds["test"].append(
            dict(
                id="math500/" + x["unique_id"],
                source_id=x["unique_id"],
                domain="math",
                stratum=str(x["level"]),
                subject=x["subject"],
                question=x["problem"],
                gold=x["answer"],
            )
        )
    for split in ("train", "test"):
        bylevel = {i: [] for i in range(2, 6)}
        for subject in SUBJECTS:
            file = cached(full, f"{subject}/{split}-00000-of-00001.parquet")
            sources[str(file.relative_to(ROOT))] = digest(file.read_bytes())
            for i, x in enumerate(pq.read_table(file).to_pylist()):
                key = normalized(x["problem"])
                level = re.fullmatch(r"(?:Level )?([2-5])", str(x["level"]))
                if not level or key in keys:
                    continue
                source_id = f"math/{subject}/{split}/{i}"
                events = box_events(x["solution"])
                if len(events) > 1:
                    multiple[source_id] = [b[2] for b in events]
                gold = events[-1][2] if events else None
                if not gold:
                    continue
                level = int(level[1])
                bylevel[level].append(
                    dict(
                        id=f"math/{subject}/{split}/{i}",
                        domain="math",
                        stratum=str(level),
                        subject=subject,
                        question=x["problem"],
                        gold=gold,
                    )
                )
        for level, candidates in bylevel.items():
            random.Random(2197 + level + 100 * (split == "test")).shuffle(candidates)
            selections = (
                [("cal1", 40), ("cal2", 350)]
                if split == "train"
                else [("test_supplement", 250)]
            )
            for fold, count in selections:
                while count:
                    row = candidates.pop()
                    key = normalized(row["question"])
                    if key in keys:
                        continue
                    keys.add(key)
                    folds[fold].append(row)
                    count -= 1
    for fold, rows in folds.items():
        for row in rows:
            rid = row["id"]
            if rid not in multiple:
                continue
            boxes = multiple[rid]
            if rid in COMPONENT_ANSWERS or rid in EXPLICIT_COMPONENTS:
                row["gold_components"] = EXPLICIT_COMPONENTS.get(rid, boxes)
                row["gold"] = ", ".join(row["gold_components"])
                classification = "required answer components"
            elif rid == "math/intermediate_algebra/train/868":
                row["gold_alternatives"] = boxes
                classification = "either individual focus accepted"
            elif len(set(boxes)) == 1:
                classification = "repeated equivalent derivations"
            else:
                classification = INTERMEDIATE_BOXES[rid]
            if audit is not None:
                audit.append(
                    dict(
                        fold=fold,
                        id=rid,
                        boxes=boxes,
                        gold=row["gold"],
                        classification=classification,
                    )
                )
    return folds, sources


def cache_tokenizers():
    files = {}
    for key, (repo, revision) in MODELS.items():
        for file in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            dest = ROOT / "inputs" / "tokenizers" / key / file
            if not dest.exists():
                if os.environ.get("HF_HUB_OFFLINE") == "1":
                    raise FileNotFoundError(dest)
                r = requests.get(
                    f"https://huggingface.co/{repo}/resolve/{revision}/{file}",
                    timeout=60,
                )
                r.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
            files[str(dest.relative_to(ROOT))] = digest(dest.read_bytes())
    return files


def build():
    kk, excluded = logic_folds()
    audit = []
    math, sources = math_folds(audit)
    dump(ROOT / "inputs" / "multibox_audit.json", audit)
    manifest = dict(
        multibox_audit_sha256=digest(
            (ROOT / "inputs" / "multibox_audit.json").read_bytes()
        ),
        revisions=SOURCE,
        source_sha256=sources,
        kk_seeds=KK_SEEDS,
        excluded_pilot_formula_classes=excluded,
        folds={},
        overlap={},
    )
    for domain, folds in (("kk", kk), ("math", math)):
        signatures = {}
        for f in FOLDS:
            data = folds[f]
            if len(data) != SIZES[domain][FOLDS.index(f)]:
                raise ValueError((domain, f, len(data)))
            # Presentation order is independent of difficulty and of all scores.
            random.Random(20261205).shuffle(data)
            path = ROOT / "inputs" / f"{domain}_{f}.jsonl"
            write_rows(path, data)
            manifest["folds"][path.name] = dict(
                n=len(data),
                sha256=digest(path.read_bytes()),
                strata=dict(Counter(x["stratum"] for x in data)),
            )
            signatures[f] = {normalized(x["question"]) for x in data}
            assert len(signatures[f]) == len(data)
        overlap = {
            a + "__" + b: len(signatures[a] & signatures[b])
            for a, b in itertools.combinations(FOLDS, 2)
        }
        if any(overlap.values()):
            raise ValueError(overlap)
        manifest["overlap"][domain] = overlap
    earlier = load(ROOT.parent / "pilots" / "inputs" / "c7.json")
    prior = {normalized(x["question"]) for x in earlier}
    manifest["prior_c7_math500_exact_text_overlap"] = sum(
        normalized(x["question"]) in prior for x in math["test"]
    )
    manifest["model_revisions"] = {k: list(m) for k, m in MODELS.items()}
    manifest["tokenizer_sha256"] = cache_tokenizers()
    dump(ROOT / "inputs" / "splits_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build()["folds"], indent=2))
