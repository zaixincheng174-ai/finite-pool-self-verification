"""Regrade original completions locally and check final assertions independently."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import sys
import os
from grader import literal

from common import ROOT, dump, load, records
from pools import analyze_bank

BEFORE = ROOT / "runs_pre_regrade"
WORK = Path(os.environ.get("M5_PREP_WORK", ROOT / ".build/regrade-worker/runs"))
NAMED = re.compile(r"\b([A-E])\s*[:=]\s*(Knight|Knave|K|N)\b", re.I)
END = re.compile(
    r"\b([A-E]\s*[:=]\s*(?:Knight|Knave|K|N)(?:\s*[,;]\s*[A-E]\s*[:=]\s*(?:Knight|Knave|K|N)){3,4})[\s.*\x60)\]]*\Z",
    re.I,
)


def final_tuple(text, n):
    end = END.search(text.replace("**", "").replace("`", ""))
    if not end:
        return None
    pairs = NAMED.findall(end[1])
    names = {a.upper(): k.upper() for a, k in pairs}
    if len(pairs) == n and set(names) == set("ABCDE"[:n]):
        return "".join("K" if names[a] in ("KNIGHT", "K") else "N" for a in "ABCDE"[:n])


def legacy_label(row):
    return (
        ("correct" if row["correct"] else "wrong")
        if row["status"] == "graded"
        else "unparsed"
    )


def audit_math_format(s):
    s=literal(s).translate(str.maketrans("−×÷π","-*/π")).strip(".").lower()
    s=re.sub(r"\\(?:text|mathrm|textbf|operatorname)\s*\{([^{}]*)\}",r"\1",s)
    for z in (r"\left",r"\right",r"\,",r"\!",r"\;","\\ ","$",r"\(",r"\)",r"\[",r"\]"):
        s=s.replace(z,"")
    return "".join(s.replace(r"\dfrac",r"\frac").replace(r"\tfrac",r"\frac").split())


def audit_bank(path):
    model, domain, name = path.relative_to(BEFORE).parts
    fold = name.removesuffix("_banks.json")
    items = {x["id"]: x for x in records(ROOT / "inputs" / f"{domain}_{fold}.jsonl")}
    banks = load(path)
    counts = Counter()
    misses = Counter()
    examples = []
    witness = None
    for i, bank in banks.items():
        x = items[i]
        raw = [
            {k: r[k] for k in ("text", "finish", "tokens", "seed", "index") if k in r}
            for r in bank
        ]
        new = analyze_bank(x, raw)
        for old, r in zip(bank, new, strict=True):
            assert old["id"] == r["id"]
            transition = legacy_label(old) + " -> " + legacy_label(r)
            counts[transition] += 1
            if (old["answer"], old["correct"], old["status"], old["cluster"]) != (
                r["answer"],
                r["correct"],
                r["status"],
                r["cluster"],
            ):
                misses["changed_rows"] += 1
            if domain == "kk":
                key = final_tuple(r["text"], x["n"])
                if r["status"]=="ambiguous":
                    assert len(set(r["alternatives"]))==2 and key==r["alternatives"][1] and r["cluster"] is None
                    misses["explicit_competing_answers"]+=1
                elif key is not None:
                    misses["explicit_terminal_assignments"] += 1
                    if r["status"] != "graded":
                        misses["kk_terminal_unparsed"] += 1
                    if key != r["answer"]:
                        misses["kk_terminal_mismatch"] += 1
                    if key == x["gold"] and not r["correct"]:
                        misses["wrong_with_gold_conclusion"] += 1
                    if key != r["answer"] and len(examples) < 8:
                        examples.append([i, r["id"], r["text"][-220:]])
            elif (
                r["status"] != "graded"
                and (r.get("extracted") or "").strip().removesuffix(".") == x["gold"]
            ):
                misses["punctuation_rejections"] += 1
            if domain=="math" and not old["correct"]:
                e=old.get("answer") or old.get("extracted") or ""
                if e and e.rstrip().endswith(".") and audit_math_format(e)==audit_math_format(x["gold"]):
                    misses["audit_format_prior_period_rejections"]+=1
                    if not r["correct"]: misses["audit_format_period_residual"]+=1
            if model == "hermes" and r["id"] == "kk/test/4/76#14":
                witness = dict(
                    id=r["id"],
                    old=old["answer"],
                    new=r["answer"],
                    gold=x["gold"],
                    correct=r["correct"],
                )
                assert (
                    witness["old"] == "KKNN"
                    and witness["new"] == witness["gold"] == "KKKK"
                    and r["correct"]
                )
        banks[i] = new
    dump(WORK / model / domain / name, banks)
    return f"{model}/{domain}/{fold}", dict(
        prompts=len(banks),
        draws=sum(counts.values()),
        transitions=dict(counts),
        changes_and_checks=dict(misses),
        witness=witness,
        examples=examples,
    )


def main():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_stage2 import official_math_self_grades

    files = sorted(BEFORE.glob("*/*/*_banks.json"))
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(audit_bank, p) for p in files]
        folds = {}
        for future in futures:
            k, v = future.result()
            folds[k] = v
            print(k, v["draws"], v["changes_and_checks"], flush=True)
    grades, failures = official_math_self_grades()
    counts = {
        k: sum(x[k] for x in grades.values()) for k in ("total", "parsed", "correct")
    }
    residual = {
        k: sum(x["changes_and_checks"].get(k, 0) for x in folds.values())
        for k in (
            "kk_terminal_unparsed",
            "kk_terminal_mismatch",
            "punctuation_rejections",
            "audit_format_period_residual",
            "wrong_with_gold_conclusion",
        )
    }
    result = dict(
        official_math=dict(folds=grades, **counts, failures=failures),
        banks=folds,
        residual=residual,
        checked_wrong_slots="All saved bank candidates against independently extracted complete terminal K&K assignments; realized vectors separately checked at publication.",
    )
    dump(ROOT / "logs/regrade_audit.json", result)
    assert (
        counts == dict.fromkeys(counts, 3060)
        and not failures
        and not any(residual.values())
    ), residual


if __name__ == "__main__":
    main()
