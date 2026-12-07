"""Narrow final-answer grammar for quantity units and explicit scalar declarations."""

import re
import json
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SCALAR = rf"(?:{NUMBER}|[+-]?\\(?:[dt]?frac)\{{[+-]?\d+\}}\{{[1-9]\d*\}})"
NAMED_QUANTITY = rf"(?:there (?:is|are) (?:only )?)?({SCALAR})\s+((?:square |cubic )?[a-z]+(?:\s*(?:/|\bper\b)\s*[a-z]+)?)"
DECLARATION = rf"(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|[:=])\s*)?({SCALAR})"
EXTREMUM = rf"(?:the\s+)?(minimum|maximum|largest possible|smallest possible)\s+value\s+is\s+({SCALAR})"
PERCENT_QUESTION = re.compile(
    r"\b(?:what|how many)\s+(?:(?:is|was|would be)\s+(?:the\s+)?"
    r"(?:(?:absolute value|sum) of the\s+)?(?:[a-z-]+\s+){0,3})?"
    r"(?:single\s+)?(?:percent(?:age)?|per cent)\b"
    r"|\b(?:in|as a)\s+(?:percent(?:age)?|per cent)\b"
)
PERCENT_SCALAR = re.compile(
    rf"(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|[:=])\s*)?"
    rf"({SCALAR}|[+-]?\.\d+|[+-]?\d+\s*/\s*[1-9]\d*)\s*(\\?%|percent(?:age)?|per cent)?"
)


def plain(text):
    text = re.sub(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\\(?:[,;!]| )", " ", text)
    text = text.replace("$", "").replace(r"\(", "").replace(r"\)", "")
    return " ".join(text.strip().rstrip(".").split()).lower()


@lru_cache(maxsize=1)
def reviewed_forms():
    path = Path(__file__).with_name("semantic_answer_forms.json")
    return json.loads(path.read_text())


def percent_comparison(item, answer):
    """Compare the stated percentage points without converting a bare proportion."""
    if item.get("gold_components") or item.get("gold_alternatives"):
        return None
    if not PERCENT_QUESTION.search(plain(item.get("question", ""))):
        return None

    def number(match):
        token = match[1].replace(",", "").replace(" ", "")
        tex = re.fullmatch(r"([+-]?)\\[dt]?frac\{([+-]?\d+)\}\{([1-9]\d*)\}", token)
        if tex:
            return (-1 if tex[1] == "-" else 1) * Fraction(int(tex[2]), int(tex[3]))
        return Fraction(token)

    def points(surface):
        surface = re.sub(r"(\\[dt]?frac)\s*([+-]?\d)\s*([1-9])(?!\d)", r"\1{\2}{\3}", plain(surface))
        match = PERCENT_SCALAR.fullmatch(surface)
        if match:
            return match[1], number(match), True
        terms = [PERCENT_SCALAR.fullmatch(x.strip()) for x in surface.split("=")]
        if len(terms) == 2 and all(terms):
            first, second = terms
            if bool(first[2]) == bool(second[2]):
                return second[1], number(second), number(first) == number(second)
            marked, bare = (first, second) if first[2] else (second, first)
            return marked[1], number(marked), 100 * number(bare) == number(marked)
        return None

    gold, stated = points(item["gold"]), points(answer)
    return (stated[0], stated[2] and gold[1] == stated[1]) if gold and gold[2] and stated else None


@lru_cache(maxsize=1)
def gold_repairs():
    return json.loads(Path(__file__).with_name("m7_gold_repairs.json").read_text())


def repaired_gold(item):
    patch = gold_repairs().get(item.get("original_id", item.get("id")))
    return {**item, **patch} if patch else item


UNIT_ALIASES = {
    "in/s": "inches/second",
    "mph": "miles/hour",
    "mi/h": "miles/hour",
    "in/sec": "inches/second",
    "cm/sec": "cm/second",
    "centimeters": "cm",
}


def scalar_answer(item, answer):
    """Return an explicitly asserted scalar, or flag a conflicting quantity."""
    if not answer or item.get("gold_components") or item.get("gold_alternatives"):
        return None, False
    if not re.fullmatch(SCALAR, item["gold"]):
        # Preserve the complete symbolic assertion when a text wrapper has an
        # explicit answer marker and a single enclosed math expression.
        hit = re.fullmatch(
            r"\\(?:text|textbf)\{\s*(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*\$([^$]+)\$[.\s]*\}",
            answer.strip(),
            re.I,
        )
        return (hit[1], False) if hit else (None, False)
    text = plain(answer)
    question = item.get("question", "")
    cleanq = plain(question.split("[asy]")[0])
    # The RHS in a unit conversion is independently anchored to the actual question.
    relation = re.search(
        rf"\bhow many ([a-z]+) (equal|cost as much as) ({SCALAR}) ([a-z]+)\s*\?", cleanq
    )
    if relation:
        unit, verb, n, other = relation.groups()
        stated = re.fullmatch(rf"({SCALAR}) ([a-z]+) {verb} ({SCALAR}) ([a-z]+)", text)
        if stated:
            x, u, rhs, v = stated.groups()
            return (
                (x, False)
                if (u, rhs.replace(",", ""), v) == (unit, n.replace(",", ""), other)
                else (None, True)
            )
    # Repeated entity or an explicit target unit, never a bare mention in the givens.
    expected = re.search(r"\bhow many ([a-z]+)\b", cleanq)
    units = re.search(
        r"\b(?:expressed |express your answer |length, )?in (square units|cubic units|units|cents|dollars|au|inches per second|miles per hour|centimeters|cm)\b",
        cleanq,
    )
    unit = (
        relation[1]
        if relation
        else units[1]
        if units
        else expected[1]
        if expected
        else None
    )
    forms = reviewed_forms().get(item.get("id"), {})
    if forms and question == forms["question"]:
        unit = forms.get("unit", unit)
        for pattern in forms["forms"]:
            hit = re.fullmatch(pattern.replace("<value>", f"({SCALAR})"), text)
            if hit:
                return hit[1], False
    if unit:
        unit = unit.replace(" per ", "/")
        unit = UNIT_ALIASES.get(unit, unit)
        hit = re.fullmatch(NAMED_QUANTITY, text)
        if hit:
            val, label = hit.groups()
            label = re.sub(r"\s*(?:/|\bper\b)\s*", "/", label)
            if UNIT_ALIASES.get(label, label) == unit:
                return val, False
            # Only enforce a conflicting noun for a single declared answer quantity.
            direct_count = expected and re.search(
                r"\bhow many [a-z]+ (?:are|does|do|did|can|will|would|cost|equal)\b",
                cleanq,
            )
            if relation or units or direct_count or (forms and forms.get("unit")):
                return None, True
    extremum = re.fullmatch(EXTREMUM, text)
    if extremum:
        terms = (
            ("maximum", "largest")
            if extremum[1] in ("maximum", "largest possible")
            else ("minimum", "smallest")
        )
        if any(re.search(rf"\b{word}\b", cleanq) for word in terms):
            return extremum[2], False
        opposite = (
            ("minimum", "smallest") if terms[0] == "maximum" else ("maximum", "largest")
        )
        if any(re.search(rf"\b{word}\b", cleanq) for word in opposite):
            return None, True
    hit = re.fullmatch(DECLARATION, text)
    if hit:
        return hit[1], False
    var = re.search(
        r"(?i)\b(?:find|compute|determine|solve for|(?:what is|find) the (?:largest |smallest )?(?:possible )?value of)\s*\$([a-z])(?=[\s.,:$?])",
        question,
    )
    if not var:
        var = re.search(
            r"\b(?:what is|what's|for what value of)\s*\$([a-z])(?=[\s.,:$?])",
            question,
            re.I,
        )
    a = re.fullmatch(
        rf"(?:(?:the\s+)?value of\s+)?([a-z])\s*(?:=| is )\s*({SCALAR})", text
    )
    if a and var:
        return (a[2], False) if var[1].lower() == a[1] else (None, True)
    return None, False
