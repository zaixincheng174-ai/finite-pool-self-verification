"""Final-answer extraction and reference grading. Parsing failures remain auditable."""

import re
import unicodedata
from functools import lru_cache

from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException

from semantic_math import percent_comparison, repaired_gold, scalar_answer


def box_events(text):
    """Report every box, including a trailing incomplete answer."""
    events = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth = 1
        for i in range(m.end(), len(text)):
            if text[i - 1] == "\\":
                continue
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                events.append((m.start(), i + 1, text[m.end() : i].strip()))
                break
        else:
            events.append((m.start(), len(text), None))
    return events


FINAL_MARKER = re.compile(
    r"(?im)(?:\bfinal(?: answer| assignment(?: is)?)?[ \t*]*[:=][ \t*]*|"
    r"\banswer[ \t*]*[:=][ \t*]*|"
    r"\b(?:the (?:final )?answer|final answer|the only (?:possible )?(?:value|answer|solution)) is[ \t]+(?!(?:correct|incorrect|verified)\b)|"
    r"^[ \t*]*(?:final(?: answer)?|answer|####)[ \t*]*(?:is[ \t]+|[ \t]+))"
)
# These patterns bind the rejection to the box as its immediate object or subject.
# Negating a premise, eliminating a variable or counting invalid objects is ordinary reasoning.
REJECTS_OBJECT = re.compile(
    r"(?:\b(?:rul(?:e[ds]?|ing)\s+out|discard(?:ing|ed|s)?|reject(?:ing|ed|s)?|"
    r"exclud(?:e[ds]?|ing)|eliminat(?:e[ds]?|ing)|cannot\s+(?:be|equal)|not(?:\s+equal\s+to)?|never\s+equals?)"
    r"\s+(?:(?:both|the|these|candidate|values?|solutions?|roots?)\s+)*|\\ne(?:q)?\s*|≠\s*)"
    r"(?:(?:[a-z](?:\([a-z]\))?\s*=\s*)?[\s$~]*)\Z",
    re.I,
)
REJECTS_SUBJECT = re.compile(
    r"^[\s$~]*(?:,\s*(?:which\s+|so\s+)?)?(?:(?:is|are|was|were|must be)\s+"
    r"(?:ruled out|rejected|discarded|excluded|eliminated|extraneous|invalid|incorrect|impossible|not\s+(?:a|the|valid|possible|correct)\b)"
    r"|(?:does|do)\s+not\s+(?:satisfy|solve|work)|(?:we\s+)?(?:reject|discard|exclude)\b)",
    re.I,
)
JOIN = re.compile(r"(?:,\s*(?:and|or)?|and|or)\s*(?:[a-z](?:\([a-z]\))?\s*=)?", re.I)


def denied(region, start, end):
    # Math-mode delimiters do not separate a candidate from its rejection.
    delimiters = r"\\[\[\]()]|\$+"
    return bool(
        REJECTS_OBJECT.search(re.sub(delimiters, " ", region[:start]))
        or REJECTS_SUBJECT.match(re.sub(delimiters, " ", region[end:]))
    )


def assertion_parts(region, boxes, allow_cases):
    """Combine explicit lists, or affirmative case conclusions with their own premises."""
    parts = [boxes[-1][2]]
    if any(x[2] is None for x in boxes):
        return None
    for earlier, later in reversed(list(zip(boxes, boxes[1:]))):
        bridge = region[earlier[1] : later[0]].replace("$", "").strip()
        bridge = re.sub(r"\\text\{\s*(and|or)\s*\}", r"\1", bridge).strip()
        aligned = allow_cases and re.fullmatch(r",\s*\\\\\s*[^&\n]+&=[^\n]*=\s*", bridge)
        if not JOIN.fullmatch(bridge) and not aligned:
            break
        parts.insert(0, earlier[2])
    # A rejected alternative supplies no member of an asserted solution set.
    if denied(region, boxes[-len(parts)][0], boxes[-1][1]):
        return None
    if allow_cases and len(parts) == 1 and len(boxes) > 1:
        ends = [0] + [end for _, end, _ in boxes[:-1]]
        clauses = [region[start:pos] for start, (pos, _, _) in zip(ends, boxes)]
        cases = all(
            re.search(r"\bif\b[\s\S]*?\bthen\b[\s\S]*?=\s*$", c, re.I) for c in clauses
        )
        angles = all(
            re.search(
                r"\b(?:(?:this|the (?:first|second|third)) angle is|the other two angles must be equal, so they are)\b[^.]*$",
                c,
                re.I,
            )
            for c in clauses
        )
        bridges = [region[left[1] : right[0]] for left, right in zip(boxes, boxes[1:])]

        # A branch must hand off directly to the next affirmative case. Commentary
        # invalidating a previously boxed trial value breaks the case series.
        def affirmative_handoff(bridge):
            bridge = re.sub(r"^[\s.,:;$\\\[\]]+", "", bridge)
            return re.match(
                r"(?i)(?:if\b|(?:the cosine of )?another angle\b|the other two angles\b|(?:then )?the (?:first|second|third) angle\b)",
                bridge,
            )

        if (
            (cases or angles)
            and all(affirmative_handoff(b) for b in bridges)
            and not any(denied(region, pos, end) for pos, end, _ in boxes)
        ):
            parts = [v for _, _, v in boxes]
    return ", ".join(parts)


def final_answer(text, allow_cases=False, finished=True, multiline=False):
    """Take the last recognized assertion in document order, keeping each box's scope."""
    boxes = box_events(text)
    marks = [
        m
        for m in FINAL_MARKER.finditer(text)
        if not any(start <= m.start() < end for start, end, _ in boxes)
        and not re.search(
            r"\b(?:check(?:ing)?|verify(?:ing)?)\s+(?:(?:our|the|my|this)\s+)?\Z",
            text[: m.start()],
            re.I,
        )
    ]
    marker = marks[-1] if marks else None
    start = marker.end() if marker else 0
    region = text[start:]
    scoped = [(a - start, b - start, v) for a, b, v in boxes if a >= start]
    narrative = NARRATIVE.search(text) if finished else None
    if narrative and narrative.start(1) >= max(start, boxes[-1][1] if boxes else 0):
        return narrative[1].replace(",", "").replace("%", r"\%")
    if scoped:
        return assertion_parts(region, scoped, allow_cases)
    if marker:
        if multiline:
            region = region.lstrip(" *\t\r\n")
        line = region.partition("\n")[0].strip().strip("*").strip()
        return (
            re.split(r"(?:[.?]|(?<![\d)}])!)(?=\s|$)", line, maxsplit=1)[0]
            .strip()
            .strip("$")
            .strip()
            or None
        )
    return None


def tuple_answer(value, n):
    if value is None:
        return None
    named = re.fullmatch(
        r"\s*[\[(]?\s*([A-E]\s*[:=]\s*(?:KNIGHT|KNAVE|[KN])(?:\s*[,;]\s*[A-E]\s*[:=]\s*(?:KNIGHT|KNAVE|[KN]))*)\s*[\])]?[.]?\s*",
        value.upper(),
    )
    if named:
        entries = re.findall(r"([A-E])\s*[:=]\s*(KNIGHT|KNAVE|[KN])", named[1])
        mapping = dict(entries)
        if len(entries) != n or set(mapping) != set("ABCDE"[:n]):
            return None
        return tuple("K" if mapping[k] in ("K", "KNIGHT") else "N" for k in "ABCDE"[:n])
    tokens = re.split(r"[\s,;()\[\]\-]+", value.strip().upper().strip(".").strip())
    tokens = [s for s in tokens if s]
    if len(tokens) == 1 and re.fullmatch("[KN]{%d}" % n, tokens[0]):
        return tuple(tokens[0])
    kinds = {"KNIGHT": "K", "KNAVE": "N", "K": "K", "N": "N"}
    if len(tokens) == n and all(t in kinds for t in tokens):
        return tuple(kinds[t] for t in tokens)
    return None


def normalize_math_unicode(value):
    exponents = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
    value = re.sub(
        r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda m: "^{" + m[0].translate(exponents) + "}", value
    )
    return unicodedata.normalize("NFKC", value)


def literal(value):
    return " ".join(normalize_math_unicode(value).strip().strip("$").split())


@lru_cache(maxsize=8000)
def symbolic(value):
    return parse(
        r"\boxed{" + literal(value) + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        parsing_timeout=3,
        raise_on_error=True,
    )


def equivalent(a, b):
    if literal(a) == literal(b):
        return True
    x, y = symbolic(a), symbolic(b)
    return bool(
        x and y and verify(x, y, strict=True, timeout_seconds=3, raise_on_error=True)
    )


NARRATIVE = re.compile(
    r"(?i)\b(?:therefore|thus|hence|so|in conclusion),\s*(?:(?:the (?:final )?(?:answer|result|value) is)\s+|"
    r"(?:he|she|they) (?:needs?|requires?)\s+)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?)"
    r"(?:\s+(?:years?|units?))?[.!]?\s*\Z"
)


def components(value):
    value = literal(value).strip(".")
    if value.startswith(r"\{") and value.endswith(r"\}"):
        value = value[2:-2]
    elif value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    return [
        s.strip().strip("$").strip()
        for s in re.split(
            r"\s*(?:,|\bor\b|\band\b|\\text\{\s*(?:or|and)\s*\})\s*", value
        )
    ]


def complete_set(expected, answer):
    parts = components(answer)
    pm = re.fullmatch(r"(?:\\pm|±)\s*(.+)", answer)
    if pm:
        parts = [pm[1], "-" + pm[1]]
    if len(parts) != len(expected):
        return False
    remaining = list(expected)
    for p in parts:
        for j, g in enumerate(remaining):
            if equivalent(g, p):
                remaining.pop(j)
                break
        else:
            return False
    return True


# Prefer the terminal named assignment to earlier marked trials in the reasoning.
KK_ENTRY = r"[A-E]\s*[:=]\s*(?:knight|knave|[kn])"
KK_END = re.compile(
    rf"(?<!\w)({KK_ENTRY}(?:\s*[,;]\s*{KK_ENTRY})+)\s*[.)\]\s]*\Z", re.I
)


def grade(item, text, finished=True):
    item = repaired_gold(item)
    answer = final_answer(
        text,
        allow_cases="gold_components" in item,
        finished=finished,
        multiline=item["domain"] == "kk",
    )
    if item["domain"] == "kk":
        clean = text.replace("**", "").replace("`", "")
        terminal = KK_END.search(clean)
        if terminal:
            connector = re.search(r"(?i)\(?\bor\b(?:\s+equivalently)?[):,\s]*\Z",clean[:terminal.start()])
            if connector:
                earlier=KK_END.search(clean[:connector.start()].strip())
                if earlier:
                    options=[tuple_answer(x[1],item["n"]) for x in (earlier,terminal)]
                    if all(options) and options[0]!=options[1]:
                        return dict(answer=None,correct=False,status="ambiguous", alternatives=["".join(x) for x in options])
            answer = terminal[1]
        elif answer is None:
            answer = text.strip()
        assignment = tuple_answer(answer, item["n"])
        key = "".join(assignment) if assignment else None
        return {
            "answer": key,
            "correct": key == item["gold"],
            "status": "graded" if key else "unparsed",
        }
    if answer:
        # Sentence punctuation inside a math delimiter survives line-level splitting.
        token = answer.strip()
        delimited_sentence = re.fullmatch(r"\$([^$]+)\$\.", token)
        if delimited_sentence:
            answer = token = delimited_sentence[1].strip()
        if token.startswith("$") and token.endswith("$"):
            token = token.strip("$").strip()
        if "$" not in token and token.endswith("."):
            answer = re.sub(r"(?<![.\\])\.\Z", "", token)
    alternatives = item.get("gold_alternatives")
    if alternatives and re.search(
        r"\beither point is an acceptable answer\b", text, re.I
    ):
        # The worked solution lists both foci and explicitly offers either one.
        if answer == ", ".join(alternatives):
            answer = alternatives[-1]
    if not answer:
        return {"answer": None, "correct": False, "status": "unparsed"}
    percent = percent_comparison(item, answer)
    if percent is not None:
        scalar, correct = percent
        return dict(answer=literal(scalar), correct=correct, status="graded")
    scalar, conflict = scalar_answer(item, answer)
    if conflict:
        return {"answer":literal(answer),"correct":False,"status":"graded"}
    if scalar is not None:
        answer = scalar.replace(",", "")
    try:
        ok = (
            complete_set(item["gold_components"], answer)
            if "gold_components" in item
            else any(equivalent(g, answer) for g in (alternatives or [item["gold"]]))
        )
        if not ok and not symbolic(answer):
            return {
                "answer": None,
                "correct": False,
                "status": "unparsed",
                "extracted": answer,
            }
        return {"answer": literal(answer), "correct": ok, "status": "graded"}
    except TimeoutException:
        return {
            "answer": None,
            "correct": False,
            "status": "timeout",
            "extracted": answer,
        }
    except Exception as exc:
        return {
            "answer": None,
            "correct": False,
            "status": "parse_error",
            "reason": repr(exc),
            "extracted": answer,
        }
