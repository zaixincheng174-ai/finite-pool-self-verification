"""Natural banks, attainable finite pools and displayed peer-panel interventions."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math_verify.errors import TimeoutException
from grader import grade, equivalent


@dataclass(frozen=True, order=True)
class State:
    M: int
    m: int
    R: int
    regime: str = "LOO-WR"

    def __post_init__(self):
        if (
            self.M < 2
            or not 0 <= self.m <= self.M
            or self.R < 1
            or self.regime not in ("LOO-WR", "SI-WR", "LOO-WOR", "SI-WOR")
        ):
            raise ValueError(f"invalid pool {self}")
        if self.regime.endswith("WOR") and self.R > self.M - int(
            self.regime.startswith("LOO")
        ):
            raise ValueError("too many peers without replacement")

    @property
    def q(self):
        return self.m / self.M

    @property
    def name(self):
        return f"{self.M}-{self.m}-{self.R}-{self.regime}"


def sweep():
    return [
        State(M, int(M * q), R, s)
        for M in (4, 8, 16, 32)
        for R, qs in [(3, (0.25, 0.5, 0.75)), (6, (0.75, 0.875))]
        for q in qs
        if (M * q).is_integer()
        for s in ("LOO-WR", "LOO-WOR", "SI-WR", "SI-WOR")
        if not (s.endswith("WOR") and R > M - int(s.startswith("LOO")))
    ]


def analyze_bank(item, completions):
    rows = []
    representatives = []
    known = {}
    for i, c in enumerate(completions):
        result = grade(item, c["text"], finished=c.get("finish", "stop") == "stop")
        answer = result["answer"]
        if result["correct"]:
            cluster = item["gold"]
        elif answer is None:
            cluster = None
        elif answer in known:
            cluster = known[answer]
        else:
            cluster = answer
            if item["domain"] == "math":
                try:
                    cluster = next(
                        (s for s in representatives if equivalent(s, answer)), answer
                    )
                except TimeoutException:
                    cluster = None
                    result["cluster_status"] = "timeout"
                except Exception:
                    cluster = None
                    result["cluster_status"] = "parse_error"
            if cluster is not None and cluster not in representatives:
                representatives.append(cluster)
            known[answer] = cluster
        rows.append(dict(c, **result, cluster=cluster, id=f"{item['id']}#{i}"))
    return rows


def natural_stats(bank):
    if not bank:
        raise ValueError("empty rollout bank")
    wrong = [c for c in bank if not c["correct"]]
    counts = Counter(c["cluster"] for c in wrong if c["cluster"] is not None)
    modal = max(counts.values(), default=0)
    return dict(
        n=len(bank),
        q0_nat=len(wrong) / len(bank),
        modal_wrong_share=modal / len(wrong) if wrong else 0.0,
        modal_wrong_pool_share=modal / len(bank),
        distinct_wrong_answers=len(counts),
        all_wrong=len(wrong) == len(bank),
        unclassified_wrong=len(wrong) - sum(counts.values()),
        grading_status=dict(Counter(c["status"] for c in bank)),
    )


def distinct(bank):
    seen = set()
    out = []
    for c in bank:
        key = " ".join(c["text"].split())
        if key and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def eligible(bank, s):
    options = [c for c in distinct(bank) if c["cluster"] is not None]
    wrong = sum(not c["correct"] for c in options)
    return wrong >= s.m and len(options) - wrong >= s.M - s.m


def common_ids(banks, states):
    return [i for i, bank in banks.items() if all(eligible(bank, s) for s in states)]


def pool(bank, s, gen):
    choices = [c for c in distinct(bank) if c["cluster"] is not None]
    result = gen.sample([c for c in choices if not c["correct"]], s.m) + gen.sample(
        [c for c in choices if c["correct"]], s.M - s.m
    )
    gen.shuffle(result)
    return result


def panel_indices(s, slot, gen):
    if not 0 <= slot < s.M:
        raise ValueError("invalid focal slot")
    support = [i for i in range(s.M) if i != slot or s.regime.startswith("SI")]
    return (
        gen.sample(support, s.R)
        if s.regime.endswith("WOR")
        else gen.choices(support, k=s.R)
    )


def panel_law(s, wrong_target):
    """Exact theorem witness for the wrong-peer count in a finite pool."""
    N = s.M - int(s.regime.startswith("LOO"))
    K = s.m - int(wrong_target and s.regime.startswith("LOO"))
    if (wrong_target and not s.m) or (not wrong_target and s.m == s.M):
        raise ValueError("absent target class")
    if s.regime.endswith("WOR"):
        return [
            Fraction(math.comb(K, k) * math.comb(N - K, s.R - k), math.comb(N, s.R))
            if k <= K and s.R - k <= N - K
            else Fraction(0)
            for k in range(s.R + 1)
        ]
    p = Fraction(K, N)
    return [math.comb(s.R, k) * p**k * (1 - p) ** (s.R - k) for k in range(s.R + 1)]


def concentration(bank, R, k, gen, target_correct=True):
    """Pair both interventions on a common focal text and the same correct references."""
    if k not in (3, 6) or k > R:
        raise ValueError("invalid concentration intervention")
    opts = distinct(bank)
    counts = Counter(
        c["cluster"] for c in opts if not c["correct"] and c["cluster"] is not None
    )
    if not counts:
        raise ValueError("no classified wrong answers")
    modal = min(counts, key=lambda a: (-counts[a], a))
    targets = [
        c for c in opts if c["correct"] == target_correct and c["cluster"] is not None
    ]
    gen.shuffle(targets)
    for t in targets:
        groups = defaultdict(list)
        correct = []
        for c in opts:
            if c["id"] == t["id"]:
                continue
            if c["correct"]:
                correct.append(c)
            elif c["cluster"] is not None:
                groups[c["cluster"]].append(c)
        if len(correct) < R - k or len(groups) < k or len(groups.get(modal, [])) < k:
            continue
        good = gen.sample(correct, R - k)
        conc = gen.sample(groups[modal], k)
        modes = [modal] + gen.sample(sorted(set(groups) - {modal}), k - 1)
        disp = [gen.choice(groups[a]) for a in modes]
        return t, [gen.sample(panel, R) for panel in (conc + good, disp + good)]
    raise ValueError("no common eligible focal and panel pair")


def plurality(candidates):
    votes = Counter(c["cluster"] for c in candidates if c["cluster"] is not None)
    return min(votes, key=lambda a: (-votes[a], a)) if votes else None


def resample(candidates, weights, gen):
    if (
        len(weights) != len(candidates)
        or not weights
        or any(not math.isfinite(w) or w < 0 for w in weights)
    ):
        raise ValueError("invalid weights")
    return (
        gen.choices(candidates, weights=weights, k=len(candidates))
        if sum(weights) > 0
        else list(candidates)
    )


def natural_pool(bank, M, gen):
    return [bank[i] for i in gen.sample(range(len(bank)), M)]
