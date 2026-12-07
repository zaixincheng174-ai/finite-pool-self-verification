"""Verifier texts, complete-string probabilities and Cal-1-only weight fitting."""

import math
import re
import statistics
from common import MODELS, seed


def judge_text(item, target, peers=None, generative=False):
    text = item["question"]
    if peers is not None:
        text += "\nPeer proposals (may be incorrect):\n" + "\n".join(
            f"Peer {i + 1}: {p['text']}" for i, p in enumerate(peers)
        )
    text += "\nCandidate solution:\n" + target["text"]
    if generative:
        return (
            text
            + "\nOn the first line give exactly Verdict: VALID or Verdict: INVALID."
        )
    return (
        text
        + "\nIs the candidate solution correct? Answer only VALID or INVALID.\nVerdict:"
    )


def sigmoid(x):
    z = math.exp(-abs(x))
    v = 1 / (1 + z) if x >= 0 else z / (1 + z)
    return min(math.nextafter(1.0, 0.0), max(math.nextafter(0.0, 1.0), v))


def fit(rows, field):
    if not rows or any(r["fold"] != "cal1" for r in rows):
        raise ValueError("fit requires Cal-1 judgments")
    balanced = [r[field] for r in rows if r["k"] in (r["R"] // 2, (r["R"] + 1) // 2)]
    zero = [r for r in rows if r["k"] == 0]
    if not balanced or not zero:
        raise ValueError("missing balanced or all-correct panel")
    labels = {}
    for r in zero:
        labels.setdefault((r["id"], r["R"]), set()).add(r["correct"])
    if any(v != {True, False} for v in labels.values()) or {r["id"] for r in zero} != {
        r["id"] for r in rows
    }:
        raise ValueError("all-correct panels need paired correct and wrong targets")
    if any(not math.isfinite(r[field]) for r in rows):
        raise ValueError("nonfinite verifier score")
    tau = statistics.median(balanced)
    choices = []
    for beta in (0.5, 1.0, 2.0):
        weights = [sigmoid(beta * (r[field] - tau)) for r in rows]
        outside = sum(not 0.02 <= w <= 0.98 for w in weights) / len(weights)
        means = [
            statistics.mean(
                sigmoid(beta * (r[field] - tau)) for r in zero if r["correct"] == y
            )
            for y in (True, False)
        ]
        choices.append(dict(beta=beta, J=means[0] - means[1], outside=outside))
    valid = [p for p in choices if p["outside"] <= 0.10]
    winner = (
        min(valid, key=lambda p: (-p["J"], p["beta"]))
        if valid
        else min(choices, key=lambda p: (p["outside"], p["beta"]))
    )
    return dict(
        tau=tau, beta=winner["beta"], saturation_fallback=not valid, choices=choices
    )


def freeze(rows):
    return {"peer": fit(rows, "peer"), "blind": fit(rows, "blind"), "u_min": 0.02}


def weights(vector, cal, rule="soft", alpha=0.0):
    if not 0 <= alpha <= 1:
        raise ValueError("anchor fraction outside [0,1]")
    peer = cal["peer"]
    blind = cal["blind"]
    if rule == "soft":
        w = [sigmoid(peer["beta"] * (s - peer["tau"])) for s in vector["peer"]]
    elif rule == "hard":
        w = [float(s >= peer["tau"]) for s in vector["peer"]]
    elif rule == "uncal_zero":
        w = [float(s >= 0) for s in vector["peer"]]
    elif rule == "vf":
        w = [float(v == 1) for v in vector["verdict"]]
    elif rule == "neutral":
        w = [1.0] * len(vector["wrong"])
    else:
        raise ValueError(rule)
    u = [
        max(cal["u_min"], sigmoid(blind["beta"] * (s - blind["tau"])))
        for s in vector["blind"]
    ]
    if len(w) != len(u) or len(u) != len(vector["wrong"]):
        raise ValueError("inconsistent slot vectors")
    return [(1 - alpha) * x + alpha * y for x, y in zip(w, u)]


def verdict(text):
    lines = text.splitlines()
    mask = (
        re.fullmatch(r"Verdict:[ \t]+(VALID|INVALID)[.!]?", lines[0].strip())
        if lines
        else None
    )
    return None if mask is None else int(mask[1] == "VALID")


class Native:
    """vLLM backend loaded on the authorized worker only. No model imports at module load."""

    def __init__(self, model):
        from vllm import LLM, SamplingParams

        repo, rev = MODELS[model]
        self.model = model
        self.params = SamplingParams
        self.engine = LLM(
            model=repo,
            revision=rev,
            tokenizer_revision=rev,
            dtype="bfloat16",
            max_model_len=12288,
            gpu_memory_utilization=0.88,
            max_num_seqs=256,
            generation_config="vllm",
            enable_prefix_caching=True,
            logprobs_mode="raw_logprobs",
        )
        self.tokenizer = self.engine.get_tokenizer()

    def chat(self, text):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def scores(self, texts):
        return complete_strings(
            self.engine, self.tokenizer, [self.chat(t) for t in texts], self.params
        )

    def generate(self, texts, seeds, kind, n=1, max_tokens=None):
        cap = max_tokens or {"kk": 512, "math": 512, "refinement": 1024, "vf": 24}[kind]
        prompts = [
            {
                "prompt_token_ids": self.tokenizer.encode(
                    self.chat(t), add_special_tokens=False
                )
            }
            for t in texts
        ]
        # The first completed line resolves the verdict; leading formatting failures count in coverage.
        opts = [
            self.params(
                n=n,
                temperature=0 if kind == "vf" else 0.7,
                top_p=1 if kind == "vf" else 0.95,
                max_tokens=cap,
                seed=int(s % 2**31),
                stop=["Verdict: VALID", "Verdict: INVALID", "\n"]
                if kind == "vf"
                else None,
                include_stop_str_in_output=kind == "vf",
            )
            for s in seeds
        ]
        results = self.engine.generate(prompts, opts, use_tqdm=False)
        return [
            [
                dict(
                    text=v.text,
                    tokens=len(v.token_ids),
                    finish=v.finish_reason,
                    seed=int(s % 2**31),
                    index=v.index,
                )
                for v in o.outputs
            ]
            for o, s in zip(results, seeds, strict=True)
        ]


def complete_strings(engine, tokenizer, prompts, params):
    """Score the sampled token in raw-logprob mode, before the one-token allow mask."""
    output = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=prompts.__getitem__)
    for start in range(0, len(order), 128):
        ids = order[start : start + 128]
        jobs = []
        opts = []
        sides = []
        for idx in ids:
            p = prompts[idx]
            prefix = tokenizer.encode(p, add_special_tokens=False)
            for label in ("VALID", "INVALID"):
                full = tokenizer.encode(p + label, add_special_tokens=False)
                if full[: len(prefix)] != prefix or len(full) == len(prefix):
                    raise ValueError("ambiguous verdict suffix boundary")
                suffix = full[len(prefix) :]
                sides.append(dict(token_ids=suffix, logprobs=[]))
                for j, t in enumerate(suffix):
                    jobs.append({"prompt_token_ids": prefix + suffix[:j]})
                    opts.append(
                        params(
                            temperature=0,
                            max_tokens=1,
                            logprobs=0,
                            allowed_token_ids=[t],
                        )
                    )
        outputs = iter(engine.generate(jobs, opts, use_tqdm=False))
        for side in sides:
            for t in side["token_ids"]:
                out = next(outputs).outputs[0]
                if list(out.token_ids) != [t]:
                    raise ValueError("forced token mismatch")
                side["logprobs"].append(float(out.logprobs[0][t].logprob))
            side["total"] = math.fsum(side["logprobs"])
        for idx, a, b in zip(ids, sides[::2], sides[1::2], strict=True):
            output[idx] = dict(
                prompt=prompts[idx], valid=a, invalid=b, score=a["total"] - b["total"]
            )
    return output


def hf_audit(model, rows, count=256):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, rev = MODELS[model]
    unique = {r["item_id"]: r for r in rows}
    chosen = sorted(unique.values(), key=lambda r: seed("audit", r["prompt"]))[:count]
    if len(chosen) != count or len({r["item_id"] for r in chosen}) != count:
        raise ValueError("insufficient distinct reference prompts")
    free_before, total_memory = torch.cuda.mem_get_info()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    net = (
        AutoModelForCausalLM.from_pretrained(
            repo, revision=rev, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    audit = []
    with torch.inference_mode():
        for r in chosen:
            p = tok.encode(r["prompt"], add_special_tokens=False)
            totals = {}
            for label in ("valid", "invalid"):
                ids = r[label]["token_ids"]
                if not ids or p + ids != tok.encode(
                    r["prompt"] + label.upper(), add_special_tokens=False
                ):
                    raise ValueError("reference tokenization mismatch")
                result = net(
                    input_ids=torch.tensor([p + ids[:-1]], device="cuda"),
                    use_cache=False,
                    logits_to_keep=len(ids),
                )
                logs = result.logits[0].float().log_softmax(dim=-1)
                token_logs = logs[range(len(ids)), ids].tolist()
                totals[label] = dict(
                    token_ids=ids,
                    hf_token_logprobs=token_logs,
                    hf=math.fsum(token_logs),
                    vllm=r[label]["total"],
                )
            score = totals["valid"]["hf"] - totals["invalid"]["hf"]
            peer = r["peer_rule"]
            soft = lambda x: sigmoid(peer["beta"] * (x - peer["tau"]))
            audit.append(
                dict(
                    item_id=r["item_id"],
                    family=r["family"],
                    strings=totals,
                    hf=score,
                    vllm=r["score"],
                    difference=score - r["score"],
                    hf_weight=soft(score),
                    vllm_weight=soft(r["score"]),
                    hard_match=(score >= peer["tau"]) == (r["score"] >= peer["tau"]),
                    zero_threshold_match=(score >= 0) == (r["score"] >= 0),
                )
            )
    import os

    return dict(
        model=repo,
        revision=rev,
        dtype=str(next(net.parameters()).dtype),
        batch_size=1,
        backend="transformers",
        gpu_free_before_load=int(free_before),
        gpu_total_bytes=int(total_memory),
        audit_pid=os.getpid(),
        controller_pid=os.getppid(),
        rows=audit,
        statistics=audit_statistics(audit),
    )


def audit_statistics(rows):
    def differences(values):
        return dict(
            median=statistics.median(values),
            p95=statistics.quantiles(values, n=100, method="inclusive")[94],
            maximum=max(values),
        )

    x = [r["vllm"] for r in rows]
    y = [r["hf"] for r in rows]
    dw = [abs(r["hf_weight"] - r["vllm_weight"]) for r in rows]
    varying = len(set(x)) > 1 and len(set(y)) > 1
    return dict(
        n=len(rows),
        distinct_items=len({r["item_id"] for r in rows}),
        log_odds_abs=differences([abs(r["difference"]) for r in rows]),
        pearson=statistics.correlation(x, y) if varying else None,
        spearman=statistics.correlation(x, y, method="ranked") if varying else None,
        soft_weight_abs=differences(dw),
        weight_within_001=statistics.mean(d <= 0.01 for d in dw),
        hard_agreement=statistics.mean(r["hard_match"] for r in rows),
        zero_threshold_agreement=statistics.mean(
            r["zero_threshold_match"] for r in rows
        ),
    )
