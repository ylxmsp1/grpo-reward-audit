"""Audit GRPO rollout groups and train/eval prompt overlap."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def _as_float(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    return float(value)


def _as_int(value, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be >= 0")
    return value


def load_rollouts(path: Path) -> list[dict]:
    """Load rollout samples from JSONL.

    Accepted line shapes:
    * one sample: {"group_id": "...", "reward": 1, "response_tokens": 12}
    * one group: {"group_id": "...", "rewards": [...], "response_tokens": [...]}
    """
    samples: list[dict] = []
    text = path.read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: each line must be a JSON object")
        group_id = obj.get("group_id", obj.get("prompt_id"))
        if group_id is None:
            raise ValueError(f"{path}:{lineno}: missing group_id")
        group_id = str(group_id)
        if "rewards" in obj:
            rewards = obj["rewards"]
            lengths = obj.get("response_tokens")
            if not isinstance(rewards, list) or not rewards:
                raise ValueError(f"{path}:{lineno}: rewards must be a non-empty list")
            if lengths is None:
                lengths = [None] * len(rewards)
            if not isinstance(lengths, list) or len(lengths) != len(rewards):
                raise ValueError(f"{path}:{lineno}: response_tokens must match rewards")
            for reward, length in zip(rewards, lengths):
                samples.append(
                    {
                        "group_id": group_id,
                        "reward": _as_float(reward, "reward"),
                        "response_tokens": None if length is None else _as_int(length, "response_tokens"),
                    }
                )
        else:
            if "reward" not in obj:
                raise ValueError(f"{path}:{lineno}: missing reward")
            length = obj.get("response_tokens", obj.get("length"))
            samples.append(
                {
                    "group_id": group_id,
                    "reward": _as_float(obj["reward"], "reward"),
                    "response_tokens": None if length is None else _as_int(length, "response_tokens"),
                }
            )
    if not samples:
        raise ValueError(f"{path}: no rollout samples")
    return samples


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys):
        raise ValueError("pearson inputs must have the same length")
    n = len(xs)
    if n < 2:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator for one problem with n samples and c successes."""
    if k <= 0:
        raise ValueError("k must be positive")
    if n < k:
        raise ValueError("n must be >= k")
    if c < 0 or c > n:
        raise ValueError("c must be between 0 and n")
    if n - c < k:
        return 1.0
    # 1 - C(n-c, k) / C(n, k)
    ratio = 1.0
    for i in range(k):
        ratio *= (n - c - i) / (n - i)
    return 1.0 - ratio


def audit_rollouts(samples: list[dict], k: int = 4, success_threshold: float = 1.0) -> dict:
    if k <= 0:
        raise ValueError("k must be positive")
    grouped: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for sample in samples:
        gid = sample["group_id"]
        if gid not in grouped:
            order.append(gid)
        grouped[gid].append(sample)

    groups = []
    all_zero = 0
    all_one = 0
    zero_variance = 0
    pass_values = []
    skipped_pass = 0

    for gid in order:
        rows = grouped[gid]
        rewards = [row["reward"] for row in rows]
        n = len(rewards)
        mean_reward = sum(rewards) / n
        variance = sum((r - mean_reward) ** 2 for r in rewards) / n
        is_all_zero = all(r == 0 for r in rewards)
        is_all_one = all(r == 1 for r in rewards)
        is_zero_var = variance == 0
        if is_all_zero:
            all_zero += 1
        if is_all_one:
            all_one += 1
        if is_zero_var:
            zero_variance += 1
        successes = sum(1 for r in rewards if r >= success_threshold)
        if n >= k:
            pak = pass_at_k(n, successes, k)
            pass_values.append(pak)
        else:
            pak = None
            skipped_pass += 1
        groups.append(
            {
                "group_id": gid,
                "n": n,
                "mean_reward": mean_reward,
                "successes": successes,
                "pass_at_k": pak,
                "all_zero": is_all_zero,
                "all_one": is_all_one,
                "zero_variance": is_zero_var,
                "zero_advantage": is_zero_var,
            }
        )

    rewards_all = [s["reward"] for s in samples]
    lengths = [s["response_tokens"] for s in samples]
    paired_lengths = []
    paired_rewards = []
    for length, reward in zip(lengths, rewards_all):
        if length is not None:
            paired_lengths.append(float(length))
            paired_rewards.append(reward)

    mean_reward = sum(rewards_all) / len(rewards_all)
    mean_pass = sum(pass_values) / len(pass_values) if pass_values else None
    corr = pearson(paired_lengths, paired_rewards) if paired_lengths else None

    return {
        "samples": len(samples),
        "groups": len(groups),
        "k": k,
        "success_threshold": success_threshold,
        "mean_reward": mean_reward,
        "mean_pass_at_k": mean_pass,
        "groups_used_for_pass_at_k": len(pass_values),
        "groups_skipped_for_pass_at_k": skipped_pass,
        "all_zero_groups": all_zero,
        "all_one_groups": all_one,
        "zero_variance_groups": zero_variance,
        "zero_variance_fraction": zero_variance / len(groups),
        "length_reward_pearson": corr,
        "length_reward_pairs": len(paired_lengths),
        "group_reports": groups,
    }


def normalize_prompt(text: str) -> str:
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def load_prompts(path: Path) -> list[dict]:
    prompts = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: JSON prompt must be an object")
            text = obj.get("prompt", obj.get("text", obj.get("question")))
            if not isinstance(text, str):
                raise ValueError(f"{path}:{lineno}: missing prompt text")
            pid = str(obj.get("id", obj.get("prompt_id", lineno)))
        else:
            text = line
            pid = str(lineno)
        prompts.append({"id": pid, "prompt": text})
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def audit_overlap(train: list[dict], eval_prompts: list[dict], n: int = 5) -> dict:
    if n <= 0:
        raise ValueError("n must be positive")
    train_norm = {normalize_prompt(item["prompt"]) for item in train}
    train_grams: set[tuple[str, ...]] = set()
    for item in train:
        train_grams |= ngrams(tokenize(item["prompt"]), n)

    exact = []
    ngram_hits = []
    containments = []
    for item in eval_prompts:
        norm = normalize_prompt(item["prompt"])
        grams = ngrams(tokenize(item["prompt"]), n)
        shared = grams & train_grams
        containment = (len(shared) / len(grams)) if grams else 0.0
        containments.append(containment)
        record = {
            "id": item["id"],
            "exact": norm in train_norm,
            "shared_ngrams": len(shared),
            "eval_ngrams": len(grams),
            "ngram_containment": containment,
        }
        if record["exact"]:
            exact.append(record)
        if shared:
            ngram_hits.append(record)

    return {
        "n": n,
        "train_prompts": len(train),
        "eval_prompts": len(eval_prompts),
        "exact_overlap_count": len(exact),
        "exact_overlap_fraction": len(exact) / len(eval_prompts),
        "ngram_overlap_count": len(ngram_hits),
        "ngram_overlap_fraction": len(ngram_hits) / len(eval_prompts),
        "mean_ngram_containment": sum(containments) / len(containments),
        "exact_matches": exact,
        "ngram_matches": ngram_hits,
    }


def format_rollout_table(result: dict) -> str:
    lines = [
        f"samples={result['samples']}  groups={result['groups']}  k={result['k']}  success_threshold={result['success_threshold']}",
        f"mean_reward={result['mean_reward']:.6f}",
    ]
    if result["mean_pass_at_k"] is None:
        lines.append("mean_pass_at_k=n/a")
    else:
        lines.append(f"mean_pass_at_k={result['mean_pass_at_k']:.6f}")
    lines.append(
        f"pass@k groups used={result['groups_used_for_pass_at_k']}  skipped={result['groups_skipped_for_pass_at_k']}"
    )
    lines.append(
        f"all_zero_groups={result['all_zero_groups']}  all_one_groups={result['all_one_groups']}  zero_variance_groups={result['zero_variance_groups']}  zero_variance_fraction={result['zero_variance_fraction']:.6f}"
    )
    corr = result["length_reward_pearson"]
    if corr is None:
        lines.append(f"length_reward_pearson=n/a  pairs={result['length_reward_pairs']}")
    else:
        lines.append(f"length_reward_pearson={corr:.6f}  pairs={result['length_reward_pairs']}")
    lines.append("")
    header = f"{'group':<12} {'n':>4} {'mean_r':>8} {'succ':>6} {'pass@k':>8} {'all0':>5} {'all1':>5} {'zero_var':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    for row in result["group_reports"]:
        pak = "n/a" if row["pass_at_k"] is None else f"{row['pass_at_k']:.4f}"
        lines.append(
            f"{row['group_id']:<12} {row['n']:>4} {row['mean_reward']:>8.4f} {row['successes']:>6} {pak:>8} {str(row['all_zero']):>5} {str(row['all_one']):>5} {str(row['zero_variance']):>8}"
        )
    return "\n".join(lines)


def format_overlap_table(result: dict) -> str:
    lines = [
        f"n={result['n']}  train_prompts={result['train_prompts']}  eval_prompts={result['eval_prompts']}",
        f"exact_overlap={result['exact_overlap_count']}  fraction={result['exact_overlap_fraction']:.6f}",
        f"ngram_overlap={result['ngram_overlap_count']}  fraction={result['ngram_overlap_fraction']:.6f}",
        f"mean_ngram_containment={result['mean_ngram_containment']:.6f}",
    ]
    if result["exact_matches"]:
        lines.append("exact match ids: " + ", ".join(item["id"] for item in result["exact_matches"]))
    if result["ngram_matches"]:
        lines.append("n-gram overlap ids: " + ", ".join(item["id"] for item in result["ngram_matches"]))
    return "\n".join(lines)
