import json
from pathlib import Path

import pytest

from grpo_reward_audit.audit import (
    audit_overlap,
    audit_rollouts,
    load_prompts,
    load_rollouts,
    pass_at_k,
    pearson,
)
from grpo_reward_audit.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_pass_at_k_known_values():
    assert pass_at_k(4, 0, 2) == 0.0
    assert pass_at_k(4, 4, 2) == 1.0
    # n=4, c=1, k=2: 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5
    assert pass_at_k(4, 1, 2) == pytest.approx(0.5)
    # n=4, c=2, k=2: 1 - C(2,2)/C(4,2) = 1 - 1/6
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)


def test_pearson_perfect_and_undefined():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None


def test_rollout_audit_flags_collapse_and_pass_at_k():
    samples = load_rollouts(EXAMPLES / "rollouts.jsonl")
    result = audit_rollouts(samples, k=2)
    assert result["groups"] == 5
    assert result["samples"] == 18
    assert result["all_zero_groups"] == 1
    assert result["all_one_groups"] == 1
    assert result["zero_variance_groups"] == 2
    by_id = {row["group_id"]: row for row in result["group_reports"]}
    assert by_id["g-all-zero"]["zero_advantage"] is True
    assert by_id["g-all-one"]["zero_advantage"] is True
    assert by_id["g-mixed-a"]["zero_variance"] is False
    assert by_id["g-mixed-a"]["pass_at_k"] == pytest.approx(1 - 1 / 6)
    assert by_id["g-short"]["n"] == 2
    assert by_id["g-short"]["pass_at_k"] == pytest.approx(1.0)
    assert result["length_reward_pearson"] is not None
    assert result["length_reward_pearson"] > 0


def test_grouped_and_sample_lines_match(tmp_path: Path):
    grouped = tmp_path / "grouped.jsonl"
    flat = tmp_path / "flat.jsonl"
    grouped.write_text('{"group_id": "a", "rewards": [0, 1], "response_tokens": [3, 9]}\n', encoding="utf-8")
    flat.write_text(
        '{"group_id": "a", "reward": 0, "response_tokens": 3}\n{"group_id": "a", "reward": 1, "response_tokens": 9}\n',
        encoding="utf-8",
    )
    assert load_rollouts(grouped) == load_rollouts(flat)


def test_overlap_exact_and_ngram():
    train = load_prompts(EXAMPLES / "train-prompts.jsonl")
    eval_prompts = load_prompts(EXAMPLES / "eval-prompts.jsonl")
    result = audit_overlap(train, eval_prompts, n=5)
    assert result["exact_overlap_count"] == 1
    assert result["exact_matches"][0]["id"] == "e1"
    ids = {item["id"] for item in result["ngram_matches"]}
    assert "e1" in ids
    assert "e2" in ids
    assert "e3" not in ids


def test_overlap_normalizes_case_and_space(tmp_path: Path):
    train = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    train.write_text("Hello   World from the lab\n", encoding="utf-8")
    eval_path.write_text('{"id": "x", "prompt": "hello world from the lab"}\n', encoding="utf-8")
    result = audit_overlap(load_prompts(train), load_prompts(eval_path), n=3)
    assert result["exact_overlap_count"] == 1


def test_cli_rollouts_and_overlap(capsys):
    assert main([str(EXAMPLES / "rollouts.jsonl"), "--k", "2", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_zero_groups"] == 1
    assert payload["zero_variance_groups"] == 2

    assert main([str(EXAMPLES / "rollouts.jsonl"), "--k", "2"]) == 0
    table = capsys.readouterr().out
    assert "zero_variance_groups=2" in table
    assert "length_reward_pearson=" in table

    assert main([
        "--train", str(EXAMPLES / "train-prompts.jsonl"),
        "--eval", str(EXAMPLES / "eval-prompts.jsonl"),
        "--n", "5",
    ]) == 0
    overlap = capsys.readouterr().out
    assert "exact_overlap=1" in overlap


def test_bad_jsonl(tmp_path: Path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    assert main([str(path)]) == 2
    assert "invalid JSON" in capsys.readouterr().err
