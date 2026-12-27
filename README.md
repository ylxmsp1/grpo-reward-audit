# grpo-reward-audit

Lightweight Python CLI and library for auditing GRPO rollout groups, zero-variance reward collapse, length-bias correlations, and n-gram train/test overlap.

## What it checks

- **Zero-variance groups.** A GRPO group whose rewards are all equal has no advantage signal. The audit counts all-zero groups, all-one groups, and any other constant-reward group.
- **pass@k vs mean reward.** For each group with at least `k` samples, it reports the unbiased pass@k estimator and the mean reward. A sample counts as a success when `reward >= success_threshold` (default 1.0).
- **Length bias.** Pearson correlation between response token length and reward, as a length-hacking diagnostic. The correlation is `n/a` when length or reward has zero variance.
- **Prompt overlap.** Exact matches after lowercasing and whitespace normalization, plus word n-gram overlap between a train prompt set and an eval prompt set.

## Install

```bash
pip install .
```

No runtime dependencies. Python 3.10+.

## Rollout JSONL

One group per line:

```json
{"group_id": "g1", "rewards": [0, 1, 0, 1], "response_tokens": [20, 70, 25, 66]}
```

Or one sample per line:

```json
{"group_id": "g1", "reward": 0, "response_tokens": 20}
```

`prompt_id` is accepted as an alias of `group_id`. `length` is accepted as an alias of `response_tokens`.

## CLI

```bash
grpo-reward-audit examples/rollouts.jsonl --k 2
grpo-reward-audit examples/rollouts.jsonl --k 2 --json
grpo-reward-audit --train examples/train-prompts.jsonl --eval examples/eval-prompts.jsonl --n 5
```

Prompt files may be JSONL objects with a `prompt`, `text`, or `question` field, or plain text with one prompt per line.

## Example inputs

The files under `examples/` are tiny self-contained example inputs. They are not model outputs, and the numbers below are not benchmark scores.

`examples/rollouts.jsonl`:

```
{"group_id": "g-all-zero", "rewards": [0, 0, 0, 0], "response_tokens": [40, 44, 38, 41]}
{"group_id": "g-all-one", "rewards": [1, 1, 1, 1], "response_tokens": [80, 76, 90, 84]}
{"group_id": "g-mixed-a", "rewards": [0, 1, 0, 1], "response_tokens": [20, 70, 25, 66]}
{"group_id": "g-mixed-b", "rewards": [1, 0, 0, 0], "response_tokens": [55, 18, 22, 16]}
{"group_id": "g-short", "reward": 0, "response_tokens": 12}
{"group_id": "g-short", "reward": 1, "response_tokens": 30}
```

Output of `grpo-reward-audit examples/rollouts.jsonl --k 2`:

```
samples=18  groups=5  k=2  success_threshold=1.0
mean_reward=0.444444
mean_pass_at_k=0.666667
pass@k groups used=5  skipped=0
all_zero_groups=1  all_one_groups=1  zero_variance_groups=2  zero_variance_fraction=0.400000
length_reward_pearson=0.814582  pairs=18

group           n   mean_r   succ   pass@k  all0  all1 zero_var
---------------------------------------------------------------
g-all-zero      4   0.0000      0   0.0000  True False     True
g-all-one       4   1.0000      4   1.0000 False  True     True
g-mixed-a       4   0.5000      2   0.8333 False False    False
g-mixed-b       4   0.2500      1   0.5000 False False    False
g-short         2   0.5000      1   1.0000 False False    False
```

Output of `grpo-reward-audit --train examples/train-prompts.jsonl --eval examples/eval-prompts.jsonl --n 5`:

```
n=5  train_prompts=3  eval_prompts=3
exact_overlap=1  fraction=0.333333
ngram_overlap=2  fraction=0.666667
mean_ngram_containment=0.571429
exact match ids: e1
n-gram overlap ids: e1, e2
```

## Library

```python
from grpo_reward_audit import audit_rollouts, load_rollouts

samples = load_rollouts("examples/rollouts.jsonl")
print(audit_rollouts(samples, k=2)["zero_variance_groups"])
```

## Tests

```bash
pytest
```

## License

MIT
