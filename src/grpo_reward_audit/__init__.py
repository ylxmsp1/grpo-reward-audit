"""Audit GRPO rollout groups, reward collapse, length bias, and prompt overlap."""

from .audit import audit_overlap, audit_rollouts, load_prompts, load_rollouts, pass_at_k, pearson

__all__ = [
    "audit_overlap",
    "audit_rollouts",
    "load_prompts",
    "load_rollouts",
    "pass_at_k",
    "pearson",
]
__version__ = "0.1.0"
