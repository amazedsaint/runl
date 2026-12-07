"""runtime-learn-sdk: Lean 4 formally verified runtime-learning SDK for frozen models."""

from .continual import DynamicSkillPool, OrthogonalContinualLearner, TaskRunResult
from .evidence_gate import FixedShareEvidenceGate, GateStepResult
from .lean_bridge import DEFAULT_LEAN_BIN, LeanVerificationError, verify_with_lean
from .margin_shield import FastWeaveMarginShield, MarginDecision
from .mistake_cache import MistakeGatedEditMemory
from .transactional import TrackedStore, TransactionalRuntimeLearner, TxExecutionTrace
from .types import (
    CacheEntry,
    CommitReceipt,
    Provenance,
    StreamEvent,
    frac_to_pair,
    pair_to_frac,
    to_exact_fraction,
)

__all__ = [
    "CacheEntry",
    "CommitReceipt",
    "DEFAULT_LEAN_BIN",
    "DynamicSkillPool",
    "FastWeaveMarginShield",
    "FixedShareEvidenceGate",
    "GateStepResult",
    "LeanVerificationError",
    "MarginDecision",
    "MistakeGatedEditMemory",
    "OrthogonalContinualLearner",
    "Provenance",
    "StreamEvent",
    "TaskRunResult",
    "TrackedStore",
    "TransactionalRuntimeLearner",
    "TxExecutionTrace",
    "frac_to_pair",
    "pair_to_frac",
    "to_exact_fraction",
    "verify_with_lean",
]
