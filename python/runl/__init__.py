"""runl — Formally Verified Safe Online Router, Canary Firewall & Runtime Learning SDK.

Exact-rational Python SDK backed by a zero-Mathlib Lean 4.36.0 safety kernel
(51 audited theorems, zero ``sorry``, standard axioms only) and native verifier
(``runl-verify``).
"""

from .continual import DynamicSkillPool, OrthogonalContinualLearner, TaskRunResult
from .evidence_gate import FixedShareEvidenceGate, GateStepResult
from .firewall import (
    CanaryExampleOutcome,
    CanaryFirewall,
    CanaryVerdict,
    FleetDeploymentController,
    HardGuardrailConfig,
    PromotionRecord,
    canary_passes_msprt,
    canonical_policy_hash,
    check_sample_ratio_mismatch,
)
from .lean_bridge import DEFAULT_LEAN_BIN, LeanVerificationError, verify_with_lean
from .margin_shield import LogitMarginShield, MarginDecision
from .mistake_cache import MistakeGatedEditMemory
from .providers import (
    AnthropicRoute,
    CallableRoute,
    OpenAICompatibleRoute,
    RouteProvider,
    RouteResponse,
    SimulatedRoute,
    TimeoutProtectedRoute,
)
from .router import CompletedAuditWindow, SafeFleetRouter, ServeResult
from .scoring import (
    FullInfoStep,
    binary_outcome_to_likelihood,
    logprob_to_likelihood,
    quantize_positive_likelihood,
    safe_likelihoods,
    score_to_likelihood,
    utility_to_likelihood,
)
from .transactional import TrackedStore, TransactionalLearner, TxExecutionTrace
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
    # Universal Safe Online Router & Canary Firewall
    "SafeFleetRouter",
    "ServeResult",
    "CompletedAuditWindow",
    "CanaryFirewall",
    "CanaryExampleOutcome",
    "CanaryVerdict",
    "HardGuardrailConfig",
    "PromotionRecord",
    "FleetDeploymentController",
    "canary_passes_msprt",
    "canonical_policy_hash",
    "check_sample_ratio_mismatch",
    # Scoring & Providers
    "FullInfoStep",
    "quantize_positive_likelihood",
    "logprob_to_likelihood",
    "binary_outcome_to_likelihood",
    "score_to_likelihood",
    "utility_to_likelihood",
    "safe_likelihoods",
    "RouteProvider",
    "RouteResponse",
    "CallableRoute",
    "TimeoutProtectedRoute",
    "OpenAICompatibleRoute",
    "AnthropicRoute",
    "SimulatedRoute",
    # Verified Core Kernel Primitives (100% backwards-compatible)
    "CacheEntry",
    "CommitReceipt",
    "DEFAULT_LEAN_BIN",
    "DynamicSkillPool",
    "FixedShareEvidenceGate",
    "GateStepResult",
    "LeanVerificationError",
    "LogitMarginShield",
    "MarginDecision",
    "MistakeGatedEditMemory",
    "OrthogonalContinualLearner",
    "Provenance",
    "StreamEvent",
    "TaskRunResult",
    "TrackedStore",
    "TransactionalLearner",
    "TxExecutionTrace",
    "frac_to_pair",
    "pair_to_frac",
    "to_exact_fraction",
    "verify_with_lean",
]
