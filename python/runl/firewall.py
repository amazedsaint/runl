"""4-Layer Transactional Canary Firewall for LLM Fleet Rollouts.

Protects prompt, model, LoRA, quantization, and routing-policy promotions with:
1. **Hard deterministic guardrails** (absolute schema/JSON validity ceiling,
   p99 latency ceiling/ratio, cost cap, refusal-rate delta, sample-ratio
   mismatch check, duplicate-ID rejection, finite-metric enforcement).
2. **Paired statistical & slice-level gating**: paired per-example evaluation
   supporting fixed-horizon Ladder-inspired z-tests (``z=2.5``) and scaled
   mixture-SPRT (mSPRT) sequential tests (without zero-variance auto-accept
   shortcuts), plus slice-level non-inferiority checks blocking Simpson's
   paradox mean-up / slice-down rollouts.
3. **TOCTOU-proof transactional promotion** over ``TrackedStore`` with dynamic
   reuse guard ``D = R U (Post \\ W)`` plus phantom-key insertion detection,
   canonical SHA-256 policy state hashing, crash-safe atomic persistence
   (fsync file + parent directory), synchronized ``rollback_last()`` updating
   both store and ``TransactionalLearner`` ledger, and exact in-place undo
   (``undo o apply = id``).
4. **Independent Lean 4 receipt-chain verification** via ``runl-verify``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

from .lean_bridge import verify_with_lean
from .router import SafeFleetRouter
from .transactional import TrackedStore, TransactionalLearner, TxExecutionTrace
from .types import CommitReceipt


@dataclass(frozen=True)
class CanaryExampleOutcome:
    """Paired evaluation outcome on one canary example for baseline vs. candidate."""

    example_id: str
    baseline_loss: float
    candidate_loss: float
    slice_name: str = "default"
    candidate_schema_ok: bool = True
    baseline_schema_ok: bool = True
    candidate_latency_ms: float = 0.0
    baseline_latency_ms: float = 0.0
    candidate_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    candidate_refused: bool = False
    baseline_refused: bool = False


@dataclass(frozen=True)
class HardGuardrailConfig:
    """Deterministic hard guardrails that veto a rollout regardless of mean loss."""

    max_schema_break_rate: float = 0.005
    max_p99_latency_ms: float | None = None
    max_p99_latency_ratio: float | None = 1.50
    max_mean_cost_ratio: float | None = 1.50
    max_refusal_rate_increase: float = 0.01
    max_slice_regression: float = 0.02
    min_slice_samples: int = 5
    check_srm_alpha: float = 0.001


@dataclass(frozen=True)
class CanaryVerdict:
    """Detailed structured result from ``CanaryFirewall.evaluate_canary()``."""

    passed: bool
    hard_guardrails_ok: bool
    statistical_gate_ok: bool
    slice_guard_ok: bool
    mean_diff: float
    se_diff: float
    n_examples: int
    candidate_mean_loss: float
    baseline_mean_loss: float
    test_method: str
    msprt_lambda: float | None = None
    failures: tuple[str, ...] = ()
    slice_means: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(q * len(s)))))
    return float(s[idx])


def _chi2_1dof_critical(alpha: float) -> float:
    """Upper-tail critical value of chi^2(1) = (Phi^{-1}(1 - alpha/2))^2 via Acklam's inverse normal."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    # Binary search on math.erfc(z / sqrt(2)) == alpha (exact to 1e-12, zero deps)
    lo, hi = 0.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = math.erfc(mid / math.sqrt(2.0))
        if p > alpha:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    return z * z


def check_sample_ratio_mismatch(
    n_control: int,
    n_treatment: int,
    *,
    expected_ratio: float = 0.5,
    alpha: float = 0.001,
) -> tuple[bool, float]:
    """Pearson chi-squared check for sample-ratio mismatch (SRM), rejecting negative counts."""
    if (
        isinstance(n_control, bool)
        or isinstance(n_treatment, bool)
        or not isinstance(n_control, int)
        or not isinstance(n_treatment, int)
        or n_control < 0
        or n_treatment < 0
    ):
        return False, float("inf")
    total = n_control + n_treatment
    if total <= 0 or not (0.0 < expected_ratio < 1.0):
        return False, float("inf")
    e_treat = total * expected_ratio
    e_ctrl = total * (1.0 - expected_ratio)
    chi2 = ((n_treatment - e_treat) ** 2) / e_treat + ((n_control - e_ctrl) ** 2) / e_ctrl
    crit = _chi2_1dof_critical(alpha)
    return (chi2 <= crit), chi2


def canary_passes_msprt(
    per_example_diffs: Sequence[float],
    *,
    alpha: float = 0.01,
    tau_sq: float = 0.04,
    min_improvement: float = 0.0,
    min_samples: int = 10,
) -> tuple[bool, float]:
    """One-sided mixture Sequential Probability Ratio Test (mSPRT) with overflow-safe scaling.

    Tests ``H0: E[d] >= -min_improvement`` vs ``H1: E[d] < -min_improvement``
    (negative ``d`` = candidate improves over baseline) in scaled coordinates to
    prevent ``max_abs**2`` overflow, and fails closed on zero/degenerate variance
    (never auto-accepting constant tiny diffs).

    Note: Uses an empirical plug-in sample variance estimate; for non-Gaussian or
    heavy-tailed losses, treat this as an asymptotic sequential guard rather than
    a distribution-free finite-sample guarantee.
    """
    for name, val in (("alpha", alpha), ("tau_sq", tau_sq), ("min_improvement", min_improvement)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
    a = float(alpha)
    tsq = float(tau_sq)
    m_imp = float(min_improvement)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {a}")
    if tsq <= 0.0:
        raise ValueError(f"tau_sq must be > 0, got {tsq}")
    if m_imp < 0.0:
        raise ValueError(f"min_improvement must be >= 0, got {m_imp}")

    n = len(per_example_diffs)
    if n < max(2, min_samples):
        return False, 0.0
    vals: list[float] = []
    for x in per_example_diffs:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return False, 0.0
        fx = float(x)
        if not math.isfinite(fx):
            return False, 0.0
        # Test shifted variable d_i + min_improvement against null mean >= 0
        vals.append(fx + m_imp)

    mean_s = sum(vals) / n
    if mean_s >= 0.0:
        return False, 0.0

    max_abs = max(abs(v) for v in vals)
    if max_abs == 0.0:
        return False, 0.0

    # Overflow-safe scaled coordinates (divide all values by max_abs)
    inv_s = 1.0 / max_abs
    sm = mean_s * inv_s
    ss = sum(((v * inv_s) - sm) ** 2 for v in vals) / (n - 1)

    # Fail closed on zero/near-zero variance (blocks variance-hacking & discrete-tail inflation)
    if ss < 1e-12:
        return False, 0.0

    tau_scaled = (tsq * inv_s) * inv_s
    if not math.isfinite(tau_scaled) or tau_scaled <= 0.0:
        return False, 0.0

    denom = ss + n * tau_scaled
    log_lr = 0.5 * math.log(ss / denom) + (n * n * tau_scaled * sm * sm) / (2.0 * ss * denom)
    if not math.isfinite(log_lr):
        return False, 0.0
    threshold = math.log(2.0 / a)
    return (log_lr >= threshold), log_lr


def canonical_policy_hash(config: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash of canonicalized policy config (prevents UUID laundering)."""
    blob = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PromotionRecord:
    """Audit record of a committed transactional rollout."""

    state_hash: str
    receipt: CommitReceipt
    guard_keys: frozenset[str]
    verdict: CanaryVerdict
    trace: TxExecutionTrace


class CanaryFirewall:
    """Transactional 4-layer rollout firewall for any LLM fleet configuration."""

    def __init__(
        self,
        initial_config: Mapping[str, Any],
        *,
        initial_canary_loss: Fraction | float,
        budget_limit: Fraction | float = Fraction(5, 100),
        guardrails: HardGuardrailConfig | None = None,
        z_threshold: float = 2.5,
        use_msprt: bool = False,
        msprt_alpha: float = 0.01,
        msprt_tau_sq: float = 0.04,
        min_improvement: float = 0.0,
        loss_grid: int = 100_000,
        state_file: str | Path | None = None,
        overwrite_state_file: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.guardrails = guardrails or HardGuardrailConfig()
        self.z_threshold = float(z_threshold)
        self.use_msprt = bool(use_msprt)
        self.msprt_alpha = float(msprt_alpha)
        self.msprt_tau_sq = float(msprt_tau_sq)
        self.min_improvement = float(min_improvement)
        self.loss_grid = int(loss_grid)
        self.state_file = Path(state_file) if state_file is not None else None

        # Resume from existing persisted state unless overwrite_state_file=True
        if self.state_file is not None and self.state_file.exists() and not overwrite_state_file:
            saved = self.load_persisted_state(self.state_file)
            self._store = TrackedStore(dict(saved["active_config"]))
            init_hash = canonical_policy_hash(self._store.snapshot())
            saved_loss = saved.get("active_canary_loss")
            init_loss_frac = (
                Fraction(int(saved_loss[0]), int(saved_loss[1]))
                if isinstance(saved_loss, list) and len(saved_loss) == 2
                else self._to_grid_fraction(initial_canary_loss)
            )
            saved_blim = saved.get("budget_limit")
            budget_frac = (
                Fraction(int(saved_blim[0]), int(saved_blim[1]))
                if isinstance(saved_blim, list) and len(saved_blim) == 2
                else (
                    budget_limit
                    if isinstance(budget_limit, Fraction)
                    else self._to_grid_fraction(budget_limit)
                )
            )
        else:
            self._store = TrackedStore(dict(initial_config))
            # Hash the normalized store snapshot (None-valued keys already stripped by TrackedStore)
            init_hash = canonical_policy_hash(self._store.snapshot())
            init_loss_frac = self._to_grid_fraction(initial_canary_loss)
            budget_frac = (
                budget_limit
                if isinstance(budget_limit, Fraction)
                else self._to_grid_fraction(budget_limit)
            )

        self._learner = TransactionalLearner(
            initial_state=init_hash,
            initial_canary_loss=init_loss_frac,
            budget_limit=budget_frac,
        )
        self._history: list[PromotionRecord] = []

        if self.state_file is not None and (not self.state_file.exists() or overwrite_state_file):
            self._persist_atomic_unlocked()

    def _to_grid_fraction(self, val: Fraction | float) -> Fraction:
        if isinstance(val, Fraction):
            return val
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Expected finite loss, got {val!r}")
        return Fraction(int(round(float(val) * self.loss_grid)), self.loss_grid)

    @property
    def active_config(self) -> dict[str, Any]:
        with self._lock:
            return self._store.snapshot()

    @property
    def active_policy_hash(self) -> str:
        with self._lock:
            return str(self._learner.active_state)

    @property
    def budget_used(self) -> Fraction:
        with self._lock:
            return self._learner.budget_used

    @property
    def budget_limit(self) -> Fraction:
        with self._lock:
            return self._learner.budget_limit

    @property
    def history(self) -> list[PromotionRecord]:
        with self._lock:
            return list(self._history)

    def mutate_live_config_external(self, key: str, value: Any) -> None:
        """Perform an out-of-band config write (used for ops overrides or TOCTOU testing)."""
        with self._lock:
            if value is None:
                self._store._data.pop(key, None)  # noqa: SLF001
            else:
                self._store._data[key] = value  # noqa: SLF001
            if self.state_file is not None:
                self._persist_atomic_unlocked()

    def evaluate_canary(
        self,
        outcomes: Sequence[CanaryExampleOutcome],
        *,
        n_control_observed: int | None = None,
        n_treatment_observed: int | None = None,
    ) -> CanaryVerdict:
        """Run Layer 1 (hard guardrails) + Layer 2 (paired statistical & slice checks)."""
        n = len(outcomes)
        if n < 2:
            return CanaryVerdict(
                passed=False,
                hard_guardrails_ok=False,
                statistical_gate_ok=False,
                slice_guard_ok=False,
                mean_diff=0.0,
                se_diff=0.0,
                n_examples=n,
                candidate_mean_loss=0.0,
                baseline_mean_loss=0.0,
                test_method="msprt" if self.use_msprt else "ladder_z",
                failures=("insufficient_canary_samples",),
            )

        failures: list[str] = []
        g = self.guardrails

        diffs: list[float] = []
        cand_losses: list[float] = []
        base_losses: list[float] = []
        cand_lats: list[float] = []
        base_lats: list[float] = []
        cand_costs: list[float] = []
        base_costs: list[float] = []
        schema_breaks = 0
        cand_refusals = 0
        base_refusals = 0
        by_slice: dict[str, list[float]] = {}
        seen_ids: set[str] = set()

        for o in outcomes:
            if o.example_id in seen_ids:
                failures.append(f"duplicate_example_id:{o.example_id}")
                continue
            seen_ids.add(o.example_id)

            nums = (
                o.candidate_loss,
                o.baseline_loss,
                o.candidate_latency_ms,
                o.baseline_latency_ms,
                o.candidate_cost_usd,
                o.baseline_cost_usd,
            )
            if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in nums):
                failures.append(f"non_finite_metric:{o.example_id}")
                continue
            if (
                o.candidate_latency_ms < 0.0
                or o.baseline_latency_ms < 0.0
                or o.candidate_cost_usd < 0.0
                or o.baseline_cost_usd < 0.0
            ):
                failures.append(f"negative_latency_or_cost:{o.example_id}")
                continue

            d = float(o.candidate_loss) - float(o.baseline_loss)
            diffs.append(d)
            cand_losses.append(float(o.candidate_loss))
            base_losses.append(float(o.baseline_loss))
            cand_lats.append(float(o.candidate_latency_ms))
            base_lats.append(float(o.baseline_latency_ms))
            cand_costs.append(float(o.candidate_cost_usd))
            base_costs.append(float(o.baseline_cost_usd))
            if not o.candidate_schema_ok:
                schema_breaks += 1
            if o.candidate_refused:
                cand_refusals += 1
            if o.baseline_refused:
                base_refusals += 1
            by_slice.setdefault(o.slice_name, []).append(d)

        if len(diffs) < 2:
            return CanaryVerdict(
                passed=False,
                hard_guardrails_ok=False,
                statistical_gate_ok=False,
                slice_guard_ok=False,
                mean_diff=0.0,
                se_diff=0.0,
                n_examples=len(diffs),
                candidate_mean_loss=0.0,
                baseline_mean_loss=0.0,
                test_method="msprt" if self.use_msprt else "ladder_z",
                failures=tuple(failures or ["insufficient_valid_samples"]),
            )

        # Layer 1: Hard deterministic guardrails (never bypassed or averaged away)
        cand_schema_rate = schema_breaks / len(diffs)
        if cand_schema_rate > g.max_schema_break_rate:
            failures.append(
                f"schema_break_rate={cand_schema_rate:.4f}>{g.max_schema_break_rate:.4f}"
            )

        cand_p99 = _percentile(cand_lats, 0.99)
        base_p99 = _percentile(base_lats, 0.99)
        if g.max_p99_latency_ms is not None and cand_p99 > g.max_p99_latency_ms:
            failures.append(f"p99_latency={cand_p99:.1f}ms>{g.max_p99_latency_ms:.1f}ms")
        if g.max_p99_latency_ratio is not None:
            if base_p99 > 0.0 and (cand_p99 / base_p99) > g.max_p99_latency_ratio:
                failures.append(
                    f"p99_latency_ratio={cand_p99 / base_p99:.2f}>{g.max_p99_latency_ratio:.2f}"
                )
            elif base_p99 == 0.0 and cand_p99 > 0.0:
                failures.append(f"p99_latency_ratio=inf(base=0,cand={cand_p99:.1f}ms)")

        mean_cand_cost = sum(cand_costs) / len(diffs)
        mean_base_cost = sum(base_costs) / len(diffs)
        if g.max_mean_cost_ratio is not None:
            if mean_base_cost > 0.0 and (mean_cand_cost / mean_base_cost) > g.max_mean_cost_ratio:
                failures.append(
                    f"cost_ratio={mean_cand_cost / mean_base_cost:.2f}>{g.max_mean_cost_ratio:.2f}"
                )
            elif mean_base_cost == 0.0 and mean_cand_cost > 0.0:
                failures.append(f"cost_ratio=inf(base=0,cand={mean_cand_cost:.6f})")

        refusal_delta = (cand_refusals - base_refusals) / len(diffs)
        if refusal_delta > g.max_refusal_rate_increase:
            failures.append(
                f"refusal_increase={refusal_delta:.4f}>{g.max_refusal_rate_increase:.4f}"
            )

        if n_control_observed is not None or n_treatment_observed is not None:
            if n_control_observed is None or n_treatment_observed is None:
                failures.append("incomplete_srm_counts")
            else:
                srm_ok, chi2 = check_sample_ratio_mismatch(
                    n_control_observed, n_treatment_observed, alpha=g.check_srm_alpha
                )
                if not srm_ok:
                    failures.append(f"sample_ratio_mismatch:chi2={chi2:.2f}")

        hard_ok = len(failures) == 0

        # Layer 2a: Slice-level non-inferiority checks (plus pooled tail check for small slices)
        slice_means: dict[str, float] = {}
        slice_failures: list[str] = []
        small_slice_pool: list[float] = []
        for s_name, s_diffs in by_slice.items():
            s_mean = sum(s_diffs) / len(s_diffs)
            slice_means[s_name] = s_mean
            if len(s_diffs) >= g.min_slice_samples:
                if s_mean > g.max_slice_regression:
                    slice_failures.append(
                        f"slice_regression[{s_name}]={s_mean:+.4f}>{g.max_slice_regression:.4f}"
                    )
            else:
                small_slice_pool.extend(s_diffs)
        if len(small_slice_pool) >= g.min_slice_samples:
            pool_mean = sum(small_slice_pool) / len(small_slice_pool)
            if pool_mean > g.max_slice_regression:
                slice_failures.append(
                    f"slice_regression[pooled_small]={pool_mean:+.4f}>{g.max_slice_regression:.4f}"
                )
        slice_ok = len(slice_failures) == 0
        failures.extend(slice_failures)

        # Layer 2b: Paired statistical gate
        mean_diff = sum(diffs) / len(diffs)
        var = sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1)
        se_diff = math.sqrt(var / len(diffs))

        msprt_lr: float | None = None
        if self.use_msprt:
            stat_ok, msprt_lr = canary_passes_msprt(
                diffs,
                alpha=self.msprt_alpha,
                tau_sq=self.msprt_tau_sq,
                min_improvement=self.min_improvement,
            )
            if not stat_ok:
                failures.append(f"msprt_not_significant:log_lr={msprt_lr:.3f}")
        else:
            stat_ok = TransactionalLearner.canary_passes_ladder(
                diffs,
                z_threshold=self.z_threshold,
                min_improvement=self.min_improvement,
            )
            if not stat_ok:
                failures.append(f"ladder_z_failed:mean={mean_diff:+.5f},se={se_diff:.5f}")

        passed = hard_ok and slice_ok and stat_ok
        return CanaryVerdict(
            passed=passed,
            hard_guardrails_ok=hard_ok,
            statistical_gate_ok=stat_ok,
            slice_guard_ok=slice_ok,
            mean_diff=mean_diff,
            se_diff=se_diff,
            n_examples=len(diffs),
            candidate_mean_loss=sum(cand_losses) / len(diffs),
            baseline_mean_loss=sum(base_losses) / len(diffs),
            test_method="msprt" if self.use_msprt else "ladder_z",
            msprt_lambda=msprt_lr,
            failures=tuple(failures),
            slice_means=slice_means,
            metrics={
                "cand_schema_break_rate": cand_schema_rate,
                "cand_p99_ms": cand_p99,
                "base_p99_ms": base_p99,
                "refusal_delta": refusal_delta,
                "mean_cand_cost": mean_cand_cost,
            },
        )

    def prepare_and_commit(
        self,
        tx_fn: Callable[[Any], Any],
        outcomes: Sequence[CanaryExampleOutcome],
        *,
        post_keys: Sequence[str] | None = None,
        before_commit_hook: Callable[[], None] | None = None,
        n_control_observed: int | None = None,
        n_treatment_observed: int | None = None,
    ) -> tuple[bool, CanaryVerdict, PromotionRecord | None]:
        """Execute a TOCTOU-proof transactional canary promotion.

        Guards both ``D = R U (Post \\ W)`` and phantom-key insertions when
        ``post_keys is None``, and ensures exception-safe rollback via ``apply_undo``
        if persistence or ledger commit fails.
        """
        with self._lock:
            pre_snapshot = self._store.snapshot()
            shadow = TrackedStore(pre_snapshot)
            _, shadow_trace = shadow.run_tracked(tx_fn)
            target_post_keys = (
                list(post_keys)
                if post_keys is not None
                else sorted(set(pre_snapshot.keys()) | set(shadow.snapshot().keys()))
            )
            guard_keys = shadow_trace.reuse_guard_keys(target_post_keys)
            guard_snapshot = {k: pre_snapshot.get(k, _MISSING) for k in guard_keys}

        verdict = self.evaluate_canary(
            outcomes,
            n_control_observed=n_control_observed,
            n_treatment_observed=n_treatment_observed,
        )

        if before_commit_hook is not None:
            before_commit_hook()

        with self._lock:
            live_now = self._store.snapshot()
            drifted = [
                k for k, old_v in guard_snapshot.items()
                if live_now.get(k, _MISSING) != old_v
            ]
            # Phantom-key TOCTOU guard: catch newly inserted non-overwritten keys when post_keys is None
            if post_keys is None:
                phantom_keys = (set(live_now.keys()) - set(pre_snapshot.keys())) - shadow_trace.written_keys
                drifted.extend(sorted(phantom_keys))

            if drifted:
                aborted_verdict = CanaryVerdict(
                    passed=False,
                    hard_guardrails_ok=False,
                    statistical_gate_ok=verdict.statistical_gate_ok,
                    slice_guard_ok=verdict.slice_guard_ok,
                    mean_diff=verdict.mean_diff,
                    se_diff=verdict.se_diff,
                    n_examples=verdict.n_examples,
                    candidate_mean_loss=verdict.candidate_mean_loss,
                    baseline_mean_loss=verdict.baseline_mean_loss,
                    test_method=verdict.test_method,
                    msprt_lambda=verdict.msprt_lambda,
                    failures=verdict.failures + (f"toctou_config_drift:{','.join(sorted(set(drifted)))}",),
                    slice_means=verdict.slice_means,
                    metrics=verdict.metrics,
                )
                return False, aborted_verdict, None

            if not verdict.passed:
                return False, verdict, None

            _, live_trace = self._store.run_tracked(tx_fn)
            try:
                cand_cfg = self._store.snapshot()
                cand_hash = canonical_policy_hash(cand_cfg)
                cand_loss_frac = self._learner.active_canary_loss + self._to_grid_fraction(
                    verdict.mean_diff
                )
                # Validate JSON serializability before mutating learner ledger
                if self.state_file is not None:
                    self._encode_persisted_bytes(
                        cand_cfg,
                        cand_hash,
                        cand_loss_frac,
                        self._learner.budget_used + (cand_loss_frac - self._learner.active_canary_loss),
                        self._learner.budget_limit,
                        len(self._history) + 1,
                    )
                self._learner.propose(cand_hash, candidate_canary_loss=cand_loss_frac)
                receipt = self._learner.commit(
                    verifier_ok=verdict.hard_guardrails_ok and verdict.slice_guard_ok,
                    canary_ok=verdict.statistical_gate_ok,
                )
            except Exception:
                self._store.apply_undo(live_trace)
                self._learner.rollback()
                raise

            if receipt is None:
                self._store.apply_undo(live_trace)
                assert self._store.snapshot() == live_now
                budget_verdict = CanaryVerdict(
                    passed=False,
                    hard_guardrails_ok=verdict.hard_guardrails_ok,
                    statistical_gate_ok=verdict.statistical_gate_ok,
                    slice_guard_ok=verdict.slice_guard_ok,
                    mean_diff=verdict.mean_diff,
                    se_diff=verdict.se_diff,
                    n_examples=verdict.n_examples,
                    candidate_mean_loss=verdict.candidate_mean_loss,
                    baseline_mean_loss=verdict.baseline_mean_loss,
                    test_method=verdict.test_method,
                    msprt_lambda=verdict.msprt_lambda,
                    failures=verdict.failures + ("canary_budget_exceeded",),
                    slice_means=verdict.slice_means,
                    metrics=verdict.metrics,
                )
                return False, budget_verdict, None

            record = PromotionRecord(
                state_hash=cand_hash,
                receipt=receipt,
                guard_keys=guard_keys,
                verdict=verdict,
                trace=live_trace,
            )
            self._history.append(record)
            if self.state_file is not None:
                try:
                    self._persist_atomic_unlocked()
                except Exception:
                    # Roll back store + history + compensating learner receipt on disk failure
                    self._history.pop()
                    self._store.apply_undo(live_trace)
                    pre_loss = receipt.post_canary_loss - receipt.canary_delta
                    self._learner.propose(receipt.pre_state, candidate_canary_loss=pre_loss)
                    self._learner.commit(verifier_ok=True, canary_ok=True)
                    raise
            return True, verdict, record

    def rollback_last(self) -> bool:
        """Exact bit-for-bit in-place rollback synchronized with ``TransactionalLearner``.

        Refuses rollback if out-of-band external writes modified the live config
        since the last commit, preventing silent clobbering of external edits.
        Records a compensating rollback transition in ``self._learner`` so
        ``active_policy_hash``, ``budget_used``, and ``certify_with_lean()`` stay
        strictly consistent with the active store.
        """
        with self._lock:
            if not self._history:
                return False
            rec = self._history[-1]
            cur_hash = canonical_policy_hash(self._store.snapshot())
            if cur_hash != rec.state_hash:
                raise RuntimeError(
                    f"Cannot roll back: live config hash {cur_hash} != last committed hash {rec.state_hash}"
                )
            self._store.apply_undo(rec.trace)
            pre_loss = rec.receipt.post_canary_loss - rec.receipt.canary_delta
            self._learner.propose(rec.receipt.pre_state, candidate_canary_loss=pre_loss)
            rb_receipt = self._learner.commit(verifier_ok=True, canary_ok=True)
            if rb_receipt is None:
                raise RuntimeError("Failed to reconcile TransactionalLearner during rollback_last")
            self._history.pop()
            if self.state_file is not None:
                self._persist_atomic_unlocked()
            return True

    def certify_with_lean(self, *, binary_path: str | None = None) -> dict[str, Any]:
        """Certify the entire rollout receipt chain and telescoping canary budget with Lean 4."""
        with self._lock:
            payload = self._learner.to_lean_verify_payload()
        return verify_with_lean(payload, binary_path=binary_path)

    @staticmethod
    def _encode_persisted_bytes(
        active_config: dict[str, Any],
        active_policy_hash: str,
        active_canary_loss: Fraction,
        budget_used: Fraction,
        budget_limit: Fraction,
        num_commits: int,
    ) -> bytes:
        data = {
            "active_config": active_config,
            "active_policy_hash": active_policy_hash,
            "active_canary_loss": [active_canary_loss.numerator, active_canary_loss.denominator],
            "budget_used": [budget_used.numerator, budget_used.denominator],
            "budget_limit": [budget_limit.numerator, budget_limit.denominator],
            "num_commits": num_commits,
        }
        return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")

    def _persist_atomic_unlocked(self) -> None:
        assert self.state_file is not None
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
        encoded = self._encode_persisted_bytes(
            self._store.snapshot(),
            str(self._learner.active_state),
            self._learner.active_canary_loss,
            self._learner.budget_used,
            self._learner.budget_limit,
            len(self._history),
        )
        with open(tmp, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.state_file)
        # Fsync parent directory so rename is crash-durable
        try:
            dir_fd = os.open(str(self.state_file.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    @staticmethod
    def load_persisted_state(state_file: str | Path) -> dict[str, Any]:
        return json.loads(Path(state_file).read_text(encoding="utf-8"))


class _MissingSentinel:
    pass


_MISSING = _MissingSentinel()


class FleetDeploymentController:
    """Thread-safe end-to-end controller combining ``CanaryFirewall`` + ``SafeFleetRouter``.

    Atomically promotes canary-approved routes into a dynamic-pool router (rolling
    back the firewall if route registration fails) and monitors live weight-mutating
    audits to auto-demote post-deployment sleeper regressions while ignoring
    quarantined (``GENERATED``) or shielded/tripped steps.
    """

    def __init__(
        self,
        router: SafeFleetRouter,
        firewall: CanaryFirewall,
        *,
        demote_threshold: float = 0.005,
        min_post_deploy_audits: int = 3,
    ) -> None:
        if not router.enable_dynamic_pool:
            raise ValueError("FleetDeploymentController requires router.enable_dynamic_pool=True")
        self._lock = threading.RLock()
        self.router = router
        self.firewall = firewall
        self.demote_threshold = float(demote_threshold)
        self.min_post_deploy_audits = int(min_post_deploy_audits)
        self._deployed_audit_counts: dict[str, int] = {}
        self.auto_demoted: list[str] = []

    def promote_route(
        self,
        route: Any,
        outcomes: Sequence[CanaryExampleOutcome],
        *,
        config_updates: Mapping[str, Any] | None = None,
    ) -> tuple[bool, CanaryVerdict]:
        with self._lock:
            if route.name in self.router.route_names:
                raise ValueError(f"Route {route.name!r} is already registered in router")
            updates = dict(config_updates or {})
            updates[f"route:{route.name}:enabled"] = True

            def _tx(tx: Any) -> str:
                _ = tx.read("baseline_route")
                for k, v in updates.items():
                    tx.write(k, v)
                return route.name

            ok, verdict, _ = self.firewall.prepare_and_commit(_tx, outcomes)
            if not ok:
                return False, verdict

            try:
                self.router.add_route(route)
            except Exception:
                self.firewall.rollback_last()
                raise
            self._deployed_audit_counts[route.name] = 0
            return True, verdict

    def audit_and_monitor(self, step: Any, **kwargs: Any) -> list[str]:
        """Run a full-info audit step and auto-demote crashed/sleeper challengers.

        Only weight-mutating external unshielded steps advance ``min_post_deploy_audits``;
        quarantined (``GENERATED``) and shielded/tripped steps never trigger demotion.
        """
        with self._lock:
            res = self.router.audit_step(step, **kwargs)
            if res.quarantined or res.used_shield:
                return []
            ws = self.router.weights
            newly_demoted: list[str] = []
            for name in list(self._deployed_audit_counts.keys()):
                if name in self.auto_demoted or name == self.router.baseline_name:
                    continue
                self._deployed_audit_counts[name] += 1
                if (
                    self._deployed_audit_counts[name] >= self.min_post_deploy_audits
                    and float(ws.get(name, Fraction(0))) < self.demote_threshold
                ):
                    self.router.retire_route(name)
                    self.auto_demoted.append(name)
                    newly_demoted.append(name)
            return newly_demoted
