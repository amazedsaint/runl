"""Universal Safe Online Router for any LLM fleet (two-clock architecture).

Strictly separates:
1. **Serve rounds**: invoke one route using frozen Fixed-Share weights (with
   confidence shielding, activation deadzone, and fail-closed failover to the
   baseline route on errors/timeouts). Serve rounds NEVER perform partial-vector
   bandit updates, preserving Theorem 1's exact full-information preconditions.
2. **Audit rounds**: selected via a pre-committed keyed BLAKE2b coin over
   ``request_id`` (independent of prompt content and current weights) or called
   directly via ``audit_step()``. Fans out to all active routes in shadow mode,
   scores every route into a total strictly-positive ``FullInfoStep``, enforces
   ``Provenance`` quarantine, applies circuit-breaker substitutions, and updates
   Fixed-Share weights with automatic multi-window floor-grid requantization
   (proved in Lean 4: ``multiWindow_base_floor``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
import random
import secrets
import threading
from typing import Any, Callable, Mapping, Sequence

from .continual import DynamicSkillPool
from .evidence_gate import FixedShareEvidenceGate, GateStepResult
from .lean_bridge import verify_with_lean
from .mistake_cache import MistakeGatedEditMemory
from .providers import RouteProvider, RouteResponse
from .scoring import FullInfoStep, safe_likelihoods
from .types import CacheEntry, Provenance, frac_to_pair, pair_to_frac, to_exact_fraction


ScorerFn = Callable[[str, RouteResponse], Fraction]


@dataclass(frozen=True)
class ServeResult:
    """Outcome of a single ``SafeFleetRouter.serve()`` call."""

    request_id: str
    selected_route: str
    served_by: str
    response: RouteResponse
    shielded: bool
    deadzone_bypass: bool
    fallback_used: bool
    audited: bool
    audit_result: GateStepResult | None = None
    audit_error: str | None = None
    override_hit: CacheEntry | None = None
    weights_snapshot: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletedAuditWindow:
    """Immutable archived audit window ready for independent Lean 4 certification."""

    window_index: int
    payload: dict[str, Any]
    start_base_weight: Fraction
    end_base_weight: Fraction
    requantized_base_weight: Fraction
    num_steps: int


def _safe_invoke(route: RouteProvider, prompt: str, **kwargs: Any) -> RouteResponse:
    """Invoke any RouteProvider fail-closed, converting uncaught exceptions into ok=False."""
    try:
        resp = route.invoke(prompt, **kwargs)
        if not isinstance(resp, RouteResponse):
            return RouteResponse(
                route_name=route.name,
                text="",
                ok=False,
                error=f"InvalidProviderReturn: expected RouteResponse, got {type(resp).__name__}",
                actual_route=route.name,
            )
        return resp
    except Exception as exc:
        return RouteResponse(
            route_name=route.name,
            text="",
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            actual_route=route.name,
        )


class SafeFleetRouter:
    """Thread-safe, formally grounded online router for any LLM fleet.

    Supports both:
    - **Fixed-fleet mode** (default, backed by ``FixedShareEvidenceGate``):
      supports shielded base-floor bounds, automatic multi-window requantization
      (``multiWindow_base_floor``), cross-window continuity checks, and full
      ``verify_fixed_share`` Lean 4 certification on every window.
    - **Dynamic-fleet mode** (``enable_dynamic_pool=True``, backed by
      ``DynamicSkillPool``): allows hot-spawning new routes at runtime with
      ``verify_dynamic_pool`` post-birth retention certification.
    """

    def __init__(
        self,
        routes: Sequence[RouteProvider],
        *,
        baseline: str | None = None,
        alpha: Fraction | float = Fraction(1, 1000),
        base_prior: Fraction | float = Fraction(95, 100),
        tau_conf: float | None = None,
        activation_deadzone: float = 0.10,
        selection_mode: str = "sample",
        audit_rate: float = 0.0,
        audit_seed: str | None = None,
        scorer: ScorerFn | None = None,
        failure_likelihood: Fraction = Fraction(1, 10000),
        requantize_every: int = 256,
        max_denominator: int = 1_000_000,
        enable_dynamic_pool: bool = False,
        spawn_beta: Fraction | float = Fraction(1, 20),
        override_cache_capacity: int = 256,
        rng_seed: int | None = None,
    ) -> None:
        if len(routes) == 0:
            raise ValueError("SafeFleetRouter requires at least 1 route")
        names = [r.name for r in routes]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate route names: {names}")
        if selection_mode not in ("sample", "argmax"):
            raise ValueError(f"selection_mode must be 'sample' or 'argmax', got {selection_mode!r}")
        if isinstance(audit_rate, bool) or not isinstance(audit_rate, (int, float)) or not math.isfinite(float(audit_rate)):
            raise ValueError(f"audit_rate must be finite float in [0, 1], got {audit_rate!r}")
        if not (0.0 <= float(audit_rate) <= 1.0):
            raise ValueError(f"audit_rate must lie in [0, 1], got {audit_rate}")
        if isinstance(activation_deadzone, bool) or not isinstance(activation_deadzone, (int, float)) or not math.isfinite(float(activation_deadzone)):
            raise ValueError(f"activation_deadzone must be finite float in [0, 1], got {activation_deadzone!r}")
        if not (0.0 <= float(activation_deadzone) <= 1.0):
            raise ValueError(f"activation_deadzone must lie in [0, 1], got {activation_deadzone}")
        if tau_conf is not None:
            if isinstance(tau_conf, bool) or not isinstance(tau_conf, (int, float)) or not math.isfinite(float(tau_conf)) or float(tau_conf) < 0.0:
                raise ValueError(f"tau_conf must be None or finite float >= 0, got {tau_conf!r}")
        if isinstance(requantize_every, bool) or not isinstance(requantize_every, int) or requantize_every < 0:
            raise ValueError("requantize_every must be int >= 0 (0 disables auto-windowing)")
        if isinstance(max_denominator, bool) or not isinstance(max_denominator, int) or max_denominator < len(routes):
            raise ValueError(f"max_denominator must be int >= {len(routes)}, got {max_denominator!r}")
        if not isinstance(failure_likelihood, Fraction) or failure_likelihood <= 0 or failure_likelihood > 1:
            raise ValueError(f"failure_likelihood must be Fraction in (0, 1], got {failure_likelihood!r}")

        self._lock = threading.RLock()
        self._routes: list[RouteProvider] = list(routes)
        self._route_index: dict[str, int] = {r.name: i for i, r in enumerate(self._routes)}
        self._retired: set[str] = set()
        self._fleet_epoch: int = 0

        if baseline is None:
            self._base_idx = 0
        else:
            if baseline not in self._route_index:
                raise ValueError(f"Baseline route {baseline!r} not in routes {names}")
            self._base_idx = self._route_index[baseline]

        self.baseline_name = self._routes[self._base_idx].name
        self.alpha = to_exact_fraction(alpha)
        self.base_prior = to_exact_fraction(base_prior)
        if not (Fraction(0) <= self.alpha <= Fraction(1)):
            raise ValueError(f"alpha must lie in [0, 1], got {self.alpha}")
        if not (Fraction(0) <= self.base_prior <= Fraction(1)):
            raise ValueError(f"base_prior must lie in [0, 1], got {self.base_prior}")
        self.tau_conf = float(tau_conf) if tau_conf is not None else None
        self.activation_deadzone = float(activation_deadzone)
        self.selection_mode = selection_mode
        self.audit_rate = float(audit_rate)
        # Random secret key by default so callers cannot predict audit coins unless seed is fixed for tests
        self._audit_key = (
            audit_seed.encode("utf-8") if audit_seed is not None else secrets.token_bytes(16)
        )
        self._scorer = scorer
        self.failure_likelihood = failure_likelihood
        self.requantize_every = int(requantize_every)
        self.max_denominator = int(max_denominator)
        self.enable_dynamic_pool = bool(enable_dynamic_pool)
        self.spawn_beta = to_exact_fraction(spawn_beta)
        if not (Fraction(0) <= self.spawn_beta <= Fraction(1)):
            raise ValueError(f"spawn_beta must lie in [0, 1], got {self.spawn_beta}")
        self._rng = random.Random(rng_seed)

        if self.enable_dynamic_pool:
            init_w = self._build_conservative_weights(len(self._routes), self._base_idx, self.base_prior)
            self._pool: DynamicSkillPool | None = DynamicSkillPool(
                alpha=self.alpha, beta=self.spawn_beta, initial_weights=init_w
            )
            self._gate: FixedShareEvidenceGate | None = None
        else:
            self._gate = FixedShareEvidenceGate.conservative_base_prior(
                num_experts=len(self._routes),
                base_weight=self.base_prior,
                alpha=self.alpha,
                base_expert=self._base_idx,
            )
            self._pool = None

        self._completed_windows: list[CompletedAuditWindow] = []
        self._window_step_count = 0
        self._overrides = MistakeGatedEditMemory(capacity=override_cache_capacity)

        # Telemetry counters
        self.total_served = 0
        self.total_audited = 0
        self.total_audit_errors = 0
        self.total_shielded = 0
        self.total_deadzone_bypass = 0
        self.total_fallbacks = 0
        self.total_quarantined = 0
        self.total_cb_trips = 0

    @staticmethod
    def _build_conservative_weights(n: int, base_idx: int, base_prior: Fraction) -> list[Fraction]:
        if not (Fraction(0) <= base_prior <= Fraction(1)):
            raise ValueError(f"base_prior must lie in [0, 1], got {base_prior}")
        if n == 1:
            return [Fraction(1)]
        rem = (Fraction(1) - base_prior) / (n - 1)
        return [base_prior if i == base_idx else rem for i in range(n)]

    @property
    def route_names(self) -> list[str]:
        with self._lock:
            return [r.name for r in self._routes]

    @property
    def weights(self) -> dict[str, Fraction]:
        with self._lock:
            ws = self._current_weights_unlocked()
            return {r.name: ws[i] for i, r in enumerate(self._routes)}

    def _current_weights_unlocked(self) -> list[Fraction]:
        if self._pool is not None:
            return list(self._pool.weights)
        assert self._gate is not None
        return list(self._gate.weights)

    def should_audit(self, request_id: str) -> bool:
        """Keyed BLAKE2b pre-committed coin independent of prompt content and current weights."""
        if self.audit_rate <= 0.0:
            return False
        if self.audit_rate >= 1.0:
            return True
        digest = hashlib.blake2b(
            request_id.encode("utf-8"), key=self._audit_key[:64], digest_size=8
        ).digest()
        u = int.from_bytes(digest, "big") / float(1 << 64)
        return u < self.audit_rate

    def add_route(self, route: RouteProvider) -> int:
        """Hot-add a new challenger route into a dynamic-pool router."""
        with self._lock:
            if not self.enable_dynamic_pool or self._pool is None:
                raise RuntimeError("add_route requires enable_dynamic_pool=True")
            if route.name in self._route_index:
                raise ValueError(f"Route {route.name!r} already registered")
            idx = self._pool.spawn_skill()
            assert idx == len(self._routes)
            self._routes.append(route)
            self._route_index[route.name] = idx
            self._fleet_epoch += 1
            return idx

    def retire_route(self, route_name: str) -> None:
        """Soft-retire a non-baseline route so it is never chosen on serve rounds."""
        with self._lock:
            if route_name == self.baseline_name:
                raise ValueError("Cannot retire the baseline route")
            if route_name not in self._route_index:
                raise KeyError(f"Unknown route {route_name!r}")
            self._retired.add(route_name)

    def restore_route(self, route_name: str) -> None:
        """Re-enable a previously retired route."""
        with self._lock:
            self._retired.discard(route_name)

    # ------------------------------------------------------------------
    # Mistake-gated incident override memory & exact counterfactual unlearning
    # ------------------------------------------------------------------
    def admit_override(self, *, mistake: bool, seg_id: int, key: str, val: Any) -> bool:
        with self._lock:
            return self._overrides.admit(mistake=mistake, entry=CacheEntry(seg_id=seg_id, key=key, val=val))

    def lookup_override(self, key: str) -> CacheEntry | None:
        """Return the newest matching override entry for ``key`` (index 0 in MistakeCache)."""
        with self._lock:
            hits = self._overrides.query(lambda k: k == key)
            return hits[0] if hits else None

    def purge_override_segment(self, seg_id: int) -> None:
        """Fast cache-only retraction of a segment (does not resurrect evicted entries)."""
        with self._lock:
            self._overrides.purge_segment(seg_id)

    def unlearn_override_segment(
        self,
        *,
        checkpoint: Sequence[CacheEntry],
        log: Sequence[tuple[bool, CacheEntry]],
        drop_seg_id: int,
    ) -> None:
        """Exact counterfactual unlearning via pre-segment checkpoint replay."""
        with self._lock:
            self._overrides = MistakeGatedEditMemory.replay_without_segment(
                capacity=self._overrides.capacity,
                checkpoint=checkpoint,
                log=log,
                drop_seg_id=drop_seg_id,
            )

    # ------------------------------------------------------------------
    # Serve clock (fast 1-route path, frozen weights, zero bandit update)
    # ------------------------------------------------------------------
    def _select_route_unlocked(self, *, confidence: float | None) -> tuple[int, bool, bool]:
        if (
            self.tau_conf is not None
            and confidence is not None
            and not isinstance(confidence, bool)
            and math.isfinite(float(confidence))
            and float(confidence) > self.tau_conf
        ):
            return self._base_idx, True, False

        ws = self._current_weights_unlocked()
        active_indices = [i for i, r in enumerate(self._routes) if r.name not in self._retired]
        active_mass = sum(ws[i] for i in active_indices)
        if active_mass <= 0:
            return self._base_idx, False, True

        challenger_mass = float(
            sum(ws[i] for i in active_indices if i != self._base_idx) / active_mass
        )
        if challenger_mass < self.activation_deadzone:
            return self._base_idx, False, True

        if self.selection_mode == "argmax":
            best_i = max(active_indices, key=lambda i: (ws[i], i == self._base_idx))
            return best_i, False, False

        # Strict `<` avoids selecting a 0-weight route when rng.random() == 0.0
        u = self._rng.random() * float(active_mass)
        acc = 0.0
        for i in active_indices:
            w_f = float(ws[i])
            if w_f <= 0.0:
                continue
            acc += w_f
            if u < acc:
                return i, False, False
        return self._base_idx, False, False

    def serve(
        self,
        prompt: str,
        *,
        request_id: str,
        confidence: float | None = None,
        override_key: str | None = None,
        provenance: Provenance = Provenance.EXTERNAL,
        force_audit: bool = False,
        **invoke_kwargs: Any,
    ) -> ServeResult:
        """Serve one request on the fast path, optionally running a pre-committed full-info audit.

        Serve rounds NEVER mutate weights from single-route feedback.
        Audit errors or concurrent dynamic route additions are isolated so they
        never discard an already-served user response.
        """
        if not isinstance(provenance, Provenance):
            raise TypeError(f"provenance must be Provenance, got {type(provenance).__name__}")

        with self._lock:
            self.total_served += 1
            override_hit = self.lookup_override(override_key) if override_key is not None else None
            selected_idx, shielded, dz_bypass = self._select_route_unlocked(confidence=confidence)
            if shielded:
                self.total_shielded += 1
            if dz_bypass:
                self.total_deadzone_bypass += 1
            selected_route = self._routes[selected_idx]
            baseline_route = self._routes[self._base_idx]
            routes_snapshot = list(self._routes)
            retired_snapshot = set(self._retired)
            epoch_snapshot = self._fleet_epoch
            weights_float = {
                r.name: float(w)
                for r, w in zip(self._routes, self._current_weights_unlocked())
            }

        # Invoke primary route outside lock, fail-closed on uncaught exceptions
        primary_resp = _safe_invoke(selected_route, prompt, **invoke_kwargs)
        resp = primary_resp
        fb_resp: RouteResponse | None = None
        fallback_used = False
        if not primary_resp.ok and selected_route.name != baseline_route.name:
            fb_resp = _safe_invoke(baseline_route, prompt, **invoke_kwargs)
            fallback_used = True
            resp = RouteResponse(
                route_name=selected_route.name,
                text=fb_resp.text,
                ok=fb_resp.ok,
                error=fb_resp.error if not fb_resp.ok else primary_resp.error,
                latency_ms=primary_resp.latency_ms + fb_resp.latency_ms,
                cost_usd=primary_resp.cost_usd + fb_resp.cost_usd,
                logprob=fb_resp.logprob,
                confidence=fb_resp.confidence,
                fallback_used=True,
                actual_route=baseline_route.name,
                metadata={**fb_resp.metadata, "primary_error": primary_resp.error},
            )
            with self._lock:
                self.total_fallbacks += 1

        # Optional pre-committed full-information shadow audit round (isolated from user response)
        audit_result: GateStepResult | None = None
        audit_error: str | None = None
        do_audit = (force_audit or self.should_audit(request_id)) and (self._scorer is not None)
        audited_ok = False
        if do_audit:
            assert self._scorer is not None
            try:
                shadow_resps: list[RouteResponse] = []
                for r in routes_snapshot:
                    if r.name == selected_route.name:
                        r_resp = primary_resp
                    elif fallback_used and r.name == baseline_route.name and fb_resp is not None:
                        r_resp = fb_resp
                    elif r.name in retired_snapshot:
                        r_resp = RouteResponse(
                            route_name=r.name, ok=False, error="RetiredRoute", actual_route=r.name
                        )
                    else:
                        r_resp = _safe_invoke(r, prompt, **invoke_kwargs)
                    shadow_resps.append(r_resp)

                likes: list[Fraction] = []
                for r, r_resp in zip(routes_snapshot, shadow_resps):
                    if r.name in retired_snapshot or not r_resp.ok:
                        likes.append(self.failure_likelihood)
                    else:
                        scored = self._scorer(prompt, r_resp)
                        if not isinstance(scored, Fraction) or scored <= 0:
                            raise ValueError(f"Scorer returned invalid likelihood {scored!r}")
                        likes.append(scored)

                cb_tripped = not shadow_resps[self._base_idx].ok
                with self._lock:
                    # Reconcile if dynamic add_route landed during shadow I/O:
                    # pad newly added routes with neutral baseline likelihood so audit_step stays total
                    if self._fleet_epoch != epoch_snapshot and len(self._routes) > len(likes):
                        p_pad = likes[self._base_idx]
                        for extra_r in self._routes[len(likes):]:
                            likes.append(
                                self.failure_likelihood if extra_r.name in self._retired else p_pad
                            )
                    step = FullInfoStep(likelihoods=tuple(likes), healthy=None, tripped=cb_tripped)
                    audit_result = self.audit_step(step, provenance=provenance, shielded=shielded)
                    audited_ok = True
                    weights_float = {
                        r.name: float(w)
                        for r, w in zip(self._routes, self._current_weights_unlocked())
                    }
            except Exception as exc:
                audit_error = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self.total_audit_errors += 1

        return ServeResult(
            request_id=request_id,
            selected_route=selected_route.name,
            served_by=resp.served_by,
            response=resp,
            shielded=shielded,
            deadzone_bypass=dz_bypass,
            fallback_used=fallback_used,
            audited=audited_ok,
            audit_result=audit_result,
            audit_error=audit_error,
            override_hit=override_hit,
            weights_snapshot=weights_float,
        )

    # ------------------------------------------------------------------
    # Audit clock (exact full-information Fixed-Share / DynamicSkillPool step)
    # ------------------------------------------------------------------
    def audit_step(
        self,
        step: FullInfoStep | Mapping[str, Fraction] | Sequence[Fraction],
        *,
        provenance: Provenance = Provenance.EXTERNAL,
        shielded: bool = False,
    ) -> GateStepResult:
        """Apply one full-information exact-rational audit update."""
        if not isinstance(provenance, Provenance):
            raise TypeError(f"provenance must be Provenance, got {type(provenance).__name__}")
        if not isinstance(shielded, bool):
            raise TypeError(f"shielded must be bool, got {type(shielded).__name__}")

        with self._lock:
            n_routes = len(self._routes)
            if isinstance(step, FullInfoStep):
                raw_likes = list(step.likelihoods)
                healthy = step.healthy
                tripped = step.tripped
            elif isinstance(step, Mapping):
                missing = [r.name for r in self._routes if r.name not in step]
                if missing:
                    raise ValueError(f"Full-info audit step missing routes: {missing}")
                raw_likes = [step[r.name] for r in self._routes]
                healthy = None
                tripped = False
            else:
                raw_likes = list(step)
                healthy = None
                tripped = False

            if len(raw_likes) != n_routes:
                raise ValueError(
                    f"Full-info audit requires {n_routes} likelihoods, got {len(raw_likes)}"
                )

            if healthy is not None:
                likes = safe_likelihoods(raw_likes, healthy, base_idx=self._base_idx)
            else:
                FullInfoStep(likelihoods=tuple(raw_likes))
                likes = raw_likes

            # Provenance quarantine (exact 2-trace noninterference in both modes)
            if provenance == Provenance.GENERATED:
                self.total_quarantined += 1
                ws = self._current_weights_unlocked()
                if self._gate is not None:
                    return self._gate.step(likes, provenance=Provenance.GENERATED, shielded=shielded)
                return GateStepResult(
                    mixture_likelihood=likes[self._base_idx],
                    weights_after=tuple(ws),
                    used_shield=False,
                    quarantined=True,
                )

            # Dynamic pool mode
            if self._pool is not None:
                self.total_audited += 1
                if tripped:
                    self.total_cb_trips += 1
                    return GateStepResult(
                        mixture_likelihood=likes[self._base_idx],
                        weights_after=tuple(self._pool.weights),
                        used_shield=True,
                        quarantined=False,
                    )
                if shielded:
                    return GateStepResult(
                        mixture_likelihood=likes[self._base_idx],
                        weights_after=tuple(self._pool.weights),
                        used_shield=True,
                        quarantined=False,
                    )
                m = self._pool.observe(likes)
                return GateStepResult(
                    mixture_likelihood=m,
                    weights_after=tuple(self._pool.weights),
                    used_shield=False,
                    quarantined=False,
                )

            # Fixed-fleet mode (FixedShareEvidenceGate + auto multi-window requantize)
            assert self._gate is not None
            self.total_audited += 1
            effective_shield = bool(shielded or tripped)
            if tripped:
                self.total_cb_trips += 1
            res = self._gate.step(
                likes,
                provenance=Provenance.EXTERNAL,
                shielded=effective_shield,
            )
            self._window_step_count += 1

            if self.requantize_every > 0 and self._window_step_count >= self.requantize_every:
                self._roll_window_unlocked()
            return res

    def _roll_window_unlocked(self) -> CompletedAuditWindow:
        assert self._gate is not None
        payload = self._gate.to_lean_verify_payload()
        start_b = self._gate.w0[self._base_idx]
        end_b = self._gate.weights[self._base_idx]
        next_gate = self._gate.requantize_checkpoint(max_denominator=self.max_denominator)
        req_b = next_gate.w0[self._base_idx]
        assert req_b >= end_b, "Floor-grid requantization invariant violated"
        win = CompletedAuditWindow(
            window_index=len(self._completed_windows),
            payload=payload,
            start_base_weight=start_b,
            end_base_weight=end_b,
            requantized_base_weight=req_b,
            num_steps=self._window_step_count,
        )
        self._completed_windows.append(win)
        self._gate = next_gate
        self._window_step_count = 0
        return win

    def flush_audit_window(self) -> CompletedAuditWindow | None:
        """Close the active fixed-fleet audit window and start a fresh bounded-denominator window."""
        with self._lock:
            if self._gate is None or self._window_step_count == 0:
                return None
            return self._roll_window_unlocked()

    @property
    def completed_windows(self) -> list[CompletedAuditWindow]:
        with self._lock:
            return list(self._completed_windows)

    # ------------------------------------------------------------------
    # Lean 4 certification (including cross-window continuity) & telemetry
    # ------------------------------------------------------------------
    def certify_with_lean(
        self,
        *,
        all_windows: bool = True,
        binary_path: str | None = None,
    ) -> dict[str, Any]:
        """Independently certify router traces using the compiled Lean 4 ``runl-verify`` binary.

        Releases ``self._lock`` before subprocess I/O in both fixed and dynamic modes,
        and verifies cross-window requantization continuity (``w0_{k+1}[base] >= wEnd_k[base]``)
        across all fixed-share audit windows.
        """
        with self._lock:
            if self._pool is not None:
                dyn_payload = self._pool.to_lean_verify_payload()
                mode = "dynamic_pool"
                windows_to_check: list[dict[str, Any]] = []
                win_records: list[CompletedAuditWindow] = []
            else:
                assert self._gate is not None
                mode = "fixed_share_multi_window"
                dyn_payload = None
                win_records = list(self._completed_windows) if all_windows else []
                windows_to_check = [w.payload for w in win_records]
                if self._window_step_count > 0 or not windows_to_check:
                    windows_to_check.append(self._gate.to_lean_verify_payload())

        if mode == "dynamic_pool":
            assert dyn_payload is not None
            verdict = verify_with_lean(dyn_payload, binary_path=binary_path)
            return {"ok": bool(verdict.get("ok")), "mode": mode, "verdict": verdict}

        verdicts = [verify_with_lean(p, binary_path=binary_path) for p in windows_to_check]
        per_window_ok = all(
            v.get("ok") and v.get("bound_holds") and v.get("simplex_ok")
            for v in verdicts
        )
        # Cross-window continuity check matching `multiWindow_base_floor`
        continuity_ok = True
        for i in range(len(windows_to_check) - 1):
            p_cur = windows_to_check[i]
            p_nxt = windows_to_check[i + 1]
            if p_cur["alpha"] != p_nxt["alpha"] or p_cur["base_expert"] != p_nxt["base_expert"]:
                continuity_ok = False
                break
            b_idx = p_cur["base_expert"]
            if i < len(win_records):
                if pair_to_frac(p_nxt["w0"][b_idx]) < win_records[i].end_base_weight:
                    continuity_ok = False
                    break

        return {
            "ok": per_window_ok and continuity_ok,
            "mode": mode,
            "windows_verified": len(verdicts),
            "continuity_ok": continuity_ok,
            "verdicts": verdicts,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            ws = self._current_weights_unlocked()
            return {
                "baseline": self.baseline_name,
                "routes": [r.name for r in self._routes],
                "retired": sorted(self._retired),
                "weights": {r.name: float(ws[i]) for i, r in enumerate(self._routes)},
                "weights_exact": {r.name: frac_to_pair(ws[i]) for i, r in enumerate(self._routes)},
                "total_served": self.total_served,
                "total_audited": self.total_audited,
                "total_audit_errors": self.total_audit_errors,
                "total_shielded": self.total_shielded,
                "total_deadzone_bypass": self.total_deadzone_bypass,
                "total_fallbacks": self.total_fallbacks,
                "total_quarantined": self.total_quarantined,
                "total_cb_trips": self.total_cb_trips,
                "completed_windows": len(self._completed_windows),
                "active_window_steps": self._window_step_count,
                "mode": "dynamic_pool" if self.enable_dynamic_pool else "fixed_share",
            }
