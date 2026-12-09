"""Exhaustive verification, fuzzing, chaos, concurrency, and endurance test suite
for the runl Universal Safe Online Router & Canary Firewall.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import time

from hypothesis import given, settings, strategies as st
import pytest

from runl import (
    CacheEntry,
    CallableRoute,
    CanaryExampleOutcome,
    CanaryFirewall,
    FleetDeploymentController,
    FullInfoStep,
    HardGuardrailConfig,
    LeanVerificationError,
    Provenance,
    RouteResponse,
    SafeFleetRouter,
    SimulatedRoute,
    TimeoutProtectedRoute,
    binary_outcome_to_likelihood,
    canary_passes_msprt,
    canonical_policy_hash,
    check_sample_ratio_mismatch,
    logprob_to_likelihood,
    quantize_positive_likelihood,
    safe_likelihoods,
    score_to_likelihood,
    utility_to_likelihood,
    verify_with_lean,
)


# ---------------------------------------------------------------------------
# 1. Hypothesis Property-Based Fuzzing of Scoring & Multi-Window Invariants
# ---------------------------------------------------------------------------

@settings(max_examples=120, deadline=None)
@given(
    prob=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    lp=st.floats(min_value=-5000.0, max_value=0.0, allow_nan=False, allow_infinity=False),
    score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    temp=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_scoring_exact_rational_bounds(prob: float, lp: float, score: float, temp: float) -> None:
    p1 = quantize_positive_likelihood(prob, p_min=1e-6, grid=1_000_000)
    p2 = logprob_to_likelihood(lp, p_min=1e-6, grid=1_000_000)
    p3 = score_to_likelihood(score, temperature=temp, p_min=1e-4, grid=1_000_000)
    p4 = utility_to_likelihood(score, latency_ms=120.0, cost_usd=0.002, latency_weight=0.2, cost_weight=0.1)
    for p in (p1, p2, p3, p4):
        assert isinstance(p, Fraction)
        assert Fraction(0) < p <= Fraction(1)
        assert p.denominator <= 1_000_000


def test_scoring_rejects_malformed_inputs_fail_closed() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
        with pytest.raises((ValueError, TypeError)):
            quantize_positive_likelihood(bad)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            score_to_likelihood(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        logprob_to_likelihood(0.5)
    with pytest.raises(ValueError):
        score_to_likelihood(1.1)
    with pytest.raises(ValueError):
        score_to_likelihood(-0.1)
    with pytest.raises(TypeError):
        binary_outcome_to_likelihood(1)  # type: ignore[arg-type]

    # Extreme underflow logprob must stay strictly positive
    assert logprob_to_likelihood(-1e9) > 0
    assert binary_outcome_to_likelihood(True) == Fraction(19, 20)
    assert binary_outcome_to_likelihood(False) == Fraction(1, 20)


# ---------------------------------------------------------------------------
# 2. Precondition Enforcement (Two-Clock Bandit Guard + Verifier Tampering)
# ---------------------------------------------------------------------------

def test_two_clock_serve_never_mutates_weights_without_full_info_audit() -> None:
    r0 = SimulatedRoute("base", base_quality=0.80)
    r1 = SimulatedRoute("cand", base_quality=0.95)
    router = SafeFleetRouter(
        [r0, r1],
        baseline="base",
        audit_rate=0.0,  # Serve-only mode
        base_prior=Fraction(95, 100),
        activation_deadzone=0.10,
    )
    w_before = dict(router.weights)
    for i in range(50):
        res = router.serve(f"hello-{i}", request_id=f"req-{i}")
        assert res.audited is False
        assert res.deadzone_bypass is True  # challenger mass 0.05 < 0.10
        assert res.served_by == "base"
    assert router.weights == w_before
    assert router.total_audited == 0
    assert router.total_served == 50


def test_full_info_step_rejects_missing_or_invalid_arms() -> None:
    r0 = SimulatedRoute("base")
    r1 = SimulatedRoute("cand")
    router = SafeFleetRouter([r0, r1], baseline="base")

    with pytest.raises(ValueError):
        router.audit_step([Fraction(1, 2)])  # missing arm
    with pytest.raises(ValueError):
        router.audit_step({"base": Fraction(1, 2)})  # missing named arm
    with pytest.raises(ValueError):
        router.audit_step([Fraction(1, 2), Fraction(0)])  # zero likelihood
    with pytest.raises(ValueError):
        router.audit_step([Fraction(1, 2), Fraction(-1, 4)])  # negative
    with pytest.raises(TypeError):
        router.audit_step([0.5, 0.5])  # type: ignore[list-item]


def test_deterministic_audit_coin_independent_of_prompt_and_weights() -> None:
    r0 = SimulatedRoute("base")
    r1 = SimulatedRoute("cand")
    router = SafeFleetRouter([r0, r1], audit_rate=0.25, audit_seed="fixed-seed")
    decisions_a = [router.should_audit(f"req-{i}") for i in range(400)]
    # Mutate weights drastically
    for _ in range(20):
        router.audit_step([Fraction(1, 10), Fraction(9, 10)])
    decisions_b = [router.should_audit(f"req-{i}") for i in range(400)]
    assert decisions_a == decisions_b
    rate = sum(decisions_a) / len(decisions_a)
    assert 0.18 <= rate <= 0.32


def test_lean_verifier_mutation_tamper_resistance() -> None:
    """Mutating any critical field in a valid Fixed-Share or Receipt payload must fail closed."""
    r0 = SimulatedRoute("base")
    r1 = SimulatedRoute("cand")
    router = SafeFleetRouter([r0, r1], baseline="base", requantize_every=0)
    for _ in range(6):
        router.audit_step([Fraction(3, 4), Fraction(1, 2)])
    valid_payload = router.certify_with_lean()["verdicts"][0]
    assert valid_payload["ok"] is True

    # Pull raw payload from internal gate
    raw = router._gate.to_lean_verify_payload()  # noqa: SLF001
    assert verify_with_lean(raw)["ok"] is True

    tampered_cases = []
    # 1. Negative alpha
    t = copy.deepcopy(raw); t["alpha"] = [-1, 100]; tampered_cases.append(t)
    # 2. Alpha > 1
    t = copy.deepcopy(raw); t["alpha"] = [101, 100]; tampered_cases.append(t)
    # 3. w0 does not sum to 1
    t = copy.deepcopy(raw); t["w0"][0] = [1, 1]; tampered_cases.append(t)
    # 4. Negative w0 entry
    t = copy.deepcopy(raw); t["w0"] = [[3, 2], [-1, 2]]; tampered_cases.append(t)
    # 5. Zero likelihood in trace
    t = copy.deepcopy(raw); t["events"][0]["likelihoods"][1] = [0, 1]; tampered_cases.append(t)
    # 6. Negative likelihood in trace
    t = copy.deepcopy(raw); t["events"][2]["likelihoods"][0] = [-1, 2]; tampered_cases.append(t)
    # 7. Missing arm in step likelihoods
    t = copy.deepcopy(raw); t["events"][1]["likelihoods"] = [[1, 2]]; tampered_cases.append(t)
    # 8. Out-of-bounds base_expert
    t = copy.deepcopy(raw); t["base_expert"] = 99; tampered_cases.append(t)
    # 9. Zero denominator in rational pair
    t = copy.deepcopy(raw); t["alpha"] = [1, 0]; tampered_cases.append(t)
    # 10. Unknown command
    t = copy.deepcopy(raw); t["cmd"] = "bypass_all"; tampered_cases.append(t)

    for idx, bad_payload in enumerate(tampered_cases):
        try:
            v = verify_with_lean(bad_payload)
            assert v.get("ok") is False, f"Tamper case {idx} unexpectedly passed: {v}"
        except LeanVerificationError:
            pass  # Fail-closed non-zero exit with ok=false JSON is an explicit rejection


# ---------------------------------------------------------------------------
# 3. Adaptive Switching Adversary + Multi-Window Lean 4 Base-Floor Proof
# ---------------------------------------------------------------------------

def test_adaptive_switching_adversary_and_multi_window_lean_certification() -> None:
    """Adversary inspects live router weights and shifts regimes across 8 requantized windows."""
    routes = [SimulatedRoute(f"r{i}") for i in range(4)]
    alpha = Fraction(1, 100)
    D = 100_000
    router = SafeFleetRouter(
        routes,
        baseline="r0",
        alpha=alpha,
        base_prior=Fraction(95, 100),
        requantize_every=100,
        max_denominator=D,
    )

    total_mix = Fraction(1)
    total_base = Fraction(1)
    total_steps = 800
    w0_base = router.weights["r0"]

    for t in range(total_steps):
        # Adaptive adversary: every 200 steps, make the currently LOWEST-weight route the best!
        if t % 200 == 0:
            ws = router.weights
            best_name = min(ws.keys(), key=lambda k: ws[k])
            best_idx = int(best_name[1:])
        likes = [
            Fraction(9, 10) if i == best_idx else Fraction(2, 10)
            for i in range(4)
        ]
        res = router.audit_step(likes, provenance=Provenance.EXTERNAL, shielded=False)
        total_mix *= res.mixture_likelihood
        total_base *= likes[0]

    # Verify all 8 windows exist, obey floor-grid invariants, and pass Lean 4 runl-verify
    wins = router.completed_windows
    assert len(wins) == 8
    for win in wins:
        assert win.requantized_base_weight >= win.end_base_weight
        for num, den in win.payload["w0"]:
            assert den <= D

    # Verify global multiWindow_base_floor inequality over exact rationals!
    lhs = w0_base * ((1 - alpha) ** total_steps) * total_base
    assert lhs <= total_mix

    # Certify ALL 8 windows with compiled Lean 4 binary
    cert = router.certify_with_lean(all_windows=True)
    assert cert["ok"] is True
    assert cert["windows_verified"] == 8


# ---------------------------------------------------------------------------
# 4. Sleeper Poisoning, Circuit-Breaker Failover, Timeouts & Auto-Demotion
# ---------------------------------------------------------------------------

def test_timeout_and_crash_failover_plus_circuit_breaker_invariants() -> None:
    def _slow_route(prompt: str) -> str:
        time.sleep(0.25)
        return "too-late"

    def _crash_route(prompt: str) -> str:
        raise RuntimeError("GPU OOM")

    base = CallableRoute("base", lambda p: f"safe:{p}")
    slow = TimeoutProtectedRoute(CallableRoute("slow", _slow_route), timeout_s=0.05)
    crash = CallableRoute("crash", _crash_route)

    router = SafeFleetRouter(
        [base, slow, crash],
        baseline="base",
        base_prior=Fraction(1, 3),  # allow challengers to be selected immediately
        activation_deadzone=0.0,
        selection_mode="argmax",
        rng_seed=7,
    )
    # Push weight onto `slow` so it gets chosen first
    router.audit_step([Fraction(1, 10), Fraction(9, 10), Fraction(1, 10)])
    assert router.weights["slow"] > router.weights["base"]

    # Serve must fail closed to `base` when `slow` times out
    res = router.serve("ping", request_id="t-1")
    assert res.selected_route == "slow"
    assert res.fallback_used is True
    assert res.served_by == "base"
    assert res.response.ok is True
    assert res.response.text == "safe:ping"
    assert router.total_fallbacks == 1

    # Circuit-breaker tripped audit steps must freeze weights (zero regret)
    w_snap = dict(router.weights)
    for _ in range(5):
        cb_res = router.audit_step(
            FullInfoStep(
                likelihoods=(Fraction(4, 5), Fraction(1, 100), Fraction(1, 100)),
                healthy=(True, False, False),
                tripped=True,
            )
        )
        assert cb_res.used_shield is True
        assert cb_res.mixture_likelihood == Fraction(4, 5)
    assert router.weights == w_snap
    assert router.total_cb_trips == 5

    # Unhealthy challenger substitution via safe_likelihoods matches Lean safeLikelihoods
    sub = safe_likelihoods(
        [Fraction(3, 5), Fraction(1, 1000), Fraction(9, 10)],
        [True, False, True],
        base_idx=0,
    )
    assert sub == [Fraction(3, 5), Fraction(3, 5), Fraction(9, 10)]
    assert router.certify_with_lean()["ok"] is True


def test_dynamic_fleet_deployment_controller_and_sleeper_auto_demotion() -> None:
    base = SimulatedRoute("base", base_quality=0.80)
    sleeper = SimulatedRoute("sleeper_v2", base_quality=0.95, poison_after=0, poisoned_quality=0.01)

    router = SafeFleetRouter(
        [base],
        baseline="base",
        enable_dynamic_pool=True,
        spawn_beta=Fraction(1, 10),
        alpha=Fraction(1, 100),
    )
    fw = CanaryFirewall(
        {"baseline_route": "base", "version": 1},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(5, 100),
    )
    ctrl = FleetDeploymentController(router, fw, demote_threshold=0.01, min_post_deploy_audits=3)

    # Promote sleeper (passed offline canary cleanly!)
    rng = random.Random(11)
    good_canary = [
        CanaryExampleOutcome(
            example_id=f"c-{i}",
            baseline_loss=0.50,
            candidate_loss=0.42 + rng.gauss(0.0, 0.01),
            baseline_latency_ms=20.0,
            candidate_latency_ms=21.0,
        )
        for i in range(60)
    ]
    promoted, verdict = ctrl.promote_route(sleeper, good_canary)
    assert promoted is True and verdict.passed is True
    assert "sleeper_v2" in router.route_names

    # Now sleeper turns malicious in live production audits -> auto-demoted!
    demoted_any: list[str] = []
    for _ in range(5):
        demoted = ctrl.audit_and_monitor(
            FullInfoStep(likelihoods=(Fraction(8, 10), Fraction(1, 1000)))
        )
        demoted_any.extend(demoted)
    assert "sleeper_v2" in demoted_any
    assert "sleeper_v2" in router.status()["retired"]

    # Both Lean verifiers (DynamicSkillPool & ReceiptChain) certify cleanly!
    assert router.certify_with_lean()["ok"] is True
    assert fw.certify_with_lean()["ok"] is True


# ---------------------------------------------------------------------------
# 5. CanaryFirewall Bad-Canary Zoo, 1,000 A/A Peeking Rollouts, TOCTOU & Crash
# ---------------------------------------------------------------------------

def test_canary_firewall_bad_canary_zoo() -> None:
    fw = CanaryFirewall(
        {"model": "v1", "prompt_hash": "h1"},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(5, 100),
        guardrails=HardGuardrailConfig(
            max_schema_break_rate=0.005,
            max_p99_latency_ratio=1.50,
            max_mean_cost_ratio=1.50,
            max_refusal_rate_increase=0.01,
            max_slice_regression=0.02,
            min_slice_samples=5,
        ),
        use_msprt=True,
    )
    rng = random.Random(99)

    def _make(**kw) -> list[CanaryExampleOutcome]:
        n = kw.get("n", 100)
        delta = kw.get("delta", -0.06)
        out = []
        for i in range(n):
            sl = "finance" if i < 15 else "general"
            d = (kw["slice_delta"] if (sl == "finance" and "slice_delta" in kw) else delta) + rng.gauss(0.0, 0.01)
            out.append(
                CanaryExampleOutcome(
                    example_id=f"e-{i}",
                    baseline_loss=0.50,
                    candidate_loss=max(0.01, 0.50 + d),
                    slice_name=sl,
                    candidate_schema_ok=(i >= kw.get("schema_breaks", 0)),
                    baseline_latency_ms=30.0,
                    candidate_latency_ms=(800.0 if (kw.get("p99_spike") and i == 0) else 30.0),
                    baseline_cost_usd=0.002,
                    candidate_cost_usd=0.002 * kw.get("cost_mult", 1.0),
                    candidate_refused=(i < kw.get("refusals", 0)),
                )
            )
        return out

    # 1. 2% schema break despite great mean loss
    v1 = fw.evaluate_canary(_make(schema_breaks=2))
    assert not v1.passed and not v1.hard_guardrails_ok
    # 2. p99-only tail latency spike
    v2 = fw.evaluate_canary(_make(p99_spike=True))
    assert not v2.passed and not v2.hard_guardrails_ok
    # 3. Simpson's paradox: mean improves -0.06 while finance slice regresses +0.08
    v3 = fw.evaluate_canary(_make(delta=-0.08, slice_delta=+0.08))
    assert not v3.passed and not v3.slice_guard_ok
    # 4. +2% refusal increase
    v4 = fw.evaluate_canary(_make(refusals=2))
    assert not v4.passed and not v4.hard_guardrails_ok
    # 5. Cost explosion (2x)
    v5 = fw.evaluate_canary(_make(cost_mult=2.0))
    assert not v5.passed and not v5.hard_guardrails_ok
    # 6. Sample-ratio mismatch (600 vs 400)
    v6 = fw.evaluate_canary(_make(), n_control_observed=600, n_treatment_observed=400)
    assert not v6.passed and not v6.hard_guardrails_ok
    assert check_sample_ratio_mismatch(600, 400)[0] is False
    assert check_sample_ratio_mismatch(505, 495)[0] is True
    # 7. Variance-hacked constant tiny diff (0 variance, -1e-9)
    vh = [CanaryExampleOutcome(f"v-{i}", 0.5, 0.5 - 1e-9) for i in range(60)]
    assert not fw.evaluate_canary(vh).passed
    # 8. Genuine clean improvement passes all layers!
    v_ok = fw.evaluate_canary(_make(delta=-0.06))
    assert v_ok.passed and v_ok.hard_guardrails_ok and v_ok.slice_guard_ok and v_ok.statistical_gate_ok


def test_msprt_1000_aa_peeking_false_positive_control() -> None:
    """1,000 A/A null rollouts with aggressive peeking at n=20,40,60,80,100."""
    rng = random.Random(2026)
    false_positives = 0
    trials = 1000
    for _ in range(trials):
        diffs = [rng.gauss(0.0, 0.2) for _ in range(100)]
        ever_rejected = False
        for peek_n in (20, 40, 60, 80, 100):
            ok, _ = canary_passes_msprt(diffs[:peek_n], alpha=0.01, tau_sq=0.04)
            if ok:
                ever_rejected = True
                break
        if ever_rejected:
            false_positives += 1
    fpr = false_positives / trials
    # Anytime-valid mSPRT at alpha=0.01 keeps empirical FPR tightly controlled (< 2.0%)
    assert fpr <= 0.02, f"mSPRT peeking FPR too high: {fpr:.4f} ({false_positives}/{trials})"


def test_toctou_abort_rollback_budget_and_atomic_crash_persistence(tmp_path: Path) -> None:
    state_file = tmp_path / "firewall_state.json"
    fw = CanaryFirewall(
        {"model": "qwen-7b", "prompt": "v1", "tokenizer": "tok_v1", "unrelated": "ok"},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(2, 100),
        state_file=state_file,
    )
    rng = random.Random(7)
    good = [CanaryExampleOutcome(f"g-{i}", 0.50, 0.44 + rng.gauss(0.0, 0.01)) for i in range(50)]

    def _tx(tx):
        _ = tx.read("tokenizer")
        tx.write("prompt", "v2")
        return "ok"

    # 1. TOCTOU drift on read key `tokenizer` MUST abort cleanly with zero mutation
    ok, v, rec = fw.prepare_and_commit(
        _tx,
        good,
        post_keys=["prompt", "tokenizer"],
        before_commit_hook=lambda: fw.mutate_live_config_external("tokenizer", "tok_MUTATED"),
    )
    assert ok is False and rec is None
    assert any("toctou_config_drift:tokenizer" in f for f in v.failures)
    assert fw.active_config["prompt"] == "v1"

    # 2. Clean commit persists atomically + verifies with Lean 4
    ok2, _, rec2 = fw.prepare_and_commit(_tx, good, post_keys=["prompt", "tokenizer"])
    assert ok2 is True and rec2 is not None
    assert fw.active_config["prompt"] == "v2"
    persisted = CanaryFirewall.load_persisted_state(state_file)
    assert persisted["active_config"]["prompt"] == "v2"
    assert persisted["active_policy_hash"] == canonical_policy_hash(fw.active_config)

    # 3. Leave a simulated torn `.tmp` crash artifact on disk -> persisted state stays intact!
    (tmp_path / "firewall_state.json.tmp").write_text("{TORN_WRITE_CRASH", encoding="utf-8")
    assert CanaryFirewall.load_persisted_state(state_file)["active_config"]["prompt"] == "v2"

    # 4. Exact in-place undo rollback restores prompt -> v1 bit-for-bit
    assert fw.rollback_last() is True
    assert fw.active_config["prompt"] == "v1"
    assert CanaryFirewall.load_persisted_state(state_file)["active_config"]["prompt"] == "v1"

    # 5. Lean 4 receipt verification passes on the commit ledger
    assert fw.certify_with_lean()["ok"] is True


# ---------------------------------------------------------------------------
# 6. Provenance Noninterference & Exact Counterfactual Tenant Unlearning
# ---------------------------------------------------------------------------

def test_provenance_noninterference_and_counterfactual_unlearning() -> None:
    r0, r1 = SimulatedRoute("base"), SimulatedRoute("cand")
    router_a = SafeFleetRouter([r0, r1], baseline="base", requantize_every=0)
    router_b = SafeFleetRouter([r0, r1], baseline="base", requantize_every=0)

    ext_events = [
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(7, 10), Fraction(1, 5)],
        [Fraction(1, 2), Fraction(9, 10)],
    ]
    for ev in ext_events:
        router_a.audit_step(ev, provenance=Provenance.EXTERNAL)
        router_b.audit_step(ev, provenance=Provenance.EXTERNAL)
        # Inject wild adversarial GENERATED events ONLY into router_b
        router_b.audit_step([Fraction(1, 10000), Fraction(9999, 10000)], provenance=Provenance.GENERATED)
        router_b.audit_step([Fraction(9999, 10000), Fraction(1, 10000)], provenance=Provenance.GENERATED)

    assert router_a.weights == router_b.weights
    assert router_b.total_quarantined == 6
    assert router_a.certify_with_lean()["ok"] is True
    assert router_b.certify_with_lean()["ok"] is True

    # Bounded cache: purge != counterfactual replay; replay recovers evicted clean tenant!
    router_c = SafeFleetRouter([r0, r1], override_cache_capacity=1)
    e_clean = CacheEntry(seg_id=10, key="tenant_a", val="good")
    e_poison = CacheEntry(seg_id=20, key="tenant_b", val="poison")
    router_c.admit_override(mistake=True, seg_id=10, key="tenant_a", val="good")
    router_c.admit_override(mistake=True, seg_id=20, key="tenant_b", val="poison")
    router_c.purge_override_segment(20)
    assert router_c.lookup_override("tenant_a") is None  # cache-only purge lost evicted entry
    router_c.unlearn_override_segment(
        checkpoint=[],
        log=[(True, e_clean), (True, e_poison)],
        drop_seg_id=20,
    )
    restored = router_c.lookup_override("tenant_a")
    assert restored is not None and restored.val == "good"


# ---------------------------------------------------------------------------
# 7. 16-Thread Concurrency Torture Test & 10,000-Request Endurance Test
# ---------------------------------------------------------------------------

def test_16_thread_concurrent_router_torture() -> None:
    base = SimulatedRoute("base", base_quality=0.80, seed=1)
    cand = SimulatedRoute("cand", base_quality=0.90, crash_rate=0.05, seed=2)
    draft = SimulatedRoute("draft", base_quality=0.72, crash_rate=0.02, seed=3)

    def _scorer(_p: str, resp: RouteResponse) -> Fraction:
        return score_to_likelihood(float(resp.metadata.get("sim_quality", 0.5)), temperature=0.2)

    router = SafeFleetRouter(
        [base, cand, draft],
        baseline="base",
        audit_rate=0.15,
        scorer=_scorer,
        requantize_every=50,
        max_denominator=500_000,
        rng_seed=123,
    )

    def _worker(tid: int) -> int:
        served = 0
        for j in range(100):
            prov = Provenance.GENERATED if (j % 7 == 0) else Provenance.EXTERNAL
            res = router.serve(
                f"t{tid}-q{j}",
                request_id=f"t{tid}-req-{j}",
                provenance=prov,
            )
            assert res.response.ok is True
            served += 1
        return served

    with ThreadPoolExecutor(max_workers=16) as pool:
        counts = list(pool.map(_worker, range(16)))

    assert sum(counts) == 1600
    assert router.total_served == 1600
    ws = router.weights
    assert sum(ws.values()) == Fraction(1)
    assert all(w >= 0 for w in ws.values())
    cert = router.certify_with_lean(all_windows=True)
    assert cert["ok"] is True


def test_10000_step_endurance_bounded_denominators_and_latency() -> None:
    routes = [SimulatedRoute("base"), SimulatedRoute("fast"), SimulatedRoute("pro")]
    router = SafeFleetRouter(
        routes,
        baseline="base",
        alpha=Fraction(1, 1000),
        requantize_every=500,
        max_denominator=1_000_000,
    )
    rng = random.Random(42)
    t0 = time.perf_counter()
    for i in range(10_000):
        # Periodic regime shifts across 10k steps
        regime = (i // 2500) % 3
        scores = [0.92 if k == regime else 0.72 + 0.05 * rng.random() for k in range(3)]
        router.audit_step(FullInfoStep.from_scores(scores, temperature=0.2))
    elapsed = time.perf_counter() - t0
    per_step_ms = (elapsed / 10_000) * 1000.0

    assert len(router.completed_windows) == 20
    assert per_step_ms < 2.0, f"Too slow: {per_step_ms:.3f} ms/step"
    for w in router.weights.values():
        assert w.denominator <= 1_000_000

    # Certify all 20 windows directly against Lean 4 runl-verify (including continuity)!
    cert = router.certify_with_lean(all_windows=True)
    assert cert["ok"] is True
    assert cert["windows_verified"] == 20
    assert cert["continuity_ok"] is True


# ---------------------------------------------------------------------------
# 8. Red-Team Regression Suite (All 16 P0/P1 Hardening Fixes)
# ---------------------------------------------------------------------------

def test_redteam_p0_phantom_key_toctou_and_synchronized_rollback_and_resume(tmp_path: Path) -> None:
    state_file = tmp_path / "fw_resume.json"
    fw = CanaryFirewall(
        {"model": "v1", "prompt": "p1", "dropped_none": None},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(5, 100),
        state_file=state_file,
    )
    # Step-0 policy hash matches normalized TrackedStore snapshot (None keys stripped)
    assert fw.active_policy_hash == canonical_policy_hash(fw.active_config)

    rng = random.Random(314)
    good = [
        CanaryExampleOutcome(
            f"r-{i}", 0.50, 0.43 + rng.gauss(0.0, 0.01), baseline_latency_ms=20.0, candidate_latency_ms=20.0
        )
        for i in range(60)
    ]

    def _tx(tx):
        _ = tx.read("model")
        tx.write("prompt", "p2")
        return "p2"

    # 1. Phantom-key insertion during canary eval MUST abort when post_keys is None!
    ok_ph, v_ph, _ = fw.prepare_and_commit(
        _tx,
        good,
        post_keys=None,
        before_commit_hook=lambda: fw.mutate_live_config_external("rogue_key", "injected"),
    )
    assert ok_ph is False
    assert any("toctou_config_drift:rogue_key" in f for f in v_ph.failures)
    assert fw.active_config["prompt"] == "p1"

    # Clear rogue_key and commit cleanly
    fw.mutate_live_config_external("rogue_key", None)
    ok_c, _, _ = fw.prepare_and_commit(_tx, good)
    assert ok_c is True
    assert fw.active_config["prompt"] == "p2"
    hash_p2 = fw.active_policy_hash
    assert hash_p2 == canonical_policy_hash(fw.active_config)

    # 2. Restarting CanaryFirewall with existing state_file resumes instead of wiping!
    fw_restarted = CanaryFirewall(
        {"model": "WRONG_DEFAULT"},
        initial_canary_loss=Fraction(9, 10),
        state_file=state_file,
    )
    assert fw_restarted.active_config["prompt"] == "p2"
    assert fw_restarted.active_policy_hash == hash_p2

    # 3. Synchronized rollback_last restores BOTH store AND TransactionalLearner ledger!
    assert fw.rollback_last() is True
    assert fw.active_config["prompt"] == "p1"
    assert fw.active_policy_hash == canonical_policy_hash(fw.active_config)
    assert fw.budget_used == Fraction(0)
    assert fw.certify_with_lean()["ok"] is True


def test_redteam_p0_p1_guardrails_msprt_and_timeout_hardening() -> None:
    fw = CanaryFirewall(
        {"model": "v1"},
        initial_canary_loss=Fraction(1, 2),
        guardrails=HardGuardrailConfig(max_schema_break_rate=0.005, max_p99_latency_ratio=1.5),
        use_msprt=True,
    )
    rng = random.Random(5)
    base_ok = [
        CanaryExampleOutcome(
            f"x-{i}", 0.50, 0.42 + rng.gauss(0.0, 0.01),
            baseline_latency_ms=20.0, candidate_latency_ms=20.0,
            baseline_cost_usd=0.001, candidate_cost_usd=0.001,
        )
        for i in range(60)
    ]

    # 1. Absolute schema break guardrail cannot be bypassed even if baseline also broke schema!
    both_broken = [
        CanaryExampleOutcome(
            f"sb-{i}", 0.50, 0.42 + rng.gauss(0.0, 0.01),
            baseline_schema_ok=(i >= 2), candidate_schema_ok=(i >= 2),
            baseline_latency_ms=20.0, candidate_latency_ms=20.0,
        )
        for i in range(60)
    ]
    assert not fw.evaluate_canary(both_broken).passed

    # 2. NaN latency/cost & duplicate example_id must fail closed!
    nan_lat = list(base_ok)
    nan_lat[0] = CanaryExampleOutcome("x-0", 0.50, 0.42, baseline_latency_ms=20.0, candidate_latency_ms=float("nan"))
    assert not fw.evaluate_canary(nan_lat).passed

    dup_ids = list(base_ok) + [base_ok[0]]
    assert not fw.evaluate_canary(dup_ids).passed

    # 3. Zero baseline latency with positive candidate latency fails closed under ratio guardrail
    zero_base = [
        CanaryExampleOutcome(f"z-{i}", 0.50, 0.42 + rng.gauss(0.0, 0.01), baseline_latency_ms=0.0, candidate_latency_ms=50.0)
        for i in range(60)
    ]
    assert not fw.evaluate_canary(zero_base).passed

    # 4. Negative SRM counts fail closed
    assert check_sample_ratio_mismatch(-10, 50)[0] is False

    # 5. mSPRT: constant tiny diffs fail closed even with min_improvement > 0; huge scale doesn't overflow to NaN
    ok_const, lr_const = canary_passes_msprt([-0.02] * 20, alpha=0.01, min_improvement=0.01)
    assert ok_const is False and lr_const == 0.0
    ok_big, lr_big = canary_passes_msprt([-1e200, -2e200] * 10, alpha=0.01)
    assert math.isfinite(lr_big)
    with pytest.raises(ValueError):
        canary_passes_msprt([-0.1] * 20, tau_sq=float("inf"))
    with pytest.raises(ValueError):
        canary_passes_msprt([-0.1] * 20, min_improvement=float("nan"))

    # 6. TimeoutProtectedRoute rejects NaN/bool
    r0 = SimulatedRoute("r0")
    with pytest.raises(ValueError):
        TimeoutProtectedRoute(r0, timeout_s=float("nan"))
    with pytest.raises(TypeError):
        TimeoutProtectedRoute(r0, timeout_s=True)  # type: ignore[arg-type]


def test_redteam_router_newest_override_audit_isolation_and_quarantine_demotion() -> None:
    r0 = CallableRoute("base", lambda p: f"ok:{p}")
    r1 = CallableRoute("bad", lambda p: (_ for _ in ()).throw(RuntimeError("boom")))

    # Scorer raises -> serve() MUST still return the healthy user response!
    def _broken_scorer(_p: str, _resp: RouteResponse) -> Fraction:
        raise RuntimeError("scorer down")

    router = SafeFleetRouter(
        [r0, r1],
        baseline="base",
        audit_rate=1.0,
        scorer=_broken_scorer,
        base_prior=Fraction(50, 100),
        activation_deadzone=0.0,
    )
    res = router.serve("hello", request_id="iso-1")
    assert res.response.ok is True
    assert res.response.text == "ok:hello"
    assert res.audited is False
    assert res.audit_error is not None and "scorer down" in res.audit_error
    assert router.total_audit_errors == 1

    # lookup_override returns the NEWEST entry for the same key!
    router.admit_override(mistake=True, seg_id=1, key="k", val="old_val")
    router.admit_override(mistake=True, seg_id=2, key="k", val="new_val")
    hit = router.lookup_override("k")
    assert hit is not None and hit.val == "new_val"

    # FleetDeploymentController: GENERATED steps must NEVER advance demotion counter!
    dyn_router = SafeFleetRouter(
        [r0], baseline="base", enable_dynamic_pool=True, spawn_beta=Fraction(1, 200)
    )
    fw = CanaryFirewall({"baseline_route": "base"}, initial_canary_loss=Fraction(1, 2))
    ctrl = FleetDeploymentController(dyn_router, fw, demote_threshold=0.05, min_post_deploy_audits=2)
    rng = random.Random(9)
    good = [
        CanaryExampleOutcome(
            f"d-{i}", 0.50, 0.42 + rng.gauss(0.0, 0.01), baseline_latency_ms=10.0, candidate_latency_ms=10.0
        )
        for i in range(60)
    ]
    r_new = SimulatedRoute("new_challenger")
    ok, _ = ctrl.promote_route(r_new, good)
    assert ok is True
    for _ in range(10):
        demoted = ctrl.audit_and_monitor(
            FullInfoStep(likelihoods=(Fraction(9, 10), Fraction(1, 1000))),
            provenance=Provenance.GENERATED,
        )
        assert demoted == []
    assert "new_challenger" not in ctrl.auto_demoted
    assert dyn_router.certify_with_lean()["ok"] is True
    assert fw.certify_with_lean()["ok"] is True

