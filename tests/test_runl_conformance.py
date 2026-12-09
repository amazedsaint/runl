"""Comprehensive Python SDK + Lean 4 `runl-verify` conformance, red-team & Hypothesis fuzz tests."""
from __future__ import annotations

import math
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from runl import (
    CacheEntry,
    DynamicSkillPool,
    FixedShareEvidenceGate,
    LeanVerificationError,
    LogitMarginShield,
    MistakeGatedEditMemory,
    OrthogonalContinualLearner,
    Provenance,
    TrackedStore,
    TransactionalLearner,
    pair_to_frac,
    to_exact_fraction,
    verify_with_lean,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lean_axiom_audit_enforces_standard_axioms_only() -> None:
    """CI gate: `Runl/Audit.lean` must exit 0 and depend ONLY on standard Lean axioms."""
    proc = subprocess.run(
        ["lake", "env", "lean", "Runl/Audit.lean"],
        cwd=REPO_ROOT / "lean",
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Audit.lean failed: {proc.stdout}\n{proc.stderr}"
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    assert "sorryAx" not in proc.stdout
    assert "Lean.ofReduceBool" not in proc.stdout
    lines = [ln.strip() for ln in proc.stdout.splitlines() if "depends on axioms:" in ln]
    assert len(lines) >= 40
    for ln in lines:
        bracket = ln.split("[", 1)[1].split("]", 1)[0]
        axioms = {a.strip() for a in bracket.split(",") if a.strip()}
        assert axioms.issubset(allowed), f"Forbidden axiom in line: {ln}"


@pytest.mark.parametrize(
    "num_experts,alpha",
    [
        (2, Fraction(0)),
        (3, Fraction(1, 50)),
        (4, Fraction(1, 10)),
        (2, Fraction(1)),
    ],
)
def test_fixed_share_and_margin_shield_lean_conformance(num_experts: int, alpha: Fraction) -> None:
    """Multi-regime randomized traces match compiled Lean 4 `runl-verify` bit-for-bit."""
    rng = random.Random(42 + num_experts)
    gate = FixedShareEvidenceGate(num_experts=num_experts, alpha=alpha, base_expert=0)
    for _ in range(12):
        prov = Provenance.GENERATED if rng.random() < 0.35 else Provenance.EXTERNAL
        shielded = rng.random() < 0.4
        ps = [Fraction(rng.randint(1, 20), 25) for _ in range(num_experts)]
        gate.step(ps, provenance=prov, shielded=shielded)

    verdict = verify_with_lean(gate.to_lean_verify_payload(), raise_on_fail=True)
    assert verdict["ok"] is True
    assert verdict["bound_holds"] is True
    assert verdict["simplex_ok"] is True
    assert verdict["n_external"] == gate.n_external
    assert verdict["n_generated_quarantined"] == gate.n_generated_quarantined
    assert verdict["n_unshielded"] == gate.n_unshielded
    assert pair_to_frac(verdict["cum_mix"]) == gate.cum_mix
    assert pair_to_frac(verdict["cum_base"]) == gate.cum_base
    assert pair_to_frac(verdict["floor_bound"]) == gate.certified_floor_bound()
    assert gate.cum_mix >= gate.certified_floor_bound()
    lean_weights = tuple(pair_to_frac(p) for p in verdict["final_weights"])
    assert lean_weights == gate.weights


def test_fixed_share_all_shielded_exact_equality() -> None:
    """When n_unshielded == 0, cum_mix == cum_base identically and regret bound is 0."""
    gate = FixedShareEvidenceGate(num_experts=2, alpha=Fraction(1, 10), base_expert=0)
    gate.step([Fraction(3, 5), Fraction(1, 5)], provenance=Provenance.EXTERNAL, shielded=True)
    gate.step([Fraction(2, 5), Fraction(4, 5)], provenance=Provenance.EXTERNAL, shielded=True)
    assert gate.n_unshielded == 0
    assert gate.cum_mix == gate.cum_base
    assert gate.log_loss_regret_upper_bound_nats() == 0.0
    verdict = verify_with_lean(gate.to_lean_verify_payload(), raise_on_fail=True)
    assert verdict["ok"] is True
    assert pair_to_frac(verdict["cum_mix"]) == pair_to_frac(verdict["cum_base"])


def test_runl_verify_rejects_redteam_precondition_bypasses() -> None:
    """Regression suite for every P0 red-team exploit against `runl-verify`."""
    # 1. alpha > 1 and alpha < 0
    for bad_alpha in ([2, 1], [-1, 1]):
        payload = {
            "cmd": "verify_fixed_share",
            "alpha": bad_alpha,
            "base_expert": 0,
            "w0": [[1, 2], [1, 2]],
            "events": [{"provenance": "external", "shielded": False, "likelihoods": [[1, 2], [1, 2]]}],
        }
        v = verify_with_lean(payload)
        assert v["ok"] is False and "alpha" in v["reason"]

    # 2. w0 not on simplex (negative entry or sum != 1)
    for bad_w0 in ([[-1, 1], [2, 1]], [[10, 1], [10, 1]]):
        payload = {
            "cmd": "verify_fixed_share",
            "alpha": [1, 1],
            "base_expert": 0,
            "w0": bad_w0,
            "events": [{"provenance": "external", "shielded": False, "likelihoods": [[1, 2], [1, 2]]}],
        }
        v = verify_with_lean(payload)
        assert v["ok"] is False and "simplex" in v["reason"]

    # 3. Non-positive likelihoods (both unshielded and shielded)
    for sh in (False, True):
        payload = {
            "cmd": "verify_fixed_share",
            "alpha": [1, 2],
            "base_expert": 0,
            "w0": [[1, 10], [9, 10]],
            "events": [{"provenance": "external", "shielded": sh, "likelihoods": [[-1, 1], [2, 1]]}],
        }
        v = verify_with_lean(payload)
        assert v["ok"] is False and "positive" in v["reason"]

    # 4. Negative budget_limit
    v = verify_with_lean(
        {
            "cmd": "verify_receipt_chain",
            "initial_state": "v0",
            "initial_canary_loss": [1, 2],
            "budget_limit": [-1, 1],
            "receipts": [],
        }
    )
    assert v["ok"] is False and "budget_limit" in v["reason"]

    # 5. Canary laundering attack: v0(1/2) -> v1(53/100) -> v0(0) -> v2(1/2)
    launder = {
        "cmd": "verify_receipt_chain",
        "initial_state": "v0",
        "initial_canary_loss": [1, 2],
        "budget_limit": [1, 10],
        "receipts": [
            {
                "pre_state": "v0",
                "post_state": "v1",
                "post_canary_loss": [53, 100],
                "canary_delta": [3, 100],
                "verifier_ok": True,
                "canary_ok": True,
            },
            {
                "pre_state": "v1",
                "post_state": "v0",
                "post_canary_loss": [0, 1],
                "canary_delta": [-53, 100],
                "verifier_ok": True,
                "canary_ok": True,
            },
        ],
    }
    v = verify_with_lean(launder)
    assert v["ok"] is False and "inconsistent canary_loss" in v["reason"]
    with pytest.raises(LeanVerificationError):
        verify_with_lean(launder, raise_on_fail=True)


def test_provenance_quarantine_exact_noninterference() -> None:
    """Inserting arbitrary GENERATED events leaves weights and cum_mix strictly invariant."""
    g1 = FixedShareEvidenceGate(num_experts=2, alpha=Fraction(1, 10), base_expert=0)
    g2 = FixedShareEvidenceGate(num_experts=2, alpha=Fraction(1, 10), base_expert=0)

    ext_events = [
        ([Fraction(1, 5), Fraction(4, 5)], False),
        ([Fraction(3, 5), Fraction(2, 5)], True),
        ([Fraction(1, 10), Fraction(9, 10)], False),
    ]
    for ps, sh in ext_events:
        g1.step(ps, provenance=Provenance.EXTERNAL, shielded=sh)
        g2.step([Fraction(99, 100), Fraction(1, 100)], provenance=Provenance.GENERATED, shielded=False)
        g2.step(ps, provenance=Provenance.EXTERNAL, shielded=sh)
        g2.step([Fraction(1, 100), Fraction(99, 100)], provenance=Provenance.GENERATED, shielded=False)

    assert g1.weights == g2.weights
    assert g1.cum_mix == g2.cum_mix
    assert g1.cum_base == g2.cum_base
    v1 = verify_with_lean(g1.to_lean_verify_payload(), raise_on_fail=True)
    v2 = verify_with_lean(g2.to_lean_verify_payload(), raise_on_fail=True)
    assert v1["final_weights"] == v2["final_weights"]
    assert v1["cum_mix"] == v2["cum_mix"]


def test_python_sdk_strict_input_validation() -> None:
    """Verify hardened Python SDK rejects bools, NaN/inf, negative thresholds, invalid labels."""
    with pytest.raises(TypeError):
        to_exact_fraction(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        to_exact_fraction(float("nan"))
    with pytest.raises(ValueError):
        to_exact_fraction(float("inf"))
    with pytest.raises(TypeError):
        to_exact_fraction((1.9, 2))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        LogitMarginShield(tau_conf=-1)

    gate = FixedShareEvidenceGate(num_experts=2, alpha=Fraction(1), base_expert=0)
    with pytest.raises(TypeError):
        gate.step([Fraction(1, 2), Fraction(1, 2)], provenance="bogus")  # type: ignore[arg-type]
    gate.step([Fraction(1, 2), Fraction(1, 2)], provenance=Provenance.EXTERNAL, shielded=False)
    assert math.isfinite(gate.log_loss_regret_upper_bound_nats())
    gate.step([Fraction(1, 2), Fraction(1, 2)], provenance=Provenance.EXTERNAL, shielded=False)
    assert math.isinf(gate.log_loss_regret_upper_bound_nats())

    with pytest.raises(ValueError):
        DynamicSkillPool(alpha=2, beta=Fraction(1, 10))
    with pytest.raises(ValueError):
        DynamicSkillPool(alpha=Fraction(1, 10), beta=-1)

    cl = OrthogonalContinualLearner(dim=2)
    with pytest.raises(ValueError):
        cl.predict_score([1])
    with pytest.raises(ValueError):
        cl.learn_task([([1, 0], 0)])
    with pytest.raises(ValueError):
        cl.learn_task([([1, 0], 1)], eta=0)
    with pytest.raises(ValueError):
        cl.learn_task([([1, 0], 1)], max_epochs=0)
    # Atomic failure: bad second example must NOT mutate w or basis!
    with pytest.raises(ValueError):
        cl.learn_task([([1, 0], 1), ([1, 2, 3], 1)])
    assert cl.w == (Fraction(0), Fraction(0))
    assert cl.rank == 0


def test_logit_margin_stability_and_violation() -> None:
    shield = LogitMarginShield(tau_conf=Fraction(3, 2))
    logits = [Fraction(6), Fraction(4), Fraction(2)]
    dec = shield.inspect_logits(logits)
    assert dec.top1_index == 0
    assert dec.margin == Fraction(2)
    assert dec.shielded is True

    # Ties are never shielded even when tau_conf == 0
    tie_shield = LogitMarginShield(tau_conf=0)
    assert tie_shield.inspect_logits([Fraction(5), Fraction(5), Fraction(1)]).shielded is False

    safe_delta = [Fraction(-1, 2), Fraction(1, 2), Fraction(1, 2)]
    assert shield.perturbation_preserves_argmax(logits, safe_delta) is True

    unsafe_delta = [Fraction(-3, 2), Fraction(3, 2), Fraction(0)]
    assert shield.perturbation_preserves_argmax(logits, unsafe_delta) is False
    perturbed = [z + d for z, d in zip(logits, unsafe_delta)]
    assert perturbed[1] > perturbed[0]


def test_mistake_cache_capacity_purge_and_counterfactual_replay() -> None:
    zero_mem = MistakeGatedEditMemory(capacity=0)
    assert zero_mem.admit(True, CacheEntry(seg_id=0, key="k", val="v")) is False

    mem = MistakeGatedEditMemory(capacity=2)
    e0 = CacheEntry(seg_id=0, key="k0", val="v0")
    e1 = CacheEntry(seg_id=1, key="k1", val="v1")
    e2 = CacheEntry(seg_id=2, key="k2", val="v2")

    assert mem.admit(False, e0) is False
    mem.admit(True, e0)
    mem.admit(True, e1)
    mem.admit(True, e2)
    assert len(mem.entries) == 2

    removed = mem.purge_segment(1)
    assert removed == 1
    assert all(e.seg_id != 1 for e in mem.query(lambda _: True))
    assert mem.entries == (e2,)

    log = [(True, e0), (True, e1), (True, e2)]
    cf = MistakeGatedEditMemory.replay_without_segment(2, [], log, drop_seg_id=1)
    assert cf.entries == (e2, e0)
    assert cf.entries != mem.entries

    # Counterfactual replay rejects a post-segment checkpoint containing drop_seg_id
    with pytest.raises(ValueError):
        MistakeGatedEditMemory.replay_without_segment(2, [e1], log, drop_seg_id=1)

    assert (
        MistakeGatedEditMemory.eviction_gated_prob(False, Fraction(1, 2), Fraction(3, 4), Fraction(1, 10))
        == Fraction(3, 4)
    )
    with pytest.raises(ValueError):
        MistakeGatedEditMemory.eviction_gated_prob(False, Fraction(2), Fraction(3, 4), Fraction(1, 10))


def test_tracked_store_undo_deepcopy_exception_and_reuse_guard() -> None:
    s1 = TrackedStore({"a": 10, "b": [1], "none_key": None, "unrelated": 111})
    assert "none_key" not in s1.snapshot()
    before_snap = s1.snapshot()

    def prog(tx):
        v = tx.read("a")
        lst = tx.read("b")
        lst.append(2)
        if v == 10:
            tx.write("b", lst)
        return "ok"

    out1, trace1 = s1.run_tracked(prog)
    assert out1 == "ok"
    assert s1.get("b") == [1, 2]
    assert trace1.reads == frozenset({"a", "b"})
    assert trace1.written_keys == frozenset({"b"})
    assert trace1.reuse_guard_keys(["b", "c"]) == frozenset({"a", "b", "c"})

    # Deepcopy-safe in-place undo restores mutable list [1] identically
    s1.apply_undo(trace1)
    assert s1.snapshot() == before_snap

    # Exception inside run_tracked automatically rolls back partial writes
    def failing_prog(tx):
        tx.write("a", 999)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        s1.run_tracked(failing_prog)
    assert s1.snapshot() == before_snap


def test_transactional_commit_receipt_chain_and_canary_laundering_blocked() -> None:
    learner = TransactionalLearner(
        initial_state="v0",
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(1, 10),
    )

    learner.propose("v1", Fraction(53, 100))
    assert learner.commit(verifier_ok=True, canary_ok=True) is not None

    # Non-bool verifier_ok rejected
    learner.propose("v_str", Fraction(54, 100))
    with pytest.raises(TypeError):
        learner.commit(verifier_ok="yes", canary_ok=True)  # type: ignore[arg-type]

    # Canary laundering attempt (revisiting v0 with lower fake loss) rejected
    learner.propose("v0", Fraction(0))
    assert learner.commit(verifier_ok=True, canary_ok=True) is None
    assert learner.active_state == "v1"

    # Rollback spends zero budget
    learner.propose("v_bad_rollback", Fraction(99, 100))
    learner.rollback()
    assert learner.budget_used == Fraction(3, 100)

    # Valid commit improving canary
    learner.propose("v2", Fraction(52, 100))
    assert learner.commit(verifier_ok=True, canary_ok=True) is not None

    verdict = verify_with_lean(learner.to_lean_verify_payload(), raise_on_fail=True)
    assert verdict["ok"] is True
    assert verdict["telescoping_ok"] is True
    assert verdict["final_state"] == "v2"
    assert pair_to_frac(verdict["budget_used"]) == Fraction(2, 100)


def test_continual_learning_and_dynamic_pool_lean_cli_conformance() -> None:
    """Full Python <-> Lean CLI conformance for BOTH ContinualLearning and DynamicSkillPool."""
    cl = OrthogonalContinualLearner(dim=3)
    r1 = cl.learn_task([([1, 0, 0], +1)], eta=1)
    assert r1.converged is True and r1.mistakes >= 1
    s1 = cl.predict_score([1, 0, 0])

    r2 = cl.learn_task([([1, 1, 0], -1)], eta=1)
    assert r2.converged is True and cl.predict_score([1, 0, 0]) == s1
    s2 = cl.predict_score([1, 1, 0])

    r3 = cl.learn_task([([1, 1, 1], +1)], eta=1)
    assert r3.converged is True and r3.capacity_exhausted is True
    assert cl.predict_score([1, 0, 0]) == s1
    assert cl.predict_score([1, 1, 0]) == s2

    # Conflicting Task 4 at full rank cannot converge and leaves w frozen
    w_before = cl.w
    r4 = cl.learn_task([([1, 0, 0], -1)], eta=1, max_epochs=3)
    assert r4.converged is False
    assert cl.w == w_before

    # Verify the ENTIRE 4-task run directly against the compiled Lean `runl-verify` kernel!
    cl_verdict = verify_with_lean(cl.to_lean_verify_payload(), raise_on_fail=True)
    assert cl_verdict["ok"] is True
    assert cl_verdict["zero_forgetting_ok"] is True
    assert cl_verdict["orth_basis_ok"] is True
    assert cl_verdict["basis_rank"] == 3
    assert cl_verdict["converged_per_task"] == [True, True, True, False]
    assert tuple(pair_to_frac(x) for x in cl_verdict["final_w"]) == cl.w

    # DynamicSkillPool Python <-> Lean CLI conformance
    pool = DynamicSkillPool(alpha=Fraction(1, 20), beta=Fraction(1, 10))
    pool.observe([Fraction(4, 5)])
    assert pool.spawn_skill() == 1
    pool.observe([Fraction(1, 5), Fraction(9, 10)])
    assert pool.spawn_skill() == 2
    pool.observe([Fraction(1, 2), Fraction(1, 4), Fraction(4, 5)])

    dp_verdict = verify_with_lean(pool.to_lean_verify_payload(), raise_on_fail=True)
    assert dp_verdict["ok"] is True
    assert dp_verdict["simplex_ok"] is True
    assert dp_verdict["bounds_ok"] is True
    assert pair_to_frac(dp_verdict["cum_mix"]) == pool.cum_mix
    assert [pair_to_frac(x) for x in dp_verdict["final_weights"]] == pool.weights


@settings(max_examples=25, deadline=None)
@given(
    alpha_num=st.integers(min_value=0, max_value=10),
    events=st.lists(
        st.tuples(
            st.booleans(),  # external vs generated
            st.booleans(),  # shielded
            st.lists(st.integers(min_value=1, max_value=20), min_size=3, max_size=3),
        ),
        min_size=1,
        max_size=10,
    ),
)
def test_hypothesis_fixed_share_invariants(alpha_num: int, events: list[tuple[bool, bool, list[int]]]) -> None:
    """Property-based fuzz test checking simplex & floor bound across arbitrary traces."""
    gate = FixedShareEvidenceGate(num_experts=3, alpha=Fraction(alpha_num, 10), base_expert=0)
    for is_ext, shielded, nums in events:
        gate.step(
            [Fraction(n, 25) for n in nums],
            provenance=Provenance.EXTERNAL if is_ext else Provenance.GENERATED,
            shielded=shielded,
        )
    assert sum(gate.weights, Fraction(0)) == Fraction(1)
    assert all(w >= 0 for w in gate.weights)
    assert gate.cum_mix >= gate.certified_floor_bound()


def test_torch_surprise_gated_ladder_adapter_hardened() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from runl.torch_adapter import SurpriseGatedLadderAdapter

    torch.manual_seed(0)
    d, V = 32, 64
    adapter = SurpriseGatedLadderAdapter(d_model=d, r_slow=8, r_fast=4, tau_surp=3.0, tau_conf=2.0)
    head = nn.Linear(d, V, bias=False)

    # 1. Exact bit-for-bit step-0 no-op (not just allclose)
    h_last = torch.randn(2, 4, d)
    h_mid = torch.randn(2, 4, d)
    assert torch.equal(adapter.refine_hidden(h_last, h_mid), h_last)

    # 2. 3D (B, T, V) tensor support + all-generated quarantine (zero gradient, no NaN even with inf)
    base_logits = head(h_last).detach()
    adapted_logits = head(adapter.refine_hidden(h_last, h_mid))
    targets = torch.randint(0, V, (2, 4))
    gen_mask = torch.zeros((2, 4), dtype=torch.bool)
    with pytest.warns(UserWarning, match="label-selection bias"):
        loss, n_admit = adapter.surprise_gated_loss(base_logits, adapted_logits, targets, gen_mask)
    assert n_admit == 0 and float(loss.item()) == 0.0 and torch.isfinite(loss)

    # 3. Shield fails closed to base_logits when adapted_logits contain NaN/inf
    bad_adapted = adapted_logits.clone()
    bad_adapted[0, 0, 0] = float("nan")
    out, shielded = adapter.shielded_logits(base_logits, bad_adapted)
    assert shielded[0, 0].item() is True
    assert torch.equal(out[0, 0], base_logits[0, 0])

    # 4. Snapshot loader rejects non-fast_* keys
    with pytest.raises(ValueError):
        adapter.load_fast_state_snapshot({"slow_B.weight": torch.zeros_like(adapter.slow_B.weight)})


def test_v2_conservative_prior_requantize_and_lean_linear_scaling() -> None:
    """Verify conservative_base_prior, requantize_checkpoint, and O(E*T) runl-verify speed."""
    gate = FixedShareEvidenceGate.conservative_base_prior(
        num_experts=3, base_weight=Fraction(95, 100), alpha=Fraction(1, 1000)
    )
    assert gate.w0 == (Fraction(95, 100), Fraction(1, 40), Fraction(1, 40))
    assert gate.log_loss_regret_upper_bound_nats() == 0.0

    # Run 30 unshielded steps (previously timed out >30s under exponential closure blowup!)
    for i in range(30):
        p0 = Fraction(300 + (i % 7) * 50, 1000)
        p1 = Fraction(500 + (i % 5) * 40, 1000)
        p2 = Fraction(200 + (i % 3) * 30, 1000)
        gate.step([p0, p1, p2], provenance=Provenance.EXTERNAL, shielded=(i % 3 == 0))

    verdict = verify_with_lean(gate.to_lean_verify_payload(), raise_on_fail=True)
    assert verdict["ok"] is True and verdict["bound_holds"] is True and verdict["simplex_ok"] is True

    # Re-quantized checkpoint stays on exact probability simplex with bounded denominators for ALL experts
    next_win = gate.requantize_checkpoint(max_denominator=10_000)
    assert sum(next_win.w0, Fraction(0)) == Fraction(1)
    assert all(w >= 0 for w in next_win.w0)
    assert all(w.denominator <= 10_000 for w in next_win.w0)
    assert next_win.w0[next_win.base_expert] >= gate.weights[gate.base_expert]
    next_win.step([Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)], provenance=Provenance.EXTERNAL)
    v2 = verify_with_lean(next_win.to_lean_verify_payload(), raise_on_fail=True)
    assert v2["ok"] is True

    # Base weight never wiped to 0 even with tiny max_denominator
    edge_gate = FixedShareEvidenceGate(
        num_experts=3, alpha=Fraction(1, 100), base_expert=0,
        w0=[Fraction(1, 100), Fraction(49, 100), Fraction(50, 100)],
    )
    edge_q = edge_gate.requantize_checkpoint(max_denominator=10)
    assert edge_q.w0[0] >= edge_gate.weights[0] and edge_q.w0[0] > 0
    assert all(w.denominator <= 10 for w in edge_q.w0)
    with pytest.raises(ValueError):
        FixedShareEvidenceGate.conservative_base_prior(num_experts=1, base_weight=Fraction(1, 2))


def test_v2_ladder_canary_gate() -> None:
    """Ladder statistical gate rejects noisy zero-mean perturbations, zero-var exploits, and accepts true gains."""
    noisy = [0.05, -0.06, 0.04, -0.05, 0.03, -0.04, 0.02, -0.03]
    assert TransactionalLearner.canary_passes_ladder(noisy, z_threshold=2.5) is False
    # Zero-variance tiny-noise exploit must fail closed when min_improvement == 0
    assert TransactionalLearner.canary_passes_ladder([-1e-16, -1e-16, -1e-16], z_threshold=1000.0) is False
    assert TransactionalLearner.canary_passes_ladder([-0.05, -0.05], z_threshold=2.5, min_improvement=0.01) is True
    # Overflow-safe on huge finite values and rejects bools
    assert TransactionalLearner.canary_passes_ladder([1e200, -1e200]) is False
    with pytest.raises(TypeError):
        TransactionalLearner.canary_passes_ladder([True, False])  # type: ignore[list-item]
    # Consistent genuine improvement -> accepted
    good = [-0.08, -0.10, -0.09, -0.11, -0.07, -0.09, -0.10, -0.08]
    assert TransactionalLearner.canary_passes_ladder(good, z_threshold=2.5) is True
    assert TransactionalLearner.canary_passes_ladder([-1.0]) is False
    assert TransactionalLearner.canary_passes_ladder([-1.0, float("nan")]) is False


def test_v2_torch_margin_gated_early_exit_recalib_and_mixture() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from runl.torch_adapter import MarginGatedLadderAdapter, verify_readout_parity

    torch.manual_seed(0)
    d, V = 32, 64
    adapter = MarginGatedLadderAdapter(
        d_model=d, r_slow=8, r_fast=4, tau_conf=2.0, vocab_size=V, use_recalib_head=True
    )
    head = nn.Linear(d, V, bias=False)
    for p in head.parameters():
        p.requires_grad_(False)

    # 1. Exact step-0 identity including recalib head + mixed-precision BF16 hidden states!
    h_last = torch.randn(16, d)
    h_mid = torch.randn(16, d)
    h_last_bf16 = h_last.to(torch.bfloat16)
    h_mid_bf16 = h_mid.to(torch.bfloat16)
    ref_bf16 = adapter.refine_hidden(h_last_bf16, h_mid_bf16)
    assert ref_bf16.dtype == torch.bfloat16 and torch.equal(ref_bf16, h_last_bf16)

    base_logits = head(h_last).detach()
    assert torch.equal(adapter.apply_recalib(base_logits), base_logits)

    # 2. Causal quantile tau calibration (kthvalue-based, MPS & >2^24 safe)
    margins = adapter.compute_base_margin(base_logits)
    tau = adapter.calibrate_tau_conf(margins, target_skip_rate=0.40)
    assert tau >= 0.0
    skip_frac = float((margins > tau).float().mean().item())
    assert 0.25 <= skip_frac <= 0.55

    # 3. Unbiased input-only margin-gated early-exit loss + ignore_index=-100 + NaN non-top-2 base safety
    targets = torch.randint(0, V, (16,))
    targets[5] = -100  # ignore_index must not produce NaN or count in n_admit
    ext = torch.ones(16, dtype=torch.bool)
    ext[:4] = False
    loss, n_admit, sh_mask, out_logits = adapter.forward_and_loss_early_exit(
        head, h_last, targets, ext, h_mid=h_mid, base_logits=base_logits
    )
    assert n_admit == int((ext & (~sh_mask) & (targets != -100)).sum().item())
    assert torch.isfinite(loss)
    if sh_mask.any():
        assert torch.equal(out_logits[sh_mask], base_logits[sh_mask].float())
    loss.backward()
    assert any(p.grad is not None for p in adapter.fast_parameters())
    assert head.weight.grad is None

    # 4. Shielded probability mixture: log-space simplex preservation even with extreme gap > 80
    corrupt_logits = torch.full_like(base_logits, -100.0)
    corrupt_logits[:, 0] = 100.0  # gap = 200 -> would underflow naive exp normalization!
    p_mix, sh_mix = adapter.shielded_probability_mixture(
        base_logits, corrupt_logits, w_base=0.95, w_adapt=0.05, min_base_prob=0.01
    )
    assert torch.isfinite(p_mix).all()
    assert torch.allclose(p_mix.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert torch.equal(p_mix[sh_mix].argmax(dim=-1), base_logits[sh_mix].argmax(dim=-1))

    # Non-top-2 NaN in base_logits must be caught by shielded_logits
    nan_base = base_logits.clone()
    nan_base[0, -1] = float("nan")
    _, sh_nan = adapter.shielded_logits(nan_base, base_logits)
    assert bool(sh_nan[0].item()) is True

    # NaN tau_conf rejected at __init__
    with pytest.raises(ValueError):
        MarginGatedLadderAdapter(d_model=d, tau_conf=float("nan"))

    # 5. KL-anchored Slow-Skill consolidation + canary early stopping freezes fast_* and lm_head cleanly
    for p in adapter.fast_parameters():
        p.grad = None
    fast_before = {k: v.clone() for k, v in adapter.fast_state_snapshot().items()}
    losses = adapter.consolidate_slow_skill(
        head,
        h_last,
        targets,
        margins,
        h_mid=h_mid,
        is_external_mask=ext,
        epochs=2,
        batch_size=8,
        kl_beta=0.5,
        canary_data=(h_last, h_mid, targets, margins),
    )
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    assert all(p.grad is None for p in adapter.fast_parameters())
    assert head.weight.grad is None
    for k, v in adapter.fast_state_snapshot().items():
        assert torch.equal(v, fast_before[k])

    # Activation deadzone guarantees 100% bit-exact p_base when w_adapt < deadzone
    p_dead, sh_dead = adapter.shielded_probability_mixture(
        base_logits, corrupt_logits, w_base=0.95, w_adapt=0.05, activation_deadzone=0.10
    )
    assert bool(sh_dead.all().item()) is True
    assert torch.equal(p_dead, torch.softmax(base_logits.float(), dim=-1))

    # 6. verify_readout_parity passes on matching LM and fails closed on NaN logits
    class _DummyBody(nn.Module):
        def forward(self, x, output_hidden_states=True):
            h = torch.ones(x.shape[0], x.shape[1], d)
            return type("Out", (), {"hidden_states": (h,)})()

    class _DummyLM(nn.Module):
        def __init__(self, emit_nan: bool = False):
            super().__init__()
            self.model = _DummyBody()
            self.lm_head = head
            self.emit_nan = emit_nan

        def forward(self, x):
            h = self.model(x).hidden_states[-1]
            out = self.lm_head(h)
            if self.emit_nan:
                out = out.clone()
                out[0, 0, 0] = float("nan")
            return type("Out", (), {"logits": out})()

    assert verify_readout_parity(_DummyLM(), torch.zeros((1, 4), dtype=torch.long)) == 0.0
    with pytest.raises(ValueError):
        verify_readout_parity(_DummyLM(emit_nan=True), torch.zeros((1, 4), dtype=torch.long))
