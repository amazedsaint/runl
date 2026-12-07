"""End-to-end Python SDK + Lean 4 `runtime-learn-verify` conformance tests."""
from __future__ import annotations

import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from runtime_learn_sdk import (
    CacheEntry,
    DynamicSkillPool,
    FastWeaveMarginShield,
    FixedShareEvidenceGate,
    MistakeGatedEditMemory,
    OrthogonalContinualLearner,
    Provenance,
    TrackedStore,
    TransactionalRuntimeLearner,
    pair_to_frac,
    verify_with_lean,
)
from runtime_learn_sdk.torch_adapter import SurpriseGatedLadderAdapter


def test_fixed_share_and_margin_shield_lean_conformance() -> None:
    """Randomized multi-step traces match compiled Lean 4 verifier bit-for-bit on exact rationals."""
    rng = random.Random(42)
    for trial in range(10):
        E = 3
        alpha = Fraction(1, 50)
        gate = FixedShareEvidenceGate(num_experts=E, alpha=alpha, base_expert=0)
        for _ in range(15):
            prov = Provenance.GENERATED if rng.random() < 0.35 else Provenance.EXTERNAL
            shielded = rng.random() < 0.4
            ps = [Fraction(rng.randint(1, 20), 25) for _ in range(E)]
            gate.step(ps, provenance=prov, shielded=shielded)

        verdict = verify_with_lean(gate.to_lean_verify_payload())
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
    v1 = verify_with_lean(g1.to_lean_verify_payload())
    v2 = verify_with_lean(g2.to_lean_verify_payload())
    assert v1["ok"] and v2["ok"]
    assert v1["final_weights"] == v2["final_weights"]
    assert v1["cum_mix"] == v2["cum_mix"]


def test_fastweave_margin_stability_and_violation() -> None:
    shield = FastWeaveMarginShield(tau_conf=Fraction(3, 2))
    logits = [Fraction(6), Fraction(4), Fraction(2)]  # margin = 2 > 3/2
    dec = shield.inspect_logits(logits)
    assert dec.top1_index == 0
    assert dec.margin == Fraction(2)
    assert dec.shielded is True

    # Perturbation |delta| < margin / 2 = 1 preserves argmax
    safe_delta = [Fraction(-1, 2), Fraction(1, 2), Fraction(1, 2)]
    assert shield.perturbation_preserves_argmax(logits, safe_delta) is True

    # Violation |delta| > margin / 2 flips argmax
    unsafe_delta = [Fraction(-3, 2), Fraction(3, 2), Fraction(0)]
    assert shield.perturbation_preserves_argmax(logits, unsafe_delta) is False
    perturbed = [z + d for z, d in zip(logits, unsafe_delta)]
    assert perturbed[1] > perturbed[0]


def test_mistake_cache_capacity_purge_and_counterfactual_replay() -> None:
    mem = MistakeGatedEditMemory(capacity=2)
    e0 = CacheEntry(seg_id=0, key="k0", val="v0")
    e1 = CacheEntry(seg_id=1, key="k1", val="v1")
    e2 = CacheEntry(seg_id=2, key="k2", val="v2")

    assert mem.admit(False, e0) is False
    assert len(mem.entries) == 0

    mem.admit(True, e0)
    mem.admit(True, e1)
    mem.admit(True, e2)  # evicts e0
    assert len(mem.entries) == 2

    # Cache-only purge eliminates seg 1 but cannot resurrect e0
    removed = mem.purge_segment(1)
    assert removed == 1
    assert all(e.seg_id != 1 for e in mem.query(lambda _: True))
    assert mem.entries == (e2,)

    # Counterfactual replay restores e0 cleanly (matches Lean AntiVacuity theorem!)
    log = [(True, e0), (True, e1), (True, e2)]
    cf = MistakeGatedEditMemory.replay_without_segment(2, [], log, drop_seg_id=1)
    assert cf.entries == (e2, e0)
    assert cf.entries != mem.entries

    # In-window zero perturbation
    assert MistakeGatedEditMemory.eviction_gated_prob(False, Fraction(1, 2), Fraction(3, 4), Fraction(1, 10)) == Fraction(3, 4)


def test_tracked_store_undo_and_certificate_reuse_guard() -> None:
    s1 = TrackedStore({"a": 10, "b": 1, "unrelated": 111})
    before_snap = s1.snapshot()

    def prog(tx):
        v = tx.read("a")
        if v == 10:
            tx.write("b", 99)
        else:
            tx.write("b", 0)
        return "ok"

    out1, trace1 = s1.run_tracked(prog)
    assert out1 == "ok"
    assert trace1.reads == frozenset({"a"})
    assert trace1.written_keys == frozenset({"b"})
    # Minimal guard D = R U (Post \ W) for Post = {"b", "c"} is {"a", "c"}
    guard = trace1.reuse_guard_keys(["b", "c"])
    assert guard == frozenset({"a", "c"})

    # Exact in-place undo restores original state identically
    s1.apply_undo(trace1)
    assert s1.snapshot() == before_snap

    # Transfer to s2 agreeing on D = {"a", "c"} even though "b" and "unrelated" differ
    s2 = TrackedStore({"a": 10, "b": 999, "unrelated": 777})
    assert s1.agrees_on(guard, s2.snapshot())
    out2, _ = s2.run_tracked(prog)
    assert out2 == out1
    assert s2.get("b") == 99


def test_transactional_commit_receipt_chain_and_poison_rejection() -> None:
    learner = TransactionalRuntimeLearner(
        initial_state="v0",
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(1, 10),
    )

    # Proposal 1: valid commit within canary budget (+3/100 <= 1/10)
    learner.propose("v1", Fraction(53, 100))
    r1 = learner.commit(verifier_ok=True, canary_ok=True)
    assert r1 is not None and learner.active_state == "v1"

    # Proposal 2: rolled back -> spends ZERO budget
    learner.propose("v_bad_rollback", Fraction(99, 100))
    learner.rollback()
    assert learner.active_state == "v1"
    assert learner.budget_used == Fraction(3, 100)

    # Proposal 3: poison block fails verifier -> rejected, zero budget spent
    learner.propose("v_poison", Fraction(54, 100))
    r_poison = learner.commit(verifier_ok=False, canary_ok=True)
    assert r_poison is None and learner.active_state == "v1"

    # Proposal 4: exceeds remaining canary budget (+8/100 -> 11/100 > 10/100) -> rejected
    learner.propose("v_overbudget", Fraction(61, 100))
    r_over = learner.commit(verifier_ok=True, canary_ok=True)
    assert r_over is None and learner.active_state == "v1"

    # Proposal 5: valid commit improving canary (-1/100 -> 2/100 <= 10/100)
    learner.propose("v2", Fraction(52, 100))
    r2 = learner.commit(verifier_ok=True, canary_ok=True)
    assert r2 is not None and learner.active_state == "v2"

    # Independently certify the entire receipt chain with the compiled Lean 4 binary
    verdict = verify_with_lean(learner.to_lean_verify_payload())
    assert verdict["ok"] is True
    assert verdict["telescoping_ok"] is True
    assert verdict["final_state"] == "v2"
    assert pair_to_frac(verdict["budget_used"]) == Fraction(2, 100)

    # Tampering with pre_state in a stale receipt MUST be rejected by Lean CLI
    tampered = learner.to_lean_verify_payload()
    tampered["receipts"][1]["pre_state"] = "v0"  # stale!
    bad_verdict = verify_with_lean(tampered)
    assert bad_verdict["ok"] is False
    assert "stale pre_state" in bad_verdict["reason"]


def test_torch_surprise_gated_ladder_adapter_step0_noop_and_quarantine() -> None:
    torch.manual_seed(0)
    d, V = 32, 64
    adapter = SurpriseGatedLadderAdapter(d_model=d, r_slow=8, r_fast=4, tau_surp=3.0, tau_conf=2.0)
    head = nn.Linear(d, V, bias=False)
    h_last = torch.randn(16, d)
    h_mid = torch.randn(16, d)

    # 1. Exact step-0 no-op
    h_ref = adapter.refine_hidden(h_last, h_mid)
    assert torch.allclose(h_ref, h_last, atol=1e-7)

    # 2. Provenance quarantine: all-generated batch produces zero gradient & 0 admitted tokens
    base_logits = head(h_last).detach()
    adapted_logits = head(adapter.refine_hidden(h_last, h_mid))
    targets = torch.randint(0, V, (16,))
    gen_mask = torch.zeros(16, dtype=torch.bool)
    loss, n_admit = adapter.surprise_gated_loss(base_logits, adapted_logits, targets, gen_mask)
    assert n_admit == 0
    assert float(loss.item()) == 0.0

    # 3. High-margin tokens are strictly shielded to base_logits
    sharp_base = torch.zeros(4, V)
    sharp_base[:, 0] = 10.0  # margin = 10 > tau_conf = 2.0
    fake_adapted = torch.randn(4, V)
    out, shielded = adapter.shielded_logits(sharp_base, fake_adapted)
    assert shielded.all().item() is True
    assert torch.equal(out, sharp_base)


def test_multi_task_continual_zero_forgetting_acquisition_and_capacity_wall() -> None:
    """End-to-end test of continual_learning_full_chain + full_rank_continual_impossibility."""
    learner = OrthogonalContinualLearner(dim=3)

    # Task 1 along e0 = (1, 0, 0)
    t1 = [([1, 0, 0], +1)]
    r1 = learner.learn_task(t1, eta=1)
    assert r1.mistakes >= 1  # actually learned (non-trivial!)
    score_t1_after_t1 = learner.predict_score([1, 0, 0])
    assert score_t1_after_t1 > 0
    assert r1.basis_rank_after == 1

    # Task 2 along (1, 1, 0) with label -1 (prior w_prev actively disagrees!)
    t2 = [([1, 1, 0], -1)]
    assert learner.predict_score([1, 1, 0]) > 0  # prior predicts wrong sign!
    r2 = learner.learn_task(t2, eta=1)
    assert r2.mistakes >= 1
    score_t2_after_t2 = learner.predict_score([1, 1, 0])
    assert score_t2_after_t2 < 0  # Task 2 acquired!
    assert learner.predict_score([1, 0, 0]) == score_t1_after_t1  # 0% forgetting on Task 1!
    assert r2.basis_rank_after == 2

    # Task 3 along (1, 1, 1) with label +1 (fills rank 3 = dim!)
    t3 = [([1, 1, 1], +1)]
    r3 = learner.learn_task(t3, eta=1)
    assert learner.predict_score([1, 1, 1]) > 0  # Task 3 acquired!
    assert learner.predict_score([1, 0, 0]) == score_t1_after_t1  # 0% forgetting on Task 1!
    assert learner.predict_score([1, 1, 0]) == score_t2_after_t2  # 0% forgetting on Task 2!
    assert r3.capacity_exhausted is True

    # Task 4 conflicts with Task 1 at full rank: zero-forgetting update MUST freeze w
    w_before_t4 = learner.w
    r4 = learner.learn_task([([1, 0, 0], -1)], eta=1, max_epochs=5)
    assert learner.w == w_before_t4  # Frozen identically (zero_forgetting_full_rank_frozen)
    assert learner.predict_score([1, 0, 0]) == score_t1_after_t1


def test_dynamic_skill_pool_retention_bound() -> None:
    """Tests `DynamicSkillPool.dynamic_pool_retention_bound` across interleaved spawns & observations."""
    pool = DynamicSkillPool(alpha=Fraction(1, 20), beta=Fraction(1, 10))
    w0_base = pool.weights[0]
    cum_base = Fraction(1)

    pool.observe([Fraction(4, 5)])
    cum_base *= Fraction(4, 5)
    idx1 = pool.spawn_skill()
    assert idx1 == 1
    assert sum(pool.weights, Fraction(0)) == Fraction(1)

    pool.observe([Fraction(1, 5), Fraction(9, 10)])
    cum_base *= Fraction(1, 5)
    idx2 = pool.spawn_skill()
    assert idx2 == 2
    assert sum(pool.weights, Fraction(0)) == Fraction(1)

    pool.observe([Fraction(1, 2), Fraction(1, 4), Fraction(4, 5)])
    cum_base *= Fraction(1, 2)

    # Exact proved retention bound for base expert (j=0)
    bound = (
        w0_base
        * ((Fraction(1) - pool.beta) ** pool.n_spawns)
        * ((Fraction(1) - pool.alpha) ** pool.n_observes)
        * cum_base
    )
    assert pool.cum_mix >= bound
    assert sum(pool.weights, Fraction(0)) == Fraction(1)
