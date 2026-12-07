# `runtime-learn-sdk`

A **Lean 4.36.0 formally verified** kernel and Python/PyTorch SDK for **provenance- and margin-gated runtime and continual learning on frozen language models**.

This repository is completely self-contained: it provides a zero-`sorry`, zero-Mathlib (`Std`-only) formal specification in Lean 4, compiles that specification into a native executable verifier (`runtime-learn-verify`), and mirrors the verified kernel 1-to-1 in a Python + optional PyTorch SDK.

---

## Architecture

```text
External Evidence (User / Tool / Retrieved Doc / Verified Edit)
   │   (Generated tokens quarantined at update boundary)
   ▼
┌──────────────────────────────────────────────────────────────┐
│ 1. Logit Margin Shield (MarginShield.lean)                   │
│    • High margin (μ > τ_conf) ──▶ Frozen Model (0 giveback)  │
│    • Low margin / Surprised   ──▶ Adapted Mixture            │
├──────────────────────────────────────────────────────────────┤
│ 2. Fixed-Share Evidence Gate (EvidenceGate.lean)             │
│    • Exact Herbster–Warmuth mixture over {base, slow, fast}  │
│    • Tightened floor exponent: (1 - α)^(n_unshielded - 1)    │
├──────────────────────────────────────────────────────────────┤
│ 3. Mistake-Gated Edit Memory (MistakeCache.lean)             │
│    • Bounded capacity B, segment-tagged purge & replay       │
├──────────────────────────────────────────────────────────────┤
│ 4. Transactional Commit Engine (TransactionalCommit.lean)    │
│    • propose → verify (D = R ∪ (Post \ W)) → receipt → commit│
│    • In-place undo log (undo ∘ apply = id) & canary budget   │
└──────────────────────────────────────────────────────────────┘
   │
   ▼  Exact rational JSON bridge (`[num, den]`)
Compiled Lean 4 Verifier (`lean/.lake/build/bin/runtime-learn-verify`)
```

---

## Formally Verified Theorems (`lean/RuntimeLearn/`)

All proofs compile under **Lean 4.36.0** with **zero `sorry`**, **zero warnings**, **zero `native_decide`**, and depend **only** on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`), audited in `lean/RuntimeLearn/Audit.lean`:

| Module | Theorem | What Is Proved |
|---|---|---|
| `EvidenceGate.lean` | `fixedShareStep_onSimplex` | Fixed-Share preserves the exact rational probability simplex at every step. |
| `EvidenceGate.lean` | `bma_exact_telescoping`, `bma_dominates_every_expert` | Exact multiplicative BMA ($\alpha=0$) identity $M_T = \sum_e w_0(e) L_T(e) \ge w_0(e^*) L_T(e^*)$. |
| `EvidenceGate.lean` | `fixed_share_k_switch_bound` | Full multiplicative Herbster–Warmuth $k$-switching bound: $w_0(e_0)(1-\alpha)^{T-1-k}(\alpha/E)^k \prod_t p_t(e_t) \le M_T$ for any non-empty schedule. |
| `EvidenceGate.lean` | `fixed_share_base_floor` | Bounded-cost floor relative to frozen base expert: $w_0(e_{\text{base}})(1-\alpha)^{T-1} L_T(e_{\text{base}}) \le M_T$. |
| `MarginShield.lean` | `argmax_stable_under_margin` | Logit margin stability: $\mu \le z_{i^*} - z_j$ and $\forall k, |\delta_k| < \mu/2 \implies \arg\max(z+\delta) = i^*$. |
| `MarginShield.lean` | `shielded_all_zero_regret`, `shielded_fixed_share_base_floor` | **Composite predictable-subsequence theorem:** skipping Fixed-Share on shielded tokens drops the regret exponent strictly from $T-1$ to $n_{\text{unshielded}} - 1$ (and exact 0 regret when $n_{\text{unshielded}}=0$). |
| `Provenance.lean` | `external_projection_noninterference`, `causal_prefix_invariance` | 2-trace hyperproperty: identical `External` projections yield identical adapter & gate states regardless of interleaved `Generated` tokens; predictions depend strictly on prefix $< t$. |
| `MistakeCache.lean` | `reachable_preserves_capacity`, `purge_eliminates_segment_queries`, `replayLog_no_segment`, `in_window_readout_equals_model` | Reachable capacity invariant $\le B$, cache-only segment purge, exact counterfactual replay unlearning, and in-window zero perturbation. |
| `TransactionalCommit.lean` | `evalTx_eq_of_agrees_on_reads`, `certificate_reuse_sound` | Dynamic-footprint soundness over a concrete branching transaction DSL (`TxProg`), proving certificate transfer over $D = R \cup (\text{Post} \setminus W)$. |
| `TransactionalCommit.lean` | `applyUndoLog_applyWithUndo_eq_id` | Exact in-place rollback (`undo ∘ apply = id`) for key-value mutation logs. |
| `TransactionalCommit.lean` | `reachable_receipt_chain_and_canary_budget` | Across arbitrary `propose`/`commit`/`rollback` interleavings, active state equals exact replay of its pre-state-bound valid receipt chain, rollbacks spend 0 budget, and cumulative canary drift telescopes to $\le B$. |
| `OrthogonalProjection.lean` | `projOrth_dot_basis`, `continual_zero_forgetting`, `extendBasis_covers_all`, `pythagoras_projOrth`, `bessel_inequality`, `orthBasis_length_le_dim`, `zero_forgetting_full_rank_frozen` | Exact rational Gram–Schmidt projection onto $Q^\perp$, exact zero forgetting on $\text{InSpan}(Q)$, Pythagorean non-expansiveness $\|P_{Q^\perp}(v)\|^2 \le \|v\|^2$, Bessel dimension bound $|Q| \le d$ (zero Mathlib!), and full-rank weight freeze ($|Q|=d \implies w' = w_{\text{prev}}$). |
| `ContinualLearning.lean` | `cauchy_schwarz_sq`, `parameter_free_continual_novikoff`, `interference_cancelling_continual_novikoff`, `multi_task_zero_forgetting_chain`, `continual_learning_full_chain`, `full_rank_continual_impossibility` | **Continual Learning in the Linear / Frozen-Feature Model:** simultaneous exact zero forgetting across multi-task sequences $T_1,\dots,T_K$ AND guaranteed finite-mistake positive acquisition ($M \gamma^2 \le \|u^*\|^2 R^2$, ruling out the trivial no-op!), plus the Bessel-proved fixed-dimension impossibility barrier at $|Q| = d$. |
| `DynamicSkillPool.lean` | `spawnSkill_preserves_simplex`, `dynamic_pool_retention_invariant`, `dynamic_pool_retention_bound` | Dynamically growing Fixed-Share expert pool overcoming the fixed-$d$ wall: across $s$ skill spawns ($\beta$) and $t$ observations ($\alpha$), every existing skill $j$ satisfies $w_0[j](1-\beta)^s(1-\alpha)^t L_{tr}(j) \le M_{tr}$. |
| `AntiVacuity.lean` | Witnesses + negative mutation theorems | Concrete satisfiability witnesses (including a 2-task continual learning witness on $\mathbb{Q}^2$) + formal proofs that removing guards breaks invariants. |

---

## Honest Scope Boundary (What Lean Proves vs. What It Cannot Prove)

**What Lean proves:** Mathematical invariants of the exact-rational runtime-learning kernel given oracle inputs (provenance tags, per-expert likelihoods, logits/margins, and canary/verifier verdicts).

**What Lean does NOT prove (and cannot prove statically):**
1. **Tag trust boundary:** Provenance tagging is external to the kernel. If a user pastes model output back as input or a tool echoes model text, that launders `Generated` into `External`. Poisoning *via* `External` tokens is outside provenance noninterference (mitigated instead by verifier/canary commit gates).
2. **Indirect conditioning in live generation:** Generated tokens stay in the prompt context and can indirectly influence the frozen LLM's likelihoods on subsequent `External` tokens. Full end-to-end invariance requires scoring external tokens under external-only context.
3. **GPU floating-point numerics:** The Lean kernel operates over exact rationals (`Rat`), while PyTorch/GPU inference runs in IEEE FP32 / BF16. Note also that exact rational Fixed-Share denominators grow across long streams; production long-stream runs should either periodically re-quantize into dyadic intervals or run FP64 with exact Lean audit on checkpoint windows.
4. **Finite-sample canary overfitting & task quality:** Log-loss regret bounds compare against the best schedule in a fixed expert set; they do not guarantee absolute task accuracy, safety, or immunity to adaptive canary overfitting (the reusable-holdout problem).
5. **Cache purge $\neq$ counterfactual unlearning:** As proved explicitly by `bounded_purge_not_counterfactual_unlearning`, purging a segment from a bounded cache cannot resurrect entries previously evicted by that segment. True counterfactual removal requires `replay_without_segment` from a pre-segment checkpoint.

---

## Quickstart & Verification

```bash
# 1. Build the Lean 4 proof library and native verifier binary
cd lean
lake build

# 2. Run the #print axioms audit (must report only propext, Classical.choice, Quot.sound)
lake env lean RuntimeLearn/Audit.lean

# 3. Run the Python SDK + cross-language Lean verifier conformance tests
cd ..
python3 -m pytest -v
```

### Python SDK Example

```python
from fractions import Fraction
from runtime_learn_sdk import (
    FixedShareEvidenceGate,
    LogitMarginShield,
    OrthogonalContinualLearner,
    Provenance,
    verify_with_lean,
)

# 1. Provenance-quarantined, margin-shielded Fixed-Share gate
shield = LogitMarginShield(tau_conf=Fraction(2))
gate = FixedShareEvidenceGate(num_experts=3, alpha=Fraction(1, 100), base_expert=0)
dec = shield.inspect_logits([Fraction(6), Fraction(4), Fraction(2)])
gate.step([Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
          provenance=Provenance.EXTERNAL, shielded=dec.shielded)
verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"]

# 2. Exact zero-forgetting orthogonal continual learner
learner = OrthogonalContinualLearner(dim=3)
learner.learn_task([([1, 0, 0], +1)], eta=1)
learner.learn_task([([1, 1, 0], -1)], eta=1)
```
