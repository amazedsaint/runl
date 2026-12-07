# Formal Verification Guide (`lean/Runl/`)

This guide explains every Lean 4 theorem in `runl` in plain English, along with its exact mathematical statement, why it matters, and how anti-vacuity is enforced.

All proofs are written in **Lean 4.36.0** using only core `Std` (zero Mathlib dependency). Every theorem builds with **0 errors**, **0 warnings**, **0 `sorry`**, **0 `native_decide`**, and depends exclusively on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

---

## 1. Evidence Gate (`Runl.EvidenceGate`)

Why exact rationals? Instead of approximating logarithms in floating point, `runl` proves exact **multiplicative (likelihood) inequalities** over `Rat`. Taking $-\log$ recovers the standard log-loss regret bounds without any rounding error.

- **`fixedShareStep_onSimplex`**: Starting from any probability vector $w_0$ on the simplex and positive likelihoods $p_t(e) > 0$, every Herbster–Warmuth update $w_{t+1}(e) = (1-\alpha)\frac{w_t(e)p_t(e)}{m_t} + \frac{\alpha}{E}$ remains strictly on the simplex ($\sum_e w_{t+1}(e) = 1$, $w_{t+1}(e) \ge 0$).
- **`bma_exact_telescoping` & `bma_dominates_every_expert`**: At $\alpha = 0$ (plain Bayesian Model Averaging), cumulative mixture likelihood equals the exact prior-weighted average $M_T = \sum_e w_0(e) L_T(e)$, and therefore dominates every expert $e^*$ via $M_T \ge w_0(e^*) L_T(e^*)$.
- **`fixed_share_k_switch_bound`**: For **any** non-empty expert schedule $(e_0, \dots, e_{T-1})$ with $k$ switches ($e_t \neq e_{t-1}$):
  $$w_0(e_0) \cdot (1-\alpha)^{T-1-k} \cdot \left(\frac{\alpha}{E}\right)^k \cdot \prod_{t=0}^{T-1} p_t(e_t) \le M_T.$$
- **`fixed_share_base_floor`**: Specializing $k = 0$ to the frozen base model $e_{\text{base}}$ yields $w_0(e_{\text{base}})(1-\alpha)^{T-1} L_T(e_{\text{base}}) \le M_T$ (a bounded linear-in-$T$ overhead of $\approx \alpha T$ nats; note that this is a bounded cost, not zero harm, unless $\alpha = 0$ or paired with `MarginShield`).

---

## 2. Logit Margin Shield (`Runl.MarginShield`)

- **`argmax_stable_under_margin`**: If top-1 logit $z_{i^*}$ beats every competitor $z_j$ ($j \neq i^*$) by at least margin $\mu > 0$, and an adapter or precision perturbation $\delta$ satisfies $|\delta_k| < \mu/2$ on every coordinate $k$, then $i^*$ remains the strict unique argmax of $z + \delta$.
- **`shielded_all_zero_regret` & `shielded_fixed_share_base_floor`** *(Composite Theorem)*: When a causal margin shield routes high-margin tokens ($\mu_t > \tau_{\text{conf}}$) directly to the frozen model and pauses Fixed-Share updates on those tokens, the cumulative shielded likelihood satisfies:
  $$w_0(e_{\text{base}}) \cdot (1-\alpha)^{n_{\text{unshielded}} - 1} \cdot L_T(e_{\text{base}}) \le M_T^{\text{shielded}}$$
  (and exact equality $M_T^{\text{shielded}} = L_T(e_{\text{base}})$ with zero regret when $n_{\text{unshielded}} = 0$). Every shielded token removes one factor of $(1-\alpha)$ from the regret exponent.

---

## 3. Provenance Quarantine (`Runl.Provenance`)

- **`external_projection_noninterference`**: Stated honestly as a 2-trace hyperproperty. If two session traces have identical `External` projections (same observed external tokens and likelihoods), inserting, deleting, or mutating arbitrary `Generated` events leaves both the adapter parameters and Fixed-Share gate weights identically equal.
- **`causal_prefix_invariance`**: The state used to predict at step $t$ depends strictly on the prefix `< t`; corrupting any suffix `≥ t` cannot change any earlier prediction.
- **`unguarded_generated_breaks_invariance`**: Anti-vacuity mutation proof showing that removing the provenance filter immediately breaks noninterference when a single `Generated` event is injected.

---

## 4. Mistake-Gated Episodic Memory (`Runl.MistakeCache`)

- **`reachable_preserves_capacity`**: Across arbitrary sequences of `admit`, `purgeSegment`, and `clear`, the cache length never exceeds capacity $B$.
- **`purge_eliminates_segment_queries`**: After `purgeSegment s`, no entry from segment $s$ can be returned by any query.
- **`replayLog_no_segment`**: Because bounded capacity causes evictions, in-place purge is *cache-only retraction*. Exact counterfactual unlearning (matching a run where segment $s$ never existed) is proved via checkpoint replay over the filtered event log.
- **`in_window_readout_equals_model`**: When `evicted = false`, the eviction-gated mixture equals `pModel` identically.

---

## 5. Transactional Commits & Certificate Reuse (`Runl.TransactionalCommit`)

- **`evalTx_eq_of_agrees_on_reads` & `certificate_reuse_sound`**: Over a concrete branching transaction DSL (`TxProg` with `read`, `write`, `assertEq`, `done`, `fail`) that dynamically records its read set $R$ and write set $W$: if two stores agree on the minimal sufficient guard $D = R \cup (\text{Post} \setminus W)$, then the transaction takes identical branches, returns the identical verdict, and produces identical post-state values on every key in $\text{Post}$.
- **`applyUndoLog_applyWithUndo_eq_id`**: Proves `undo ∘ apply = id` for concrete in-place key-value mutation logs (exact rollback without needing full store copies).
- **`reachable_receipt_chain_and_canary_budget`**: Across arbitrary interleavings of `propose`, `commit`, and `rollback`, every active state equals exact replay of its valid pre-state-bound receipt chain (rejecting stale receipts), rolled-back or rejected proposals spend zero canary budget, and cumulative canary loss drift telescopes exactly to `budgetUsed ≤ budgetLimit`.

---

## 6. Continual Learning & Full-Rank Impossibility (`Runl.OrthogonalProjection`, `Runl.ContinualLearning`)

These modules formalize continual learning in the **linear / frozen-feature model** over $\mathbb{Q}^d$ (`Fin d → Rat`):

- **Exact Zero Forgetting (`projOrth_dot_basis`, `continual_zero_forgetting`, `extendBasis_covers_all`):** Any update projected into $Q^\perp$ preserves $\langle w_{\text{next}}, x \rangle = \langle w_{\text{prev}}, x \rangle$ identically for every $x \in \mathrm{span}(Q)$. Running exact Gram–Schmidt (`extendBasis`) over a task's inputs guarantees every input of that task is protected from all future tasks.
- **Exact Rational Cauchy–Schwarz (`cauchy_schwarz_sq`):** $\langle a, b \rangle^2 \le \|a\|^2 \|b\|^2$ proved without square roots.
- **Parameter-Free Continual Acquisition (`parameter_free_continual_novikoff`, $\eta = 1$):** Using zero hyperparameters, simultaneously proves exact zero forgetting on $\mathrm{span}(Q)$ AND a finite mistake bound $M \cdot \gamma^2 \le \|u^*\|^2 (R^2 + 2 B_0)$, ruling out the trivial $\Delta w \equiv 0$ no-op.
- **Interference-Cancelling Acquisition (`interference_cancelling_continual_novikoff`, $\eta = \gamma / R^2$):** Arbitrary prior-weight interference $w_{\text{prev}}$ cancels identically at every mistake, tightening the bound to $M \cdot \gamma^2 \le \|u^*\|^2 R^2$ with zero $B_0$ term.
- **Multi-Task Continual Learning Chain (`multi_task_zero_forgetting_chain`, `continual_learning_full_chain`):** Inductively chains sequential tasks $T_1, \dots, T_K$, proving Task $k$ is acquired in bounded mistakes while preserving tasks $1 \dots k-1$ with 0% forgetting, and Task $k$ itself is preserved with 0% forgetting across all future tasks $T_{k+1}, \dots, T_K$.
- **Bessel Dimension Bound & Full-Rank Impossibility (`bessel_inequality`, `orthBasis_length_le_dim`, `zero_forgetting_full_rank_frozen`, `full_rank_continual_impossibility`):** Proves without Mathlib that any orthogonal basis in $\mathbb{Q}^d$ has length $|Q| \le d$, and at $|Q| = d$ every zero-forgetting weight is completely frozen ($w' = w_{\text{prev}}$), making new conflicting tasks provably unlearnable without expanding capacity.

---

## 7. Dynamic Skill Spawning (`Runl.DynamicSkillPool`)

When fixed-dimension capacity saturates ($|Q| = d$), `DynamicSkillPool` spawns a new expert into a growing simplex with initial mass $\beta$, scaling existing skills by $(1-\beta)$.

- **`spawnSkill_preserves_simplex`**: Spawning preserves simplex validity across all existing and new skills.
- **`dynamic_pool_retention_invariant` & `dynamic_pool_retention_bound`**: Across arbitrary interleavings of $s$ spawns and $t$ Fixed-Share observations, every existing skill $j$ (frozen base or any previously spawned skill) satisfies:
  $$w_0[j] \cdot (1-\beta)^s \cdot (1-\alpha)^t \cdot L_{\text{tr}}(j) \le M_{\text{tr}}.$$

---

## 8. Anti-Vacuity & Axiom Audit (`Runl.AntiVacuity`, `Runl.Audit`)

Every headline theorem is paired with concrete satisfiability witnesses (including a 2-task continual learning witness on $\mathbb{Q}^2$) and negative mutation theorems proving that removing a guard breaks the corresponding property:

- `unguarded_generated_breaks_invariance`
- `margin_violation_flips_argmax`
- `missing_post_minus_w_breaks_transfer`
- `bounded_purge_not_counterfactual_unlearning`

To reproduce the complete build and axiom audit:

```bash
cd lean
lake build
lake env lean Runl/Audit.lean
```
