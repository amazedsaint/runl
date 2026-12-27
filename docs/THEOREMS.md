# Formal Verification Guide (`lean/Runl/`)

This guide explains the audited Lean 4 theorems in `runl` in plain English, along with the exact mathematical statements, why they matter, and how anti-vacuity is enforced.

All proofs are written in **Lean 4.36.0** using only core `Std` (zero Mathlib dependency). Every theorem builds with **0 errors**, **0 warnings**, **0 `sorry`**, **0 `native_decide`**, and depends exclusively on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`). Total: **51 audited library theorems** in `lean/Runl/` plus proved tail-recursive evaluator equivalences in `lean/Main.lean`.

---

## 1. Evidence Gate (`Runl.EvidenceGate`)

Why exact rationals? Instead of approximating logarithms in floating point, `runl` proves exact **multiplicative (likelihood) inequalities** over `Rat`. Taking $-\log$ recovers the standard log-loss regret bounds without any rounding error.

- **`fixedShareStep_onSimplex`**: Starting from any probability vector $w_0$ on the simplex and positive likelihoods $p_t(e) > 0$, every Herbster–Warmuth update $w_{t+1}(e) = (1-\alpha)\frac{w_t(e)p_t(e)}{m_t} + \frac{\alpha}{E}$ remains strictly on the simplex ($\sum_e w_{t+1}(e) = 1$, $w_{t+1}(e) \ge 0$).
- **`bma_exact_telescoping` & `bma_dominates_every_expert`**: At $\alpha = 0$ (plain Bayesian Model Averaging), cumulative mixture likelihood equals the exact prior-weighted average $M_T = \sum_e w_0(e) L_T(e)$, and therefore dominates every expert $e^*$ via $M_T \ge w_0(e^*) L_T(e^*)$.
- **`fixed_share_k_switch_bound`**: For **any** non-empty expert schedule $(e_0, \dots, e_{T-1})$ with $k$ switches ($e_t \neq e_{t-1}$):
  $$w_0(e_0) \cdot (1-\alpha)^{T-1-k} \cdot \left(\frac{\alpha}{E}\right)^k \cdot \prod_{t=0}^{T-1} p_t(e_t) \le M_T.$$
- **`fixed_share_base_floor`**: Specializing $k = 0$ to the frozen base model $e_{\text{base}}$ yields $w_0(e_{\text{base}})(1-\alpha)^{T-1} L_T(e_{\text{base}}) \le M_T$ (a bounded linear-in-$T$ overhead of $\approx \alpha T$ nats; note that this is a bounded cost, not zero harm, unless $\alpha = 0$ or paired with `MarginShield`).
- **`requantizeWeights_base_ge` & `requantizeWeights_onSimplex`**: Exact floor-grid checkpoint compaction onto $1/D$ ($D \ge E > 0$) preserves simplex membership and never reduces the baseline weight ($w(e_{\text{base}}) \le \tilde{w}(e_{\text{base}})$).
- **`fixed_share_window_invariant` & `multiWindow_base_floor`**: Composing $K$ audit windows separated by `requantizeWeights` keeps the base floor across arbitrarily many windows. The exponent is the total number of steps $T$, so the bound is weaker than the single-window floor above by one factor $1-\alpha$ (about $\alpha$ nats), however many windows there are:
  $$w_0(e_{\text{base}}) \cdot (1-\alpha)^{\sum_k |W_k|} \cdot L_{\text{flat}}(e_{\text{base}}) \le M_{\text{multi}}.$$
- **`safeLikelihoods_pos`, `bayesPosterior_const`, `cb_all_tripped_zero_regret`, `cb_base_floor`**: Substituting baseline likelihood $p_t(e_{\text{base}})$ for unhealthy/crashed challenger routes preserves positive likelihoods and prevents posterior poisoning; fail-closed circuit-breaker trips (`tripped = true`) tighten the base-floor exponent to $n_{\text{untripped}} - 1$ (and achieve exact zero regret when all steps trip).

---

## 2. Logit Margin Shield (`Runl.MarginShield`)

- **`argmax_stable_under_margin`**: If top-1 logit $z_{i^*}$ beats every competitor $z_j$ ($j \neq i^*$) by at least margin $\mu > 0$, and an adapter or precision perturbation $\delta$ satisfies $|\delta_k| < \mu/2$ on every coordinate $k$, then $i^*$ remains the strict unique argmax of $z + \delta$.
- **`shielded_all_zero_regret` & `shielded_fixed_share_base_floor`** *(Composite Theorem)*: Modeling the causal shield decision as a boolean flag `ShieldedStep.shielded` (computed from `LogitMarginShield` in the SDK), skipping Fixed-Share updates on shielded tokens yields:
  $$w_0(e_{\text{base}}) \cdot (1-\alpha)^{n_{\text{unshielded}} - 1} \cdot L_T(e_{\text{base}}) \le M_T^{\text{shielded}}$$
  when $n_{\text{unshielded}} \ge 1$, and exact equality $M_T^{\text{shielded}} = L_T(e_{\text{base}})$ (zero regret) when $n_{\text{unshielded}} = 0$.

---

## 3. Provenance Quarantine (`Runl.Provenance`)

- **`external_projection_noninterference`**: Stated honestly as a 2-trace hyperproperty. If two session traces have identical `External` projections (same observed external tokens and likelihoods), inserting, deleting, or mutating arbitrary `Generated` events leaves both the adapter parameters and Fixed-Share gate weights identically equal.
- **`causal_prefix_invariance`**: The state used to predict at step $t$ depends strictly on the prefix `< t`; corrupting any suffix `≥ t` cannot change any earlier prediction.
- **`unguarded_generated_breaks_invariance`**: Anti-vacuity mutation proof showing that removing the provenance filter immediately breaks noninterference when a single `Generated` event is injected.

---

## 4. Mistake-Gated Episodic Memory (`Runl.MistakeCache`)

- **`reachable_preserves_capacity`**: Across arbitrary sequences of `admit`, `purgeSegment`, and `clear`, the cache length never exceeds capacity $B$.
- **`purge_eliminates_segment_queries`**: After `purgeSegment s`, no entry from segment $s$ can be returned by any query.
- **`replayLog_no_segment`**: Because bounded capacity causes evictions, in-place purge is *cache-only retraction*. Replaying a pre-segment checkpoint over the filtered event log (`dropSegmentFromLog s log`) guarantees no entry from segment $s$ enters the replayed cache.
- **`in_window_readout_equals_model`**: When `evicted = false`, the eviction-gated mixture equals `pModel` identically.

---

## 5. Transactional Commits & Certificate Reuse (`Runl.TransactionalCommit`)

- **`evalTx_eq_of_agrees_on_reads` & `certificate_reuse_sound`**: Over a concrete branching transaction DSL (`TxProg` with `read`, `write`, `assertEq`, `done`, `fail`) that dynamically records its read set $R$ and write set $W$: if two stores agree on the sufficient guard $D = R \cup (\text{Post} \setminus W)$ (minimal for read-before-write programs), then the transaction takes identical branches, returns the identical verdict, and produces identical post-state values on every key in $\text{Post}$.
- **`applyUndoLog_applyWithUndo_eq_id`**: Proves `undo ∘ apply = id` for concrete in-place key-value mutation logs (exact rollback without needing full store copies).
- **`reachable_receipt_chain_and_canary_budget`**: Across arbitrary interleavings of `propose`, `commit`, and `rollback`, every active state equals exact replay of its valid pre-state-bound receipt chain (rejecting stale receipts), rolled-back or rejected proposals spend zero canary budget, and cumulative canary loss drift telescopes exactly to `budgetUsed ≤ budgetLimit`.

---

## 6. Continual Learning & Full-Rank Impossibility (`Runl.OrthogonalProjection`, `Runl.ContinualLearning`)

These modules formalize continual learning in the **linear / frozen-feature model** over $\mathbb{Q}^d$ (`Fin d → Rat`):

- **Exact Zero Forgetting (`projOrth_dot_basis`, `continual_zero_forgetting`, `extendBasis_covers_all`):** Any update projected into $Q^\perp$ preserves $\langle w_{\text{next}}, x \rangle = \langle w_{\text{prev}}, x \rangle$ identically for every $x \in \mathrm{span}(Q)$. Running exact Gram–Schmidt (`extendBasis`) over a task's inputs guarantees every input of that task is protected from all future tasks.
- **Exact Rational Cauchy–Schwarz (`cauchy_schwarz_sq`):** $\langle a, b \rangle^2 \le \|a\|^2 \|b\|^2$ proved without square roots.
- **Parameter-Free Continual Acquisition (`parameter_free_continual_novikoff`, $\eta = 1$):** Using zero hyperparameters, proves exact zero forgetting on $\mathrm{span}(Q)$ AND a finite mistake bound $M \cdot \gamma^2 \le \|u^*\|^2 (R^2 + 2 B_0)$.
- **General Step-Size & Interference-Cancelling Acquisition (`general_eta_continual_novikoff`, `interference_cancelling_continual_novikoff`):** For ANY $0 < \eta$ with $\eta R^2 < 2\gamma$, arbitrary prior-weight interference $w_{\text{prev}}$ cancels identically, giving $M \cdot \eta(2\gamma - \eta R^2) \le \|u^*\|^2$ (and $M \cdot \gamma^2 \le \|u^*\|^2 R^2$ at $\eta = \gamma / R^2$).
- **Multi-Epoch Zero-Mistake Convergence (`zero_mistakes_pass_correct`, `runContinualEpochs_converges`):** Cycling over a finite separable dataset for $K > \|u^*\|^2 / (\eta(2\gamma - \eta R^2))$ epochs is guaranteed to terminate with `converged = true`, classifying **every** example strictly correctly ($0 < y \langle w_{\text{prev}} + \Delta w_{\text{final}}, x \rangle$, ruling out the trivial $\Delta w \equiv 0$ no-op!) while keeping exact zero forgetting on $\mathrm{span}(Q)$.
- **Multi-Task Continual Learning Chain (`multi_task_zero_forgetting_chain`, `continual_learning_full_chain`):** Inductively chains sequential tasks $T_1, \dots, T_K$, proving Task $k$ obeys its Novikoff bound while preserving tasks $1 \dots k-1$ with 0% forgetting, and after Gram–Schmidt protection Task $k$ itself is preserved with 0% forgetting across all future tasks $T_{k+1}, \dots, T_K$.
- **Bessel Dimension Bound & Full-Rank Impossibility (`bessel_inequality`, `orthBasis_length_le_dim`, `zero_forgetting_full_rank_frozen`, `full_rank_continual_impossibility`):** Proves without Mathlib that any orthogonal basis in $\mathbb{Q}^d$ has length $|Q| \le d$, and at $|Q| = d$ every zero-forgetting weight is completely frozen ($w' = w_{\text{prev}}$), making new conflicting tasks provably unlearnable without expanding capacity.

---

## 7. Dynamic Skill Spawning (`Runl.DynamicSkillPool`)

When fixed-dimension capacity saturates ($|Q| = d$), callers can transition to `DynamicSkillPool`, which spawns new experts into a growing simplex with initial mass $\beta$ while scaling existing skills by $(1-\beta)$.

- **`spawnSkill_preserves_simplex`**: Spawning preserves simplex validity across all existing and new skills.
- **`dynamic_pool_retention_invariant` & `dynamic_pool_retention_bound`**: Across arbitrary interleavings of $s$ spawns and $t$ Fixed-Share observations, every skill $j$ present at the start of `tr` satisfies:
  $$w_0[j] \cdot (1-\beta)^s \cdot (1-\alpha)^t \cdot L_{\text{tr}}(j) \le M_{\text{tr}}.$$
- **`spawned_skill_post_birth_retention`**: Every newly spawned skill at index `jNew = ws.length` starts with exact weight $\beta$ and immediately satisfies $\beta \cdot (1-\beta)^{s_{\text{post}}} (1-\alpha)^{t_{\text{post}}} L_{\text{post}}(j_{\text{new}}) \le M_{\text{.spawn :: post}}$.

---

## 8. Anti-Vacuity, Verifier Equivalence & Axiom Audit (`Runl.AntiVacuity`, `Runl.Audit`, `Main.lean`)

Core theorems are paired with concrete satisfiability witnesses (including Fixed-Share switching, logit margin stability, branching certificate reuse, and 2-task continual learning on $\mathbb{Q}^2$) plus 4 negative mutation theorems proving that removing a guard breaks the corresponding property:

- `unguarded_generated_breaks_invariance`
- `margin_violation_flips_argmax`
- `missing_post_minus_w_breaks_transfer`
- `bounded_purge_not_counterfactual_unlearning`

In `lean/Main.lean`, the executable verifier `runl-verify` replaces unmemoized function-closure iteration with strict tail-recursive `Array Rat` state (`fixedShareStepArr`, `shieldedCumLikelihoodArr`) and proves extensional equivalence to the kernel specification (`fixedShareStepArr_eq`, `shieldedCumLikelihoodArr_eq`), keeping verification `O(E · T)` in time and `O(1)` in stack depth while checking post-birth dynamic-pool retention and step-by-step continual orthogonality.

The four verifier commands do not all rest on the same evidence:

| Command | How it relates to the Lean library |
|---|---|
| `verify_fixed_share` | Runs the array evaluators that are proved equal to the specification. |
| `verify_dynamic_pool` | Calls the library function `runDynamicPool` directly. |
| `verify_receipt_chain` | Rechecks the ledger with separate code. No theorem connects it to the library definitions. |
| `verify_continual_learning` | Recomputes the learner with separate array code. No theorem connects it to the library definitions. |

To reproduce the complete build and axiom audit:

```bash
cd lean
lake build
lake env lean Runl/Audit.lean
```
