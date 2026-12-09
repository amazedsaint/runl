import Runl.RatExtras
import Runl.EvidenceGate
import Runl.MarginShield
import Runl.Provenance
import Runl.MistakeCache
import Runl.TransactionalCommit
import Runl.OrthogonalProjection
import Runl.ContinualLearning
import Runl.DynamicSkillPool
import Runl.AntiVacuity

/-!
Axiom Audit: prints the exact axioms depended upon by every main theorem.
All theorems must depend ONLY on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`)
with ZERO `sorryAx`, ZERO `Lean.ofReduceBool` (`native_decide`), and ZERO custom axioms.
-/

#print axioms Runl.EvidenceGate.fixedShareStep_onSimplex
#print axioms Runl.EvidenceGate.bma_exact_telescoping
#print axioms Runl.EvidenceGate.bma_dominates_every_expert
#print axioms Runl.EvidenceGate.fixed_share_k_switch_bound
#print axioms Runl.EvidenceGate.fixed_share_base_floor
#print axioms Runl.EvidenceGate.requantizeWeights_base_ge
#print axioms Runl.EvidenceGate.requantizeWeights_onSimplex
#print axioms Runl.EvidenceGate.fixed_share_window_invariant
#print axioms Runl.EvidenceGate.multiWindow_base_floor
#print axioms Runl.EvidenceGate.safeLikelihoods_pos
#print axioms Runl.EvidenceGate.bayesPosterior_const
#print axioms Runl.EvidenceGate.cb_all_tripped_zero_regret
#print axioms Runl.EvidenceGate.cb_base_floor

#print axioms Runl.MarginShield.argmax_stable_under_margin
#print axioms Runl.MarginShield.shielded_all_zero_regret
#print axioms Runl.MarginShield.shielded_fixed_share_base_floor

#print axioms Runl.Provenance.external_projection_noninterference
#print axioms Runl.Provenance.causal_prefix_invariance
#print axioms Runl.Provenance.unguarded_generated_breaks_invariance

#print axioms Runl.MistakeCache.reachable_preserves_capacity
#print axioms Runl.MistakeCache.purge_eliminates_segment_queries
#print axioms Runl.MistakeCache.replayLog_no_segment
#print axioms Runl.MistakeCache.in_window_readout_equals_model

#print axioms Runl.TransactionalCommit.evalTx_eq_of_agrees_on_reads
#print axioms Runl.TransactionalCommit.certificate_reuse_sound
#print axioms Runl.TransactionalCommit.applyUndoLog_applyWithUndo_eq_id
#print axioms Runl.TransactionalCommit.reachable_receipt_chain_and_canary_budget

#print axioms Runl.AntiVacuity.margin_violation_flips_argmax
#print axioms Runl.AntiVacuity.missing_post_minus_w_breaks_transfer
#print axioms Runl.AntiVacuity.bounded_purge_not_counterfactual_unlearning

#print axioms Runl.OrthogonalProjection.projOrth_dot_basis
#print axioms Runl.OrthogonalProjection.projOrth_dot_span
#print axioms Runl.OrthogonalProjection.continual_zero_forgetting
#print axioms Runl.OrthogonalProjection.extendBasis_covers_all
#print axioms Runl.OrthogonalProjection.pythagoras_projOrth
#print axioms Runl.OrthogonalProjection.bessel_inequality
#print axioms Runl.OrthogonalProjection.orthBasis_length_le_dim
#print axioms Runl.OrthogonalProjection.zero_forgetting_full_rank_frozen

#print axioms Runl.ContinualLearning.cauchy_schwarz_sq
#print axioms Runl.ContinualLearning.parameter_free_continual_novikoff
#print axioms Runl.ContinualLearning.general_eta_continual_novikoff
#print axioms Runl.ContinualLearning.interference_cancelling_continual_novikoff
#print axioms Runl.ContinualLearning.zero_mistakes_pass_correct
#print axioms Runl.ContinualLearning.runContinualEpochs_converges
#print axioms Runl.ContinualLearning.multi_task_zero_forgetting_chain
#print axioms Runl.ContinualLearning.continual_learning_full_chain
#print axioms Runl.ContinualLearning.full_rank_continual_impossibility

#print axioms Runl.DynamicSkillPool.spawnSkill_preserves_simplex
#print axioms Runl.DynamicSkillPool.dynamic_pool_retention_invariant
#print axioms Runl.DynamicSkillPool.dynamic_pool_retention_bound
#print axioms Runl.DynamicSkillPool.spawned_skill_post_birth_retention
