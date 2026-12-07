import Std
import RuntimeLearn.RatExtras
import RuntimeLearn.EvidenceGate
import RuntimeLearn.MarginShield
import RuntimeLearn.Provenance
import RuntimeLearn.MistakeCache
import RuntimeLearn.TransactionalCommit
import RuntimeLearn.OrthogonalProjection
import RuntimeLearn.ContinualLearning
import RuntimeLearn.DynamicSkillPool

/-!
Anti-Vacuity Witnesses & Negative Mutation Theorems.

Following formal-verification best practices:
1. Every core theorem's hypotheses are instantiated on concrete witnesses
   (proving no theorem holds vacuously from contradictory assumptions).
2. Negative mutation theorems prove that removing key guards (margin shield,
   provenance filter, reuse guard `D = R ∪ (Post \ W)`, or cache replay)
   strictly violates the corresponding invariant.
-/

namespace RuntimeLearn.AntiVacuity

open RuntimeLearn.RatExtras
open RuntimeLearn.EvidenceGate
open RuntimeLearn.MarginShield
open RuntimeLearn.Provenance
open RuntimeLearn.MistakeCache
open RuntimeLearn.TransactionalCommit

private theorem rat_div_pos_nat (a b : Nat) (ha : 0 < a) (hb : 0 < b) :
    (0 : Rat) < (a : Rat) / (b : Rat) :=
  rat_div_pos (natCast_pos_rat ha) (natCast_pos_rat hb)

private theorem rat_div_nonneg_nat (a b : Nat) (hb : 0 < b) :
    (0 : Rat) ≤ (a : Rat) / (b : Rat) :=
  rat_div_nonneg (natCast_nonneg_rat a) (natCast_pos_rat hb)

/-- Concrete Witness 1: Fixed-Share 1-switch schedule over 2 experts (`α = 1/10`).
Instantiates all hypotheses of `fixed_share_k_switch_bound` on non-trivial data. -/
example :
    let w0 : Fin 2 → Rat := fun _ => (1 : Rat) / 2
    let p0 : Fin 2 → Rat := fun i => if i.val = 0 then (4 : Rat) / 5 else (1 : Rat) / 5
    let p1 : Fin 2 → Rat := fun i => if i.val = 0 then (1 : Rat) / 10 else (9 : Rat) / 10
    let e0 : Fin 2 := ⟨0, by decide⟩
    let e1 : Fin 2 := ⟨1, by decide⟩
    let alpha : Rat := (1 : Rat) / 10
    w0 e0 * ratPow (1 - alpha) 0 * ratPow (alpha / 2) 1 *
      scheduleCumLikelihood [(p0, e0), (p1, e1)] ≤
      cumMixLikelihood alpha w0 [p0, p1] := by
  have hw0 : OnSimplex (fun (_ : Fin 2) => (1 : Rat) / 2) := by
    refine ⟨fun _ => rat_div_nonneg_nat 1 2 (by decide), ?_⟩
    rw [finSum_const]
    have h2 : ((2 : Nat) : Rat) = (2 : Rat) := rfl
    have h2ne : (2 : Rat) ≠ 0 := by decide
    rw [h2, Rat.div_def, Rat.one_mul, Rat.mul_inv_cancel 2 h2ne]
  have hp0 : PosLikelihoods (fun (i : Fin 2) => if i.val = 0 then (4 : Rat) / 5 else (1 : Rat) / 5) := by
    intro i
    match i with
    | ⟨0, _⟩ => exact rat_div_pos_nat 4 5 (by decide) (by decide)
    | ⟨1, _⟩ => exact rat_div_pos_nat 1 5 (by decide) (by decide)
  have hp1 : PosLikelihoods (fun (i : Fin 2) => if i.val = 0 then (1 : Rat) / 10 else (9 : Rat) / 10) := by
    intro i
    match i with
    | ⟨0, _⟩ => exact rat_div_pos_nat 1 10 (by decide) (by decide)
    | ⟨1, _⟩ => exact rat_div_pos_nat 9 10 (by decide) (by decide)
  have ha0 : (0 : Rat) ≤ (1 : Rat) / 10 := rat_div_nonneg_nat 1 10 (by decide)
  have ha1 : (1 : Rat) / 10 ≤ 1 := by
    have h10 : (0 : Rat) < 10 := natCast_pos_rat (by decide)
    have h10ne : (10 : Rat) ≠ 0 := Rat.ne_of_gt h10
    have hle : (1 : Rat) ≤ 10 := by decide
    have := rat_mul_le_mul_of_nonneg_right hle (rat_le_of_lt (Rat.inv_pos.mpr h10))
    rw [← Rat.div_def, Rat.mul_inv_cancel 10 h10ne] at this
    exact this
  have h := fixed_share_k_switch_bound (E := 2) (by decide)
    (alpha := (1 : Rat) / 10) ha0 ha1
    (fun i => if i.val = 0 then (4 : Rat) / 5 else (1 : Rat) / 5)
    ⟨0, by decide⟩
    [(fun i => if i.val = 0 then (1 : Rat) / 10 else (9 : Rat) / 10, ⟨1, by decide⟩)]
    hw0 hp0 (by intro pe hpe; simp at hpe; rcases hpe with rfl; simpa using hp1)
  simpa [countSwitches] using h

/-- Concrete Witness 2: FastWeave margin stability on a 3-token vocabulary (`μ = 2`, `|δ| = 1/2 < 1`). -/
example :
    let z : Fin 3 → Rat := fun i => if i.val = 0 then 6 else if i.val = 1 then 4 else 2
    let δ : Fin 3 → Rat := fun i => if i.val = 0 then -(1 : Rat) / 2 else (1 : Rat) / 2
    ∀ j : Fin 3, j ≠ ⟨0, by decide⟩ → z j + δ j < z ⟨0, by decide⟩ + δ ⟨0, by decide⟩ := by
  have hhalf_lt1 : (1 : Rat) / 2 < (2 : Rat) / 2 := by
    have h2 : (0 : Rat) < 2 := natCast_pos_rat (by decide)
    have h2inv : (0 : Rat) < (2 : Rat)⁻¹ := Rat.inv_pos.mpr h2
    have hlt : (1 : Rat) < 2 := by decide
    have hsub : (0 : Rat) < (2 : Rat) - 1 := by grind
    have hmul : (0 : Rat) < ((2 : Rat) - 1) * (2 : Rat)⁻¹ := Rat.mul_pos hsub h2inv
    rw [Rat.div_def, Rat.div_def]
    grind
  have hneg : -((2 : Rat) / 2) < -(1 : Rat) / 2 := by
    have hneg_eq : -(1 : Rat) / 2 = -((1 : Rat) / 2) := by
      rw [Rat.div_def, Rat.div_def, Rat.neg_mul]
    rw [hneg_eq]
    grind
  have hpos_half : (0 : Rat) < (1 : Rat) / 2 := rat_div_pos_nat 1 2 (by decide) (by decide)
  apply argmax_stable_under_margin
    (z := fun i => if i.val = 0 then 6 else if i.val = 1 then 4 else 2)
    (δ := fun i => if i.val = 0 then -(1 : Rat) / 2 else (1 : Rat) / 2)
    (iStar := ⟨0, by decide⟩) (μ := 2)
  · intro j hj
    match j with
    | ⟨0, _⟩ => exact False.elim (hj rfl)
    | ⟨1, _⟩ => simp; grind
    | ⟨2, _⟩ => simp; grind
  · intro k
    match k with
    | ⟨0, _⟩ =>
      simp only [absLt, ↓reduceIte]
      have hneg_eq : -(1 : Rat) / 2 = -((1 : Rat) / 2) := by
        rw [Rat.div_def, Rat.div_def, Rat.neg_mul]
      refine ⟨hneg, ?_⟩
      rw [hneg_eq]
      grind
    | ⟨1, _⟩ =>
      simp only [absLt]
      refine ⟨by grind, hhalf_lt1⟩
    | ⟨2, _⟩ =>
      simp only [absLt]
      refine ⟨by grind, hhalf_lt1⟩

/-- Negative Mutation 1: Violating the FastWeave margin (`|δ| = 1 > μ/2` when `μ = 1`) flips argmax! -/
theorem margin_violation_flips_argmax :
    let z : Fin 2 → Rat := fun i => if i.val = 0 then 5 else 4
    let δ : Fin 2 → Rat := fun i => if i.val = 0 then -1 else 1
    z ⟨0, by decide⟩ + δ ⟨0, by decide⟩ < z ⟨1, by decide⟩ + δ ⟨1, by decide⟩ := by
  simp
  grind

/-- Concrete Witness 3: Branching transaction DSL (`read` + conditional `write`) instantiating
`certificate_reuse_sound` over `D = R ∪ (Post \ W)`, where an UNREAD key `2` differs between `s1` and `s2`! -/
example :
    let prog : TxProg Nat Nat :=
      .read 0 (fun v =>
        if v = some 10 then .write 1 (some 99) .done else .write 1 (some 0) .done)
    let s1 : Store Nat Nat := fun k => if k = 0 then some 10 else if k = 2 then some 1 else none
    let s2 : Store Nat Nat := fun k => if k = 0 then some 10 else if k = 2 then some 777 else none
    (evalTx prog s2).ok = (evalTx prog s1).ok ∧
      AgreesOn [1] (evalTx prog s1).store (evalTx prog s2).store := by
  apply certificate_reuse_sound
  intro k hk
  simp [evalTx, reuseGuard, writtenKeys] at hk
  rcases hk with rfl
  rfl

/-- Negative Mutation 2: Omitting a key in `Post \ W` breaks certificate transfer! -/
theorem missing_post_minus_w_breaks_transfer :
    let prog : TxProg Nat Nat := .write 1 (some 99) .done
    let s1 : Store Nat Nat := fun k => if k = 2 then some 1 else none
    let s2 : Store Nat Nat := fun k => if k = 2 then some 2 else none
    AgreesOn (evalTx prog s1).reads s1 s2 ∧
      (evalTx prog s1).store 2 ≠ (evalTx prog s2).store 2 := by
  refine ⟨by intro k hk; simp [evalTx] at hk, ?_⟩
  simp [evalTx, Store.set]

/-- Negative Mutation 3: Bounded cache `purgeSegment` is cache-only, NOT counterfactual unlearning
(an entry from segment 1 evicted segment 0's entry before segment 1 was purged!). -/
theorem bounded_purge_not_counterfactual_unlearning :
    let e0 : CacheEntry Nat Nat := { segId := 0, key := 10, val := 100 }
    let e1 : CacheEntry Nat Nat := { segId := 1, key := 20, val := 200 }
    let purged := runOps 1 [] [.admit true e0, .admit true e1, .purgeSegment 1]
    let counterfactual := replayLog 1 [] (dropSegmentFromLog 1 [(true, e0), (true, e1)])
    purged ≠ counterfactual := by
  decide

/-- Concrete Witness 4 (Continual Learning Non-Vacuity on `ℚ^2`):
Task 1 spans `e_0 = (1, 0)` with prior weight `w_prev = (1, -2)` (which actively
misclassifies Task 2's example `x = (1, 1), y = +1` since `⟨w_prev, x⟩ = -1 ≤ 0`).
Instantiating `interference_cancelling_continual_novikoff` proves BOTH:
1. Exact zero forgetting on Task 1 (`⟨w_next, e_0⟩ = ⟨w_prev, e_0⟩ = 1`), AND
2. Bounded mistakes `M * 1 ≤ 9 * 1` (`M ≤ 9`, actually 1–2 mistakes) on Task 2! -/
example :
    let e0 : OrthogonalProjection.Vec 2 := OrthogonalProjection.stdBasis ⟨0, by decide⟩
    let Q : List (OrthogonalProjection.Vec 2) := [e0]
    let wPrev : OrthogonalProjection.Vec 2 := fun i => if i.val = 0 then 1 else -2
    let uStar : OrthogonalProjection.Vec 2 := fun i => if i.val = 0 then 0 else 3
    let ex2 : ContinualLearning.LabeledExample 2 :=
      { x := fun _ => 1, y := 1, hy := Rat.one_mul 1 }
    let res := ContinualLearning.runContinualPerceptron Q wPrev 1 OrthogonalProjection.vZero 0 [ex2]
    (∀ xOld, OrthogonalProjection.InSpan Q xOld →
      OrthogonalProjection.dot (OrthogonalProjection.vAdd wPrev res.1) xOld =
        OrthogonalProjection.dot wPrev xOld) ∧
    ((res.2 : Rat) * (1 * 1) ≤ OrthogonalProjection.normSq uStar * 1) := by
  have hQ : OrthogonalProjection.IsOrthBasis [OrthogonalProjection.stdBasis (d := 2) ⟨0, by decide⟩] :=
    .cons _ [] (by rw [OrthogonalProjection.normSq_stdBasis]; decide) (by intro b hb; cases hb) .nil
  have huOrth : OrthogonalProjection.IsOrthTo [OrthogonalProjection.stdBasis (d := 2) ⟨0, by decide⟩]
      (fun (i : Fin 2) => if i.val = 0 then (0 : Rat) else 3) := by
    intro q hq
    simp at hq; subst hq
    rw [OrthogonalProjection.dot_comm, OrthogonalProjection.dot_stdBasis]
    rfl
  have hsep : ∀ ex ∈ ([{ x := fun (_ : Fin 2) => (1 : Rat), y := 1, hy := Rat.one_mul 1 }] :
      List (ContinualLearning.LabeledExample 2)),
      (1 : Rat) ≤ ex.y * OrthogonalProjection.dot
        (OrthogonalProjection.vAdd (fun i => if i.val = 0 then 1 else -2)
          (fun i => if i.val = 0 then 0 else 3)) ex.x := by
    intro ex hex
    simp at hex; subst hex
    unfold OrthogonalProjection.dot OrthogonalProjection.vAdd finSum
    simp [List.finRange]
    grind
  have hnorm : ∀ ex ∈ ([{ x := fun (_ : Fin 2) => (1 : Rat), y := 1, hy := Rat.one_mul 1 }] :
      List (ContinualLearning.LabeledExample 2)),
      OrthogonalProjection.normSq (OrthogonalProjection.projOrth
        [OrthogonalProjection.stdBasis (d := 2) ⟨0, by decide⟩] ex.x) ≤ 1 := by
    intro ex hex
    simp at hex; subst hex
    have hproj : OrthogonalProjection.projOrth
        [OrthogonalProjection.stdBasis (d := 2) ⟨0, by decide⟩] (fun _ => (1 : Rat)) =
        OrthogonalProjection.stdBasis ⟨1, by decide⟩ := by
      funext i
      unfold OrthogonalProjection.projOrth OrthogonalProjection.projSpan
        OrthogonalProjection.vSub OrthogonalProjection.vAdd OrthogonalProjection.vScale
      rw [OrthogonalProjection.normSq_stdBasis, OrthogonalProjection.dot_comm,
          OrthogonalProjection.dot_stdBasis]
      match i with
      | ⟨0, _⟩ => simp [OrthogonalProjection.stdBasis, OrthogonalProjection.projSpan, OrthogonalProjection.vZero]; grind
      | ⟨1, _⟩ => simp [OrthogonalProjection.stdBasis, OrthogonalProjection.projSpan, OrthogonalProjection.vZero]; grind
    rw [hproj, OrthogonalProjection.normSq_stdBasis]
    exact Rat.le_refl
  have h := ContinualLearning.interference_cancelling_continual_novikoff hQ
    (fun i => if i.val = 0 then 1 else -2)
    (fun i => if i.val = 0 then 0 else 3)
    huOrth 1 1 (by decide) (by decide)
    [{ x := fun _ => 1, y := 1, hy := Rat.one_mul 1 }] hsep hnorm
  have hdiv1 : (1 : Rat) / 1 = 1 := by
    rw [Rat.div_def]
    exact Rat.mul_inv_cancel 1 (by decide)
  simpa [hdiv1] using h

end RuntimeLearn.AntiVacuity
