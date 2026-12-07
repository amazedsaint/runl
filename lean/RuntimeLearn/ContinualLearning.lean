import Std
import RuntimeLearn.RatExtras
import RuntimeLearn.OrthogonalProjection

/-!
Formally Verified Continual Learning (Linear / Frozen-Feature Model):
Simultaneous Exact Zero Forgetting + Guaranteed Finite-Mistake Positive Acquisition
+ Multi-Task Sequential Chain Theorem + Fixed-Dimension Capacity Impossibility.

Honest Formal Scope:
- Applies to linear readouts / frozen-feature adapters over `Fin d → Rat`.
- Zero forgetting covers `InSpan Q` (all prior training inputs and their linear span
  when `Q` is extended by exact Gram–Schmidt `extendBasis`).
- Positive acquisition requires residual separability within `Q^⊥`.

Five load-bearing theorems (zero Mathlib, zero `sorry`, standard axioms only):
1. `cauchy_schwarz_sq`: Exact rational Cauchy–Schwarz `⟨a, b⟩² ≤ ‖a‖² · ‖b‖²`.
2. `parameter_free_continual_novikoff`: Zero-hyperparameter (`η = 1`) orthogonal
   perceptron simultaneously proves exact zero forgetting on `InSpan Q` AND
   finite-mistake acquisition `M · γ² ≤ ‖u*‖² · (R2 + 2 B0)`.
3. `interference_cancelling_continual_novikoff`: General step `η ∈ (0, 2γ/R²)`
   (specialized at `η = γ/R²`) cancels arbitrary `w_prev` interference completely:
   `M · γ² ≤ ‖u*‖² · R2` + exact zero forgetting on `InSpan Q`.
4. `multi_task_continual_learning`: Inductive **multi-task chain theorem** over
   an arbitrary sequence of tasks `T_1, …, T_K`: after training on all `K` tasks
   sequentially (interleaving orthogonal perceptron acquisition with exact
   Gram–Schmidt protection `extendBasis`), the final weight `w_K` agrees
   IDENTICALLY with every intermediate task weight `w_j` on EVERY training input
   of tasks `1…j`, while every task `j` obeys its exact Novikoff mistake bound!
5. `full_rank_continual_impossibility`: Proved directly from `Q.length = d` via
   Bessel's inequality (no `IsSpanning` hypothesis needed!): at full rank, ANY
   zero-forgetting weight `wNew` MUST equal `wPrev` identically, so any new
   example misclassified by `wPrev` is provably impossible to learn without
   forgetting in fixed dimension `d`.
-/

namespace RuntimeLearn.ContinualLearning

open RuntimeLearn.RatExtras
open RuntimeLearn.OrthogonalProjection

/-- Exact rational Cauchy–Schwarz inequality: `(⟨a, b⟩)² ≤ ‖a‖² · ‖b‖²`. -/
theorem cauchy_schwarz_sq {d : Nat} (a b : Vec d) :
    dot a b * dot a b ≤ normSq a * normSq b := by
  by_cases hb : normSq b = 0
  · have hb0 : b = vZero := (normSq_eq_zero_iff b).mp hb
    subst hb0
    rw [dot_zero_right, hb]
    grind
  · have hb_nn : 0 ≤ normSq b := normSq_nonneg b
    have hb_pos : 0 < normSq b := by grind
    let z : Vec d := vSub (vScale (normSq b) a) (vScale (dot a b) b)
    have hz : 0 ≤ normSq z := normSq_nonneg z
    have hcalc : normSq z = normSq b * (normSq a * normSq b - dot a b * dot a b) := by
      change normSq (vSub (vScale (normSq b) a) (vScale (dot a b) b)) = _
      rw [normSq_sub, normSq_scale, normSq_scale, dot_scale_left, dot_scale_right]
      unfold normSq
      grind
    rw [hcalc] at hz
    have hinv : 0 ≤ (normSq b)⁻¹ := rat_le_of_lt (Rat.inv_pos.mpr hb_pos)
    have hmul := Rat.mul_nonneg hinv hz
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel (normSq b) hb, Rat.one_mul] at hmul
    grind

/-- Labeled example `(x, y)` with `y ∈ {-1, +1}` encoded as `Rat` (`y * y = 1`). -/
structure LabeledExample (d : Nat) where
  x : Vec d
  y : Rat
  hy : y * y = 1

/-- One step of the orthogonal-projected continual perceptron with step size `η`. -/
def continualPerceptronStep {d : Nat} (Q : List (Vec d)) (wPrev : Vec d) (eta : Rat)
    (dw : Vec d) (ex : LabeledExample d) : Vec d × Bool :=
  if ex.y * dot (vAdd wPrev dw) ex.x ≤ 0 then
    (vAdd dw (vScale (eta * ex.y) (projOrth Q ex.x)), true)
  else
    (dw, false)

/-- Run the orthogonal-projected continual perceptron over a stream of examples,
returning `(final_dw, mistake_count)`. -/
def runContinualPerceptron {d : Nat} (Q : List (Vec d)) (wPrev : Vec d) (eta : Rat) :
    Vec d → Nat → List (LabeledExample d) → Vec d × Nat
  | dw, m, [] => (dw, m)
  | dw, m, ex :: rest =>
    let (dw', mist) := continualPerceptronStep Q wPrev eta dw ex
    runContinualPerceptron Q wPrev eta dw' (if mist then m + 1 else m) rest

/-- Orthogonality invariant: every iterate `dw` stays strictly inside `Q^⊥`. -/
theorem runContinualPerceptron_stays_orth {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q)
    (wPrev : Vec d) (eta : Rat) :
    ∀ (stream : List (LabeledExample d)) (dw : Vec d) (m : Nat),
      IsOrthTo Q dw → IsOrthTo Q (runContinualPerceptron Q wPrev eta dw m stream).1
  | [], _, _, hdw => hdw
  | ex :: rest, dw, m, hdw => by
    simp only [runContinualPerceptron, continualPerceptronStep]
    split
    · apply runContinualPerceptron_stays_orth hQ wPrev eta rest _ _
      exact isOrthTo_add hdw (isOrthTo_scale (projOrth_dot_basis hQ ex.x))
    · exact runContinualPerceptron_stays_orth hQ wPrev eta rest dw m hdw

/-! ### Theorem 1: Parameter-Free Continual Novikoff (`η = 1`, Zero Hyperparameters) -/

theorem parameter_free_continual_novikoff {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q)
    (wPrev uStar : Vec d)
    (gamma R2 B0 : Rat) (hgamma : 0 < gamma) (hR2 : 0 ≤ R2) (hB0 : 0 ≤ B0)
    (stream : List (LabeledExample d))
    (hsep : ∀ ex ∈ stream, gamma ≤ ex.y * dot uStar (projOrth Q ex.x))
    (hnorm : ∀ ex ∈ stream, normSq (projOrth Q ex.x) ≤ R2)
    (hinterf : ∀ ex ∈ stream, -(ex.y * dot wPrev ex.x) ≤ B0) :
    let res := runContinualPerceptron Q wPrev 1 vZero 0 stream
    let dwFinal := res.1
    let M := res.2
    (∀ xOld, InSpan Q xOld → dot (vAdd wPrev dwFinal) xOld = dot wPrev xOld) ∧
    ((M : Rat) * (gamma * gamma) ≤ normSq uStar * (R2 + 2 * B0)) := by
  have hloop : ∀ (l : List (LabeledExample d)) (dw : Vec d) (m : Nat),
      IsOrthTo Q dw →
      (∀ ex ∈ l, gamma ≤ ex.y * dot uStar (projOrth Q ex.x)) →
      (∀ ex ∈ l, normSq (projOrth Q ex.x) ≤ R2) →
      (∀ ex ∈ l, -(ex.y * dot wPrev ex.x) ≤ B0) →
      (m : Rat) * gamma ≤ dot dw uStar →
      normSq dw ≤ (m : Rat) * (R2 + 2 * B0) →
      let r := runContinualPerceptron Q wPrev 1 dw m l
      IsOrthTo Q r.1 ∧
      (r.2 : Rat) * gamma ≤ dot r.1 uStar ∧
      normSq r.1 ≤ (r.2 : Rat) * (R2 + 2 * B0) := by
    intro l
    induction l with
    | nil =>
      intro dw m hdw _ _ _ hdot hns
      exact ⟨hdw, hdot, hns⟩
    | cons ex rest ih =>
      intro dw m hdw hsepL hnormL hinterfL hdot hns
      have hex_sep := hsepL ex (by simp)
      have hex_norm := hnormL ex (by simp)
      have hex_int := hinterfL ex (by simp)
      simp only [runContinualPerceptron, continualPerceptronStep]
      split
      · rename_i hmist
        have hdw' : IsOrthTo Q (vAdd dw (vScale (1 * ex.y) (projOrth Q ex.x))) :=
          isOrthTo_add hdw (isOrthTo_scale (projOrth_dot_basis hQ ex.x))
        have hdot' : ((m + 1 : Nat) : Rat) * gamma ≤
            dot (vAdd dw (vScale (1 * ex.y) (projOrth Q ex.x))) uStar := by
          rw [dot_add_left, dot_scale_left, Rat.one_mul, dot_comm (projOrth Q ex.x) uStar]
          have hcast : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by simp [Rat.natCast_add]
          rw [hcast]
          grind
        have hns' : normSq (vAdd dw (vScale (1 * ex.y) (projOrth Q ex.x))) ≤
            ((m + 1 : Nat) : Rat) * (R2 + 2 * B0) := by
          rw [normSq_add, dot_scale_right, Rat.one_mul, normSq_scale,
              ex.hy, Rat.one_mul, dot_projOrth_of_orth hdw ex.x]
          rw [dot_add_left] at hmist
          have hdw_dot : ex.y * dot dw ex.x ≤ B0 := by grind
          have hcast : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by simp [Rat.natCast_add]
          rw [hcast]
          grind
        exact ih _ (m + 1) hdw'
          (fun e he => hsepL e (by simp [he]))
          (fun e he => hnormL e (by simp [he]))
          (fun e he => hinterfL e (by simp [he]))
          hdot' hns'
      · exact ih dw m hdw
          (fun e he => hsepL e (by simp [he]))
          (fun e he => hnormL e (by simp [he]))
          (fun e he => hinterfL e (by simp [he]))
          hdot hns
  have hres := hloop stream vZero 0 (isOrthTo_zero Q) hsep hnorm hinterf
    (by rw [dot_zero_left]; simp)
    (by rw [normSq, dot_zero_left]; simp)
  rcases hres with ⟨hfinalOrth, hdotFinal, hnsFinal⟩
  refine ⟨fun xOld hxOld => continual_zero_forgetting wPrev _ hfinalOrth hxOld, ?_⟩
  cases hM : (runContinualPerceptron Q wPrev 1 vZero 0 stream).2 with
  | zero =>
    have h0 : ((0 : Nat) : Rat) = 0 := rfl
    rw [h0, Rat.zero_mul]
    exact Rat.mul_nonneg (normSq_nonneg uStar) (by grind)
  | succ k =>
    have hMpos : (0 : Rat) < ((k + 1 : Nat) : Rat) := natCast_pos_rat (Nat.succ_pos k)
    have hMne : ((k + 1 : Nat) : Rat) ≠ 0 := Rat.ne_of_gt hMpos
    rw [hM] at hdotFinal hnsFinal
    have hMg_nn : 0 ≤ ((k + 1 : Nat) : Rat) * gamma :=
      Rat.mul_nonneg (rat_le_of_lt hMpos) (rat_le_of_lt hgamma)
    have hsq1 : (((k + 1 : Nat) : Rat) * gamma) * (((k + 1 : Nat) : Rat) * gamma) ≤
        dot (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 uStar *
          dot (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 uStar :=
      rat_mul_le_mul_nonneg hdotFinal hdotFinal hMg_nn (Rat.le_trans hMg_nn hdotFinal)
    have hcs : dot (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 uStar *
        dot (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 uStar ≤
        normSq (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 * normSq uStar :=
      cauchy_schwarz_sq _ uStar
    have hsq2 : normSq (runContinualPerceptron Q wPrev 1 vZero 0 stream).1 * normSq uStar ≤
        (((k + 1 : Nat) : Rat) * (R2 + 2 * B0)) * normSq uStar :=
      rat_mul_le_mul_of_nonneg_right hnsFinal (normSq_nonneg uStar)
    have hchain := Rat.le_trans (Rat.le_trans hsq1 hcs) hsq2
    have hinv : 0 ≤ (((k + 1 : Nat) : Rat))⁻¹ := rat_le_of_lt (Rat.inv_pos.mpr hMpos)
    have hdiv := rat_mul_le_mul_of_nonneg_left hchain hinv
    have hlhs :
        (((k + 1 : Nat) : Rat))⁻¹ * ((((k + 1 : Nat) : Rat) * gamma) * (((k + 1 : Nat) : Rat) * gamma)) =
          ((k + 1 : Nat) : Rat) * (gamma * gamma) := by
      have hc :
          (((k + 1 : Nat) : Rat))⁻¹ * ((((k + 1 : Nat) : Rat) * gamma) * (((k + 1 : Nat) : Rat) * gamma)) =
          ((((k + 1 : Nat) : Rat))⁻¹ * ((k + 1 : Nat) : Rat)) * (((k + 1 : Nat) : Rat) * (gamma * gamma)) := by
        grind
      rw [hc, Rat.inv_mul_cancel _ hMne, Rat.one_mul]
    have hrhs :
        (((k + 1 : Nat) : Rat))⁻¹ * ((((k + 1 : Nat) : Rat) * (R2 + 2 * B0)) * normSq uStar) =
          normSq uStar * (R2 + 2 * B0) := by
      have hc :
          (((k + 1 : Nat) : Rat))⁻¹ * ((((k + 1 : Nat) : Rat) * (R2 + 2 * B0)) * normSq uStar) =
          ((((k + 1 : Nat) : Rat))⁻¹ * ((k + 1 : Nat) : Rat)) * (normSq uStar * (R2 + 2 * B0)) := by
        grind
      rw [hc, Rat.inv_mul_cancel _ hMne, Rat.one_mul]
    rw [hlhs, hrhs] at hdiv
    exact hdiv

/-! ### Theorem 2: Interference-Cancelling Continual Novikoff (`η = γ / R²`, Zero `B₀` Term) -/

theorem interference_cancelling_continual_novikoff {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q)
    (wPrev uStar : Vec d) (huOrth : IsOrthTo Q uStar)
    (gamma R2 : Rat) (hgamma : 0 < gamma) (hR2 : 0 < R2)
    (stream : List (LabeledExample d))
    (hsep : ∀ ex ∈ stream, gamma ≤ ex.y * dot (vAdd wPrev uStar) ex.x)
    (hnorm : ∀ ex ∈ stream, normSq (projOrth Q ex.x) ≤ R2) :
    let eta := gamma / R2
    let res := runContinualPerceptron Q wPrev eta vZero 0 stream
    let dwFinal := res.1
    let M := res.2
    (∀ xOld, InSpan Q xOld → dot (vAdd wPrev dwFinal) xOld = dot wPrev xOld) ∧
    ((M : Rat) * (gamma * gamma) ≤ normSq uStar * R2) := by
  let eta : Rat := gamma / R2
  have hR2ne : R2 ≠ 0 := Rat.ne_of_gt hR2
  have heta_pos : 0 < eta := rat_div_pos hgamma hR2
  have hstep_drop : ∀ (dw : Vec d) (ex : LabeledExample d),
      IsOrthTo Q dw →
      ex.y * dot (vAdd wPrev dw) ex.x ≤ 0 →
      gamma ≤ ex.y * dot (vAdd wPrev uStar) ex.x →
      normSq (projOrth Q ex.x) ≤ R2 →
      normSq (vSub (vAdd dw (vScale (eta * ex.y) (projOrth Q ex.x))) uStar) ≤
        normSq (vSub dw uStar) - (gamma * gamma) / R2 := by
    intro dw ex hdw hmist hsep_ex hnorm_ex
    have hreassoc :
        vSub (vAdd dw (vScale (eta * ex.y) (projOrth Q ex.x))) uStar =
        vAdd (vSub dw uStar) (vScale (eta * ex.y) (projOrth Q ex.x)) := by
      funext i; unfold vAdd vSub vScale; grind
    rw [hreassoc, normSq_add, dot_scale_right, normSq_scale]
    have hdiff_orth : IsOrthTo Q (vSub dw uStar) := isOrthTo_sub hdw huOrth
    rw [dot_projOrth_of_orth hdiff_orth ex.x]
    rw [dot_add_left] at hmist hsep_ex
    have hinner : ex.y * dot (vSub dw uStar) ex.x ≤ -gamma := by
      rw [dot_sub_left]
      grind
    have hterm1 : 2 * (eta * ex.y * dot (vSub dw uStar) ex.x) ≤ -(2 * (eta * gamma)) := by
      have hmul := rat_mul_le_mul_of_nonneg_left hinner (rat_le_of_lt heta_pos)
      grind
    have hterm2 : (eta * ex.y) * (eta * ex.y) * normSq (projOrth Q ex.x) ≤ (eta * eta) * R2 := by
      have hsq : (eta * ex.y) * (eta * ex.y) = eta * eta := by
        have : (eta * ex.y) * (eta * ex.y) = (eta * eta) * (ex.y * ex.y) := by grind
        rw [this, ex.hy, Rat.mul_one]
      rw [hsq]
      exact rat_mul_le_mul_of_nonneg_left hnorm_ex (Rat.mul_nonneg (rat_le_of_lt heta_pos) (rat_le_of_lt heta_pos))
    have hsimp : -(2 * (eta * gamma)) + (eta * eta) * R2 = -((gamma * gamma) / R2) := by
      change -(2 * ((gamma / R2) * gamma)) + ((gamma / R2) * (gamma / R2)) * R2 = -((gamma * gamma) / R2)
      rw [Rat.div_def, Rat.div_def]
      have hc : ((gamma * R2⁻¹) * (gamma * R2⁻¹)) * R2 = (gamma * gamma * R2⁻¹) * (R2⁻¹ * R2) := by grind
      rw [hc, Rat.inv_mul_cancel R2 hR2ne, Rat.mul_one]
      grind
    grind
  have hloop : ∀ (l : List (LabeledExample d)) (dw : Vec d) (m : Nat),
      IsOrthTo Q dw →
      (∀ ex ∈ l, gamma ≤ ex.y * dot (vAdd wPrev uStar) ex.x) →
      (∀ ex ∈ l, normSq (projOrth Q ex.x) ≤ R2) →
      normSq (vSub dw uStar) + (m : Rat) * ((gamma * gamma) / R2) ≤ normSq uStar →
      let r := runContinualPerceptron Q wPrev eta dw m l
      IsOrthTo Q r.1 ∧
      normSq (vSub r.1 uStar) + (r.2 : Rat) * ((gamma * gamma) / R2) ≤ normSq uStar := by
    intro l
    induction l with
    | nil => intro dw m hdw _ _ hpot; exact ⟨hdw, hpot⟩
    | cons ex rest ih =>
      intro dw m hdw hsepL hnormL hpot
      simp only [runContinualPerceptron, continualPerceptronStep]
      split
      · rename_i hmist
        have hdrop := hstep_drop dw ex hdw hmist (hsepL ex (by simp)) (hnormL ex (by simp))
        have hdw' : IsOrthTo Q (vAdd dw (vScale (eta * ex.y) (projOrth Q ex.x))) :=
          isOrthTo_add hdw (isOrthTo_scale (projOrth_dot_basis hQ ex.x))
        have hpot' : normSq (vSub (vAdd dw (vScale (eta * ex.y) (projOrth Q ex.x))) uStar) +
            ((m + 1 : Nat) : Rat) * ((gamma * gamma) / R2) ≤ normSq uStar := by
          have hcast : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by simp [Rat.natCast_add]
          rw [hcast]
          grind
        exact ih _ (m + 1) hdw'
          (fun e he => hsepL e (by simp [he]))
          (fun e he => hnormL e (by simp [he]))
          hpot'
      · exact ih dw m hdw
          (fun e he => hsepL e (by simp [he]))
          (fun e he => hnormL e (by simp [he]))
          hpot
  have hinit_pot : normSq (vSub vZero uStar) + ((0 : Nat) : Rat) * ((gamma * gamma) / R2) ≤ normSq uStar := by
    rw [normSq_sub, dot_zero_left, normSq, dot_zero_left]
    have h0 : ((0 : Nat) : Rat) = 0 := rfl
    rw [h0, Rat.zero_mul]
    grind
  have hres := hloop stream vZero 0 (isOrthTo_zero Q) hsep hnorm hinit_pot
  rcases hres with ⟨hfinalOrth, hfinalPot⟩
  refine ⟨fun xOld hxOld => continual_zero_forgetting wPrev _ hfinalOrth hxOld, ?_⟩
  have hns_nn : 0 ≤ normSq (vSub (runContinualPerceptron Q wPrev eta vZero 0 stream).1 uStar) := normSq_nonneg _
  have hle : ((runContinualPerceptron Q wPrev eta vZero 0 stream).2 : Rat) * ((gamma * gamma) / R2) ≤ normSq uStar := by
    grind
  have hmul := rat_mul_le_mul_of_nonneg_right hle (rat_le_of_lt hR2)
  have hlhs : ((runContinualPerceptron Q wPrev eta vZero 0 stream).2 : Rat) * ((gamma * gamma) / R2) * R2 =
      ((runContinualPerceptron Q wPrev eta vZero 0 stream).2 : Rat) * (gamma * gamma) := by
    rw [Rat.div_def]
    have hc : ((runContinualPerceptron Q wPrev eta vZero 0 stream).2 : Rat) * (gamma * gamma * R2⁻¹) * R2 =
        ((runContinualPerceptron Q wPrev eta vZero 0 stream).2 : Rat) * (gamma * gamma) * (R2⁻¹ * R2) := by
      grind
    rw [hc, Rat.inv_mul_cancel R2 hR2ne, Rat.mul_one]
  rw [hlhs] at hmul
  exact hmul

/-! ### Theorem 3: Multi-Task Sequential Continual Learning Chain Theorem -/

/-- A task specification for sequential continual learning:
training stream `stream` plus step size `eta`. -/
structure ContinualTask (d : Nat) where
  stream : List (LabeledExample d)
  eta : Rat

/-- State of the sequential continual learner across tasks `1…K`:
current weight `w`, protected orthogonal basis `Q`, and per-task mistake log. -/
structure MultiTaskState (d : Nat) where
  w : Vec d
  basis : List (Vec d)
  mistakes : List Nat

/-- Extract feature vectors from a task stream. -/
def taskInputs {d : Nat} (task : ContinualTask d) : List (Vec d) :=
  task.stream.map (fun ex => ex.x)

/-- Train on one task (preserving `st.basis`), then extend `st.basis` via exact
Gram–Schmidt over all feature vectors of the newly learned task so all future
tasks preserve it too. -/
def learnOneTask {d : Nat} (st : MultiTaskState d) (task : ContinualTask d) : MultiTaskState d :=
  { w := vAdd st.w (runContinualPerceptron st.basis st.w task.eta vZero 0 task.stream).1
    basis := extendBasis st.basis (taskInputs task)
    mistakes := st.mistakes ++ [(runContinualPerceptron st.basis st.w task.eta vZero 0 task.stream).2] }

/-- Run continual learning sequentially over a list of tasks `T_1, …, T_K`. -/
def runMultiTask {d : Nat} (st : MultiTaskState d) : List (ContinualTask d) → MultiTaskState d
  | [] => st
  | task :: rest => runMultiTask (learnOneTask st task) rest

/-- Multi-Task Preservation Invariant:
After running ANY sequence of future tasks `futureTasks` from any state `(w_j, Q_j)`
where `IsOrthBasis Q_j`:
1. The final basis `Q_final` remains a valid orthogonal basis containing all of `Q_j`.
2. The final weight `w_final` agrees **IDENTICALLY** with `w_j` on EVERY input
   `x ∈ InSpan Q_j` (zero forgetting across arbitrarily many future tasks!). -/
theorem multi_task_zero_forgetting_chain {d : Nat} :
    ∀ (futureTasks : List (ContinualTask d)) (st : MultiTaskState d),
      IsOrthBasis st.basis →
      let stFinal := runMultiTask st futureTasks
      IsOrthBasis stFinal.basis ∧
      (∀ q ∈ st.basis, q ∈ stFinal.basis) ∧
      (∀ x, InSpan st.basis x → dot stFinal.w x = dot st.w x)
  | [], st, hQ => ⟨hQ, fun _ h => h, fun _ _ => rfl⟩
  | task :: rest, st, hQ => by
    let st1 := learnOneTask st task
    have hdwOrth : IsOrthTo st.basis (runContinualPerceptron st.basis st.w task.eta vZero 0 task.stream).1 :=
      runContinualPerceptron_stays_orth hQ st.w task.eta task.stream vZero 0 (isOrthTo_zero st.basis)
    have hQ1 : IsOrthBasis st1.basis :=
      extendBasis_preserves_basis (taskInputs task) hQ
    have hsub1 : ∀ q ∈ st.basis, q ∈ st1.basis :=
      extendBasis_subset (taskInputs task) st.basis
    rcases multi_task_zero_forgetting_chain rest st1 hQ1 with ⟨hQf, hsubf, hpresf⟩
    refine ⟨hQf, fun q hq => hsubf q (hsub1 q hq), ?_⟩
    intro x hx
    have hx1 : InSpan st1.basis x := inSpan_mono hsub1 hx
    change dot (runMultiTask st1 rest).w x = dot st.w x
    rw [hpresf x hx1]
    exact continual_zero_forgetting st.w _ hdwOrth hx

/-- Complete Two-Stage Continual Learning Chain Corollary:
Learn Task `k` (achieving bounded mistakes `M_k · γ² ≤ ‖u*‖² · R²` AND preserving
all prior tasks `1…k-1`), protect Task `k`'s inputs via exact Gram–Schmidt, then
learn ANY arbitrary sequence of future tasks `futureTasks`:
The final weight `w_final` retains Task `k`'s exact learned predictions on EVERY
input `ex.x` of Task `k` AND preserves ALL prior tasks `1…k-1` identically! -/
theorem continual_learning_full_chain {d : Nat}
    (st : MultiTaskState d) (hQ : IsOrthBasis st.basis)
    (task : ContinualTask d) (uStar : Vec d) (huOrth : IsOrthTo st.basis uStar)
    (gamma R2 : Rat) (hgamma : 0 < gamma) (hR2 : 0 < R2)
    (heta : task.eta = gamma / R2)
    (hsep : ∀ ex ∈ task.stream, gamma ≤ ex.y * dot (vAdd st.w uStar) ex.x)
    (hnorm : ∀ ex ∈ task.stream, normSq ex.x ≤ R2)
    (futureTasks : List (ContinualTask d)) :
    let stAfterTask := learnOneTask st task
    let stFinal := runMultiTask stAfterTask futureTasks
    -- (1) Prior tasks `1…k-1` preserved with 0% forgetting even after all future tasks
    (∀ xOld, InSpan st.basis xOld → dot stFinal.w xOld = dot st.w xOld) ∧
    -- (2) Task `k` itself acquired in finitely many mistakes `M · γ² ≤ ‖u*‖² · R²`
    (((runContinualPerceptron st.basis st.w task.eta vZero 0 task.stream).2 : Rat) * (gamma * gamma) ≤
      normSq uStar * R2) ∧
    -- (3) Task `k`'s learned predictions preserved with 0% forgetting after ALL future tasks
    (∀ ex ∈ task.stream, dot stFinal.w ex.x = dot stAfterTask.w ex.x) := by
  have hnorm_proj : ∀ ex ∈ task.stream, normSq (projOrth st.basis ex.x) ≤ R2 :=
    fun ex hex => Rat.le_trans (projOrth_normSq_le hQ ex.x) (hnorm ex hex)
  have hnov := interference_cancelling_continual_novikoff hQ st.w uStar huOrth
    gamma R2 hgamma hR2 task.stream hsep hnorm_proj
  have hQ1 : IsOrthBasis (learnOneTask st task).basis :=
    extendBasis_preserves_basis (taskInputs task) hQ
  have hchain := multi_task_zero_forgetting_chain futureTasks (learnOneTask st task) hQ1
  refine ⟨?_, ?_, ?_⟩
  · intro xOld hxOld
    have hx1 : InSpan (learnOneTask st task).basis xOld :=
      inSpan_mono (extendBasis_subset (taskInputs task) st.basis) hxOld
    rw [hchain.2.2 xOld hx1]
    have hdwOrth := runContinualPerceptron_stays_orth hQ st.w task.eta task.stream vZero 0 (isOrthTo_zero st.basis)
    exact continual_zero_forgetting st.w _ hdwOrth hxOld
  · rw [heta]
    exact hnov.2
  · intro ex hex
    have hx_in : ex.x ∈ taskInputs task := List.mem_map.mpr ⟨ex, hex, rfl⟩
    have hx_span : InSpan (learnOneTask st task).basis ex.x :=
      extendBasis_covers_all (taskInputs task) st.basis ex.x hx_in
    exact hchain.2.2 ex.x hx_span

/-! ### Theorem 4: Fixed-Dimension Capacity Impossibility Barrier (No `IsSpanning` Needed!) -/

/-- Full-Rank Continual Learning Impossibility (proved directly from `Q.length = d` via Bessel):
Once an orthogonal basis `Q` reaches full dimension `Q.length = d`:
1. ANY zero-forgetting weight `wNew` MUST equal `wPrev` identically (`wNew = wPrev`).
2. Therefore NO zero-forgetting learner can ever correct even a single example `(x, y)`
   that `wPrev` misclassifies. -/
theorem full_rank_continual_impossibility {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (hfull : Q.length = d) (wPrev wNew : Vec d)
    (hretain : ∀ x, InSpan Q x → dot wNew x = dot wPrev x)
    (ex : LabeledExample d)
    (hprevWrong : ex.y * dot wPrev ex.x ≤ 0) :
    wNew = wPrev ∧ ¬ (0 < ex.y * dot wNew ex.x) := by
  have hfrozen : wNew = wPrev := zero_forgetting_full_rank_frozen hQ hfull wPrev wNew hretain
  refine ⟨hfrozen, ?_⟩
  rw [hfrozen]
  grind

end RuntimeLearn.ContinualLearning
