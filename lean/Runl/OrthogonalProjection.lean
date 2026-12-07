import Std
import Runl.RatExtras

/-!
Exact Rational Orthogonal Subspace Projection & Continual Zero Forgetting.

Defines exact inner products, squared norms, orthogonal bases, and the exact
rational Gram–Schmidt projector `projOrth Q v` onto `Q^⊥` in `Fin d → Rat`,
with zero Mathlib and zero floating-point approximations.

Key Theorems:
1. `projOrth_dot_basis`: `⟨projOrth Q v, q⟩ = 0` for every `q ∈ Q`.
2. `projOrth_dot_span`: `⟨projOrth Q v, x⟩ = 0` for every `x ∈ InSpan Q`.
3. `dot_projOrth_of_orth`: If `u ∈ Q^⊥`, then `⟨u, x⟩ = ⟨u, projOrth Q x⟩` for all `x`.
4. `continual_zero_forgetting`: Adding any update in `Q^⊥` (or `projOrth Q raw`)
   preserves exact predictions `⟨w_next, x⟩ = ⟨w_prev, x⟩` on ALL prior task
   inputs `x ∈ InSpan Q`.
5. `gram_schmidt_extends_orth_basis`: Appending a nonzero residual `r = projOrth Q u`
   yields a strictly larger valid orthogonal basis `r :: Q`.
6. `bessel_inequality`, `orthBasis_length_le_dim`, `projOrth_zero_of_full_rank`,
   `zero_forgetting_full_rank_frozen`: Once `Q` reaches full rank `Q.length = d`,
   `projOrth Q v = 0` identically and any zero-forgetting update is frozen.
-/

namespace Runl.OrthogonalProjection

open Runl.RatExtras

/-- Vector in `ℚ^d`. -/
abbrev Vec (d : Nat) := Fin d → Rat

def vZero {d : Nat} : Vec d := fun _ => 0
def vAdd {d : Nat} (u v : Vec d) : Vec d := fun i => u i + v i
def vSub {d : Nat} (u v : Vec d) : Vec d := fun i => u i - v i
def vScale {d : Nat} (c : Rat) (v : Vec d) : Vec d := fun i => c * v i

/-- Exact rational inner product `⟨u, v⟩ = ∑_i u_i v_i`. -/
def dot {d : Nat} (u v : Vec d) : Rat :=
  finSum (fun i => u i * v i)

/-- Exact rational squared Euclidean norm `‖v‖² = ⟨v, v⟩`. -/
def normSq {d : Nat} (v : Vec d) : Rat :=
  dot v v

theorem dot_comm {d : Nat} (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  exact finSum_congr (fun i => Rat.mul_comm (u i) (v i))

theorem dot_zero_left {d : Nat} (v : Vec d) : dot vZero v = 0 := by
  unfold dot vZero
  rw [finSum_congr (fun i => Rat.zero_mul (v i)), finSum_const, Rat.mul_zero]

theorem dot_zero_right {d : Nat} (u : Vec d) : dot u vZero = 0 := by
  rw [dot_comm, dot_zero_left]

theorem dot_add_left {d : Nat} (u v w : Vec d) : dot (vAdd u v) w = dot u w + dot v w := by
  unfold dot vAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => Rat.add_mul (u i) (v i) (w i))

theorem dot_add_right {d : Nat} (u v w : Vec d) : dot u (vAdd v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_sub_left {d : Nat} (u v w : Vec d) : dot (vSub u v) w = dot u w - dot v w := by
  have h : vAdd (vSub u v) v = u := by
    funext i; unfold vAdd vSub; grind
  have hdot := dot_add_left (vSub u v) v w
  rw [h] at hdot
  grind

theorem dot_sub_right {d : Nat} (u v w : Vec d) : dot u (vSub v w) = dot u v - dot u w := by
  rw [dot_comm, dot_sub_left, dot_comm v u, dot_comm w u]

theorem dot_scale_left {d : Nat} (c : Rat) (u v : Vec d) : dot (vScale c u) v = c * dot u v := by
  unfold dot vScale
  rw [← finSum_mul_left]
  exact finSum_congr (fun i => Rat.mul_assoc c (u i) (v i))

theorem dot_scale_right {d : Nat} (c : Rat) (u v : Vec d) : dot u (vScale c v) = c * dot u v := by
  rw [dot_comm, dot_scale_left, dot_comm]

theorem normSq_nonneg {d : Nat} (v : Vec d) : 0 ≤ normSq v := by
  unfold normSq dot
  apply finSum_nonneg
  intro i
  by_cases h : 0 ≤ v i
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -(v i) := by grind
    have hmul := Rat.mul_nonneg hneg hneg
    have heq : (-(v i)) * (-(v i)) = v i * v i := by grind
    rw [heq] at hmul
    exact hmul

theorem normSq_eq_zero_iff {d : Nat} (v : Vec d) : normSq v = 0 ↔ v = vZero := by
  constructor
  · intro hzero
    funext i
    have hsq_nonneg : ∀ j : Fin d, 0 ≤ v j * v j := by
      intro j
      by_cases h : 0 ≤ v j
      · exact Rat.mul_nonneg h h
      · have hneg : 0 ≤ -(v j) := by grind
        have hmul := Rat.mul_nonneg hneg hneg
        have heq : (-(v j)) * (-(v j)) = v j * v j := by grind
        rw [heq] at hmul
        exact hmul
    have hle : v i * v i ≤ normSq v := single_le_finSum hsq_nonneg i
    rw [hzero] at hle
    have hvi_sq : v i * v i = 0 := Rat.le_antisymm hle (hsq_nonneg i)
    by_cases hvi : v i = 0
    · exact hvi
    · have hpos : 0 < v i * v i := by
        by_cases hp : 0 < v i
        · exact Rat.mul_pos hp hp
        · have hn : 0 < -(v i) := by grind
          have hmul := Rat.mul_pos hn hn
          have heq : (-(v i)) * (-(v i)) = v i * v i := by grind
          rw [heq] at hmul
          exact hmul
      grind
  · intro hv
    subst hv
    exact dot_zero_left vZero

theorem normSq_add {d : Nat} (u v : Vec d) :
    normSq (vAdd u v) = normSq u + 2 * dot u v + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u]
  grind

theorem normSq_sub {d : Nat} (u v : Vec d) :
    normSq (vSub u v) = normSq u - 2 * dot u v + normSq v := by
  unfold normSq
  rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_comm v u]
  grind

theorem normSq_scale {d : Nat} (c : Rat) (v : Vec d) :
    normSq (vScale c v) = (c * c) * normSq v := by
  unfold normSq
  rw [dot_scale_left, dot_scale_right]
  grind

/-- Pairwise orthogonal basis of nonzero vectors in `ℚ^d`. -/
inductive IsOrthBasis {d : Nat} : List (Vec d) → Prop where
  | nil : IsOrthBasis []
  | cons (q : Vec d) (qs : List (Vec d)) :
      0 < normSq q →
      (∀ b ∈ qs, dot q b = 0) →
      IsOrthBasis qs →
      IsOrthBasis (q :: qs)

/-- Membership in the linear span of a list of vectors `Q`. -/
inductive InSpan {d : Nat} (Q : List (Vec d)) : Vec d → Prop where
  | zero : InSpan Q vZero
  | add_scaled (c : Rat) (q x : Vec d) : q ∈ Q → InSpan Q x → InSpan Q (vAdd (vScale c q) x)

/-- Orthogonality to every vector in `Q`. -/
def IsOrthTo {d : Nat} (Q : List (Vec d)) (v : Vec d) : Prop :=
  ∀ q ∈ Q, dot v q = 0

/-- Exact rational orthogonal projection component onto `span(Q)`:
`projSpan Q v = ∑_{q ∈ Q} (⟨v, q⟩ / ‖q‖²) * q`. -/
def projSpan {d : Nat} : List (Vec d) → Vec d → Vec d
  | [], _ => vZero
  | q :: qs, v => vAdd (vScale (dot v q / normSq q) q) (projSpan qs v)

/-- Exact rational orthogonal projector onto `Q^⊥`:
`projOrth Q v = v - projSpan Q v`. -/
def projOrth {d : Nat} (Q : List (Vec d)) (v : Vec d) : Vec d :=
  vSub v (projSpan Q v)

theorem projSpan_in_span {d : Nat} (Q : List (Vec d)) (v : Vec d) :
    InSpan Q (projSpan Q v) := by
  have hmono : ∀ {A B : List (Vec d)} {x : Vec d},
      (∀ q ∈ A, q ∈ B) → InSpan A x → InSpan B x := by
    intro A B x hsub hx
    induction hx with
    | zero => exact .zero
    | add_scaled c q y hq _ ih => exact .add_scaled c q y (hsub q hq) ih
  induction Q with
  | nil => exact .zero
  | cons q qs ih =>
    exact .add_scaled (dot v q / normSq q) q (projSpan qs v) (by simp)
      (hmono (fun b hb => by simp [hb]) ih)

theorem dot_eq_zero_of_orth_span {d : Nat} {Q : List (Vec d)} {v : Vec d}
    (horth : IsOrthTo Q v) {x : Vec d} (hx : InSpan Q x) :
    dot v x = 0 := by
  induction hx with
  | zero => exact dot_zero_right v
  | add_scaled c q y hq _ ih =>
    rw [dot_add_right, dot_scale_right, horth q hq, ih]
    grind

theorem dot_projSpan_basis {d : Nat} :
    ∀ {Q : List (Vec d)}, IsOrthBasis Q → ∀ (v : Vec d) (b : Vec d),
      b ∈ Q → dot (projSpan Q v) b = dot v b
  | [], _, _, _, hb => by simp at hb
  | q :: qs, .cons _ _ hqpos hqorth hqs, v, b, hb => by
    simp only [projSpan, dot_add_left, dot_scale_left]
    rcases List.mem_cons.mp hb with rfl | hmem
    · have hrest : dot (projSpan qs v) b = 0 := by
        have horth_b : IsOrthTo qs b := fun x hx => hqorth x hx
        rw [dot_comm]
        exact dot_eq_zero_of_orth_span horth_b (projSpan_in_span qs v)
      rw [hrest, Rat.add_zero]
      change (dot v b / normSq b) * normSq b = dot v b
      have hne : normSq b ≠ 0 := Rat.ne_of_gt hqpos
      rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel (normSq b) hne, Rat.mul_one]
    · have hqb : dot q b = 0 := hqorth b hmem
      rw [hqb, Rat.mul_zero, Rat.zero_add]
      exact dot_projSpan_basis hqs v b hmem

/-- Theorem A1: `projOrth Q v` is strictly orthogonal to every basis vector `q ∈ Q`. -/
theorem projOrth_dot_basis {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q) (v : Vec d) :
    IsOrthTo Q (projOrth Q v) := by
  intro b hb
  unfold projOrth
  rw [dot_sub_left, dot_projSpan_basis hQ v b hb]
  grind

/-- Theorem A2: `projOrth Q v` is strictly orthogonal to EVERY vector in `span(Q)`. -/
theorem projOrth_dot_span {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q)
    (v : Vec d) {x : Vec d} (hx : InSpan Q x) :
    dot (projOrth Q v) x = 0 :=
  dot_eq_zero_of_orth_span (projOrth_dot_basis hQ v) hx

/-- Key Orthogonality Identity: If `u ∈ Q^⊥`, then `⟨u, x⟩ = ⟨u, projOrth Q x⟩` for ALL `x`. -/
theorem dot_projOrth_of_orth {d : Nat} {Q : List (Vec d)} {u : Vec d}
    (hu : IsOrthTo Q u) (x : Vec d) :
    dot u (projOrth Q x) = dot u x := by
  unfold projOrth
  rw [dot_sub_right, dot_eq_zero_of_orth_span hu (projSpan_in_span Q x)]
  grind

theorem isOrthTo_zero {d : Nat} (Q : List (Vec d)) : IsOrthTo Q vZero :=
  fun q _ => dot_zero_left q

theorem isOrthTo_add {d : Nat} {Q : List (Vec d)} {u v : Vec d}
    (hu : IsOrthTo Q u) (hv : IsOrthTo Q v) : IsOrthTo Q (vAdd u v) := by
  intro q hq
  rw [dot_add_left, hu q hq, hv q hq, Rat.add_zero]

theorem isOrthTo_sub {d : Nat} {Q : List (Vec d)} {u v : Vec d}
    (hu : IsOrthTo Q u) (hv : IsOrthTo Q v) : IsOrthTo Q (vSub u v) := by
  intro q hq
  rw [dot_sub_left, hu q hq, hv q hq]
  grind

theorem isOrthTo_scale {d : Nat} {Q : List (Vec d)} {c : Rat} {u : Vec d}
    (hu : IsOrthTo Q u) : IsOrthTo Q (vScale c u) := by
  intro q hq
  rw [dot_scale_left, hu q hq, Rat.mul_zero]

/-- Theorem A3 (Continual Zero Forgetting):
Updating `w_prev` by ANY increment `dw ∈ Q^⊥` preserves exact predictions
`⟨w_prev + dw, x⟩ = ⟨w_prev, x⟩` on EVERY input `x ∈ InSpan Q` of ALL prior tasks. -/
theorem continual_zero_forgetting {d : Nat} {Q : List (Vec d)}
    (wPrev dw : Vec d) (hdw : IsOrthTo Q dw)
    {x : Vec d} (hx : InSpan Q x) :
    dot (vAdd wPrev dw) x = dot wPrev x := by
  rw [dot_add_left, dot_eq_zero_of_orth_span hdw hx, Rat.add_zero]

/-- Theorem A4 (Gram–Schmidt Basis Extension):
If a new task feature `u` has nonzero orthogonal residual `r = projOrth Q u`,
prepending `r` yields a valid extended orthogonal basis `r :: Q`. -/
theorem gram_schmidt_extends_orth_basis {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (u : Vec d) (hpos : 0 < normSq (projOrth Q u)) :
    IsOrthBasis (projOrth Q u :: Q) :=
  .cons (projOrth Q u) Q hpos (projOrth_dot_basis hQ u) hQ

theorem inSpan_mono {d : Nat} {A B : List (Vec d)} {x : Vec d}
    (hsub : ∀ q ∈ A, q ∈ B) (hx : InSpan A x) : InSpan B x := by
  induction hx with
  | zero => exact .zero
  | add_scaled c q y hq _ ih => exact .add_scaled c q y (hsub q hq) ih

/-- Span inclusion after Gram–Schmidt step: `u` ALWAYS lies in `InSpan (projOrth Q u :: Q)`
(because `u = 1 · projOrth Q u + projSpan Q u`). -/
theorem mem_span_extend {d : Nat} (Q : List (Vec d)) (u : Vec d) :
    InSpan (projOrth Q u :: Q) u := by
  have heq : vAdd (vScale 1 (projOrth Q u)) (projSpan Q u) = u := by
    funext i; unfold vAdd vScale projOrth vSub; grind
  have hmem : InSpan (projOrth Q u :: Q) (vAdd (vScale 1 (projOrth Q u)) (projSpan Q u)) :=
    .add_scaled 1 (projOrth Q u) (projSpan Q u) (by simp)
      (inSpan_mono (fun b hb => by simp [hb]) (projSpan_in_span Q u))
  rwa [heq] at hmem

/-- If `normSq (projOrth Q u) = 0`, then `u` is ALREADY in `InSpan Q`. -/
theorem mem_span_of_projOrth_zero {d : Nat} (Q : List (Vec d)) (u : Vec d)
    (hzero : normSq (projOrth Q u) = 0) : InSpan Q u := by
  have hr : projOrth Q u = vZero := (normSq_eq_zero_iff _).mp hzero
  have heq : u = projSpan Q u := by
    funext i
    have hi : projOrth Q u i = 0 := by rw [hr]; rfl
    unfold projOrth vSub at hi
    grind
  rw [heq]
  exact projSpan_in_span Q u

/-- Append a single vector `u` to an orthogonal basis via exact Gram–Schmidt
(no-op if `u ∈ InSpan Q`). -/
def gramSchmidtStep {d : Nat} (Q : List (Vec d)) (u : Vec d) : List (Vec d) :=
  let r := projOrth Q u
  if 0 < normSq r then r :: Q else Q

theorem gramSchmidtStep_preserves_basis {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (u : Vec d) : IsOrthBasis (gramSchmidtStep Q u) := by
  unfold gramSchmidtStep; dsimp only
  split
  · rename_i hpos; exact gram_schmidt_extends_orth_basis hQ u hpos
  · exact hQ

theorem gramSchmidtStep_subset {d : Nat} (Q : List (Vec d)) (u : Vec d) :
    ∀ q ∈ Q, q ∈ gramSchmidtStep Q u := by
  intro q hq
  unfold gramSchmidtStep; dsimp only
  split
  · simp [hq]
  · exact hq

theorem gramSchmidtStep_covers {d : Nat} (Q : List (Vec d)) (u : Vec d) :
    InSpan (gramSchmidtStep Q u) u := by
  unfold gramSchmidtStep; dsimp only
  split
  · exact mem_span_extend Q u
  · rename_i hnotpos
    have hnn := normSq_nonneg (projOrth Q u)
    have hzero : normSq (projOrth Q u) = 0 := by grind
    exact mem_span_of_projOrth_zero Q u hzero

/-- Run exact Gram–Schmidt over a list of task feature vectors `xs` to protect them all. -/
def extendBasis {d : Nat} (Q : List (Vec d)) : List (Vec d) → List (Vec d)
  | [] => Q
  | u :: rest => extendBasis (gramSchmidtStep Q u) rest

theorem extendBasis_preserves_basis {d : Nat} :
    ∀ (xs : List (Vec d)) {Q : List (Vec d)}, IsOrthBasis Q → IsOrthBasis (extendBasis Q xs)
  | [], _, hQ => hQ
  | u :: rest, _, hQ =>
    extendBasis_preserves_basis rest (gramSchmidtStep_preserves_basis hQ u)

theorem extendBasis_subset {d : Nat} :
    ∀ (xs : List (Vec d)) (Q : List (Vec d)) (q : Vec d), q ∈ Q → q ∈ extendBasis Q xs
  | [], _, _, hq => hq
  | u :: rest, Q, q, hq =>
    extendBasis_subset rest (gramSchmidtStep Q u) q (gramSchmidtStep_subset Q u q hq)

theorem extendBasis_covers_all {d : Nat} :
    ∀ (xs : List (Vec d)) (Q : List (Vec d)),
      ∀ x ∈ xs, InSpan (extendBasis Q xs) x
  | [], _, _, hx => by simp at hx
  | u :: rest, Q, x, hx => by
    rcases List.mem_cons.mp hx with hux | hmem
    · subst hux
      exact inSpan_mono (extendBasis_subset rest (gramSchmidtStep Q x)) (gramSchmidtStep_covers Q x)
    · exact extendBasis_covers_all rest (gramSchmidtStep Q u) x hmem

/-- Exact Pythagorean Decomposition: `‖v‖² = ‖projOrth Q v‖² + ‖projSpan Q v‖²`. -/
theorem pythagoras_projOrth {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q) (v : Vec d) :
    normSq v = normSq (projOrth Q v) + normSq (projSpan Q v) := by
  have hv : vAdd (projOrth Q v) (projSpan Q v) = v := by
    funext i; unfold vAdd projOrth vSub; grind
  have hcross : dot (projOrth Q v) (projSpan Q v) = 0 :=
    projOrth_dot_span hQ v (projSpan_in_span Q v)
  have hadd := normSq_add (projOrth Q v) (projSpan Q v)
  rw [hv, hcross] at hadd
  grind

/-- Non-Expansiveness of Orthogonal Projection: `‖projOrth Q v‖² ≤ ‖v‖²`
(allows bounding `R²` directly from raw input norm `‖x‖²`). -/
theorem projOrth_normSq_le {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q) (v : Vec d) :
    normSq (projOrth Q v) ≤ normSq v := by
  have hpyth := pythagoras_projOrth hQ v
  have hspan_nn := normSq_nonneg (projSpan Q v)
  grind

/-- Explicit squared norm of `projSpan Q v` as sum of squared projections (Bessel sum). -/
def besselSum {d : Nat} : List (Vec d) → Vec d → Rat
  | [], _ => 0
  | q :: qs, v => (dot v q * dot v q) / normSq q + besselSum qs v

theorem normSq_projSpan_eq_besselSum {d : Nat} :
    ∀ {Q : List (Vec d)}, IsOrthBasis Q → ∀ (v : Vec d),
      normSq (projSpan Q v) = besselSum Q v
  | [], _, _ => by simp [projSpan, besselSum, normSq, dot_zero_left]
  | q :: qs, .cons _ _ hqpos hqorth hqs, v => by
    simp only [projSpan, besselSum]
    rw [normSq_add, normSq_scale, dot_scale_left]
    have hcross : dot q (projSpan qs v) = 0 :=
      dot_eq_zero_of_orth_span (fun b hb => hqorth b hb) (projSpan_in_span qs v)
    rw [hcross, normSq_projSpan_eq_besselSum hqs v]
    have hqne : normSq q ≠ 0 := Rat.ne_of_gt hqpos
    have hterm : (dot v q / normSq q) * (dot v q / normSq q) * normSq q =
        (dot v q * dot v q) / normSq q := by
      rw [Rat.div_def, Rat.div_def]
      have hc : (dot v q * (normSq q)⁻¹) * (dot v q * (normSq q)⁻¹) * normSq q =
          (dot v q * dot v q * (normSq q)⁻¹) * ((normSq q)⁻¹ * normSq q) := by grind
      rw [hc, Rat.inv_mul_cancel (normSq q) hqne, Rat.mul_one]
    rw [hterm]
    grind

/-- Exact Rational Bessel Inequality: `∑_{q ∈ Q} ⟨v, q⟩² / ‖q‖² ≤ ‖v‖²`. -/
theorem bessel_inequality {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q) (v : Vec d) :
    besselSum Q v ≤ normSq v := by
  have hpyth := pythagoras_projOrth hQ v
  rw [normSq_projSpan_eq_besselSum hQ v] at hpyth
  have hnn := normSq_nonneg (projOrth Q v)
  grind

/-- Standard basis vector `e_i` in `ℚ^d`. -/
def stdBasis {d : Nat} (i : Fin d) : Vec d :=
  fun j => if j = i then 1 else 0

theorem dot_stdBasis {d : Nat} (i : Fin d) (v : Vec d) :
    dot (stdBasis i) v = v i := by
  unfold dot stdBasis
  have hsum : ∀ (l : List (Fin d)), l.Nodup →
      listSum l (fun j => (if j = i then (1 : Rat) else 0) * v j) =
        if i ∈ l then v i else 0 := by
    intro l hnd
    induction l with
    | nil => simp
    | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      rw [listSum_cons, ih hnd.2]
      by_cases hxi : x = i
      · subst hxi
        have hnot : x ∉ xs := hnd.1
        simp [hnot, Rat.add_zero]
      · have hne : x ≠ i := hxi
        have hne' : i ≠ x := Ne.symm hne
        by_cases hmem : i ∈ xs
        · simp [hne, hmem, Rat.zero_add]
        · simp [hne, hne', hmem, Rat.zero_add]
  rw [finSum_eq_listSum, hsum (List.finRange d) (List.nodup_finRange d)]
  simp [List.mem_finRange]

theorem normSq_stdBasis {d : Nat} (i : Fin d) : normSq (stdBasis i) = 1 := by
  unfold normSq
  rw [dot_stdBasis]
  simp [stdBasis]

theorem finSum_besselSum_stdBasis {d : Nat} :
    ∀ {Q : List (Vec d)}, IsOrthBasis Q →
      finSum (fun i : Fin d => besselSum Q (stdBasis i)) = (Q.length : Rat)
  | [], _ => by
    simp only [besselSum, List.length_nil]
    rw [finSum_const, Rat.mul_zero]
    rfl
  | q :: qs, .cons _ _ hqpos _ hqs => by
    simp only [besselSum, List.length_cons]
    rw [finSum_add, finSum_besselSum_stdBasis hqs]
    have hqne : normSq q ≠ 0 := Rat.ne_of_gt hqpos
    have hfirst : finSum (fun i : Fin d => (dot (stdBasis i) q * dot (stdBasis i) q) / normSq q) = 1 := by
      have hrew : finSum (fun i : Fin d => (dot (stdBasis i) q * dot (stdBasis i) q) / normSq q) =
          finSum (fun i : Fin d => (q i * q i) * (normSq q)⁻¹) :=
        finSum_congr (fun i => by rw [dot_stdBasis, Rat.div_def])
      rw [hrew, finSum_mul_right]
      change normSq q * (normSq q)⁻¹ = 1
      exact Rat.mul_inv_cancel (normSq q) hqne
    rw [hfirst]
    have hcast : ((qs.length + 1 : Nat) : Rat) = (qs.length : Rat) + 1 := by simp [Rat.natCast_add]
    rw [hcast]
    grind

/-- Dimension Bound (proved via Bessel's inequality, ZERO Mathlib!):
Any pairwise orthogonal nonzero basis `Q` in `ℚ^d` has length `Q.length ≤ d`. -/
theorem orthBasis_length_le_dim {d : Nat} {Q : List (Vec d)} (hQ : IsOrthBasis Q) :
    Q.length ≤ d := by
  have hle : finSum (fun i : Fin d => besselSum Q (stdBasis i)) ≤
      finSum (fun i : Fin d => normSq (stdBasis i)) :=
    finSum_le_finSum (fun i => bessel_inequality hQ (stdBasis i))
  rw [finSum_besselSum_stdBasis hQ] at hle
  have hrhs : finSum (fun i : Fin d => normSq (stdBasis i)) = (d : Rat) := by
    rw [finSum_congr (fun i => normSq_stdBasis i), finSum_const, Rat.mul_one]
  rw [hrhs] at hle
  -- Convert `(Q.length : Rat) ≤ (d : Rat)` back to `Q.length ≤ d`
  by_cases h : Q.length ≤ d
  · exact h
  · exfalso
    have hgt : d < Q.length := Nat.lt_of_not_le h
    have hdiff : 0 < Q.length - d := Nat.sub_pos_of_lt hgt
    have hpos : (0 : Rat) < ((Q.length - d : Nat) : Rat) := natCast_pos_rat hdiff
    have hn : d + (Q.length - d) = Q.length := Nat.add_sub_of_le (Nat.le_of_lt hgt)
    have heq : (Q.length : Rat) = (d : Rat) + ((Q.length - d : Nat) : Rat) := by
      rw [← hn]
      simp [Rat.natCast_add]
    grind

/-- Full-Rank Collapse (NO `IsSpanning` hypothesis needed!):
If an orthogonal basis `Q` in `ℚ^d` reaches full rank `Q.length = d`, then
ANY vector orthogonal to `Q` MUST be `vZero` (`IsOrthTo Q v → v = vZero`). -/
theorem orth_to_full_rank_eq_zero {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (hfull : Q.length = d) {v : Vec d} (hv : IsOrthTo Q v) :
    v = vZero := by
  by_cases h0 : normSq v = 0
  · exact (normSq_eq_zero_iff v).mp h0
  · exfalso
    have hnn := normSq_nonneg v
    have hpos : 0 < normSq v := by grind
    have hQ' : IsOrthBasis (v :: Q) := .cons v Q hpos hv hQ
    have hle := orthBasis_length_le_dim hQ'
    simp [hfull] at hle
    omega

/-- Corollary: At full rank `Q.length = d`, `projOrth Q v = 0` identically AND `Q` spans `ℚ^d`! -/
theorem projOrth_zero_of_full_rank {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (hfull : Q.length = d) (v : Vec d) :
    projOrth Q v = vZero :=
  orth_to_full_rank_eq_zero hQ hfull (projOrth_dot_basis hQ v)

theorem full_rank_is_spanning {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (hfull : Q.length = d) : ∀ v : Vec d, InSpan Q v := by
  intro v
  have hzero : normSq (projOrth Q v) = 0 := by
    rw [projOrth_zero_of_full_rank hQ hfull v]
    exact dot_zero_left vZero
  exact mem_span_of_projOrth_zero Q v hzero

/-- Non-Tautological Frozen-Weight Impossibility at Full Rank (`Q.length = d`):
If `Q` is an orthogonal basis of length `d`, ANY updated weight `wNew` that preserves
predictions on `InSpan Q` MUST equal `wPrev` identically (`wNew = wPrev`)! -/
theorem zero_forgetting_full_rank_frozen {d : Nat} {Q : List (Vec d)}
    (hQ : IsOrthBasis Q) (hfull : Q.length = d) (wPrev wNew : Vec d)
    (hretain : ∀ x, InSpan Q x → dot wNew x = dot wPrev x) :
    wNew = wPrev := by
  have hdiff_orth : IsOrthTo Q (vSub wNew wPrev) := by
    intro q hq
    rw [dot_sub_left]
    have hq_span : InSpan Q q := by
      have : q = vAdd (vScale 1 q) vZero := by funext i; unfold vAdd vScale vZero; grind
      rw [this]
      exact .add_scaled 1 q vZero hq .zero
    rw [hretain q hq_span]
    grind
  have hzero := orth_to_full_rank_eq_zero hQ hfull hdiff_orth
  funext i
  have hi : vSub wNew wPrev i = 0 := by rw [hzero]; rfl
  unfold vSub at hi
  grind

end Runl.OrthogonalProjection
