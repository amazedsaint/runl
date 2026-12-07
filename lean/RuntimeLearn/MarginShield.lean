import Std
import RuntimeLearn.RatExtras
import RuntimeLearn.EvidenceGate

/-!
FastWeave Logit Margin Stability & Composite Shielded Fixed-Share Theorem.

Two load-bearing results (zero Mathlib, exact `Rat`):
1. `argmax_stable_under_margin`: Exact rational FastWeave logit margin stability.
   If top-1 logit `z i*` beats every `z j` (`j ≠ i*`) by at least `μ > 0`, and
   every coordinate perturbation satisfies `|δ k| < μ / 2`, then `i*` remains the
   strict unique argmax of `z + δ`.
2. `shielded_fixed_share_base_floor`: Composite predictable-subsequence theorem
   fusing `MarginShield` with `EvidenceGate`. When a causal margin shield skips
   Fixed-Share updates on high-margin tokens (emitting `p_t(eBase)` directly),
   the cumulative likelihood over ALL `T` tokens satisfies:
     `w_0(eBase) * (1 - alpha)^(n_u - 1) * L_T(eBase) ≤ M_T^shielded`
   where `n_u ≤ T` is ONLY the number of UNSHIELDED tokens (and exact equality
   with `0` regret when `n_u = 0`).
-/

namespace RuntimeLearn.MarginShield

open RuntimeLearn.RatExtras
open RuntimeLearn.EvidenceGate

/-- Rational absolute value bound `|x| < b` expressed as `-b < x ∧ x < b`. -/
def absLt (x b : Rat) : Prop := -b < x ∧ x < b

/-- FastWeave Exact Logit Margin Stability Theorem:
If `iStar` has top-1 margin at least `μ` over every competitor `j ≠ iStar`, and
perturbation `δ` satisfies `|δ k| < μ / 2` for all `k`, then `iStar` stays the
strict unique argmax after adding `δ`. -/
theorem argmax_stable_under_margin {V : Nat} (z δ : Fin V → Rat)
    (iStar : Fin V) (μ : Rat)
    (hmargin : ∀ j : Fin V, j ≠ iStar → μ ≤ z iStar - z j)
    (hpert : ∀ k : Fin V, absLt (δ k) (μ / 2)) :
    ∀ j : Fin V, j ≠ iStar → z j + δ j < z iStar + δ iStar := by
  intro j hj
  have hm := hmargin j hj
  have hi := (hpert iStar).1
  have hjp := (hpert j).2
  have htwo : μ / 2 + μ / 2 = μ := by
    rw [Rat.div_def, ← Rat.mul_add]
    have h1 : (2 : Rat)⁻¹ + (2 : Rat)⁻¹ = 1 := by
      have : (2 : Rat) ≠ 0 := by decide
      have hmul : (2 : Rat) * ((2 : Rat)⁻¹ + (2 : Rat)⁻¹) = (2 : Rat) * 1 := by
        rw [Rat.mul_add, Rat.mul_inv_cancel 2 this]
        grind
      have hinv := congrArg ((2 : Rat)⁻¹ * ·) hmul
      rw [← Rat.mul_assoc, ← Rat.mul_assoc, Rat.inv_mul_cancel 2 this, Rat.one_mul, Rat.one_mul] at hinv
      exact hinv
    rw [h1, Rat.mul_one]
  grind

/-- A single step in a margin-shielded Fixed-Share stream:
`shielded = true` means the causal prefix margin exceeded `τ_conf`, so the
shield emits `p eBase` directly and does NOT advance the Fixed-Share state. -/
structure ShieldedStep (E : Nat) where
  shielded : Bool
  p : Fin E → Rat

/-- Cumulative likelihood of the margin-shielded Fixed-Share mixture over all steps. -/
def shieldedCumLikelihood {E : Nat} (alpha : Rat) (eBase : Fin E) :
    (Fin E → Rat) → List (ShieldedStep E) → Rat
  | _, [] => 1
  | w, s :: rest =>
    if s.shielded then
      s.p eBase * shieldedCumLikelihood alpha eBase w rest
    else
      mixLikelihood w s.p * shieldedCumLikelihood alpha eBase (fixedShareStep alpha w s.p) rest

/-- Product of `eBase`'s likelihoods strictly over the shielded steps. -/
def shieldedBaseProd {E : Nat} (eBase : Fin E) : List (ShieldedStep E) → Rat
  | [] => 1
  | s :: rest =>
    if s.shielded then
      s.p eBase * shieldedBaseProd eBase rest
    else
      shieldedBaseProd eBase rest

/-- Extract the likelihood vectors of strictly the unshielded steps. -/
def unshieldedLikelihoods {E : Nat} : List (ShieldedStep E) → List (Fin E → Rat)
  | [] => []
  | s :: rest =>
    if s.shielded then
      unshieldedLikelihoods rest
    else
      s.p :: unshieldedLikelihoods rest

/-- Exact factorization: the cumulative shielded mixture likelihood equals the
product of `eBase` on shielded tokens times the plain Fixed-Share cumulative
likelihood on ONLY the unshielded subsequence. -/
theorem shielded_factorization {E : Nat} (alpha : Rat) (eBase : Fin E) :
    ∀ (steps : List (ShieldedStep E)) (w : Fin E → Rat),
      shieldedCumLikelihood alpha eBase w steps =
        shieldedBaseProd eBase steps *
          cumMixLikelihood alpha w (unshieldedLikelihoods steps)
  | [], _ => by simp [shieldedCumLikelihood, shieldedBaseProd, unshieldedLikelihoods, cumMixLikelihood]
  | s :: rest, w => by
    simp only [shieldedCumLikelihood, shieldedBaseProd, unshieldedLikelihoods]
    cases hs : s.shielded
    · -- unshielded
      simp only [Bool.false_eq_true, ↓reduceIte, cumMixLikelihood]
      rw [shielded_factorization alpha eBase rest (fixedShareStep alpha w s.p)]
      grind
    · -- shielded
      simp only [↓reduceIte]
      rw [shielded_factorization alpha eBase rest w]
      grind

/-- Exact factorization of `eBase`'s cumulative likelihood into shielded × unshielded steps. -/
theorem base_likelihood_factorization {E : Nat} (eBase : Fin E) :
    ∀ (steps : List (ShieldedStep E)),
      expertCumLikelihood eBase (steps.map (·.p)) =
        shieldedBaseProd eBase steps *
          expertCumLikelihood eBase (unshieldedLikelihoods steps)
  | [] => by simp [expertCumLikelihood, shieldedBaseProd, unshieldedLikelihoods]
  | s :: rest => by
    simp only [List.map_cons, expertCumLikelihood, shieldedBaseProd, unshieldedLikelihoods]
    cases hs : s.shielded
    · simp only [Bool.false_eq_true, ↓reduceIte, expertCumLikelihood]
      rw [base_likelihood_factorization eBase rest]
      grind
    · simp only [↓reduceIte]
      rw [base_likelihood_factorization eBase rest]
      grind

theorem shieldedBaseProd_nonneg {E : Nat} (eBase : Fin E) :
    ∀ (steps : List (ShieldedStep E)),
      (∀ s ∈ steps, PosLikelihoods s.p) → 0 ≤ shieldedBaseProd eBase steps
  | [], _ => by simp [shieldedBaseProd]; grind
  | s :: rest, h => by
    simp only [shieldedBaseProd]
    cases s.shielded
    · exact shieldedBaseProd_nonneg eBase rest (fun x hx => h x (by simp [hx]))
    · exact Rat.mul_nonneg (rat_le_of_lt (h s (by simp) eBase))
        (shieldedBaseProd_nonneg eBase rest (fun x hx => h x (by simp [hx])))

theorem unshielded_pos {E : Nat} :
    ∀ (steps : List (ShieldedStep E)),
      (∀ s ∈ steps, PosLikelihoods s.p) →
      ∀ p ∈ unshieldedLikelihoods steps, PosLikelihoods p
  | [], _, _, hp => by simp [unshieldedLikelihoods] at hp
  | s :: rest, h, p, hp => by
    simp only [unshieldedLikelihoods] at hp
    cases hs : s.shielded
    · simp only [hs, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hp
      rcases hp with rfl | hmem
      · exact h s (by simp)
      · exact unshielded_pos rest (fun x hx => h x (by simp [hx])) p hmem
    · simp only [hs, ↓reduceIte] at hp
      exact unshielded_pos rest (fun x hx => h x (by simp [hx])) p hp

/-- Case 1 (All tokens shielded, `n_u = 0`): Exact ZERO regret — shielded cumulative
likelihood equals `eBase`'s cumulative likelihood identically. -/
theorem shielded_all_zero_regret {E : Nat} (alpha : Rat) (eBase : Fin E)
    (w : Fin E → Rat) (steps : List (ShieldedStep E))
    (hall : unshieldedLikelihoods steps = []) :
    shieldedCumLikelihood alpha eBase w steps =
      expertCumLikelihood eBase (steps.map (·.p)) := by
  rw [shielded_factorization, base_likelihood_factorization, hall]
  simp [cumMixLikelihood, expertCumLikelihood]

/-- Case 2 (Composite Predictable-Subsequence Theorem, `n_u ≥ 1`):
When a causal margin shield skips Fixed-Share on shielded tokens, the cumulative
mixture likelihood over ALL `T` tokens satisfies:
```
  w_0(eBase) * (1 - alpha)^(n_u - 1) * L_T(eBase) ≤ M_T^shielded
```
tightening the linear-in-`T` Fixed-Share exponent from `T - 1` down to `n_u - 1`
(counting ONLY unshielded tokens). -/
theorem shielded_fixed_share_base_floor {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1)
    (eBase : Fin E) (steps : List (ShieldedStep E))
    {w : Fin E → Rat} (hw : OnSimplex w)
    (hpos : ∀ s ∈ steps, PosLikelihoods s.p)
    (hnu : 0 < (unshieldedLikelihoods steps).length) :
    w eBase * ratPow (1 - alpha) ((unshieldedLikelihoods steps).length - 1) *
        expertCumLikelihood eBase (steps.map (·.p)) ≤
      shieldedCumLikelihood alpha eBase w steps := by
  have hun_pos := unshielded_pos steps hpos
  have hs_nn := shieldedBaseProd_nonneg eBase steps hpos
  rw [shielded_factorization, base_likelihood_factorization]
  cases hun : unshieldedLikelihoods steps with
  | nil =>
    rw [hun] at hnu
    simp at hnu
  | cons p0 ps =>
    have hp0 : PosLikelihoods p0 := hun_pos p0 (by rw [hun]; simp)
    have hps : ∀ p ∈ ps, PosLikelihoods p := fun p hp => hun_pos p (by rw [hun]; simp [hp])
    have hfloor := fixed_share_base_floor hE ha0 ha1 eBase p0 ps hw hp0 hps
    have hmul := rat_mul_le_mul_of_nonneg_left hfloor hs_nn
    simp only [List.length_cons, Nat.add_sub_cancel]
    have hlhs :
        w eBase * ratPow (1 - alpha) ps.length *
            (shieldedBaseProd eBase steps * expertCumLikelihood eBase (p0 :: ps)) =
          shieldedBaseProd eBase steps *
            (w eBase * ratPow (1 - alpha) ps.length * expertCumLikelihood eBase (p0 :: ps)) := by
      grind
    rw [hlhs]
    exact hmul

end RuntimeLearn.MarginShield
