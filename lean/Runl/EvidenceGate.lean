import Std
import Runl.RatExtras

/-!
Exact-rational Bayesian Model Averaging and Herbster–Warmuth Fixed-Share
Evidence Gate.

All inequalities are proved in exact multiplicative (likelihood) form over `Rat`
with zero floating-point rounding and zero transcendental approximations. Taking
`-log` recovers the exact cumulative NLL regret bounds:
- BMA (`alpha = 0`): `Loss_mix ≤ Loss_{e*} + ln(1 / w_0(e*))`
- Fixed-Share (`0 ≤ alpha ≤ 1`, any schedule with `k` switches):
  `Loss_mix ≤ Loss_sched + ln(1 / w_0(e_0)) + (T - 1 - k) ln(1 / (1 - alpha)) + k ln(E / alpha)`
- Base-Branch Floor (`k = 0` on frozen base expert `e_base`):
  `Loss_mix ≤ Loss_base + ln(1 / w_0(e_base)) + (T - 1) ln(1 / (1 - alpha))`
  (bounded linear-in-`T` cost `≈ αT`, tightened to `n_unshielded - 1` when paired with `MarginShield`).
-/

namespace Runl.EvidenceGate

open Runl.RatExtras

/-- A probability vector over `E` experts lies on the simplex. -/
def OnSimplex {E : Nat} (w : Fin E → Rat) : Prop :=
  (∀ e, 0 ≤ w e) ∧ finSum w = 1

/-- Strictly positive expert likelihood vector at a single step. -/
def PosLikelihoods {E : Nat} (p : Fin E → Rat) : Prop :=
  ∀ e, 0 < p e

/-- One-step mixture likelihood `m_t = ∑_e w_t(e) * p_t(e)`. -/
def mixLikelihood {E : Nat} (w p : Fin E → Rat) : Rat :=
  finSum (fun e => w e * p e)

/-- Exact Bayes posterior `v_t(e) = w_t(e) * p_t(e) / m_t`. -/
def bayesPosterior {E : Nat} (w p : Fin E → Rat) : Fin E → Rat :=
  let m := mixLikelihood w p
  fun e => (w e * p e) / m

/-- Herbster–Warmuth Fixed-Share weight update:
`w_{t+1}(e) = (1 - alpha) * v_t(e) + alpha / E`. -/
def fixedShareStep {E : Nat} (alpha : Rat) (w p : Fin E → Rat) : Fin E → Rat :=
  let v := bayesPosterior w p
  fun e => (1 - alpha) * v e + alpha / (E : Rat)

/-- Cumulative mixture likelihood across a trace of expert likelihood vectors. -/
def cumMixLikelihood {E : Nat} (alpha : Rat) : (Fin E → Rat) → List (Fin E → Rat) → Rat
  | _, [] => 1
  | w, p :: ps => mixLikelihood w p * cumMixLikelihood alpha (fixedShareStep alpha w p) ps

/-- Cumulative likelihood of a fixed expert `e` across a trace. -/
def expertCumLikelihood {E : Nat} (e : Fin E) : List (Fin E → Rat) → Rat
  | [] => 1
  | p :: ps => p e * expertCumLikelihood e ps

/-- Cumulative likelihood of a switching schedule `[(p_0, e_0), ...]`. -/
def scheduleCumLikelihood {E : Nat} : List ((Fin E → Rat) × Fin E) → Rat
  | [] => 1
  | (p, e) :: rest => p e * scheduleCumLikelihood rest

/-- Count adjacent expert switches in a schedule starting from previous expert `prev`. -/
def countSwitches {E : Nat} : Fin E → List ((Fin E → Rat) × Fin E) → Nat
  | _, [] => 0
  | prev, (_, e) :: rest => (if e = prev then 0 else 1) + countSwitches e rest

theorem countSwitches_le_length {E : Nat} :
    ∀ (prev : Fin E) (rest : List ((Fin E → Rat) × Fin E)),
      countSwitches prev rest ≤ rest.length
  | _, [] => Nat.le_refl 0
  | prev, (_, e) :: rest => by
    simp only [countSwitches, List.length_cons]
    have ih := countSwitches_le_length e rest
    split <;> omega

theorem mixLikelihood_pos {E : Nat} {w p : Fin E → Rat}
    (hw : OnSimplex w) (hp : PosLikelihoods p) :
    0 < mixLikelihood w p := by
  have hne : ∃ e : Fin E, 0 < w e := by
    apply Classical.byContradiction
    intro hall
    have hzero : ∀ e : Fin E, w e = 0 := by
      intro e
      have hge := hw.1 e
      have hnotpos : ¬ (0 < w e) := fun h => hall ⟨e, h⟩
      grind
    have hsum : finSum w = 0 := by
      rw [finSum_congr hzero, finSum_const, Rat.mul_zero]
    rw [hw.2] at hsum
    exact (by decide : (1 : Rat) ≠ 0) hsum
  rcases hne with ⟨e0, he0⟩
  unfold mixLikelihood
  exact finSum_pos_of_pos (fun e => Rat.mul_nonneg (hw.1 e) (rat_le_of_lt (hp e)))
    e0 (Rat.mul_pos he0 (hp e0))

theorem bayesPosterior_onSimplex {E : Nat} {w p : Fin E → Rat}
    (hw : OnSimplex w) (hp : PosLikelihoods p) :
    OnSimplex (bayesPosterior w p) := by
  have hm : 0 < mixLikelihood w p := mixLikelihood_pos hw hp
  have hmne : mixLikelihood w p ≠ 0 := Rat.ne_of_gt hm
  refine ⟨?_, ?_⟩
  · intro e
    exact rat_div_nonneg (Rat.mul_nonneg (hw.1 e) (rat_le_of_lt (hp e))) hm
  · unfold bayesPosterior
    have hrewrite :
        finSum (fun e => (w e * p e) / mixLikelihood w p) =
          finSum (fun e => (w e * p e) * (mixLikelihood w p)⁻¹) :=
      finSum_congr (fun e => Rat.div_def (w e * p e) (mixLikelihood w p))
    rw [hrewrite, finSum_mul_right]
    change mixLikelihood w p * (mixLikelihood w p)⁻¹ = 1
    exact Rat.mul_inv_cancel (mixLikelihood w p) hmne

/-- Fixed-Share preserves the probability simplex at every step. -/
theorem fixedShareStep_onSimplex {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) {w p : Fin E → Rat}
    (hw : OnSimplex w) (hp : PosLikelihoods p) :
    OnSimplex (fixedShareStep alpha w p) := by
  have hv := bayesPosterior_onSimplex hw hp
  have hEpos : (0 : Rat) < (E : Rat) := natCast_pos_rat hE
  have hEne : (E : Rat) ≠ 0 := natCast_ne_zero_rat hE
  have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
  refine ⟨?_, ?_⟩
  · intro e
    unfold fixedShareStep
    exact Rat.add_nonneg (Rat.mul_nonneg h1ma (hv.1 e)) (rat_div_nonneg ha0 hEpos)
  · unfold fixedShareStep
    rw [finSum_add, finSum_mul_left, hv.2, Rat.mul_one, finSum_const]
    have hcancel : (E : Rat) * (alpha / (E : Rat)) = alpha := by
      rw [Rat.div_def, Rat.mul_comm alpha (E : Rat)⁻¹, ← Rat.mul_assoc,
          Rat.mul_inv_cancel (E : Rat) hEne, Rat.one_mul]
    rw [hcancel]
    grind

/-- Exact BMA (`alpha = 0`) telescoping identity:
cumulative mixture likelihood equals prior-weighted average of expert cumulative likelihoods. -/
theorem bma_exact_telescoping {E : Nat} (ps : List (Fin E → Rat))
    {w : Fin E → Rat} (hw : OnSimplex w)
    (hps : ∀ p ∈ ps, PosLikelihoods p) :
    cumMixLikelihood 0 w ps = finSum (fun e => w e * expertCumLikelihood e ps) := by
  induction ps generalizing w with
  | nil =>
    simp only [cumMixLikelihood, expertCumLikelihood, Rat.mul_one]
    exact hw.2.symm
  | cons p rest ih =>
    have hp : PosLikelihoods p := hps p (by simp)
    have hrest : ∀ q ∈ rest, PosLikelihoods q := fun q hq => hps q (by simp [hq])
    have hm : 0 < mixLikelihood w p := mixLikelihood_pos hw hp
    have hmne : mixLikelihood w p ≠ 0 := Rat.ne_of_gt hm
    have hv := bayesPosterior_onSimplex hw hp
    have hstep_eq : fixedShareStep 0 w p = bayesPosterior w p := by
      funext e
      unfold fixedShareStep
      rw [Rat.div_def, Rat.zero_mul]
      grind
    simp only [cumMixLikelihood, expertCumLikelihood]
    rw [hstep_eq, ih hv hrest, ← finSum_mul_left]
    apply finSum_congr
    intro e
    unfold bayesPosterior
    rw [Rat.div_def]
    have hc : mixLikelihood w p * (w e * p e * (mixLikelihood w p)⁻¹ * expertCumLikelihood e rest) =
        (w e * p e) * (mixLikelihood w p * (mixLikelihood w p)⁻¹) * expertCumLikelihood e rest := by
      grind
    rw [hc, Rat.mul_inv_cancel (mixLikelihood w p) hmne]
    grind

theorem expertCumLikelihood_nonneg {E : Nat} (e : Fin E) :
    ∀ (ps : List (Fin E → Rat)), (∀ p ∈ ps, PosLikelihoods p) → 0 ≤ expertCumLikelihood e ps
  | [], _ => by simp [expertCumLikelihood]; grind
  | p :: rest, hps =>
    Rat.mul_nonneg (rat_le_of_lt (hps p (by simp) e))
      (expertCumLikelihood_nonneg e rest fun q hq => hps q (by simp [hq]))

/-- Exact BMA zero-harm dominance: for every expert `e*` (including frozen base),
`M_T ≥ w_0(e*) * L_T(e*)`. -/
theorem bma_dominates_every_expert {E : Nat} (ps : List (Fin E → Rat))
    {w : Fin E → Rat} (hw : OnSimplex w)
    (hps : ∀ p ∈ ps, PosLikelihoods p) (eStar : Fin E) :
    w eStar * expertCumLikelihood eStar ps ≤ cumMixLikelihood 0 w ps := by
  rw [bma_exact_telescoping ps hw hps]
  exact single_le_finSum (fun e => Rat.mul_nonneg (hw.1 e) (expertCumLikelihood_nonneg e ps hps)) eStar

theorem scheduleCumLikelihood_nonneg {E : Nat} :
    ∀ (l : List ((Fin E → Rat) × Fin E)),
      (∀ pe ∈ l, PosLikelihoods pe.1) → 0 ≤ scheduleCumLikelihood l
  | [], _ => by simp [scheduleCumLikelihood]; grind
  | (p, e) :: rest, hl =>
    Rat.mul_nonneg (rat_le_of_lt (hl (p, e) (by simp) e))
      (scheduleCumLikelihood_nonneg rest fun y hy => hl y (by simp [hy]))

/-- Main Theorem: Exact multiplicative Herbster–Warmuth `k`-switching Fixed-Share bound.
For any non-empty schedule `(p0, e0) :: rest` of length `T = rest.length + 1` with
`k = countSwitches e0 rest ≤ rest.length` switches,
```
  w_0(e_0) * (1 - alpha)^(T - 1 - k) * (alpha / E)^k * ∏_t p_t(e_t) ≤ M_T
```
with zero floating-point approximation and zero Mathlib dependency. -/
theorem fixed_share_k_switch_bound {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1)
    (p0 : Fin E → Rat) (e0 : Fin E) (rest : List ((Fin E → Rat) × Fin E)) :
    ∀ {w : Fin E → Rat}, OnSimplex w →
      PosLikelihoods p0 →
      (∀ pe ∈ rest, PosLikelihoods pe.1) →
      let k := countSwitches e0 rest
      w e0 * ratPow (1 - alpha) (rest.length - k) * ratPow (alpha / (E : Rat)) k *
        scheduleCumLikelihood ((p0, e0) :: rest) ≤
        cumMixLikelihood alpha w (p0 :: rest.map Prod.fst) := by
  induction rest generalizing p0 e0 with
  | nil =>
    intro w hw hp0 _
    simp only [countSwitches, List.length_nil, Nat.sub_zero, ratPow_zero,
      Rat.mul_one, scheduleCumLikelihood, List.map_nil, cumMixLikelihood]
    unfold mixLikelihood
    exact single_le_finSum (fun e => Rat.mul_nonneg (hw.1 e) (rat_le_of_lt (hp0 e))) e0
  | cons pe1 tail ih =>
    rcases pe1 with ⟨p1, e1⟩
    intro w hw hp0 hrest
    have hp1 : PosLikelihoods p1 := hrest (p1, e1) (by simp)
    have htail : ∀ pe ∈ tail, PosLikelihoods pe.1 := fun pe hpe => hrest pe (by simp [hpe])
    have hw1 : OnSimplex (fixedShareStep alpha w p0) :=
      fixedShareStep_onSimplex hE ha0 ha1 hw hp0
    have hm0 : 0 < mixLikelihood w p0 := mixLikelihood_pos hw hp0
    have hm0ne : mixLikelihood w p0 ≠ 0 := Rat.ne_of_gt hm0
    have hEpos : (0 : Rat) < (E : Rat) := natCast_pos_rat hE
    have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
    have haE : 0 ≤ alpha / (E : Rat) := rat_div_nonneg ha0 hEpos
    have hsched_tail_nonneg : 0 ≤ scheduleCumLikelihood ((p1, e1) :: tail) :=
      scheduleCumLikelihood_nonneg ((p1, e1) :: tail) hrest
    have hIH := ih p1 e1 hw1 hp1 htail
    dsimp only at hIH ⊢
    have hk'_le : countSwitches e1 tail ≤ tail.length := countSwitches_le_length e1 tail
    simp only [List.map_cons, cumMixLikelihood]
    have hmul := rat_mul_le_mul_of_nonneg_left hIH (rat_le_of_lt hm0)
    by_cases heq : e1 = e0
    · -- Stay step: `k = k'`, `(tail.length + 1) - k' = (tail.length - k') + 1`
      have hsw : countSwitches e0 ((p1, e1) :: tail) = countSwitches e1 tail := by
        simp [countSwitches, heq]
      have hsub : (tail.length + 1) - countSwitches e1 tail = (tail.length - countSwitches e1 tail) + 1 := by
        omega
      rw [hsw, List.length_cons, hsub, ratPow_succ]
      have hstep_bound : (1 - alpha) * (w e0 * p0 e0) ≤
          mixLikelihood w p0 * fixedShareStep alpha w p0 e1 := by
        subst heq
        unfold fixedShareStep bayesPosterior
        rw [Rat.mul_add]
        have hterm1 : mixLikelihood w p0 * ((1 - alpha) * (w e1 * p0 e1 / mixLikelihood w p0)) =
            (1 - alpha) * (w e1 * p0 e1) := by
          rw [Rat.div_def]
          have hc : mixLikelihood w p0 * ((1 - alpha) * (w e1 * p0 e1 * (mixLikelihood w p0)⁻¹)) =
              (1 - alpha) * (w e1 * p0 e1) * (mixLikelihood w p0 * (mixLikelihood w p0)⁻¹) := by
            grind
          rw [hc, Rat.mul_inv_cancel (mixLikelihood w p0) hm0ne, Rat.mul_one]
        rw [hterm1]
        have hterm2 : 0 ≤ mixLikelihood w p0 * (alpha / (E : Rat)) :=
          Rat.mul_nonneg (rat_le_of_lt hm0) haE
        grind
      have htail_factor_nonneg :
          0 ≤ ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail) :=
        Rat.mul_nonneg (Rat.mul_nonneg (ratPow_nonneg h1ma _) (ratPow_nonneg haE _)) hsched_tail_nonneg
      have hchain := rat_mul_le_mul_of_nonneg_right hstep_bound htail_factor_nonneg
      have hreassoc :
          mixLikelihood w p0 * fixedShareStep alpha w p0 e1 *
            (ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail)) =
          mixLikelihood w p0 *
            (fixedShareStep alpha w p0 e1 *
              ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail)) := by grind
      rw [hreassoc] at hchain
      refine Rat.le_trans ?_ (Rat.le_trans hchain hmul)
      simp only [scheduleCumLikelihood]
      grind
    · -- Switch step: `k = k' + 1`, `(tail.length + 1) - (k' + 1) = tail.length - k'`
      have hsw : countSwitches e0 ((p1, e1) :: tail) = 1 + countSwitches e1 tail := by
        simp [countSwitches, heq]
      have hsub : (tail.length + 1) - (1 + countSwitches e1 tail) = tail.length - countSwitches e1 tail := by
        omega
      have hpow : ratPow (alpha / (E : Rat)) (1 + countSwitches e1 tail) =
          (alpha / (E : Rat)) * ratPow (alpha / (E : Rat)) (countSwitches e1 tail) := by
        have hcomm : 1 + countSwitches e1 tail = countSwitches e1 tail + 1 := Nat.add_comm 1 _
        rw [hcomm, ratPow_succ]
      rw [hsw, List.length_cons, hsub, hpow]
      have hm_ge : w e0 * p0 e0 ≤ mixLikelihood w p0 :=
        single_le_finSum (fun e => Rat.mul_nonneg (hw.1 e) (rat_le_of_lt (hp0 e))) e0
      have hw1_ge : alpha / (E : Rat) ≤ fixedShareStep alpha w p0 e1 := by
        unfold fixedShareStep
        have hv1 : 0 ≤ (1 - alpha) * bayesPosterior w p0 e1 :=
          Rat.mul_nonneg h1ma ((bayesPosterior_onSimplex hw hp0).1 e1)
        grind
      have hstep_bound : (w e0 * p0 e0) * (alpha / (E : Rat)) ≤
          mixLikelihood w p0 * fixedShareStep alpha w p0 e1 :=
        rat_mul_le_mul_nonneg hm_ge hw1_ge
          (Rat.mul_nonneg (hw.1 e0) (rat_le_of_lt (hp0 e0)))
          (hw1.1 e1)
      have htail_factor_nonneg :
          0 ≤ ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail) :=
        Rat.mul_nonneg (Rat.mul_nonneg (ratPow_nonneg h1ma _) (ratPow_nonneg haE _)) hsched_tail_nonneg
      have hchain := rat_mul_le_mul_of_nonneg_right hstep_bound htail_factor_nonneg
      have hreassoc :
          mixLikelihood w p0 * fixedShareStep alpha w p0 e1 *
            (ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail)) =
          mixLikelihood w p0 *
            (fixedShareStep alpha w p0 e1 *
              ratPow (1 - alpha) (tail.length - countSwitches e1 tail) *
              ratPow (alpha / (E : Rat)) (countSwitches e1 tail) *
              scheduleCumLikelihood ((p1, e1) :: tail)) := by grind
      rw [hreassoc] at hchain
      refine Rat.le_trans ?_ (Rat.le_trans hchain hmul)
      simp only [scheduleCumLikelihood]
      grind

/-- Base-Branch Bounded-Cost Floor Corollary (`k = 0` on the frozen base branch `eBase`):
For any non-empty trace `p0 :: ps` of length `T = ps.length + 1`,
`M_T ≥ w_0(eBase) * (1 - alpha)^(T - 1) * L_T(eBase)`.
Note: in log-loss this is a bounded cost of `ln(1/w_0(eBase)) + (T - 1) ln(1/(1 - alpha)) ≈ αT`
(linear in `T`, NOT zero harm—tune `α ≈ 1/T` or pair with `MarginShield` so the exponent
drops from `T - 1` to `n_unshielded - 1`). -/
theorem fixed_share_base_floor {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1)
    (eBase : Fin E) (p0 : Fin E → Rat) (ps : List (Fin E → Rat))
    {w : Fin E → Rat} (hw : OnSimplex w)
    (hp0 : PosLikelihoods p0) (hps : ∀ p ∈ ps, PosLikelihoods p) :
    w eBase * ratPow (1 - alpha) ps.length * expertCumLikelihood eBase (p0 :: ps) ≤
      cumMixLikelihood alpha w (p0 :: ps) := by
  have hconst_sw : ∀ (l : List (Fin E → Rat)),
      countSwitches eBase (l.map (fun p => (p, eBase))) = 0 := by
    intro l
    induction l with
    | nil => rfl
    | cons p rest ih => simp [countSwitches, ih]
  have hconst_sched : ∀ (l : List (Fin E → Rat)),
      scheduleCumLikelihood (l.map (fun p => (p, eBase))) = expertCumLikelihood eBase l := by
    intro l
    induction l with
    | nil => rfl
    | cons p rest ih => simp [scheduleCumLikelihood, expertCumLikelihood, ih]
  have hmap_fst : ∀ (l : List (Fin E → Rat)), (l.map (fun p => (p, eBase))).map Prod.fst = l := by
    intro l
    induction l with
    | nil => rfl
    | cons p rest ih =>
      simp only [List.map_cons, ih]
  have hbound := fixed_share_k_switch_bound hE ha0 ha1 p0 eBase
    (ps.map (fun p => (p, eBase))) hw hp0 (by
      intro pe hpe
      rcases List.mem_map.mp hpe with ⟨p, hp, rfl⟩
      exact hps p hp)
  dsimp only at hbound
  rw [hconst_sw ps, List.length_map, Nat.sub_zero, ratPow_zero, Rat.mul_one, hmap_fst ps] at hbound
  have hsched_eq : scheduleCumLikelihood ((p0, eBase) :: ps.map (fun p => (p, eBase))) =
      expertCumLikelihood eBase (p0 :: ps) := by
    simp [scheduleCumLikelihood, expertCumLikelihood, hconst_sched]
  rw [hsched_eq] at hbound
  exact hbound

/-! ### Multi-Window Floor-Grid Requantization & Circuit-Breaker Fallback -/

/-- Exact floor-grid checkpoint requantization matching `FixedShareEvidenceGate.requantize_checkpoint`.
Non-base experts are floored onto the integer grid `1 / D`, and the base expert `eBase` absorbs the remainder. -/
def requantizeWeights {E : Nat} (D : Nat) (eBase : Fin E) (w : Fin E → Rat) : Fin E → Rat :=
  let nonBase : Fin E → Rat := fun e =>
    if e = eBase then 0 else ((w e * (D : Rat)).floor : Rat) / (D : Rat)
  fun e => if e = eBase then 1 - finSum nonBase else nonBase e

/-- Helper: floor of a non-negative rational is non-negative as a rational. -/
private theorem floor_nonneg_rat {x : Rat} (hx : 0 ≤ x) : (0 : Rat) ≤ (x.floor : Rat) := by
  have h0 : (0 : Int) ≤ x.floor := Rat.le_floor_iff.mpr (by simpa using hx)
  exact Rat.intCast_nonneg.mpr h0

/-- Requantization never decreases the baseline expert weight (`w eBase ≤ w' eBase`). -/
theorem requantizeWeights_base_ge {E : Nat} (hE : 0 < E) {D : Nat} (hDE : E ≤ D)
    (eBase : Fin E) {w : Fin E → Rat} (hw : OnSimplex w) :
    w eBase ≤ requantizeWeights D eBase w eBase := by
  have hDpos : (0 : Rat) < (D : Rat) := natCast_pos_rat (Nat.lt_of_lt_of_le hE hDE)
  have hDne : (D : Rat) ≠ 0 := Rat.ne_of_gt hDpos
  unfold requantizeWeights
  simp only [ite_true]
  let nonBase : Fin E → Rat := fun e =>
    if e = eBase then 0 else ((w e * (D : Rat)).floor : Rat) / (D : Rat)
  let baseDrop : Fin E → Rat := fun e => if e = eBase then 0 else w e
  have hle : ∀ e : Fin E, nonBase e ≤ baseDrop e := by
    intro e
    by_cases h : e = eBase
    · simp [nonBase, baseDrop, h]
    · simp only [nonBase, baseDrop, h, ite_false]
      have hfl : ((w e * (D : Rat)).floor : Rat) ≤ w e * (D : Rat) := Rat.floor_le (w e * (D : Rat))
      have hdiv := rat_div_le_div_of_pos hfl hDpos
      have hcancel : (w e * (D : Rat)) / (D : Rat) = w e := by
        rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel (D : Rat) hDne, Rat.mul_one]
      rw [hcancel] at hdiv
      exact hdiv
  have hsum_le : finSum nonBase ≤ finSum baseDrop := finSum_le_finSum hle
  have hsplit : finSum w = finSum (fun e => (if e = eBase then w eBase else 0) + baseDrop e) := by
    apply finSum_congr
    intro e
    by_cases h : e = eBase
    · subst h; simp [baseDrop, Rat.add_zero]
    · simp [baseDrop, h, Rat.zero_add]
  rw [finSum_add, finSum_single] at hsplit
  have hdrop : finSum baseDrop = 1 - w eBase := by
    rw [hw.2] at hsplit
    grind
  grind

/-- Exact floor-grid checkpoint requantization preserves the probability simplex. -/
theorem requantizeWeights_onSimplex {E : Nat} (hE : 0 < E) {D : Nat} (hDE : E ≤ D)
    (eBase : Fin E) {w : Fin E → Rat} (hw : OnSimplex w) :
    OnSimplex (requantizeWeights D eBase w) := by
  have hDpos : (0 : Rat) < (D : Rat) := natCast_pos_rat (Nat.lt_of_lt_of_le hE hDE)
  have hbase_ge := requantizeWeights_base_ge hE hDE eBase hw
  let nonBase : Fin E → Rat := fun e =>
    if e = eBase then 0 else ((w e * (D : Rat)).floor : Rat) / (D : Rat)
  refine ⟨?_, ?_⟩
  · intro e
    by_cases h : e = eBase
    · subst h
      exact Rat.le_trans (hw.1 e) hbase_ge
    · unfold requantizeWeights
      simp only [h, ite_false]
      exact rat_div_nonneg (floor_nonneg_rat (Rat.mul_nonneg (hw.1 e) (rat_le_of_lt hDpos))) hDpos
  · have hrew : finSum (requantizeWeights D eBase w) =
        finSum (fun e => (if e = eBase then 1 - finSum nonBase else 0) + nonBase e) := by
      apply finSum_congr
      intro e
      unfold requantizeWeights
      by_cases h : e = eBase
      · subst h; simp [nonBase, Rat.add_zero]
      · simp [nonBase, h, Rat.zero_add]
    rw [hrew, finSum_add, finSum_single]
    grind

/-- Final Fixed-Share weights after running a trace `ps`. -/
def fixedShareWeights {E : Nat} (alpha : Rat) : (Fin E → Rat) → List (Fin E → Rat) → (Fin E → Rat)
  | w, [] => w
  | w, p :: ps => fixedShareWeights alpha (fixedShareStep alpha w p) ps

theorem fixedShareWeights_onSimplex {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    ∀ (ps : List (Fin E → Rat)) {w : Fin E → Rat},
      OnSimplex w → (∀ p ∈ ps, PosLikelihoods p) →
      OnSimplex (fixedShareWeights alpha w ps)
  | [], _, hw, _ => hw
  | p :: ps, w, hw, hps =>
    fixedShareWeights_onSimplex hE ha0 ha1 ps
      (fixedShareStep_onSimplex hE ha0 ha1 hw (hps p (by simp)))
      (fun q hq => hps q (by simp [hq]))

/-- Window-level invariant linking start weight, cumulative mixture, and end weight (valid even for empty windows). -/
theorem fixed_share_window_invariant {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (eBase : Fin E) :
    ∀ (ps : List (Fin E → Rat)) {w : Fin E → Rat},
      OnSimplex w → (∀ p ∈ ps, PosLikelihoods p) →
      w eBase * ratPow (1 - alpha) ps.length * expertCumLikelihood eBase ps ≤
        cumMixLikelihood alpha w ps * fixedShareWeights alpha w ps eBase
  | [], w, _, _ => by
    simp [fixedShareWeights, cumMixLikelihood, expertCumLikelihood, Rat.mul_one, Rat.one_mul]
  | p :: ps, w, hw, hps => by
    have hp : PosLikelihoods p := hps p (by simp)
    have hrest : ∀ q ∈ ps, PosLikelihoods q := fun q hq => hps q (by simp [hq])
    have hw1 : OnSimplex (fixedShareStep alpha w p) :=
      fixedShareStep_onSimplex hE ha0 ha1 hw hp
    have hm : 0 < mixLikelihood w p := mixLikelihood_pos hw hp
    have hmne : mixLikelihood w p ≠ 0 := Rat.ne_of_gt hm
    have hEpos : (0 : Rat) < (E : Rat) := natCast_pos_rat hE
    have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
    have haE : 0 ≤ alpha / (E : Rat) := rat_div_nonneg ha0 hEpos
    have hIH := fixed_share_window_invariant hE ha0 ha1 eBase ps hw1 hrest
    have hmul := rat_mul_le_mul_of_nonneg_left hIH (rat_le_of_lt hm)
    have hstep : (1 - alpha) * (w eBase * p eBase) ≤
        mixLikelihood w p * fixedShareStep alpha w p eBase := by
      unfold fixedShareStep bayesPosterior
      rw [Rat.mul_add]
      have hterm1 : mixLikelihood w p * ((1 - alpha) * (w eBase * p eBase / mixLikelihood w p)) =
          (1 - alpha) * (w eBase * p eBase) := by
        rw [Rat.div_def]
        have hc : mixLikelihood w p * ((1 - alpha) * (w eBase * p eBase * (mixLikelihood w p)⁻¹)) =
            (1 - alpha) * (w eBase * p eBase) * (mixLikelihood w p * (mixLikelihood w p)⁻¹) := by
          grind
        rw [hc, Rat.mul_inv_cancel (mixLikelihood w p) hmne, Rat.mul_one]
      rw [hterm1]
      have hterm2 : 0 ≤ mixLikelihood w p * (alpha / (E : Rat)) :=
        Rat.mul_nonneg (rat_le_of_lt hm) haE
      grind
    have htail_nn : 0 ≤ ratPow (1 - alpha) ps.length * expertCumLikelihood eBase ps :=
      Rat.mul_nonneg (ratPow_nonneg h1ma _) (expertCumLikelihood_nonneg eBase ps hrest)
    have hchain := rat_mul_le_mul_of_nonneg_right hstep htail_nn
    simp only [List.length_cons, ratPow_succ, expertCumLikelihood, cumMixLikelihood, fixedShareWeights]
    have h1 : w eBase * ((1 - alpha) * ratPow (1 - alpha) ps.length) * (p eBase * expertCumLikelihood eBase ps) =
        ((1 - alpha) * (w eBase * p eBase)) * (ratPow (1 - alpha) ps.length * expertCumLikelihood eBase ps) := by
      grind
    have h2 : mixLikelihood w p * fixedShareStep alpha w p eBase *
          (ratPow (1 - alpha) ps.length * expertCumLikelihood eBase ps) =
        mixLikelihood w p * (fixedShareStep alpha w p eBase * ratPow (1 - alpha) ps.length *
          expertCumLikelihood eBase ps) := by
      grind
    have h3 : mixLikelihood w p * (cumMixLikelihood alpha (fixedShareStep alpha w p) ps *
          fixedShareWeights alpha (fixedShareStep alpha w p) ps eBase) =
        mixLikelihood w p * cumMixLikelihood alpha (fixedShareStep alpha w p) ps *
          fixedShareWeights alpha (fixedShareStep alpha w p) ps eBase := by
      grind
    rw [h1]
    rw [h2] at hchain
    rw [h3] at hmul
    exact Rat.le_trans hchain hmul

/-- Cumulative mixture likelihood across multiple requantized audit windows. -/
def multiWindowMix {E : Nat} (alpha : Rat) (D : Nat) (eBase : Fin E) :
    (Fin E → Rat) → List (List (Fin E → Rat)) → Rat
  | _, [] => 1
  | w, win :: rest =>
    let wEnd := fixedShareWeights alpha w win
    let wNext := requantizeWeights D eBase wEnd
    cumMixLikelihood alpha w win * multiWindowMix alpha D eBase wNext rest

/-- Final weights after multiple requantized audit windows. -/
def multiWindowWeights {E : Nat} (alpha : Rat) (D : Nat) (eBase : Fin E) :
    (Fin E → Rat) → List (List (Fin E → Rat)) → (Fin E → Rat)
  | w, [] => w
  | w, win :: rest =>
    let wEnd := fixedShareWeights alpha w win
    let wNext := requantizeWeights D eBase wEnd
    multiWindowWeights alpha D eBase wNext rest

/-- Total number of steps across all audit windows. -/
def totalWindowSteps {E : Nat} : List (List (Fin E → Rat)) → Nat
  | [] => 0
  | win :: rest => win.length + totalWindowSteps rest

theorem expertCumLikelihood_append {E : Nat} (e : Fin E) :
    ∀ (l1 l2 : List (Fin E → Rat)),
      expertCumLikelihood e (l1 ++ l2) = expertCumLikelihood e l1 * expertCumLikelihood e l2
  | [], _ => by simp [expertCumLikelihood, Rat.one_mul]
  | p :: ps, l2 => by
    simp only [List.cons_append, expertCumLikelihood, expertCumLikelihood_append e ps l2, Rat.mul_assoc]

theorem cumMixLikelihood_nonneg {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) :
    ∀ (ps : List (Fin E → Rat)) {w : Fin E → Rat},
      OnSimplex w → (∀ p ∈ ps, PosLikelihoods p) → 0 ≤ cumMixLikelihood alpha w ps
  | [], _, _, _ => by simp [cumMixLikelihood]; grind
  | p :: ps, w, hw, hps => by
    have hp := hps p (by simp)
    have hrest : ∀ q ∈ ps, PosLikelihoods q := fun q hq => hps q (by simp [hq])
    simp only [cumMixLikelihood]
    exact Rat.mul_nonneg (rat_le_of_lt (mixLikelihood_pos hw hp))
      (cumMixLikelihood_nonneg hE ha0 ha1 ps (fixedShareStep_onSimplex hE ha0 ha1 hw hp) hrest)

theorem multiWindow_invariant {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) {D : Nat} (hDE : E ≤ D) (eBase : Fin E) :
    ∀ (wins : List (List (Fin E → Rat))) {w : Fin E → Rat},
      OnSimplex w → (∀ win ∈ wins, ∀ p ∈ win, PosLikelihoods p) →
      w eBase * ratPow (1 - alpha) (totalWindowSteps wins) * expertCumLikelihood eBase wins.flatten ≤
        multiWindowMix alpha D eBase w wins * multiWindowWeights alpha D eBase w wins eBase
  | [], w, _, _ => by
    simp [totalWindowSteps, List.flatten, expertCumLikelihood, multiWindowMix, multiWindowWeights,
      Rat.mul_one, Rat.one_mul]
  | win :: rest, w, hw, hwins => by
    have hwin : ∀ p ∈ win, PosLikelihoods p := hwins win (by simp)
    have hrest : ∀ wn ∈ rest, ∀ p ∈ wn, PosLikelihoods p := fun wn hwn => hwins wn (by simp [hwn])
    have hwEnd : OnSimplex (fixedShareWeights alpha w win) :=
      fixedShareWeights_onSimplex hE ha0 ha1 win hw hwin
    have hwNext : OnSimplex (requantizeWeights D eBase (fixedShareWeights alpha w win)) :=
      requantizeWeights_onSimplex hE hDE eBase hwEnd
    have hbase_ge : fixedShareWeights alpha w win eBase ≤
        requantizeWeights D eBase (fixedShareWeights alpha w win) eBase :=
      requantizeWeights_base_ge hE hDE eBase hwEnd
    have hWinInv := fixed_share_window_invariant hE ha0 ha1 eBase win hw hwin
    have hRestInv := multiWindow_invariant hE ha0 ha1 hDE eBase rest hwNext hrest
    have hmix_nn : 0 ≤ cumMixLikelihood alpha w win := cumMixLikelihood_nonneg hE ha0 ha1 win hw hwin
    have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
    have hrest_flat : ∀ p ∈ rest.flatten, PosLikelihoods p := by
      intro p hp
      rcases List.mem_flatten.mp hp with ⟨wn, hwn, hpwn⟩
      exact hrest wn hwn p hpwn
    have htail_nn : 0 ≤ ratPow (1 - alpha) (totalWindowSteps rest) * expertCumLikelihood eBase rest.flatten :=
      Rat.mul_nonneg (ratPow_nonneg h1ma _) (expertCumLikelihood_nonneg eBase rest.flatten hrest_flat)
    have hstep1 : cumMixLikelihood alpha w win * fixedShareWeights alpha w win eBase ≤
        cumMixLikelihood alpha w win * requantizeWeights D eBase (fixedShareWeights alpha w win) eBase :=
      rat_mul_le_mul_of_nonneg_left hbase_ge hmix_nn
    have hstep2 := Rat.le_trans hWinInv hstep1
    have hstep3 := rat_mul_le_mul_of_nonneg_right hstep2 htail_nn
    have hstep4 := rat_mul_le_mul_of_nonneg_left hRestInv hmix_nn
    simp only [totalWindowSteps, List.flatten_cons, multiWindowMix, multiWindowWeights]
    rw [ratPow_add, expertCumLikelihood_append]
    have hlhs : w eBase * (ratPow (1 - alpha) win.length * ratPow (1 - alpha) (totalWindowSteps rest)) *
          (expertCumLikelihood eBase win * expertCumLikelihood eBase rest.flatten) =
        (w eBase * ratPow (1 - alpha) win.length * expertCumLikelihood eBase win) *
          (ratPow (1 - alpha) (totalWindowSteps rest) * expertCumLikelihood eBase rest.flatten) := by
      grind
    have hmid : cumMixLikelihood alpha w win * requantizeWeights D eBase (fixedShareWeights alpha w win) eBase *
          (ratPow (1 - alpha) (totalWindowSteps rest) * expertCumLikelihood eBase rest.flatten) =
        cumMixLikelihood alpha w win * (requantizeWeights D eBase (fixedShareWeights alpha w win) eBase *
          ratPow (1 - alpha) (totalWindowSteps rest) * expertCumLikelihood eBase rest.flatten) := by
      grind
    have hrhs : cumMixLikelihood alpha w win *
          (multiWindowMix alpha D eBase (requantizeWeights D eBase (fixedShareWeights alpha w win)) rest *
            multiWindowWeights alpha D eBase (requantizeWeights D eBase (fixedShareWeights alpha w win)) rest eBase) =
        cumMixLikelihood alpha w win *
          multiWindowMix alpha D eBase (requantizeWeights D eBase (fixedShareWeights alpha w win)) rest *
          multiWindowWeights alpha D eBase (requantizeWeights D eBase (fixedShareWeights alpha w win)) rest eBase := by
      grind
    rw [hlhs]
    rw [hmid] at hstep3
    rw [hrhs] at hstep4
    exact Rat.le_trans hstep3 hstep4

theorem multiWindowWeights_onSimplex {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) {D : Nat} (hDE : E ≤ D) (eBase : Fin E) :
    ∀ (wins : List (List (Fin E → Rat))) {w : Fin E → Rat},
      OnSimplex w → (∀ win ∈ wins, ∀ p ∈ win, PosLikelihoods p) →
      OnSimplex (multiWindowWeights alpha D eBase w wins)
  | [], _, hw, _ => hw
  | win :: rest, w, hw, hwins => by
    have hwin := hwins win (by simp)
    have hrest : ∀ wn ∈ rest, ∀ p ∈ wn, PosLikelihoods p := fun wn hwn => hwins wn (by simp [hwn])
    have hwEnd := fixedShareWeights_onSimplex hE ha0 ha1 win hw hwin
    have hwNext := requantizeWeights_onSimplex hE hDE eBase hwEnd
    exact multiWindowWeights_onSimplex hE ha0 ha1 hDE eBase rest hwNext hrest

theorem multiWindowMix_nonneg {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) {D : Nat} (hDE : E ≤ D) (eBase : Fin E) :
    ∀ (wins : List (List (Fin E → Rat))) {w : Fin E → Rat},
      OnSimplex w → (∀ win ∈ wins, ∀ p ∈ win, PosLikelihoods p) →
      0 ≤ multiWindowMix alpha D eBase w wins
  | [], _, _, _ => by simp [multiWindowMix]; grind
  | win :: rest, w, hw, hwins => by
    have hwin := hwins win (by simp)
    have hrest : ∀ wn ∈ rest, ∀ p ∈ wn, PosLikelihoods p := fun wn hwn => hwins wn (by simp [hwn])
    have hwEnd := fixedShareWeights_onSimplex hE ha0 ha1 win hw hwin
    have hwNext := requantizeWeights_onSimplex hE hDE eBase hwEnd
    simp only [multiWindowMix]
    exact Rat.mul_nonneg (cumMixLikelihood_nonneg hE ha0 ha1 win hw hwin)
      (multiWindowMix_nonneg hE ha0 ha1 hDE eBase rest hwNext hrest)

/-- Multi-Window Requantized Base Floor:
Compacting rational denominators via floor-grid `requantizeWeights` between audit windows
preserves the global base-model regret floor across arbitrarily many windows with ZERO extra regret. -/
theorem multiWindow_base_floor {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) {D : Nat} (hDE : E ≤ D) (eBase : Fin E)
    (wins : List (List (Fin E → Rat))) {w : Fin E → Rat}
    (hw : OnSimplex w) (hwins : ∀ win ∈ wins, ∀ p ∈ win, PosLikelihoods p) :
    w eBase * ratPow (1 - alpha) (totalWindowSteps wins) * expertCumLikelihood eBase wins.flatten ≤
      multiWindowMix alpha D eBase w wins := by
  have hInv := multiWindow_invariant hE ha0 ha1 hDE eBase wins hw hwins
  have hwFinal := multiWindowWeights_onSimplex hE ha0 ha1 hDE eBase wins hw hwins
  have hmix_nn := multiWindowMix_nonneg hE ha0 ha1 hDE eBase wins hw hwins
  have hle1 : multiWindowWeights alpha D eBase w wins eBase ≤ 1 := by
    have hsingle := single_le_finSum hwFinal.1 eBase
    rw [hwFinal.2] at hsingle
    exact hsingle
  have hmul1 : multiWindowMix alpha D eBase w wins * multiWindowWeights alpha D eBase w wins eBase ≤
      multiWindowMix alpha D eBase w wins * 1 :=
    rat_mul_le_mul_of_nonneg_left hle1 hmix_nn
  rw [Rat.mul_one] at hmul1
  exact Rat.le_trans hInv hmul1

/-! ### Fail-Closed Circuit-Breaker & Unhealthy-Route Substitution -/

/-- Substitute baseline likelihood `p eBase` for any unhealthy/crashed challenger route. -/
def safeLikelihoods {E : Nat} (eBase : Fin E) (healthy : Fin E → Bool) (p : Fin E → Rat) : Fin E → Rat :=
  fun e => if healthy e then p e else p eBase

theorem safeLikelihoods_pos {E : Nat} (eBase : Fin E) (healthy : Fin E → Bool) {p : Fin E → Rat}
    (hBase : 0 < p eBase) (hHealthy : ∀ e, healthy e = true → 0 < p e) :
    PosLikelihoods (safeLikelihoods eBase healthy p) := by
  intro e
  unfold safeLikelihoods
  cases h : healthy e
  · exact hBase
  · exact hHealthy e h

theorem safeLikelihoods_base_eq {E : Nat} (eBase : Fin E) (healthy : Fin E → Bool) (p : Fin E → Rat) :
    safeLikelihoods eBase healthy p eBase = p eBase := by
  unfold safeLikelihoods
  cases healthy eBase <;> rfl

theorem mixLikelihood_const {E : Nat} {w : Fin E → Rat} (hw : OnSimplex w) (c : Rat) :
    mixLikelihood w (fun _ => c) = c := by
  unfold mixLikelihood
  rw [finSum_mul_right, hw.2, Rat.one_mul]

theorem bayesPosterior_const {E : Nat} {w : Fin E → Rat} (hw : OnSimplex w) {c : Rat} (hc : 0 < c) :
    bayesPosterior w (fun _ => c) = w := by
  funext e
  unfold bayesPosterior
  rw [mixLikelihood_const hw c, Rat.div_def, Rat.mul_assoc,
      Rat.mul_inv_cancel c (Rat.ne_of_gt hc), Rat.mul_one]

/-- A circuit-breaker step: when `tripped = true`, the router fails closed to `eBase` and freezes weights;
otherwise it runs Fixed-Share over `safeLikelihoods eBase healthy p`. -/
structure CBStep (E : Nat) where
  tripped : Bool
  healthy : Fin E → Bool
  p : Fin E → Rat

def cbCumLikelihood {E : Nat} (alpha : Rat) (eBase : Fin E) :
    (Fin E → Rat) → List (CBStep E) → Rat
  | _, [] => 1
  | w, s :: rest =>
    if s.tripped then
      s.p eBase * cbCumLikelihood alpha eBase w rest
    else
      let psafe := safeLikelihoods eBase s.healthy s.p
      mixLikelihood w psafe * cbCumLikelihood alpha eBase (fixedShareStep alpha w psafe) rest

def cbUntrippedSafe {E : Nat} (eBase : Fin E) : List (CBStep E) → List (Fin E → Rat)
  | [] => []
  | s :: rest =>
    if s.tripped then cbUntrippedSafe eBase rest
    else safeLikelihoods eBase s.healthy s.p :: cbUntrippedSafe eBase rest

def cbTrippedBaseProd {E : Nat} (eBase : Fin E) : List (CBStep E) → Rat
  | [] => 1
  | s :: rest =>
    if s.tripped then s.p eBase * cbTrippedBaseProd eBase rest
    else cbTrippedBaseProd eBase rest

theorem cb_factorization {E : Nat} (alpha : Rat) (eBase : Fin E) :
    ∀ (steps : List (CBStep E)) (w : Fin E → Rat),
      cbCumLikelihood alpha eBase w steps =
        cbTrippedBaseProd eBase steps * cumMixLikelihood alpha w (cbUntrippedSafe eBase steps)
  | [], _ => by simp [cbCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe, cumMixLikelihood]
  | s :: rest, w => by
    cases h : s.tripped
    · simp only [cbCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe, h, Bool.false_eq_true, ite_false,
        cumMixLikelihood]
      rw [cb_factorization alpha eBase rest (fixedShareStep alpha w (safeLikelihoods eBase s.healthy s.p))]
      grind
    · simp only [cbCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe, h, ite_true]
      rw [cb_factorization alpha eBase rest w]
      grind

theorem cb_base_prod_split {E : Nat} (eBase : Fin E) :
    ∀ (steps : List (CBStep E)),
      expertCumLikelihood eBase (steps.map (·.p)) =
        cbTrippedBaseProd eBase steps * expertCumLikelihood eBase (cbUntrippedSafe eBase steps)
  | [] => by simp [expertCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe]
  | s :: rest => by
    cases h : s.tripped
    · simp only [List.map_cons, expertCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe, h,
        Bool.false_eq_true, ite_false, safeLikelihoods_base_eq]
      rw [cb_base_prod_split eBase rest]
      grind
    · simp only [List.map_cons, expertCumLikelihood, cbTrippedBaseProd, cbUntrippedSafe, h, ite_true]
      rw [cb_base_prod_split eBase rest]
      grind

theorem cbTrippedBaseProd_nonneg {E : Nat} (eBase : Fin E) :
    ∀ (steps : List (CBStep E)), (∀ s ∈ steps, 0 < s.p eBase) → 0 ≤ cbTrippedBaseProd eBase steps
  | [], _ => by simp [cbTrippedBaseProd]; grind
  | s :: rest, h => by
    cases ht : s.tripped
    · simp only [cbTrippedBaseProd, ht, Bool.false_eq_true, ite_false]
      exact cbTrippedBaseProd_nonneg eBase rest (fun x hx => h x (by simp [hx]))
    · simp only [cbTrippedBaseProd, ht, ite_true]
      exact Rat.mul_nonneg (rat_le_of_lt (h s (by simp)))
        (cbTrippedBaseProd_nonneg eBase rest (fun x hx => h x (by simp [hx])))

/-- When all steps trip the circuit breaker, `cbCumLikelihood` equals baseline identically (zero regret). -/
theorem cb_all_tripped_zero_regret {E : Nat} (alpha : Rat) (eBase : Fin E)
    (w : Fin E → Rat) (steps : List (CBStep E))
    (hall : cbUntrippedSafe eBase steps = []) :
    cbCumLikelihood alpha eBase w steps = expertCumLikelihood eBase (steps.map (·.p)) := by
  rw [cb_factorization, cb_base_prod_split, hall]
  simp [cumMixLikelihood, expertCumLikelihood]

/-- Circuit-Breaker Base Floor:
Fail-closed breaker trips and unhealthy-challenger baseline substitutions preserve the exact
Fixed-Share base floor with exponent `n_untripped - 1`. -/
theorem cb_base_floor {E : Nat} (hE : 0 < E) {alpha : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (eBase : Fin E)
    (steps : List (CBStep E)) {w : Fin E → Rat} (hw : OnSimplex w)
    (hBase : ∀ s ∈ steps, 0 < s.p eBase)
    (hHealthy : ∀ s ∈ steps, ∀ e, s.healthy e = true → 0 < s.p e)
    (hne : 0 < (cbUntrippedSafe eBase steps).length) :
    w eBase * ratPow (1 - alpha) ((cbUntrippedSafe eBase steps).length - 1) *
        expertCumLikelihood eBase (steps.map (·.p)) ≤
      cbCumLikelihood alpha eBase w steps := by
  have hpos_un : ∀ q ∈ cbUntrippedSafe eBase steps, PosLikelihoods q := by
    clear hne
    induction steps with
    | nil => intro q hq; cases hq
    | cons s rest ih =>
      intro q hq
      cases ht : s.tripped
      · simp only [cbUntrippedSafe, ht, Bool.false_eq_true, ite_false, List.mem_cons] at hq
        rcases hq with rfl | hmem
        · exact safeLikelihoods_pos eBase s.healthy (hBase s (by simp)) (hHealthy s (by simp))
        · exact ih (fun x hx => hBase x (by simp [hx])) (fun x hx => hHealthy x (by simp [hx])) q hmem
      · simp only [cbUntrippedSafe, ht, ite_true] at hq
        exact ih (fun x hx => hBase x (by simp [hx])) (fun x hx => hHealthy x (by simp [hx])) q hq
  cases hun : cbUntrippedSafe eBase steps with
  | nil => rw [hun] at hne; cases hne
  | cons q0 qs =>
    have hq0 : PosLikelihoods q0 := hpos_un q0 (by rw [hun]; simp)
    have hqs : ∀ q ∈ qs, PosLikelihoods q := fun q hq => hpos_un q (by rw [hun]; simp [hq])
    have hbase := fixed_share_base_floor hE ha0 ha1 eBase q0 qs hw hq0 hqs
    have htrip_nn : 0 ≤ cbTrippedBaseProd eBase steps := cbTrippedBaseProd_nonneg eBase steps hBase
    have hmul := rat_mul_le_mul_of_nonneg_left hbase htrip_nn
    rw [cb_factorization, cb_base_prod_split, hun]
    simp only [List.length_cons, Nat.add_sub_cancel]
    have hlhs : w eBase * ratPow (1 - alpha) qs.length *
          (cbTrippedBaseProd eBase steps * expertCumLikelihood eBase (q0 :: qs)) =
        cbTrippedBaseProd eBase steps *
          (w eBase * ratPow (1 - alpha) qs.length * expertCumLikelihood eBase (q0 :: qs)) := by
      grind
    rw [hlhs]
    exact hmul

end Runl.EvidenceGate
