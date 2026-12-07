import Std
import RuntimeLearn.RatExtras

/-!
Exact-rational Bayesian Model Averaging and Herbster–Warmuth Fixed-Share
Evidence Gate (`research/src/online.py:fixed_share`, `evidence_gate.py`).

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

namespace RuntimeLearn.EvidenceGate

open RuntimeLearn.RatExtras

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

end RuntimeLearn.EvidenceGate
