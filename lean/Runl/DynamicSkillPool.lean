import Std
import Runl.RatExtras

/-!
Dynamic Skill Spawning (`GrowingFixedShare`):
Overcoming the Fixed-Dimension Continual Capacity Wall (`full_rank_continual_impossibility`).

When the fixed-`d` orthogonal capacity saturates (or a new task collides with prior
task spans), we spawn a new skill adapter into a dynamically growing pool of experts
represented as a list of simplex weights `ws : List Rat`:
- `spawnSkill beta ws = (ws.map (fun w => (1 - beta) * w)) ++ [beta]`
  transfers fraction `beta ∈ (0, 1)` to the newly spawned skill while scaling every
  existing skill's weight by `(1 - beta)`.

Proved Theorems:
1. `spawnSkill_preserves_simplex`: Spawning a new skill preserves `sum ws = 1`
   and non-negativity across all existing + newly spawned skills.
2. `spawnSkill_old_weight`: Every existing skill `j < ws.length` retains exact
   weight `(1 - beta) * ws[j]` (bounded cost `ln(1/(1-beta))` per spawn, zero
   catastrophic overwriting!).
3. `spawnSkill_new_weight`: The newly spawned skill at index `ws.length` receives
   exact initial weight `beta`.
4. `dynamic_pool_retention_invariant` & `dynamic_pool_retention_bound`: Across an
   arbitrary interleaved sequence of `t = countObserves tr` Fixed-Share observation
   steps (`alpha`) and `s = countSpawns tr` dynamic skill spawns (`beta`), every
   previously existing skill `j` satisfies the exact multiplicative tracking lower bound:
     `w_0[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) ≤ M_tr`.
5. `spawned_skill_post_birth_retention`: Every newly spawned skill at index `ws.length`
   starts with exact weight `beta` and immediately satisfies the post-birth retention
   bound `beta * (1 - beta)^s_post * (1 - alpha)^t_post * L_post(jNew) ≤ M_{.spawn :: post}`.
-/

namespace Runl.DynamicSkillPool

open Runl.RatExtras

/-- Exact sum of a list of rationals. -/
def ratListSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + ratListSum xs

@[simp] theorem ratListSum_nil : ratListSum [] = 0 := rfl
@[simp] theorem ratListSum_cons (x : Rat) (xs : List Rat) : ratListSum (x :: xs) = x + ratListSum xs := rfl

theorem ratListSum_append : ∀ (a b : List Rat), ratListSum (a ++ b) = ratListSum a + ratListSum b
  | [], b => by simp [Rat.zero_add]
  | x :: xs, b => by
    simp only [List.cons_append, ratListSum_cons]
    rw [ratListSum_append xs b]
    grind

theorem ratListSum_map_mul (c : Rat) : ∀ (xs : List Rat),
    ratListSum (xs.map (fun x => c * x)) = c * ratListSum xs
  | [] => by simp [Rat.mul_zero]
  | x :: xs => by
    simp only [List.map_cons, ratListSum_cons]
    rw [ratListSum_map_mul c xs, Rat.mul_add]

theorem ratListSum_const (c : Rat) : ∀ (n : Nat),
    ratListSum (List.replicate n c) = (n : Rat) * c
  | 0 => by simp [Rat.zero_mul]
  | n + 1 => by
    simp only [List.replicate_succ, ratListSum_cons]
    rw [ratListSum_const c n]
    have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by simp [Rat.natCast_add]
    rw [hcast]
    grind

theorem ratListSum_add : ∀ (a b : List Rat), a.length = b.length →
    ratListSum (List.zipWith (· + ·) a b) = ratListSum a + ratListSum b
  | [], [], _ => by simp [Rat.add_zero]
  | x :: xs, y :: ys, h => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    simp only [List.zipWith_cons_cons, ratListSum_cons]
    rw [ratListSum_add xs ys h]
    grind

theorem ratListSum_nonneg : ∀ {xs : List Rat}, (∀ x ∈ xs, 0 ≤ x) → 0 ≤ ratListSum xs
  | [], _ => by simp
  | x :: xs, h => Rat.add_nonneg (h x (by simp)) (ratListSum_nonneg fun y hy => h y (by simp [hy]))

theorem getElem_le_ratListSum : ∀ (xs : List Rat) (i : Nat) (hi : i < xs.length),
    (∀ x ∈ xs, 0 ≤ x) → xs[i] ≤ ratListSum xs
  | [], _, hi, _ => by cases hi
  | x :: xs, 0, _, hnn => by
    simp only [List.getElem_cons_zero, ratListSum_cons]
    have hrest : 0 ≤ ratListSum xs := ratListSum_nonneg fun y hy => hnn y (by simp [hy])
    grind
  | x :: xs, i + 1, hi, hnn => by
    simp only [List.getElem_cons_succ, ratListSum_cons]
    have hx : 0 ≤ x := hnn x (by simp)
    have hsub := getElem_le_ratListSum xs i (Nat.lt_of_succ_lt_succ hi) (fun y hy => hnn y (by simp [hy]))
    grind

/-- List-based probability simplex for a dynamically growing expert pool. -/
def ListOnSimplex (ws : List Rat) : Prop :=
  ws.length > 0 ∧ (∀ w ∈ ws, 0 ≤ w) ∧ ratListSum ws = 1

/-- Spawn a brand-new skill expert with initial mass `beta`, scaling existing skills by `(1 - beta)`. -/
def spawnSkill (beta : Rat) (ws : List Rat) : List Rat :=
  ws.map (fun w => (1 - beta) * w) ++ [beta]

theorem spawnSkill_length (beta : Rat) (ws : List Rat) :
    (spawnSkill beta ws).length = ws.length + 1 := by
  simp [spawnSkill]

/-- Theorem C1: Spawning a new skill strictly preserves the probability simplex. -/
theorem spawnSkill_preserves_simplex {beta : Rat} (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    {ws : List Rat} (hws : ListOnSimplex ws) :
    ListOnSimplex (spawnSkill beta ws) := by
  have h1mb : 0 ≤ 1 - beta := rat_sub_nonneg_of_le hb1
  refine ⟨by rw [spawnSkill_length]; omega, ?_, ?_⟩
  · intro x hx
    unfold spawnSkill at hx
    rw [List.mem_append] at hx
    rcases hx with hmap | hnew
    · rcases List.mem_map.mp hmap with ⟨w, hw, rfl⟩
      exact Rat.mul_nonneg h1mb (hws.2.1 w hw)
    · rw [List.mem_singleton] at hnew
      subst hnew
      exact hb0
  · unfold spawnSkill
    rw [ratListSum_append, ratListSum_map_mul, hws.2.2, ratListSum_cons, ratListSum_nil]
    grind

/-- Theorem C2: Every previously spawned skill `j` retains exact weight `(1 - beta) * ws[j]`. -/
theorem spawnSkill_old_weight (beta : Rat) (ws : List Rat) (j : Nat) (hj : j < ws.length) :
    (spawnSkill beta ws)[j]'(by rw [spawnSkill_length]; omega) = (1 - beta) * ws[j] := by
  unfold spawnSkill
  rw [List.getElem_append_left (by simp [hj])]
  simp

/-- Theorem C3: The newly spawned skill at index `ws.length` receives exact weight `beta`. -/
theorem spawnSkill_new_weight (beta : Rat) (ws : List Rat) :
    (spawnSkill beta ws)[ws.length]'(by rw [spawnSkill_length]; omega) = beta := by
  unfold spawnSkill
  rw [List.getElem_append_right (by simp)]
  simp

/-- List-based Fixed-Share mixture likelihood `m = ∑_i ws[i] * ps[i]`. -/
def listMix (ws ps : List Rat) : Rat :=
  ratListSum (List.zipWith (· * ·) ws ps)

/-- List-based Fixed-Share step over a dynamically sized pool of length `ws.length`. -/
def listFixedShareStep (alpha : Rat) (ws ps : List Rat) : List Rat :=
  List.zipWith (fun w p => (1 - alpha) * ((w * p) / listMix ws ps) + alpha / (ws.length : Rat)) ws ps

theorem listMix_pos : ∀ {ws ps : List Rat},
    ws.length = ps.length → ListOnSimplex ws → (∀ p ∈ ps, 0 < p) → 0 < listMix ws ps := by
  intro ws ps hlen hws hps
  have hex : ∃ i : Nat, ∃ hi : i < ws.length, 0 < ws[i] := by
    apply Classical.byContradiction
    intro hall
    have hall0 : ∀ w ∈ ws, w = 0 := by
      intro w hw
      rcases List.mem_iff_getElem.mp hw with ⟨i, hi, rfl⟩
      have hge := hws.2.1 ws[i] (List.getElem_mem hi)
      have hnp : ¬ (0 < ws[i]) := fun hp => hall ⟨i, hi, hp⟩
      grind
    have hsum0 : ratListSum ws = 0 := by
      have h0 : ∀ l : List Rat, (∀ x ∈ l, x = 0) → ratListSum l = 0 := by
        intro l hl
        induction l with
        | nil => rfl
        | cons x xs ih =>
          rw [ratListSum_cons, hl x (by simp), ih (fun y hy => hl y (by simp [hy])), Rat.zero_add]
      exact h0 ws hall0
    rw [hws.2.2] at hsum0
    exact (by decide : (1 : Rat) ≠ 0) hsum0
  rcases hex with ⟨i, hi, hwi⟩
  have hlen_zip : (List.zipWith (· * ·) ws ps).length = ws.length := by
    rw [List.length_zipWith, hlen, Nat.min_self]
  have hzip_nn : ∀ x ∈ List.zipWith (· * ·) ws ps, 0 ≤ x := by
    intro x hx
    rcases List.mem_iff_getElem.mp hx with ⟨j, hj, rfl⟩
    rw [List.getElem_zipWith]
    have hjw : j < ws.length := by rw [hlen_zip] at hj; exact hj
    have hjp : j < ps.length := by rw [← hlen]; exact hjw
    exact Rat.mul_nonneg (hws.2.1 ws[j] (List.getElem_mem hjw))
      (rat_le_of_lt (hps ps[j] (List.getElem_mem hjp)))
  have hle := getElem_le_ratListSum (List.zipWith (· * ·) ws ps) i (by rw [hlen_zip]; exact hi) hzip_nn
  rw [List.getElem_zipWith] at hle
  have hip : i < ps.length := by rw [← hlen]; exact hi
  have hpos := Rat.mul_pos hwi (hps ps[i] (List.getElem_mem hip))
  exact rat_lt_of_lt_of_le hpos hle

theorem listFixedShareStep_length (alpha : Rat) (ws ps : List Rat) (hlen : ws.length = ps.length) :
    (listFixedShareStep alpha ws ps).length = ws.length := by
  unfold listFixedShareStep
  rw [List.length_zipWith, hlen, Nat.min_self]

theorem listFixedShareStep_preserves_simplex {alpha : Rat} (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1)
    {ws ps : List Rat} (hlen : ws.length = ps.length)
    (hws : ListOnSimplex ws) (hps : ∀ p ∈ ps, 0 < p) :
    ListOnSimplex (listFixedShareStep alpha ws ps) := by
  have hm : 0 < listMix ws ps := listMix_pos hlen hws hps
  have hmne : listMix ws ps ≠ 0 := Rat.ne_of_gt hm
  have hnpos : (0 : Rat) < (ws.length : Rat) := natCast_pos_rat hws.1
  have hnne : (ws.length : Rat) ≠ 0 := Rat.ne_of_gt hnpos
  have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
  have hsh_nn : 0 ≤ alpha / (ws.length : Rat) := rat_div_nonneg ha0 hnpos
  refine ⟨by rw [listFixedShareStep_length alpha ws ps hlen]; exact hws.1, ?_, ?_⟩
  · intro x hx
    rcases List.mem_iff_getElem.mp hx with ⟨j, hj, rfl⟩
    have hjw : j < ws.length := by
      rw [listFixedShareStep_length alpha ws ps hlen] at hj; exact hj
    have hjp : j < ps.length := by rw [← hlen]; exact hjw
    have hget : (listFixedShareStep alpha ws ps)[j]'hj =
        (1 - alpha) * ((ws[j] * ps[j]) / listMix ws ps) + alpha / (ws.length : Rat) := by
      simp only [listFixedShareStep, List.getElem_zipWith]
    rw [hget]
    exact Rat.add_nonneg
      (Rat.mul_nonneg h1ma (rat_div_nonneg
        (Rat.mul_nonneg (hws.2.1 ws[j] (List.getElem_mem hjw)) (rat_le_of_lt (hps ps[j] (List.getElem_mem hjp)))) hm))
      hsh_nn
  · -- Sum over zipWith equals `(1 - alpha) * (listMix / listMix) + n * (alpha / n) = 1`
    have hsum_zip : ∀ (a b : List Rat) (c d : Rat), a.length = b.length →
        ratListSum (List.zipWith (fun x y => c * ((x * y) / listMix ws ps) + d) a b) =
          c * (ratListSum (List.zipWith (· * ·) a b) / listMix ws ps) + (a.length : Rat) * d := by
      intro a b c d hab
      induction a generalizing b with
      | nil =>
        cases b with
        | nil => simp [Rat.div_def, Rat.zero_mul, Rat.mul_zero, Rat.add_zero]
        | cons _ _ => simp at hab
      | cons x xs ih =>
        cases b with
        | nil => simp at hab
        | cons y ys =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hab
          simp only [List.zipWith_cons_cons, ratListSum_cons]
          rw [ih ys hab, List.length_cons]
          have hcast : ((xs.length + 1 : Nat) : Rat) = (xs.length : Rat) + 1 := by simp [Rat.natCast_add]
          rw [hcast, Rat.div_def, Rat.div_def, Rat.div_def]
          grind
    unfold listFixedShareStep
    rw [hsum_zip ws ps (1 - alpha) (alpha / (ws.length : Rat)) hlen]
    change (1 - alpha) * (listMix ws ps / listMix ws ps) + (ws.length : Rat) * (alpha / (ws.length : Rat)) = 1
    rw [Rat.div_def, Rat.mul_inv_cancel (listMix ws ps) hmne, Rat.mul_one,
        Rat.div_def, Rat.mul_comm alpha (ws.length : Rat)⁻¹, ← Rat.mul_assoc,
        Rat.mul_inv_cancel (ws.length : Rat) hnne, Rat.one_mul]
    grind

/-- An event in a dynamic continual-learning pool:
either an observation step (`observe ps`) or spawning a new skill (`spawn`). -/
inductive PoolEvent where
  | observe (ps : List Rat)
  | spawn

/-- Run interleaved Fixed-Share observations and dynamic skill spawns, returning
`(final_weights, cum_mix_likelihood)`. -/
def runDynamicPool (alpha beta : Rat) : List Rat → List PoolEvent → List Rat × Rat
  | ws, [] => (ws, 1)
  | ws, .spawn :: rest =>
    runDynamicPool alpha beta (spawnSkill beta ws) rest
  | ws, .observe ps :: rest =>
    let m := listMix ws ps
    let (ws', mRest) := runDynamicPool alpha beta (listFixedShareStep alpha ws ps) rest
    (ws', m * mRest)

/-- Safe element lookup with default `1` (avoids version-dependent `List.getD` lemma names). -/
def getRatOrOne : List Rat → Nat → Rat
  | [], _ => 1
  | x :: _, 0 => x
  | _ :: xs, i + 1 => getRatOrOne xs i

theorem getRatOrOne_eq_getElem : ∀ (xs : List Rat) (i : Nat) (hi : i < xs.length),
    getRatOrOne xs i = xs[i]
  | [], _, hi => by cases hi
  | _ :: _, 0, _ => rfl
  | _ :: xs, i + 1, hi => getRatOrOne_eq_getElem xs i (Nat.lt_of_succ_lt_succ hi)

theorem getRatOrOne_nonneg : ∀ (xs : List Rat) (i : Nat),
    (∀ p ∈ xs, 0 < p) → 0 ≤ getRatOrOne xs i
  | [], _, _ => by simp [getRatOrOne]; grind
  | x :: _, 0, h => rat_le_of_lt (h x (by simp))
  | _ :: xs, i + 1, h => getRatOrOne_nonneg xs i (fun p hp => h p (by simp [hp]))

/-- Cumulative likelihood of a fixed skill `j` across all `.observe` events in a dynamic trace. -/
def skillCumLikelihood (j : Nat) : List PoolEvent → Rat
  | [] => 1
  | .spawn :: rest => skillCumLikelihood j rest
  | .observe ps :: rest => getRatOrOne ps j * skillCumLikelihood j rest

/-- Count `.spawn` events in a trace. -/
def countSpawns : List PoolEvent → Nat
  | [] => 0
  | .spawn :: rest => 1 + countSpawns rest
  | .observe _ :: rest => countSpawns rest

/-- Count `.observe` events in a trace. -/
def countObserves : List PoolEvent → Nat
  | [] => 0
  | .spawn :: rest => countObserves rest
  | .observe _ :: rest => 1 + countObserves rest

/-- Well-formedness of a dynamic trace starting from pool size `n`:
every `.observe ps` has `ps.length` equal to the current pool size and all `p > 0`. -/
def ValidPoolTrace : Nat → List PoolEvent → Prop
  | _, [] => True
  | n, .spawn :: rest => ValidPoolTrace (n + 1) rest
  | n, .observe ps :: rest => ps.length = n ∧ (∀ p ∈ ps, 0 < p) ∧ ValidPoolTrace n rest

theorem skillCumLikelihood_nonneg (j : Nat) :
    ∀ (tr : List PoolEvent) (n : Nat), ValidPoolTrace n tr → 0 ≤ skillCumLikelihood j tr
  | [], _, _ => by simp [skillCumLikelihood]; grind
  | .spawn :: rest, n, hval => skillCumLikelihood_nonneg j rest (n + 1) hval
  | .observe ps :: rest, n, ⟨_, hps, hrest⟩ =>
    Rat.mul_nonneg (getRatOrOne_nonneg ps j hps) (skillCumLikelihood_nonneg j rest n hrest)

/-- Theorem C4 (Dynamic Growing-Pool Continual Retention & Tracking Theorem):
For ANY skill `j` already present in the pool at weight `ws[j]` (whether the frozen
base model OR any previously spawned skill!), across ANY arbitrary interleaving of
`s = countSpawns tr` future skill spawns and `t = countObserves tr` Fixed-Share
observation steps:
```
  ws[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) ≤ M_tr * wsFinal[j]
```
Wait—and since `wsFinal[j] ≤ 1` (by simplex preservation!), we IMMEDIATELY obtain the
explicit cumulative likelihood retention bound:
```
  ws[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) ≤ M_tr!
```
This formally proves that spawning arbitrarily many new skills NEVER causes
catastrophic overwriting of earlier learned skills (each spawn costs at most
`ln(1 / (1 - beta))` nats, and every newly spawned skill immediately inherits this
exact retention theorem from its birth step onward with `ws[new] = beta`)! -/
theorem dynamic_pool_retention_invariant {alpha beta : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    (j : Nat) :
    ∀ (tr : List PoolEvent) (ws : List Rat) (hj : j < ws.length),
      ListOnSimplex ws →
      ValidPoolTrace ws.length tr →
      let res := runDynamicPool alpha beta ws tr
      (∃ hjf : j < res.1.length,
        ListOnSimplex res.1 ∧
        ws[j] * ratPow (1 - beta) (countSpawns tr) * ratPow (1 - alpha) (countObserves tr) *
          skillCumLikelihood j tr ≤ res.2 * res.1[j]'hjf) := by
  intro tr
  induction tr with
  | nil =>
    intro ws hj hws _
    refine ⟨hj, hws, ?_⟩
    simp [runDynamicPool, countSpawns, countObserves, skillCumLikelihood]
  | cons ev rest ih =>
    intro ws hj hws hval
    cases ev with
    | spawn =>
      have hws' : ListOnSimplex (spawnSkill beta ws) := spawnSkill_preserves_simplex hb0 hb1 hws
      have hj' : j < (spawnSkill beta ws).length := by rw [spawnSkill_length]; omega
      have hval' : ValidPoolTrace (spawnSkill beta ws).length rest := by
        rw [spawnSkill_length]; exact hval
      rcases ih (spawnSkill beta ws) hj' hws' hval' with ⟨hjf, hsimp, hbound⟩
      refine ⟨hjf, hsimp, ?_⟩
      simp only [runDynamicPool, countSpawns, countObserves, skillCumLikelihood]
      rw [spawnSkill_old_weight beta ws j hj] at hbound
      have hpow : ratPow (1 - beta) (1 + countSpawns rest) =
          (1 - beta) * ratPow (1 - beta) (countSpawns rest) := by
        have hc : 1 + countSpawns rest = countSpawns rest + 1 := Nat.add_comm 1 _
        rw [hc, ratPow_succ]
      rw [hpow]
      have hlhs :
          ws[j] * ((1 - beta) * ratPow (1 - beta) (countSpawns rest)) *
              ratPow (1 - alpha) (countObserves rest) * skillCumLikelihood j rest =
          (1 - beta) * ws[j] * ratPow (1 - beta) (countSpawns rest) *
              ratPow (1 - alpha) (countObserves rest) * skillCumLikelihood j rest := by
        grind
      rw [hlhs]
      exact hbound
    | observe ps =>
      rcases hval with ⟨hlen_ps, hps_pos, hrest_val⟩
      have hlen : ws.length = ps.length := hlen_ps.symm
      have hws' : ListOnSimplex (listFixedShareStep alpha ws ps) :=
        listFixedShareStep_preserves_simplex ha0 ha1 hlen hws hps_pos
      have hlen' : (listFixedShareStep alpha ws ps).length = ws.length :=
        listFixedShareStep_length alpha ws ps hlen
      have hj' : j < (listFixedShareStep alpha ws ps).length := by rw [hlen']; exact hj
      have hval' : ValidPoolTrace (listFixedShareStep alpha ws ps).length rest := by
        rw [hlen']; exact hrest_val
      rcases ih (listFixedShareStep alpha ws ps) hj' hws' hval' with ⟨hjf, hsimp, hbound⟩
      refine ⟨hjf, hsimp, ?_⟩
      simp only [runDynamicPool, countSpawns, countObserves, skillCumLikelihood]
      have hm : 0 < listMix ws ps := listMix_pos hlen hws hps_pos
      have hmne : listMix ws ps ≠ 0 := Rat.ne_of_gt hm
      have h1ma : 0 ≤ 1 - alpha := rat_sub_nonneg_of_le ha1
      have h1mb : 0 ≤ 1 - beta := rat_sub_nonneg_of_le hb1
      have hnpos : (0 : Rat) < (ws.length : Rat) := natCast_pos_rat hws.1
      have hsh_nn : 0 ≤ alpha / (ws.length : Rat) := rat_div_nonneg ha0 hnpos
      have hjp : j < ps.length := by rw [← hlen]; exact hj
      -- One-step inequality: `(1 - alpha) * ws[j] * ps[j] ≤ listMix ws ps * ws'[j]`
      have hstep : (1 - alpha) * (ws[j] * ps[j]) ≤
          listMix ws ps * (listFixedShareStep alpha ws ps)[j]'hj' := by
        have hget_zip : (listFixedShareStep alpha ws ps)[j]'hj' =
            (1 - alpha) * ((ws[j] * ps[j]) / listMix ws ps) + alpha / (ws.length : Rat) := by
          simp only [listFixedShareStep, List.getElem_zipWith]
        rw [hget_zip, Rat.mul_add]
        have hterm1 :
            listMix ws ps * ((1 - alpha) * ((ws[j] * ps[j]) / listMix ws ps)) =
              (1 - alpha) * (ws[j] * ps[j]) := by
          rw [Rat.div_def]
          have hc : listMix ws ps * ((1 - alpha) * (ws[j] * ps[j] * (listMix ws ps)⁻¹)) =
              (1 - alpha) * (ws[j] * ps[j]) * (listMix ws ps * (listMix ws ps)⁻¹) := by grind
          rw [hc, Rat.mul_inv_cancel (listMix ws ps) hmne, Rat.mul_one]
        rw [hterm1]
        have hterm2 : 0 ≤ listMix ws ps * (alpha / (ws.length : Rat)) :=
          Rat.mul_nonneg (rat_le_of_lt hm) hsh_nn
        grind
      have htail_nn : 0 ≤ ratPow (1 - beta) (countSpawns rest) *
          ratPow (1 - alpha) (countObserves rest) * skillCumLikelihood j rest :=
        Rat.mul_nonneg
          (Rat.mul_nonneg (ratPow_nonneg h1mb _) (ratPow_nonneg h1ma _))
          (skillCumLikelihood_nonneg j rest ws.length hrest_val)
      have hmul_ih := rat_mul_le_mul_of_nonneg_left hbound (rat_le_of_lt hm)
      have hchain := rat_mul_le_mul_of_nonneg_right hstep htail_nn
      have hreassoc_rhs :
          listMix ws ps * (listFixedShareStep alpha ws ps)[j]'hj' *
            (ratPow (1 - beta) (countSpawns rest) * ratPow (1 - alpha) (countObserves rest) *
              skillCumLikelihood j rest) =
          listMix ws ps *
            ((listFixedShareStep alpha ws ps)[j]'hj' * ratPow (1 - beta) (countSpawns rest) *
              ratPow (1 - alpha) (countObserves rest) * skillCumLikelihood j rest) := by
        grind
      rw [hreassoc_rhs] at hchain
      have hcomb := Rat.le_trans hchain hmul_ih
      have hgetD : getRatOrOne ps j = ps[j] := getRatOrOne_eq_getElem ps j hjp
      have hpow : ratPow (1 - alpha) (1 + countObserves rest) =
          (1 - alpha) * ratPow (1 - alpha) (countObserves rest) := by
        have hc : 1 + countObserves rest = countObserves rest + 1 := Nat.add_comm 1 _
        rw [hc, ratPow_succ]
      rw [hgetD, hpow]
      have hlhs :
          ws[j] * ratPow (1 - beta) (countSpawns rest) *
              ((1 - alpha) * ratPow (1 - alpha) (countObserves rest)) *
              (ps[j] * skillCumLikelihood j rest) =
          (1 - alpha) * (ws[j] * ps[j]) *
            (ratPow (1 - beta) (countSpawns rest) * ratPow (1 - alpha) (countObserves rest) *
              skillCumLikelihood j rest) := by
        grind
      rw [hlhs]
      have hrhs :
          listMix ws ps * (runDynamicPool alpha beta (listFixedShareStep alpha ws ps) rest).2 *
              (runDynamicPool alpha beta (listFixedShareStep alpha ws ps) rest).1[j]'hjf =
          listMix ws ps *
            ((runDynamicPool alpha beta (listFixedShareStep alpha ws ps) rest).2 *
              (runDynamicPool alpha beta (listFixedShareStep alpha ws ps) rest).1[j]'hjf) := by
        grind
      rw [hrhs]
      exact hcomb

/-- Explicit Cumulative-Likelihood Corollary (`wsFinal[j] ≤ 1` eliminated):
For ANY existing skill `j` (frozen base OR any previously spawned skill),
```
  ws[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) ≤ M_tr.
```
-/
theorem dynamic_pool_retention_bound {alpha beta : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    (j : Nat) (tr : List PoolEvent) (ws : List Rat) (hj : j < ws.length)
    (hws : ListOnSimplex ws) (hval : ValidPoolTrace ws.length tr) :
    ws[j] * ratPow (1 - beta) (countSpawns tr) * ratPow (1 - alpha) (countObserves tr) *
        skillCumLikelihood j tr ≤
      (runDynamicPool alpha beta ws tr).2 := by
  rcases dynamic_pool_retention_invariant ha0 ha1 hb0 hb1 j tr ws hj hws hval with ⟨hjf, hsimp, hbound⟩
  have hw_le1 : (runDynamicPool alpha beta ws tr).1[j]'hjf ≤ 1 := by
    have hle := getElem_le_ratListSum _ j hjf hsimp.2.1
    rw [hsimp.2.2] at hle
    exact hle
  have hm_nn : 0 ≤ (runDynamicPool alpha beta ws tr).2 := by
    -- `M_tr * wsFinal[j] ≥ LHS ≥ 0`, or directly by induction on `tr`
    have hnn : ∀ (l : List PoolEvent) (w : List Rat),
        ListOnSimplex w → ValidPoolTrace w.length l → 0 ≤ (runDynamicPool alpha beta w l).2 := by
      intro l
      induction l with
      | nil => intro w _ _; simp [runDynamicPool]; grind
      | cons e r ihr =>
        intro w hw hv
        cases e with
        | spawn =>
          exact ihr (spawnSkill beta w) (spawnSkill_preserves_simplex hb0 hb1 hw) (by rw [spawnSkill_length]; exact hv)
        | observe ps =>
          rcases hv with ⟨hlen, hps, hrv⟩
          have hm := listMix_pos hlen.symm hw hps
          have hw' := listFixedShareStep_preserves_simplex ha0 ha1 hlen.symm hw hps
          have hr' := ihr (listFixedShareStep alpha w ps) hw' (by rw [listFixedShareStep_length alpha w ps hlen.symm]; exact hrv)
          exact Rat.mul_nonneg (rat_le_of_lt hm) hr'
    exact hnn tr ws hws hval
  have hmul : (runDynamicPool alpha beta ws tr).2 * (runDynamicPool alpha beta ws tr).1[j]'hjf ≤
      (runDynamicPool alpha beta ws tr).2 * 1 :=
    rat_mul_le_mul_of_nonneg_left hw_le1 hm_nn
  rw [Rat.mul_one] at hmul
  exact Rat.le_trans hbound hmul

/-- Post-Birth Retention Corollary for Newly Spawned Skills:
When a brand-new skill is spawned at index `jNew = ws.length` (with birth mass `beta`),
it immediately satisfies the exact retention bound across all subsequent events `post`:
```
  beta * (1 - beta)^(countSpawns post) * (1 - alpha)^(countObserves post) * L_post(jNew)
    ≤ (runDynamicPool alpha beta ws (.spawn :: post)).2
```
-/
theorem spawned_skill_post_birth_retention {alpha beta : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha ≤ 1) (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    (ws : List Rat) (post : List PoolEvent)
    (hws : ListOnSimplex ws) (hval : ValidPoolTrace ws.length (.spawn :: post)) :
    let jNew := ws.length
    beta * ratPow (1 - beta) (countSpawns post) * ratPow (1 - alpha) (countObserves post) *
        skillCumLikelihood jNew post ≤
      (runDynamicPool alpha beta ws (.spawn :: post)).2 := by
  have hws' : ListOnSimplex (spawnSkill beta ws) := spawnSkill_preserves_simplex hb0 hb1 hws
  have hjNew : ws.length < (spawnSkill beta ws).length := by rw [spawnSkill_length]; omega
  have hval' : ValidPoolTrace (spawnSkill beta ws).length post := by
    rw [spawnSkill_length]; exact hval
  have hbound := dynamic_pool_retention_bound ha0 ha1 hb0 hb1 ws.length post
    (spawnSkill beta ws) hjNew hws' hval'
  rw [spawnSkill_new_weight beta ws] at hbound
  exact hbound

end Runl.DynamicSkillPool
