import Std

/-!
Exact rational arithmetic helpers for `Runl`.

Kept strictly within Lean 4.36 `Std` (zero Mathlib dependency) so proofs build
in seconds and depend only on standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
-/

namespace Runl.RatExtras

/-- Sum of a function over `Fin n`. -/
def finSum {n : Nat} (f : Fin n → Rat) : Rat :=
  (List.finRange n).foldl (fun acc i => acc + f i) 0

/-- Exact power of a rational number by a natural exponent. -/
def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | k + 1 => x * ratPow x k

@[simp] theorem ratPow_zero (x : Rat) : ratPow x 0 = 1 := rfl
@[simp] theorem ratPow_succ (x : Rat) (k : Nat) : ratPow x (k + 1) = x * ratPow x k := rfl

theorem ratPow_nonneg {x : Rat} (hx : 0 ≤ x) : ∀ k : Nat, 0 ≤ ratPow x k
  | 0 => by simp [ratPow]; grind
  | k + 1 => Rat.mul_nonneg hx (ratPow_nonneg hx k)

theorem ratPow_pos {x : Rat} (hx : 0 < x) : ∀ k : Nat, 0 < ratPow x k
  | 0 => by simp [ratPow]; grind
  | k + 1 => Rat.mul_pos hx (ratPow_pos hx k)

/-- Exact product of a list of rationals. -/
def ratProd : List Rat → Rat
  | [] => 1
  | x :: xs => x * ratProd xs

@[simp] theorem ratProd_nil : ratProd [] = 1 := rfl
@[simp] theorem ratProd_cons (x : Rat) (xs : List Rat) : ratProd (x :: xs) = x * ratProd xs := rfl

theorem ratProd_nonneg : ∀ {xs : List Rat}, (∀ x ∈ xs, 0 ≤ x) → 0 ≤ ratProd xs
  | [], _ => by simp [ratProd]; grind
  | x :: xs, h =>
    Rat.mul_nonneg (h x (by simp)) (ratProd_nonneg fun y hy => h y (by simp [hy]))

theorem ratProd_pos : ∀ {xs : List Rat}, (∀ x ∈ xs, 0 < x) → 0 < ratProd xs
  | [], _ => by simp [ratProd]; grind
  | x :: xs, h =>
    Rat.mul_pos (h x (by simp)) (ratProd_pos fun y hy => h y (by simp [hy]))

/-- Rational order helpers using Lean 4.36 `grind`. -/
theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  grind

theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  grind

theorem rat_le_of_lt {a b : Rat} (h : a < b) : a ≤ b := by
  grind

theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : 0 ≤ b - a := by
  grind

theorem rat_le_of_sub_nonneg {a b : Rat} (h : 0 ≤ b - a) : a ≤ b := by
  grind

theorem rat_mul_sub (c a b : Rat) : c * (b - a) = c * b - c * a := by
  grind

theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha (rat_le_of_lt (Rat.inv_pos.mpr hb))

theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

theorem rat_mul_le_mul_of_nonneg_left {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) :
    c * a ≤ c * b := by
  have h1 : 0 ≤ b - a := rat_sub_nonneg_of_le h
  have h2 : 0 ≤ c * (b - a) := Rat.mul_nonneg hc h1
  rw [rat_mul_sub] at h2
  exact rat_le_of_sub_nonneg h2

theorem rat_mul_le_mul_of_nonneg_right {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [Rat.mul_comm a c, Rat.mul_comm b c]
  exact rat_mul_le_mul_of_nonneg_left h hc

theorem rat_mul_le_mul_nonneg {a b c d : Rat}
    (hab : a ≤ b) (hcd : c ≤ d) (ha : 0 ≤ a) (hd : 0 ≤ d) :
    a * c ≤ b * d := by
  have h1 : a * c ≤ a * d := rat_mul_le_mul_of_nonneg_left hcd ha
  have h2 : a * d ≤ b * d := rat_mul_le_mul_of_nonneg_right hab hd
  exact Rat.le_trans h1 h2

theorem natCast_nonneg_rat : ∀ n : Nat, (0 : Rat) ≤ (n : Rat)
  | 0 => by decide
  | k + 1 => by
    have hk := natCast_nonneg_rat k
    have hsucc : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by simp [Rat.natCast_add]
    rw [hsucc]
    grind

theorem natCast_pos_rat {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  cases n with
  | zero => contradiction
  | succ k =>
    have hk := natCast_nonneg_rat k
    have hsucc : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by simp [Rat.natCast_add]
    rw [hsucc]
    grind

theorem natCast_ne_zero_rat {n : Nat} (hn : 0 < n) : ((n : Rat) ≠ 0) :=
  Rat.ne_of_gt (natCast_pos_rat hn)

/-- Helper: `foldl (· + f ·) acc l = acc + foldl (· + f ·) 0 l`. -/
theorem foldl_add_shift {α : Type} (f : α → Rat) :
    ∀ (l : List α) (acc : Rat),
      l.foldl (fun a x => a + f x) acc = acc + l.foldl (fun a x => a + f x) 0
  | [], acc => by simp [Rat.add_zero]
  | x :: xs, acc => by
    simp only [List.foldl_cons]
    rw [foldl_add_shift f xs (acc + f x), foldl_add_shift f xs (0 + f x),
        Rat.zero_add, Rat.add_assoc]

/-- Sum of a list via `foldl`. -/
def listSum {α : Type} (l : List α) (f : α → Rat) : Rat :=
  l.foldl (fun acc x => acc + f x) 0

@[simp] theorem listSum_nil {α : Type} (f : α → Rat) : listSum [] f = 0 := rfl

theorem listSum_cons {α : Type} (x : α) (xs : List α) (f : α → Rat) :
    listSum (x :: xs) f = f x + listSum xs f := by
  unfold listSum
  simp only [List.foldl_cons, Rat.zero_add]
  exact foldl_add_shift f xs (f x)

theorem finSum_eq_listSum {n : Nat} (f : Fin n → Rat) :
    finSum f = listSum (List.finRange n) f := rfl

theorem listSum_congr {α : Type} (l : List α) {f g : α → Rat}
    (h : ∀ x ∈ l, f x = g x) : listSum l f = listSum l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, h x (by simp),
        ih (fun y hy => h y (by simp [hy]))]

theorem finSum_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    finSum f = finSum g :=
  listSum_congr (List.finRange n) (fun i _ => h i)

theorem listSum_add {α : Type} (l : List α) (f g : α → Rat) :
    listSum l (fun x => f x + g x) = listSum l f + listSum l g := by
  induction l with
  | nil => simp [Rat.add_zero]
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, listSum_cons, ih]
    grind

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i + g i) = finSum f + finSum g :=
  listSum_add (List.finRange n) f g

theorem listSum_mul_left {α : Type} (l : List α) (c : Rat) (f : α → Rat) :
    listSum l (fun x => c * f x) = c * listSum l f := by
  induction l with
  | nil => simp [Rat.mul_zero]
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, ih, Rat.mul_add]

theorem finSum_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum (fun i => c * f i) = c * finSum f :=
  listSum_mul_left (List.finRange n) c f

theorem listSum_mul_right {α : Type} (l : List α) (f : α → Rat) (c : Rat) :
    listSum l (fun x => f x * c) = listSum l f * c := by
  induction l with
  | nil => simp [Rat.zero_mul]
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, ih, Rat.add_mul]

theorem finSum_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    finSum (fun i => f i * c) = finSum f * c :=
  listSum_mul_right (List.finRange n) f c

theorem listSum_const {α : Type} (l : List α) (c : Rat) :
    listSum l (fun _ => c) = (l.length : Rat) * c := by
  induction l with
  | nil => simp [Rat.zero_mul]
  | cons _ xs ih =>
    rw [listSum_cons, ih, List.length_cons]
    have hcast : ((xs.length + 1 : Nat) : Rat) = (xs.length : Rat) + 1 := by
      simp [Rat.natCast_add]
    rw [hcast, Rat.add_mul, Rat.one_mul, Rat.add_comm]

theorem finSum_const {n : Nat} (c : Rat) :
    finSum (n := n) (fun _ => c) = (n : Rat) * c := by
  rw [finSum_eq_listSum, listSum_const, List.length_finRange]

theorem listSum_nonneg {α : Type} (l : List α) {f : α → Rat}
    (h : ∀ x ∈ l, 0 ≤ f x) : 0 ≤ listSum l f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons x xs ih =>
    rw [listSum_cons]
    exact Rat.add_nonneg (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem finSum_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f :=
  listSum_nonneg (List.finRange n) (fun i _ => h i)

theorem single_le_listSum {α : Type} (l : List α) {f : α → Rat}
    (hnn : ∀ x ∈ l, 0 ≤ f x) {a : α} (ha : a ∈ l) :
    f a ≤ listSum l f := by
  induction l with
  | nil => cases ha
  | cons x xs ih =>
    rw [listSum_cons]
    rcases List.mem_cons.mp ha with rfl | hmem
    · have hxs : 0 ≤ listSum xs f := listSum_nonneg xs (fun y hy => hnn y (by simp [hy]))
      grind
    · have hfx : 0 ≤ f x := hnn x (by simp)
      have h1 : f a ≤ listSum xs f := ih (fun y hy => hnn y (by simp [hy])) hmem
      grind

theorem single_le_finSum {n : Nat} {f : Fin n → Rat}
    (hnn : ∀ i, 0 ≤ f i) (i : Fin n) : f i ≤ finSum f :=
  single_le_listSum (List.finRange n) (fun j _ => hnn j) (List.mem_finRange i)

theorem listSum_le_listSum {α : Type} (l : List α) {f g : α → Rat}
    (h : ∀ x ∈ l, f x ≤ g x) : listSum l f ≤ listSum l g := by
  induction l with
  | nil => exact Rat.le_refl
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons]
    exact rat_add_le_add (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i, f i ≤ g i) : finSum f ≤ finSum g :=
  listSum_le_listSum (List.finRange n) (fun i _ => h i)

theorem listSum_pos_of_mem_pos {α : Type} (l : List α) {f : α → Rat}
    (hnn : ∀ x ∈ l, 0 ≤ f x) {a : α} (ha : a ∈ l) (hpos : 0 < f a) :
    0 < listSum l f :=
  rat_lt_of_lt_of_le hpos (single_le_listSum l hnn ha)

theorem finSum_pos_of_pos {n : Nat} {f : Fin n → Rat}
    (hnn : ∀ i, 0 ≤ f i) (i : Fin n) (hpos : 0 < f i) :
    0 < finSum f :=
  listSum_pos_of_mem_pos (List.finRange n) (fun j _ => hnn j) (List.mem_finRange i) hpos

theorem ratPow_add (x : Rat) (a b : Nat) :
    ratPow x (a + b) = ratPow x a * ratPow x b := by
  induction a with
  | zero => simp [ratPow, Rat.one_mul]
  | succ k ih =>
    rw [Nat.succ_add, ratPow_succ, ratPow_succ, ih, Rat.mul_assoc]

theorem rat_div_le_div_of_pos {a b c : Rat} (h : a ≤ b) (hc : 0 < c) :
    a / c ≤ b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_le_mul_of_nonneg_right h (rat_le_of_lt (Rat.inv_pos.mpr hc))

theorem listSum_single_of_not_mem {α : Type} [DecidableEq α] (l : List α) (j : α) (c : Rat)
    (hnot : j ∉ l) : listSum l (fun x => if x = j then c else 0) = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [listSum_cons]
    have hne : x ≠ j := fun heq => hnot (by simp [heq])
    have hnot' : j ∉ xs := fun hmem => hnot (by simp [hmem])
    simp [hne, ih hnot', Rat.zero_add]

theorem listSum_single_of_nodup {α : Type} [DecidableEq α] (l : List α) (j : α) (c : Rat)
    (hnd : l.Nodup) (hmem : j ∈ l) :
    listSum l (fun x => if x = j then c else 0) = c := by
  induction l with
  | nil => cases hmem
  | cons x xs ih =>
    rw [listSum_cons]
    rcases List.nodup_cons.mp hnd with ⟨hxnot, hndxs⟩
    rcases List.mem_cons.mp hmem with rfl | hmemxs
    · simp only [↓reduceIte, listSum_single_of_not_mem xs j c hxnot, Rat.add_zero]
    · have hne : x ≠ j := fun heq => hxnot (heq ▸ hmemxs)
      simp only [hne, ↓reduceIte, ih hndxs hmemxs, Rat.zero_add]

theorem finSum_single {n : Nat} (j : Fin n) (c : Rat) :
    finSum (fun i : Fin n => if i = j then c else 0) = c :=
  listSum_single_of_nodup (List.finRange n) j c (List.nodup_finRange n) (List.mem_finRange j)

end Runl.RatExtras
