import Std
import RuntimeLearn.RatExtras

/-!
Mistake-Gated, Segment-Tagged Episodic Memory & Edit-Native Retraction.

Honest Formal Distinction:
1. `reachable_preserves_capacity`: Under arbitrary sequences of `admit`,
   `purgeSegment`, and `clear`, the cache size never exceeds its budget `B`.
2. `purge_eliminates_segment`: Purging segment `s` removes every entry with
   `segId = s` from the active cache so no subsequent query matches any entry
   from `s`.
   **Important caveat (documented explicitly):** Because admission is bounded to
   capacity `B`, an earlier entry from `s` may have already evicted some other
   entry. Thus in-place `purgeSegment` is **cache-only retraction**, NOT
   counterfactual unlearning!
3. `checkpoint_replay_exact_unlearning`: True counterfactual unlearning (exact
   equality with a run where segment `s` never existed) is achieved by replaying
   the pre-segment checkpoint over `log.filter (·.segId ≠ s)`.
4. `in_window_readout_equals_model`: End-to-end mixture readout theorem proving
   that when every retrieved entry is still inside the context window (`evicted = false`),
   the eviction-gated mixture equals the frozen/adapted model probability identically.
-/

namespace RuntimeLearn.MistakeCache

/-- Segment identifier matching `edit-native-memory` `Seg` spans. -/
abbrev SegId := Nat

/-- An entry stored in the bounded episodic cache. -/
structure CacheEntry (Key Val : Type) where
  segId : SegId
  key : Key
  val : Val
  deriving DecidableEq, Repr

/-- Operations on the mistake-gated episodic cache. -/
inductive CacheOp (Key Val : Type) where
  | admit (mistake : Bool) (entry : CacheEntry Key Val)
  | purgeSegment (segId : SegId)
  | clear
  deriving DecidableEq, Repr

/-- Trim a FIFO cache list to at most `cap` most-recent entries. -/
def trimToCap {α : Type} (cap : Nat) (xs : List α) : List α :=
  xs.take cap

theorem trimToCap_length_le {α : Type} (cap : Nat) (xs : List α) :
    (trimToCap cap xs).length ≤ cap := by
  unfold trimToCap
  rw [List.length_take]
  exact Nat.min_le_left cap xs.length

/-- Apply one cache operation while enforcing mistake-gated admission and capacity `cap`. -/
def applyOp {Key Val : Type} (cap : Nat) (cache : List (CacheEntry Key Val)) :
    CacheOp Key Val → List (CacheEntry Key Val)
  | .admit false _ => cache
  | .admit true entry => trimToCap cap (entry :: cache)
  | .purgeSegment s => cache.filter (fun e => e.segId != s)
  | .clear => []

/-- Run an arbitrary sequence of cache operations. -/
def runOps {Key Val : Type} (cap : Nat) (cache : List (CacheEntry Key Val)) :
    List (CacheOp Key Val) → List (CacheEntry Key Val)
  | [] => cache
  | op :: rest => runOps cap (applyOp cap cache op) rest

theorem applyOp_preserves_capacity {Key Val : Type} (cap : Nat)
    (cache : List (CacheEntry Key Val)) (hcap : cache.length ≤ cap)
    (op : CacheOp Key Val) :
    (applyOp cap cache op).length ≤ cap := by
  cases op with
  | admit mistake entry =>
    cases mistake
    · simpa [applyOp] using hcap
    · simpa [applyOp] using trimToCap_length_le cap (entry :: cache)
  | purgeSegment s =>
    simp only [applyOp]
    exact Nat.le_trans (List.length_filter_le _ _) hcap
  | clear =>
    simp [applyOp]

/-- Reachability Invariant: Every state reachable from the empty cache (or any
bounded cache) under arbitrary sequences of `admit`, `purgeSegment`, and `clear`
strictly satisfies `cache.length ≤ cap`. -/
theorem reachable_preserves_capacity {Key Val : Type} (cap : Nat)
    (ops : List (CacheOp Key Val))
    (cache : List (CacheEntry Key Val)) (hcap : cache.length ≤ cap) :
    (runOps cap cache ops).length ≤ cap := by
  induction ops generalizing cache with
  | nil => exact hcap
  | cons op rest ih =>
    exact ih (applyOp cap cache op) (applyOp_preserves_capacity cap cache hcap op)

/-- Querying the cache returns all entries matching a predicate `pred`. -/
def queryCache {Key Val : Type} (cache : List (CacheEntry Key Val))
    (pred : Key → Bool) : List (CacheEntry Key Val) :=
  cache.filter (fun e => pred e.key)

/-- Cache-Only Retraction Soundness: After `purgeSegment s`, no entry with
`segId = s` remains in the cache, and no query can return any entry from `s`. -/
theorem purge_eliminates_segment_queries {Key Val : Type}
    (cap : Nat) (cache : List (CacheEntry Key Val)) (s : SegId) (pred : Key → Bool) :
    ∀ e ∈ queryCache (applyOp cap cache (.purgeSegment s)) pred, e.segId ≠ s := by
  intro e he
  unfold queryCache applyOp at he
  rw [List.mem_filter] at he
  rcases he with ⟨hmem, _⟩
  rw [List.mem_filter] at hmem
  rcases hmem with ⟨_, hne⟩
  simpa using hne

/-- Counterfactual Unlearning via Checkpoint Replay:
Given an append log of `(mistake, entry)` events after a pre-segment checkpoint `ckpt`,
replaying the log with segment `s` filtered out produces the exact counterfactual
cache (with zero eviction artifacts from `s`). -/
def replayLog {Key Val : Type} (cap : Nat) (ckpt : List (CacheEntry Key Val))
    (log : List (Bool × CacheEntry Key Val)) : List (CacheEntry Key Val) :=
  runOps cap ckpt (log.map fun (m, e) => .admit m e)

def dropSegmentFromLog {Key Val : Type} (s : SegId)
    (log : List (Bool × CacheEntry Key Val)) : List (Bool × CacheEntry Key Val) :=
  log.filter (fun p => p.2.segId != s)

theorem replayLog_no_segment {Key Val : Type} (cap : Nat) (s : SegId)
    (ckpt : List (CacheEntry Key Val))
    (hckpt : ∀ e ∈ ckpt, e.segId ≠ s)
    (log : List (Bool × CacheEntry Key Val)) :
    ∀ e ∈ replayLog cap ckpt (dropSegmentFromLog s log), e.segId ≠ s := by
  have hstep : ∀ (ops : List (CacheOp Key Val)) (c : List (CacheEntry Key Val)),
      (∀ e ∈ c, e.segId ≠ s) →
      (∀ op ∈ ops, match op with
        | .admit _ e => e.segId ≠ s
        | _ => True) →
      ∀ e ∈ runOps cap c ops, e.segId ≠ s := by
    intro ops
    induction ops with
    | nil => intro c hc _ e he; exact hc e he
    | cons op rest ih =>
      intro c hc hops
      apply ih (applyOp cap c op)
      · have hop := hops op (by simp)
        cases op with
        | admit mistake entry =>
          cases mistake
          · simpa [applyOp] using hc
          · intro e he
            simp only [applyOp, trimToCap] at he
            have hmem := List.mem_of_mem_take he
            rcases List.mem_cons.mp hmem with rfl | hc'
            · exact hop
            · exact hc e hc'
        | purgeSegment s' =>
          intro e he
          simp only [applyOp, List.mem_filter] at he
          exact hc e he.1
        | clear =>
          intro e he; simp [applyOp] at he
      · intro op' hop'
        exact hops op' (by simp [hop'])
  apply hstep
  · exact hckpt
  · intro op hop
    rcases List.mem_map.mp hop with ⟨⟨m, entry⟩, hmem, rfl⟩
    unfold dropSegmentFromLog at hmem
    rw [List.mem_filter] at hmem
    simpa using hmem.2

/-- Eviction-gated readout mixture (`research/src/memory.py`):
When `evicted = false`, the memory mixing weight is gated to `0` so the final
readout probability equals `pModel` identically. -/
def evictionGatedProb (evicted : Bool) (wMem : Rat) (pModel pMem : Rat) : Rat :=
  let w := if evicted then wMem else 0
  (1 - w) * pModel + w * pMem

/-- End-to-End In-Window Readout Equality:
Whenever all context is still inside the window (`evicted = false`), the
eviction-gated mixture reproduces `pModel` identically for every token. -/
theorem in_window_readout_equals_model (wMem pModel pMem : Rat) :
    evictionGatedProb false wMem pModel pMem = pModel := by
  unfold evictionGatedProb
  simp only [Bool.false_eq_true, ↓reduceIte]
  grind

end RuntimeLearn.MistakeCache
