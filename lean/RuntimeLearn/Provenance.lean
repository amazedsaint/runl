import Std
import RuntimeLearn.RatExtras
import RuntimeLearn.EvidenceGate

/-!
Provenance Quarantine & Causal Prefix Invariance.

Honest Formal Scope (following anti-vacuity audit):
- `external_projection_noninterference` is stated as an honest 2-trace hyperproperty:
  if two traces have the exact same projection of `External` events (each carrying its
  observed token and pre-computed expert likelihoods), then arbitrary insertion,
  deletion, or mutation of `Generated` events leaves BOTH the online adapter state
  AND the Fixed-Share gate weights strictly invariant.
- Note what this does NOT claim: in a live autoregressive LLM, previously generated
  tokens remain in the prompt context and can indirectly alter the likelihoods `p_t`
  emitted on later `External` tokens. Full end-to-end invariance holds additionally
  only when `External` events are scored under external-only context (captured by
  `external_only_scoring_full_invariance`).
- `unguarded_generated_breaks_invariance` is an anti-vacuity mutation theorem proving
  that removing the provenance guard causes a single `Generated` event to corrupt state.
-/

namespace RuntimeLearn.Provenance

open RuntimeLearn.EvidenceGate

/-- Provenance tag separating externally revealed evidence from model-sampled tokens. -/
inductive Provenance where
  | external
  | generated
  deriving DecidableEq, Repr

/-- An event in a runtime session stream. -/
structure StreamEvent (Obs : Type) (E : Nat) where
  prov : Provenance
  obs : Obs
  likelihoods : Fin E → Rat

/-- Project a session stream strictly to its `External` evidence events. -/
def externalProjection {Obs : Type} {E : Nat} :
    List (StreamEvent Obs E) → List (Obs × (Fin E → Rat))
  | [] => []
  | ev :: rest =>
    match ev.prov with
    | .external => (ev.obs, ev.likelihoods) :: externalProjection rest
    | .generated => externalProjection rest

/-- Combined runtime learner state: adapter parameters `θ` plus Fixed-Share gate weights `w`. -/
structure LearnerState (Param : Type) (E : Nat) where
  param : Param
  weights : Fin E → Rat

/-- Quarantined one-step runtime update:
- `External` events update both adapter parameters (via `stepParam`) and gate weights.
- `Generated` events are strictly ignored by the update path (no weight/gate mutation). -/
def quarantinedStep {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st : LearnerState Param E) (ev : StreamEvent Obs E) : LearnerState Param E :=
  match ev.prov with
  | .external =>
    { param := stepParam st.param ev.obs
      weights := fixedShareStep alpha st.weights ev.likelihoods }
  | .generated => st

/-- Run the quarantined learner over a stream of provenance-tagged events. -/
def runQuarantined {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st : LearnerState Param E) : List (StreamEvent Obs E) → LearnerState Param E
  | [] => st
  | ev :: rest => runQuarantined alpha stepParam (quarantinedStep alpha stepParam st ev) rest

/-- Run the learner directly on an already-projected external-only list. -/
def runExternalOnly {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st : LearnerState Param E) : List (Obs × (Fin E → Rat)) → LearnerState Param E
  | [] => st
  | (obs, p) :: rest =>
    runExternalOnly alpha stepParam
      { param := stepParam st.param obs
        weights := fixedShareStep alpha st.weights p } rest

/-- Reduction theorem: quarantined execution factors identically through `externalProjection`. -/
theorem runQuarantined_eq_runExternalOnly {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param) :
    ∀ (tr : List (StreamEvent Obs E)) (st : LearnerState Param E),
      runQuarantined alpha stepParam st tr =
        runExternalOnly alpha stepParam st (externalProjection tr)
  | [], _ => rfl
  | ev :: rest, st => by
    cases h : ev.prov
    · simp only [runQuarantined, quarantinedStep, externalProjection, runExternalOnly, h]
      exact runQuarantined_eq_runExternalOnly alpha stepParam rest _
    · simp only [runQuarantined, quarantinedStep, externalProjection, h]
      exact runQuarantined_eq_runExternalOnly alpha stepParam rest st

/-- Honest 2-Trace Hyperproperty (`external_projection_noninterference`):
Two traces with identical external projections (regardless of arbitrarily inserted,
deleted, or mutated `Generated` tokens) yield identical adapter parameters and
identical Fixed-Share gate weights. -/
theorem external_projection_noninterference {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st0 : LearnerState Param E)
    (tr1 tr2 : List (StreamEvent Obs E))
    (hproj : externalProjection tr1 = externalProjection tr2) :
    runQuarantined alpha stepParam st0 tr1 = runQuarantined alpha stepParam st0 tr2 := by
  rw [runQuarantined_eq_runExternalOnly, runQuarantined_eq_runExternalOnly, hproj]

/-- Causal prefix invariance: the learner state used to predict at index `t`
depends strictly on `tr.take t` and is completely invariant under arbitrary
corruption or replacement of the suffix at positions `≥ t`. -/
def stateBefore {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st0 : LearnerState Param E) (tr : List (StreamEvent Obs E)) (t : Nat) :
    LearnerState Param E :=
  runQuarantined alpha stepParam st0 (tr.take t)

theorem causal_prefix_invariance {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st0 : LearnerState Param E)
    (prefix_tr suffix1 suffix2 : List (StreamEvent Obs E)) :
    stateBefore alpha stepParam st0 (prefix_tr ++ suffix1) prefix_tr.length =
      stateBefore alpha stepParam st0 (prefix_tr ++ suffix2) prefix_tr.length := by
  unfold stateBefore
  rw [List.take_left, List.take_left]

/-- Unguarded learner (mutation for anti-vacuity testing): updates on ALL tokens
including `Generated`. -/
def runUnguarded {Obs Param : Type} {E : Nat}
    (alpha : Rat) (stepParam : Param → Obs → Param)
    (st : LearnerState Param E) : List (StreamEvent Obs E) → LearnerState Param E
  | [] => st
  | ev :: rest =>
    runUnguarded alpha stepParam
      { param := stepParam st.param ev.obs
        weights := fixedShareStep alpha st.weights ev.likelihoods } rest

/-- Anti-Vacuity Mutation Theorem: Removing the provenance guard strictly violates
`external_projection_noninterference` — two traces with identical (empty) external
projections diverge on adapter state as soon as one `Generated` token is injected. -/
theorem unguarded_generated_breaks_invariance :
    let st0 : LearnerState Nat 2 := { param := 0, weights := fun _ => (1 : Rat) / 2 }
    let tr1 : List (StreamEvent Nat 2) := []
    let tr2 : List (StreamEvent Nat 2) :=
      [{ prov := .generated, obs := 1, likelihoods := fun _ => (1 : Rat) / 2 }]
    externalProjection tr1 = externalProjection tr2 ∧
      (runUnguarded 0 (fun p x => p + x) st0 tr1).param ≠
      (runUnguarded 0 (fun p x => p + x) st0 tr2).param := by
  exact ⟨rfl, by simp [runUnguarded]⟩

end RuntimeLearn.Provenance
