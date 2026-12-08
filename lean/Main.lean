import Lean.Data.Json
import Runl

/-!
Executable Lean 4 Receipt & Trace Verifier (`runl-verify`).

Reads canonical JSON from stdin using exact integer/rational `[num, den]` pairs
(zero float parsing or rounding), strictly enforces ALL Lean theorem preconditions,
and executes the proved Lean 4 kernel functions in `Runl.*`.

Commands (JSON field `"cmd"`):
1. `"verify_fixed_share"`: Validates `0 ≤ alpha ≤ 1`, `OnSimplex w0`, and `∀ e, 0 < p e`
   on every event; runs the proved `shieldedCumLikelihood` & `fixedShareStep`; verifies
   exact equality `cumMix = cumBase` when `n_unshielded = 0` and
   `w0[eBase] * (1 - alpha)^(n_u - 1) * cumBase ≤ cumMix` when `n_u ≥ 1`.
2. `"verify_receipt_chain"`: Validates `0 ≤ budget_limit`, pre-state chaining,
   `verifier_ok && canary_ok`, functional consistency of `state → canary_loss`
   (blocking canary laundering on revisited states), `canary_delta = post - pre`,
   and `budget_used ≤ budget_limit`.
3. `"verify_dynamic_pool"`: Validates `0 ≤ alpha, beta ≤ 1`, `ListOnSimplex w0`,
   and `∀ p > 0`; runs the proved `runDynamicPool`; verifies simplex preservation
   and retention bounds for both initial experts and newly spawned post-birth skills.
4. `"verify_continual_learning"`: Validates `dim > 0`, `eta > 0`, `y ∈ {-1, 1}`,
   runs exact rational `runContinualEpochs` + `extendBasis`, and verifies exact
   orthogonality (`IsOrthBasis`) and exact 0% forgetting on all prior task inputs.
-/

open Lean (Json ToJson toJson)
open Runl.RatExtras
open Runl.EvidenceGate
open Runl.MarginShield
open Runl.OrthogonalProjection
open Runl.ContinualLearning
open Runl.DynamicSkillPool

private def parseRat (j : Json) : Except String Rat := do
  match j with
  | Json.arr #[n, d] =>
    let num ← n.getInt?
    let den ← d.getNat?
    if den = 0 then throw "zero denominator in rational"
    pure ((num : Rat) / (den : Rat))
  | _ => throw s!"expected [num, den] rational pair, got {j.compress}"

private def ratToJson (r : Rat) : Json :=
  Json.arr #[toJson r.num, toJson r.den]

private def parseRatArray (j : Json) : Except String (Array Rat) := do
  let arr ← j.getArr?
  arr.mapM parseRat

private def vecOfArray {E : Nat} (a : Array Rat) (h : a.size = E) : Fin E → Rat :=
  fun i => a[i.val]'(by omega)

/-- Strict array-backed Fixed-Share step so Lean's compiler can NEVER eta-expand
across iterations (`O(E · T)` instead of `O((E+1)^T)`). -/
private def fixedShareStepArr {E : Nat} (alpha : Rat) (wArr : { a : Array Rat // a.size = E })
    (p : Fin E → Rat) : { a : Array Rat // a.size = E } :=
  let w := vecOfArray wArr.1 wArr.2
  let m := mixLikelihood w p
  let arr := Array.ofFn (fun e : Fin E => (1 - alpha) * ((w e * p e) / m) + alpha / (E : Rat))
  ⟨arr, Array.size_ofFn⟩

private theorem fixedShareStepArr_eq {E : Nat} (alpha : Rat)
    (wArr : { a : Array Rat // a.size = E }) (p : Fin E → Rat) :
    vecOfArray (fixedShareStepArr alpha wArr p).1 (fixedShareStepArr alpha wArr p).2 =
      fixedShareStep alpha (vecOfArray wArr.1 wArr.2) p := by
  funext i
  simp [fixedShareStepArr, vecOfArray, fixedShareStep, bayesPosterior, Array.getElem_ofFn]

/-- Tail-recursive strict array-backed `shieldedCumLikelihood` (`O(E · T)` time, `O(1)` stack),
proved extensionally identical to `Runl.MarginShield.shieldedCumLikelihood`. -/
private def shieldedCumLikelihoodArrAux {E : Nat} (alpha : Rat) (eBase : Fin E) :
    Rat → { a : Array Rat // a.size = E } → List (ShieldedStep E) → Rat
  | acc, _, [] => acc
  | acc, wArr, s :: rest =>
    if s.shielded then
      shieldedCumLikelihoodArrAux alpha eBase (acc * s.p eBase) wArr rest
    else
      let w := vecOfArray wArr.1 wArr.2
      let wNext := fixedShareStepArr alpha wArr s.p
      shieldedCumLikelihoodArrAux alpha eBase (acc * mixLikelihood w s.p) wNext rest

private def shieldedCumLikelihoodArr {E : Nat} (alpha : Rat) (eBase : Fin E)
    (wArr : { a : Array Rat // a.size = E }) (steps : List (ShieldedStep E)) : Rat :=
  shieldedCumLikelihoodArrAux alpha eBase 1 wArr steps

private theorem shieldedCumLikelihoodArrAux_eq {E : Nat} (alpha : Rat) (eBase : Fin E) :
    ∀ (steps : List (ShieldedStep E)) (acc : Rat) (wArr : { a : Array Rat // a.size = E }),
      shieldedCumLikelihoodArrAux alpha eBase acc wArr steps =
        acc * shieldedCumLikelihood alpha eBase (vecOfArray wArr.1 wArr.2) steps
  | [], acc, _ => by simp [shieldedCumLikelihoodArrAux, shieldedCumLikelihood]
  | s :: rest, acc, wArr => by
    simp only [shieldedCumLikelihoodArrAux, shieldedCumLikelihood]
    cases hs : s.shielded
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [shieldedCumLikelihoodArrAux_eq alpha eBase rest (acc * mixLikelihood (vecOfArray wArr.1 wArr.2) s.p) (fixedShareStepArr alpha wArr s.p)]
      rw [fixedShareStepArr_eq, Rat.mul_assoc]
    · simp only [↓reduceIte]
      rw [shieldedCumLikelihoodArrAux_eq alpha eBase rest (acc * s.p eBase) wArr]
      rw [Rat.mul_assoc]

private theorem shieldedCumLikelihoodArr_eq {E : Nat} (alpha : Rat) (eBase : Fin E)
    (wArr : { a : Array Rat // a.size = E }) (steps : List (ShieldedStep E)) :
    shieldedCumLikelihoodArr alpha eBase wArr steps =
      shieldedCumLikelihood alpha eBase (vecOfArray wArr.1 wArr.2) steps := by
  unfold shieldedCumLikelihoodArr
  rw [shieldedCumLikelihoodArrAux_eq, Rat.one_mul]

private def rejectJson (reason : String) : Json :=
  Json.mkObj [("ok", toJson false), ("reason", toJson reason)]

private def checkSimplex {E : Nat} (w : Fin E → Rat) : Bool :=
  decide (finSum w = 1) && (List.finRange E).all (fun i => decide (0 ≤ w i))

private def checkPosLikelihoods {E : Nat} (p : Fin E → Rat) : Bool :=
  (List.finRange E).all (fun i => decide (0 < p i))

private def verifyFixedShare (j : Json) : Except String Json := do
  let alpha ← parseRat (← j.getObjVal? "alpha")
  let eBaseNat ← (← j.getObjVal? "base_expert").getNat?
  let w0Arr ← parseRatArray (← j.getObjVal? "w0")
  let E := w0Arr.size
  if E = 0 then return rejectJson "must have at least 1 expert"
  if !(decide (0 ≤ alpha) && decide (alpha ≤ 1)) then
    return rejectJson "precondition failed: alpha must satisfy 0 ≤ alpha ≤ 1"
  if hBase : eBaseNat < E then
    let eBase : Fin E := ⟨eBaseNat, hBase⟩
    let w0 : Fin E → Rat := vecOfArray w0Arr rfl
    if !checkSimplex w0 then
      return rejectJson "precondition failed: w0 must lie on the exact probability simplex"
    let eventsJson ← (← j.getObjVal? "events").getArr?
    let mut externalSteps : Array (ShieldedStep E) := #[]
    let mut wState : { a : Array Rat // a.size = E } := ⟨w0Arr, rfl⟩
    let mut nExternal : Nat := 0
    let mut nGenerated : Nat := 0
    for evJ in eventsJson do
      let prov ← (← evJ.getObjVal? "provenance").getStr?
      let shielded ← (← evJ.getObjVal? "shielded").getBool?
      let pArr ← parseRatArray (← evJ.getObjVal? "likelihoods")
      if hp : pArr.size = E then
        let p : Fin E → Rat := vecOfArray pArr hp
        if !checkPosLikelihoods p then
          return rejectJson "precondition failed: all expert likelihoods must be strictly positive"
        if prov == "external" then
          nExternal := nExternal + 1
          externalSteps := externalSteps.push { shielded := shielded, p := p }
          if !shielded then
            wState := fixedShareStepArr alpha wState p
        else if prov == "generated" then
          nGenerated := nGenerated + 1
          pure ()
        else
          return rejectJson s!"unknown provenance tag: {prov}"
      else
        return rejectJson s!"likelihood length {pArr.size} != E={E}"
    let stepsList := externalSteps.toList
    let w : Fin E → Rat := vecOfArray wState.1 wState.2
    -- Call the proved-equivalent strict array-backed Lean kernel (`O(E·T)`)
    let cumMix := shieldedCumLikelihoodArr alpha eBase ⟨w0Arr, rfl⟩ stepsList
    let cumBase := expertCumLikelihood eBase (stepsList.map (·.p))
    let nUnshielded := (unshieldedLikelihoods stepsList).length
    let floorBound : Rat :=
      if nUnshielded = 0 then
        cumBase
      else
        w0 eBase * ratPow (1 - alpha) (nUnshielded - 1) * cumBase
    let boundHolds : Bool :=
      if nUnshielded = 0 then
        decide (cumMix = cumBase)
      else
        decide (floorBound ≤ cumMix)
    let simplexOk : Bool := checkSimplex w
    let wOut : Array Json := (List.finRange E).toArray.map (fun i => ratToJson (w i))
    pure <| Json.mkObj [
      ("ok", toJson (boundHolds && simplexOk)),
      ("reason", toJson (if boundHolds && simplexOk then "ok" else "invariant check failed")),
      ("bound_holds", toJson boundHolds),
      ("simplex_ok", toJson simplexOk),
      ("n_external", toJson nExternal),
      ("n_generated_quarantined", toJson nGenerated),
      ("n_unshielded", toJson nUnshielded),
      ("cum_mix", ratToJson cumMix),
      ("cum_base", ratToJson cumBase),
      ("floor_bound", ratToJson floorBound),
      ("final_weights", Json.arr wOut)
    ]
  else
    return rejectJson s!"base_expert {eBaseNat} out of range for E={E}"

private def verifyReceiptChain (j : Json) : Except String Json := do
  let initState ← (← j.getObjVal? "initial_state").getStr?
  let initCanary ← parseRat (← j.getObjVal? "initial_canary_loss")
  let budgetLimit ← parseRat (← j.getObjVal? "budget_limit")
  if !(decide (0 ≤ budgetLimit)) then
    return rejectJson "precondition failed: budget_limit must be ≥ 0"
  let receipts ← (← j.getObjVal? "receipts").getArr?
  let mut curState := initState
  let mut curCanary := initCanary
  let mut budgetUsed : Rat := 0
  let mut stateCanary : Std.HashMap String Rat := ({} : Std.HashMap String Rat).insert initState initCanary
  let mut valid := true
  let mut reason := "ok"
  for rJ in receipts do
    let pre ← (← rJ.getObjVal? "pre_state").getStr?
    let post ← (← rJ.getObjVal? "post_state").getStr?
    let postCanary ← parseRat (← rJ.getObjVal? "post_canary_loss")
    let delta ← parseRat (← rJ.getObjVal? "canary_delta")
    let vOk ← (← rJ.getObjVal? "verifier_ok").getBool?
    let cOk ← (← rJ.getObjVal? "canary_ok").getBool?
    if pre != curState then
      valid := false; reason := s!"stale pre_state: expected {curState}, got {pre}"; break
    if !vOk || !cOk then
      valid := false; reason := "unverified receipt in ledger"; break
    -- Functional consistency of `canaryLoss : State → Rat` (blocks canary laundering!)
    match stateCanary.get? post with
    | some prevLoss =>
      if prevLoss != postCanary then
        valid := false; reason := s!"inconsistent canary_loss for revisited state {post}"; break
    | none =>
      stateCanary := stateCanary.insert post postCanary
    if delta != postCanary - curCanary then
      valid := false; reason := "canary_delta mismatch"; break
    if budgetUsed + delta > budgetLimit then
      valid := false; reason := "canary budget exceeded"; break
    curState := post
    curCanary := postCanary
    budgetUsed := budgetUsed + delta
  let budgetOk : Bool := decide (budgetUsed ≤ budgetLimit)
  let telescopingOk : Bool := decide (curCanary - initCanary = budgetUsed)
  pure <| Json.mkObj [
    ("ok", toJson (valid && budgetOk && telescopingOk)),
    ("reason", toJson (if valid && budgetOk && telescopingOk then "ok" else reason)),
    ("final_state", toJson curState),
    ("budget_used", ratToJson budgetUsed),
    ("budget_limit", ratToJson budgetLimit),
    ("telescoping_ok", toJson telescopingOk)
  ]

private def checkListSimplex (ws : List Rat) : Bool :=
  !ws.isEmpty && decide (ratListSum ws = 1) && ws.all (fun w => decide (0 ≤ w))

private def verifyDynamicPool (j : Json) : Except String Json := do
  let alpha ← parseRat (← j.getObjVal? "alpha")
  let beta ← parseRat (← j.getObjVal? "beta")
  let w0List := (← parseRatArray (← j.getObjVal? "w0")).toList
  if !(decide (0 ≤ alpha) && decide (alpha ≤ 1)) then
    return rejectJson "precondition failed: alpha must satisfy 0 ≤ alpha ≤ 1"
  if !(decide (0 ≤ beta) && decide (beta ≤ 1)) then
    return rejectJson "precondition failed: beta must satisfy 0 ≤ beta ≤ 1"
  if !checkListSimplex w0List then
    return rejectJson "precondition failed: w0 must lie on the exact probability simplex"
  let eventsJson ← (← j.getObjVal? "events").getArr?
  let mut poolEvents : Array PoolEvent := #[]
  let mut curSize := w0List.length
  for evJ in eventsJson do
    let kind ← (← evJ.getObjVal? "kind").getStr?
    if kind == "spawn" then
      poolEvents := poolEvents.push .spawn
      curSize := curSize + 1
    else if kind == "observe" then
      let ps := (← parseRatArray (← evJ.getObjVal? "likelihoods")).toList
      if ps.length != curSize then
        return rejectJson s!"observe likelihood length {ps.length} != pool size {curSize}"
      if !ps.all (fun p => decide (0 < p)) then
        return rejectJson "precondition failed: all observe likelihoods must be strictly positive"
      poolEvents := poolEvents.push (.observe ps)
    else
      return rejectJson s!"unknown dynamic pool event kind: {kind}"
  let tr := poolEvents.toList
  -- Execute the PROVED `runDynamicPool` function directly
  let (wFinal, cumMix) := runDynamicPool alpha beta w0List tr
  let simplexOk := checkListSimplex wFinal
  let nSpawns := countSpawns tr
  let nObserves := countObserves tr
  -- Check retention bound for every initial skill `j < w0List.length`
  let mut allBoundsOk := true
  for idx in List.range w0List.length do
    let w0j := getRatOrOne w0List idx
    let bound := w0j * ratPow (1 - beta) nSpawns * ratPow (1 - alpha) nObserves * skillCumLikelihood idx tr
    if !(decide (bound ≤ cumMix)) then
      allBoundsOk := false
  -- Also check post-birth retention bound (`spawned_skill_post_birth_retention`) for every spawned skill
  let mut prefixEvents : Array PoolEvent := #[]
  let mut curPoolLen := w0List.length
  let mut remaining := tr
  while !remaining.isEmpty do
    match remaining with
    | [] => break
    | ev :: rest =>
      remaining := rest
      match ev with
      | .spawn =>
        let newIdx := curPoolLen
        let (_, mPre) := runDynamicPool alpha beta w0List prefixEvents.toList
        let sPost := countSpawns rest
        let tPost := countObserves rest
        let postBound :=
          mPre * beta * ratPow (1 - beta) sPost * ratPow (1 - alpha) tPost * skillCumLikelihood newIdx rest
        if !(decide (postBound ≤ cumMix)) then
          allBoundsOk := false
        curPoolLen := curPoolLen + 1
        prefixEvents := prefixEvents.push ev
      | .observe _ =>
        prefixEvents := prefixEvents.push ev
  pure <| Json.mkObj [
    ("ok", toJson (simplexOk && allBoundsOk)),
    ("reason", toJson (if simplexOk && allBoundsOk then "ok" else "retention or simplex check failed")),
    ("simplex_ok", toJson simplexOk),
    ("bounds_ok", toJson allBoundsOk),
    ("n_spawns", toJson nSpawns),
    ("n_observes", toJson nObserves),
    ("cum_mix", ratToJson cumMix),
    ("final_weights", Json.arr (wFinal.toArray.map ratToJson))
  ]

private def dotArr (u v : Array Rat) : Rat :=
  let n := min u.size v.size
  Id.run do
    let mut s : Rat := 0
    for i in [:n] do
      s := s + u[i]! * v[i]!
    return s

/-- Strict `Array Rat` Classical Gram–Schmidt projector matching `OrthogonalProjection.projOrth`:
`v - ∑_{q ∈ basis} (⟨v, q⟩ / ⟨q, q⟩) * q`. -/
private def projOrthArr (basis : Array (Array Rat)) (v : Array Rat) : Array Rat :=
  Id.run do
    let d := v.size
    let mut r := v
    for q in basis do
      let nsq := dotArr q q
      if nsq != 0 then
        let coeff := dotArr v q / nsq
        r := Array.ofFn (n := d) (fun i => r[i.val]! - coeff * q[i.val]!)
    return r

private def extendBasisArr (basis : Array (Array Rat)) (xs : Array (Array Rat)) : Array (Array Rat) :=
  Id.run do
    let mut b := basis
    for x in xs do
      let r := projOrthArr b x
      if dotArr r r != 0 then
        b := b.push r
    return b

private def runContinualEpochsArr (basis : Array (Array Rat)) (wInit : Array Rat)
    (eta : Rat) (exs : Array (Array Rat × Rat)) (maxEpochs : Nat) :
    Array Rat × Nat × Bool :=
  Id.run do
    let d := wInit.size
    let mut dw : Array Rat := Array.replicate d (0 : Rat)
    let mut totalMistakes : Nat := 0
    for _ in [:maxEpochs] do
      let mut epochMistakes : Nat := 0
      for (x, y) in exs do
        let score := dotArr wInit x + dotArr dw x
        if !(decide (0 < y * score)) then
          let g := projOrthArr basis x
          dw := Array.ofFn (n := d) (fun i => dw[i.val]! + (eta * y) * g[i.val]!)
          epochMistakes := epochMistakes + 1
      totalMistakes := totalMistakes + epochMistakes
      if epochMistakes == 0 then
        return (dw, totalMistakes, true)
    return (dw, totalMistakes, false)

private def verifyContinualLearning (j : Json) : Except String Json := do
  let dim ← (← j.getObjVal? "dim").getNat?
  if dim = 0 then return rejectJson "precondition failed: dim must be ≥ 1"
  let tasksJson ← (← j.getObjVal? "tasks").getArr?
  let mut w : Array Rat := Array.replicate dim (0 : Rat)
  let mut basis : Array (Array Rat) := #[]
  let mut protectedInputs : Array (Array Rat × Rat) := #[]
  let mut totalMistakes : Array Nat := #[]
  let mut convergedFlags : Array Bool := #[]
  let mut zeroForgettingOk := true
  for tJ in tasksJson do
    let eta ← parseRat (← tJ.getObjVal? "eta")
    if !(decide (0 < eta)) then
      return rejectJson "precondition failed: eta must be > 0"
    let maxEpochs ← (← tJ.getObjVal? "max_epochs").getNat?
    if maxEpochs = 0 then
      return rejectJson "precondition failed: max_epochs must be ≥ 1"
    let exsJson ← (← tJ.getObjVal? "examples").getArr?
    let mut exs : Array (Array Rat × Rat) := #[]
    for exJ in exsJson do
      let xArr ← parseRatArray (← exJ.getObjVal? "x")
      let yInt ← (← exJ.getObjVal? "y").getInt?
      if xArr.size = dim then
        if yInt = 1 then
          exs := exs.push (xArr, (1 : Rat))
        else if yInt = -1 then
          exs := exs.push (xArr, (-1 : Rat))
        else
          return rejectJson s!"precondition failed: label y must be 1 or -1, got {yInt}"
      else
        return rejectJson s!"feature vector length {xArr.size} != dim={dim}"
    let (dw, mistakes, conv) := runContinualEpochsArr basis w eta exs maxEpochs
    -- Step-by-step orthogonality invariant check: `dw ∈ basis^⊥`
    for q in basis do
      if dotArr dw q != 0 then
        zeroForgettingOk := false
    w := Array.ofFn (n := dim) (fun i => w[i.val]! + dw[i.val]!)
    totalMistakes := totalMistakes.push mistakes
    convergedFlags := convergedFlags.push conv
    for (xOld, prevScore) in protectedInputs do
      if dotArr w xOld != prevScore then
        zeroForgettingOk := false
    basis := extendBasisArr basis (exs.map Prod.fst)
    for (x, _) in exs do
      protectedInputs := protectedInputs.push (x, dotArr w x)
  let mut orthOk : Bool := decide (basis.size ≤ dim)
  for i in [:basis.size] do
    let qi := basis[i]!
    if !(decide (0 < dotArr qi qi)) then orthOk := false
    for k in [:basis.size] do
      if i != k then
        if dotArr qi basis[k]! != 0 then orthOk := false
  let wArr : Array Json := w.map ratToJson
  pure <| Json.mkObj [
    ("ok", toJson (zeroForgettingOk && orthOk)),
    ("reason", toJson (if zeroForgettingOk && orthOk then "ok" else "orthogonality or zero-forgetting check failed")),
    ("zero_forgetting_ok", toJson zeroForgettingOk),
    ("orth_basis_ok", toJson orthOk),
    ("basis_rank", toJson basis.size),
    ("mistakes_per_task", Json.arr (totalMistakes.map toJson)),
    ("converged_per_task", Json.arr (convergedFlags.map toJson)),
    ("final_w", Json.arr wArr)
  ]

def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let input ← stdin.readToEnd
  match Json.parse input with
  | .error err =>
    IO.println (Json.mkObj [("ok", toJson false), ("error", toJson s!"json parse error: {err}")]).compress
    return 1
  | .ok j =>
    let res := do
      let cmd ← (← j.getObjVal? "cmd").getStr?
      match cmd with
      | "verify_fixed_share" => verifyFixedShare j
      | "verify_receipt_chain" => verifyReceiptChain j
      | "verify_dynamic_pool" => verifyDynamicPool j
      | "verify_continual_learning" => verifyContinualLearning j
      | other => throw s!"unknown cmd: {other}"
    match res with
    | .ok out =>
      IO.println out.compress
      return 0
    | .error err =>
      IO.println (Json.mkObj [("ok", toJson false), ("error", toJson err)]).compress
      return 1
