import Lean.Data.Json
import RuntimeLearn

/-!
Executable Lean 4 Receipt & Trace Verifier (`runtime-learn-verify`).

Reads canonical JSON from stdin using exact integer/rational `(num, den)` pairs
(zero float parsing or rounding) and executes the exact Lean 4 functions proved in
`RuntimeLearn.EvidenceGate`, `RuntimeLearn.MarginShield`, `RuntimeLearn.Provenance`,
and `RuntimeLearn.TransactionalCommit`.

Commands (JSON field `"cmd"`):
1. `"verify_fixed_share"`: Runs exact rational Fixed-Share (with optional provenance
   quarantine and margin shield) over a trace, checks the proved lower bound
   `w_0(eBase) * (1 - alpha)^(n_u - 1) * L_T(eBase) ≤ M_T`, and emits exact final
   weights and cumulative likelihood as `[num, den]`.
2. `"verify_receipt_chain"`: Verifies a transactional receipt chain with exact
   pre-state binding, verifier/canary flags, and telescoping canary budget.
-/

open Lean (Json ToJson toJson)
open RuntimeLearn.RatExtras
open RuntimeLearn.EvidenceGate
open RuntimeLearn.MarginShield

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

private def verifyFixedShare (j : Json) : Except String Json := do
  let alpha ← parseRat (← j.getObjVal? "alpha")
  let eBaseNat ← (← j.getObjVal? "base_expert").getNat?
  let w0Arr ← parseRatArray (← j.getObjVal? "w0")
  let E := w0Arr.size
  if E = 0 then throw "must have at least 1 expert"
  if hBase : eBaseNat < E then
    let eBase : Fin E := ⟨eBaseNat, hBase⟩
    let w0 : Fin E → Rat := vecOfArray w0Arr rfl
    let eventsJson ← (← j.getObjVal? "events").getArr?
    let mut w := w0
    let mut cumMix : Rat := 1
    let mut cumBase : Rat := 1
    let mut nExternal : Nat := 0
    let mut nGenerated : Nat := 0
    let mut nUnshielded : Nat := 0
    for evJ in eventsJson do
      let prov ← (← evJ.getObjVal? "provenance").getStr?
      let shielded ← (← evJ.getObjVal? "shielded").getBool?
      let pArr ← parseRatArray (← evJ.getObjVal? "likelihoods")
      if hp : pArr.size = E then
        let p : Fin E → Rat := vecOfArray pArr hp
        if prov == "external" then
          nExternal := nExternal + 1
          cumBase := cumBase * p eBase
          if shielded then
            cumMix := cumMix * p eBase
          else
            nUnshielded := nUnshielded + 1
            let m := mixLikelihood w p
            if m ≤ 0 then throw "non-positive mixture likelihood"
            cumMix := cumMix * m
            w := fixedShareStep alpha w p
        else if prov == "generated" then
          nGenerated := nGenerated + 1
          -- Provenance quarantine: generated events NEVER update w or cumMix
          pure ()
        else
          throw s!"unknown provenance tag: {prov}"
      else
        throw s!"likelihood length {pArr.size} != E={E}"
    let floorBound : Rat :=
      if nUnshielded = 0 then
        cumBase
      else
        w0 eBase * ratPow (1 - alpha) (nUnshielded - 1) * cumBase
    let boundHolds : Bool := decide (floorBound ≤ cumMix)
    let wSum : Rat := finSum w
    let simplexOk : Bool := decide (wSum = 1) &&
      (List.finRange E).all (fun i => decide (0 ≤ w i))
    let wOut : Array Json := (List.finRange E).toArray.map (fun i => ratToJson (w i))
    pure <| Json.mkObj [
      ("ok", toJson (boundHolds && simplexOk)),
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
    throw s!"base_expert {eBaseNat} out of range for E={E}"

private def verifyReceiptChain (j : Json) : Except String Json := do
  let initState ← (← j.getObjVal? "initial_state").getStr?
  let initCanary ← parseRat (← j.getObjVal? "initial_canary_loss")
  let budgetLimit ← parseRat (← j.getObjVal? "budget_limit")
  let receipts ← (← j.getObjVal? "receipts").getArr?
  let mut curState := initState
  let mut curCanary := initCanary
  let mut budgetUsed : Rat := 0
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
    if delta != postCanary - curCanary then
      valid := false; reason := "canary_delta mismatch"; break
    if budgetUsed + delta > budgetLimit then
      valid := false; reason := "canary budget exceeded"; break
    curState := post
    curCanary := postCanary
    budgetUsed := budgetUsed + delta
  let telescopingOk : Bool := decide (curCanary - initCanary = budgetUsed)
  pure <| Json.mkObj [
    ("ok", toJson (valid && telescopingOk)),
    ("reason", toJson reason),
    ("final_state", toJson curState),
    ("budget_used", ratToJson budgetUsed),
    ("budget_limit", ratToJson budgetLimit),
    ("telescoping_ok", toJson telescopingOk)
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
      | other => throw s!"unknown cmd: {other}"
    match res with
    | .ok out =>
      IO.println out.compress
      return 0
    | .error err =>
      IO.println (Json.mkObj [("ok", toJson false), ("error", toJson err)]).compress
      return 1
