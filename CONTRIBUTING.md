# Contributing to `runl`

Contributions are welcome! Because `runl` uses a formally verified Lean 4 kernel as its source of truth, pull requests must maintain strict proof and conformance hygiene.

## Proof Standards (`lean/Runl/`)

1. **Zero `sorry`, zero `admit`, zero warnings:** `cd lean && lake build` must exit `0` cleanly.
2. **Standard axioms only:** Every public theorem must be listed in `lean/Runl/Audit.lean` and depend exclusively on `[propext, Classical.choice, Quot.sound]`.
   - Do **not** use `native_decide` (introduces `Lean.ofReduceBool`).
   - Do **not** declare custom `axiom`s or `unsafe` / `@[implemented_by]` shortcuts in proof modules.
3. **Zero external Lean dependencies:** Keep `lean/Runl/` strictly within Lean 4.36.0 `Std` so fresh builds finish in seconds without downloading Mathlib.
4. **Anti-vacuity discipline:** For any new headline theorem, add a concrete satisfiability witness (and ideally a negative mutation counterexample showing that removing the guard breaks the invariant) in `lean/Runl/AntiVacuity.lean`.

## SDK & Conformance Standards (`python/runl/`, `tests/`)

1. **Exact kernel parity:** Changes to transition semantics in `lean/Runl/` must be mirrored in both `lean/Main.lean` (`runl-verify`) and `python/runl/`.
2. **Cross-language tests:** Add conformance tests in `tests/test_runl_conformance.py` verifying Python SDK outputs against the compiled `runl-verify` binary.

## Running All Checks Locally

```bash
# 1. Build Lean library & verifier binary
cd lean
lake build

# 2. Audit axioms
lake env lean Runl/Audit.lean

# 3. Run Python & Lean conformance tests
cd ..
python3 -m pytest -v
```
