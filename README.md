# `runl`

**Formally verified runtime and continual learning for frozen language models.**

[![Lean 4.36.0](docs/badges/lean.svg)](#1-build-the-lean-proofs-and-verifier-binary)
[![Zero Sorry](docs/badges/proofs.svg)](#what-is-formally-proved)
[![Standard Axioms](docs/badges/axioms.svg)](#2-run-the-axiom-audit)
[![Python 3.11+](docs/badges/python.svg)](#quickstart)
[![License: MIT](docs/badges/license.svg)](LICENSE)

`runl` pairs a **self-contained Lean 4.36.0 formal kernel** (zero Mathlib dependencies, zero `sorry`, standard axioms only) with a **1-to-1 Python & PyTorch SDK** and a **compiled Lean receipt verifier (`runl-verify`)**.

---

## Why `runl`?

Adapting a frozen language model at runtime is deceptively fragile. Four failure modes show up immediately in practice:

1. **Self-contamination:** Updating on the model's own generated tokens reinforces repetition and drift.
2. **Confident-token regressions:** Dense online updates often improve high-loss domain tokens while subtly breaking already-confident syntax, JSON, or tool-call tokens.
3. **Catastrophic forgetting:** Sequential task updates overwrite weights needed for earlier tasks.
4. **Unchecked commits:** Bad or poisoned batches mutate live state without a bounded canary budget or exact rollback.

`runl` treats these as **kernel invariants first**—proving them over exact rationals in Lean 4, compiling the proved kernel to a native verifier binary, and exposing clean Python and PyTorch primitives that mirror the verified specification.

---

## Architecture Overview

```text
  External Evidence (user turns, tool output, retrieved docs, verified edits)
        │    [Model-generated tokens are quarantined at the update boundary]
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Logit Margin Shield  (Runl.MarginShield / LogitMarginShield)     │
  │    High top-1 margin (μ > τ_conf) ──▶ Frozen readout (0 giveback)   │
  │    Low margin / surprised         ──▶ Adapted mixture               │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 2. Fixed-Share Gate     (Runl.EvidenceGate / FixedShareEvidenceGate)│
  │    Exact Herbster–Warmuth mixture over {base, slow, fast, …}        │
  │    Shielding tightens regret exponent: (T - 1) ──▶ (n_unshielded-1) │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 3. Continual Subspace & Dynamic Skill Pool                          │
  │    (Runl.OrthogonalProjection, Runl.ContinualLearning,              │
  │     Runl.DynamicSkillPool / OrthogonalContinualLearner)             │
  │    Exact Gram–Schmidt zero forgetting + multi-epoch convergence;    │
  │    full-rank wall |Q| = d signals transition to DynamicSkillPool    │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 4. Mistake-Gated Memory & Transactional Commit Engine               │
  │    (Runl.MistakeCache, Runl.TransactionalCommit)                    │
  │    Bounded segment-tagged cache, dynamic reuse guard D=R∪(Post\W),  │
  │    exact in-place undo log, pre-state-bound receipts, canary budget │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼   Exact rational JSON bridge (`[num, den]`, zero float drift)
  Compiled Lean 4 Verifier (`lean/.lake/build/bin/runl-verify`)
```

---

## Quickstart

### Prerequisites
- **Lean 4.36.0** via [`elan`](https://github.com/leanprover/elan) (pinned in [`lean/lean-toolchain`](lean/lean-toolchain))
- **Python 3.11+** (`pytest` for tests; `torch` optional for `SurpriseGatedLadderAdapter`)

### 1. Build the Lean proofs and verifier binary

```bash
cd lean
lake build
```

This compiles the Lean 4 library (`Runl` and all 10 proof/helper modules, plus `Main`, zero Mathlib download required) into the native verifier CLI at `lean/.lake/build/bin/runl-verify` (`39` Lake build jobs).

### 2. Run the axiom audit

```bash
lake env lean Runl/Audit.lean
```

Every audited theorem reports only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`)—zero `sorryAx`, zero `native_decide`, and zero custom axioms.

### 3. Install the Python SDK and run conformance tests

```bash
cd ..
python3 -m pip install -e ".[dev,torch]"
python3 -m pytest -v
```

The test suite checks Python SDK traces and receipt chains bit-for-bit against the compiled Lean 4 `runl-verify` executable.

---

## Minimal Python Example

```python
from fractions import Fraction
from runl import (
    DynamicSkillPool,
    FixedShareEvidenceGate,
    LogitMarginShield,
    OrthogonalContinualLearner,
    Provenance,
    TransactionalLearner,
    verify_with_lean,
)

# 1. Provenance-quarantined, margin-shielded Fixed-Share gate
shield = LogitMarginShield(tau_conf=Fraction(2))
gate = FixedShareEvidenceGate(num_experts=3, alpha=Fraction(1, 100), base_expert=0)

decision = shield.inspect_logits([Fraction(7), Fraction(4), Fraction(2)])  # margin = 3 > 2 -> shielded
gate.step(
    [Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=decision.shielded,
)

# Independently certify the exact rational trace with the compiled Lean 4 binary
verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"]

# 2. Multi-task continual learning with exact zero forgetting on prior spans
cl = OrthogonalContinualLearner(dim=3)
cl.learn_task([([1, 0, 0], +1)], eta=1)
cl.learn_task([([1, 1, 0], -1)], eta=1)  # Task 1 score stays bit-identical!
assert verify_with_lean(cl.to_lean_verify_payload())["ok"]

# 3. Transactional canary-budgeted commits with Lean-checked receipt chains
tx = TransactionalLearner("v0", initial_canary_loss=Fraction(1, 2), budget_limit=Fraction(1, 10))
tx.propose("v1", candidate_canary_loss=Fraction(52, 100))
tx.commit(verifier_ok=True, canary_ok=True)
assert verify_with_lean(tx.to_lean_verify_payload())["ok"]
```

For full API examples—including the PyTorch `SurpriseGatedLadderAdapter` and `TrackedStore` undo logs—see **[docs/SDK_GUIDE.md](docs/SDK_GUIDE.md)**.

---

## What Is Formally Proved

`runl` contains **43 audited theorems** (including 3 negative mutation counterexamples in `AntiVacuity.lean`) plus concrete satisfiability witnesses across its Lean 4 modules. Highlights:

- **Fixed-Share & Shielded Regret (`Runl.EvidenceGate`, `Runl.MarginShield`):** Exact multiplicative Herbster–Warmuth $k$-switching bound over `Rat`, logit margin argmax stability ($|\delta|_{\max} < \mu/2$), and the composite theorem proving margin shielding reduces the base-floor exponent from $T - 1$ to $n_{\text{unshielded}} - 1$ (and exact `0` regret when $n_{\text{unshielded}} = 0$).
- **Continual Learning in the Linear / Frozen-Feature Model (`Runl.OrthogonalProjection`, `Runl.ContinualLearning`):** Simultaneous exact zero forgetting across arbitrary multi-task chains $T_1, \dots, T_K$, exact rational Cauchy–Schwarz, general step-size $0 < \eta < 2\gamma/R^2$ and parameter-free Novikoff bounds, **multi-epoch zero-mistake convergence** (`runContinualEpochs_converges`), plus a Bessel-inequality proof that fixed-dimension zero-forgetting freezes completely once $|Q| = d$.
- **Dynamic Skill Spawning (`Runl.DynamicSkillPool`):** Growing-pool Fixed-Share retention bound $w_0[j](1-\beta)^s(1-\alpha)^t L_{\text{tr}}(j) \le M_{\text{tr}}$ plus the post-birth retention corollary (`spawned_skill_post_birth_retention`) for newly spawned skills.
- **Provenance, Episodic Memory & Transactional Commits (`Runl.Provenance`, `Runl.MistakeCache`, `Runl.TransactionalCommit`):** 2-trace external-projection noninterference, bounded mistake-gated cache invariants, dynamic-footprint certificate reuse ($D = R \cup (\text{Post} \setminus W)$) over a branching transaction DSL, exact in-place undo logs (`undo ∘ apply = id`), and telescoping canary budgets.
- **Native Lean Verifier (`runl-verify`):** Independently checks exact-rational JSON traces for `verify_fixed_share`, `verify_receipt_chain`, `verify_dynamic_pool`, and `verify_continual_learning`.

Read the full plain-English theorem guide in **[docs/THEOREMS.md](docs/THEOREMS.md)**.

---

## Honest Scope & Limitations

Formal verification is only useful when its trust boundary is stated plainly. **What Lean proves** are exact algebraic and state-machine invariants of the `runl` kernel given oracle inputs (tags, likelihoods, logits/margins, and verifier/canary verdicts). **What Lean cannot prove statically:**

1. **Provenance tag honesty:** Tagging `External` vs. `Generated` sits outside the kernel. Copy-pasting model text back as user input or echoing it through a tool launders `Generated` into `External`.
2. **Indirect conditioning in live generation:** Model-generated tokens remain in the prompt context and can still influence how the frozen model scores future external tokens.
3. **Linear / frozen-feature scope for continual learning:** Exact zero-forgetting proofs cover frozen-backbone linear readouts over $\mathrm{span}(Q)$ (prior training inputs and their linear span), not arbitrary held-out test points outside $\mathrm{span}(Q)$ or deep nonlinear representation drift.
4. **Floating-point numerics & rational growth:** Lean reasons over exact rationals (`Rat`), while GPU inference runs in FP32/BF16. Exact rational Fixed-Share denominators grow across long streams; production deployments should periodically re-quantize or audit checkpoint windows.
5. **Canary overfitting & cache-only retraction:** Repeatedly checking commits against one fixed finite canary set can overfit the canary (reusable holdout). Likewise, purging a segment from a bounded cache cannot resurrect entries that segment previously evicted (proved explicitly by `bounded_purge_not_counterfactual_unlearning`); use checkpoint replay when exact counterfactual unlearning is required.

---

## Repository Layout

```text
runl/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── THEOREMS.md              # Plain-English guide to every Lean 4 theorem
│   └── SDK_GUIDE.md             # Python & PyTorch developer guide
├── lean/
│   ├── lakefile.toml            # Zero-Mathlib Lean 4.36.0 project (`Runl`, `runl-verify`)
│   ├── lean-toolchain
│   ├── Main.lean                # Native JSON verifier CLI (`runl-verify`)
│   ├── Runl.lean                # Root library module
│   └── Runl/
│       ├── RatExtras.lean       # Exact rational sum/product/power helpers
│       ├── EvidenceGate.lean    # BMA telescoping & Herbster–Warmuth Fixed-Share
│       ├── MarginShield.lean    # Logit margin stability & composite shielded floor
│       ├── Provenance.lean      # 2-trace noninterference & causal prefix invariance
│       ├── MistakeCache.lean    # Bounded mistake-gated memory & retraction
│       ├── TransactionalCommit.lean  # Branching DSL, D=R∪(Post\W), undo logs, canary ledger
│       ├── OrthogonalProjection.lean # Gram–Schmidt, Pythagoras, Bessel dimension bound
│       ├── ContinualLearning.lean    # Continual Novikoff, multi-task chain, full-rank wall
│       ├── DynamicSkillPool.lean     # Growing-pool Fixed-Share skill spawning
│       ├── AntiVacuity.lean     # Concrete satisfiability witnesses & negative mutations
│       └── Audit.lean           # `#print axioms` CI audit across all 39 theorems
├── python/runl/
│   ├── __init__.py
│   ├── types.py                 # Exact `Fraction` codecs & core dataclasses
│   ├── evidence_gate.py         # `FixedShareEvidenceGate`
│   ├── margin_shield.py         # `LogitMarginShield`
│   ├── mistake_cache.py         # `MistakeGatedEditMemory`
│   ├── transactional.py         # `TrackedStore` & `TransactionalLearner`
│   ├── continual.py             # `OrthogonalContinualLearner` & `DynamicSkillPool`
│   ├── torch_adapter.py         # Optional PyTorch `SurpriseGatedLadderAdapter`
│   └── lean_bridge.py           # Subprocess bridge to compiled `runl-verify` binary
└── tests/
    └── test_runl_conformance.py # Cross-language Python ↔ Lean conformance & PyTorch tests
```

---

## Documentation & Contributing

- **[docs/THEOREMS.md](docs/THEOREMS.md)** — Detailed walkthrough of all Lean 4 proofs and anti-vacuity checks
- **[docs/SDK_GUIDE.md](docs/SDK_GUIDE.md)** — Practical API guide for Python and PyTorch users
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Proof hygiene rules, testing workflow, and PR checklist
- **[LICENSE](LICENSE)** — MIT License
