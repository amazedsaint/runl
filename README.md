# runl

Formally verified runtime and continual learning for frozen language models.

[![Lean 4.36.0](docs/badges/lean.svg)](#1-build-the-lean-proofs-and-verifier-binary)
[![Zero Sorry](docs/badges/proofs.svg)](#what-is-formally-proved)
[![Standard Axioms](docs/badges/axioms.svg)](#2-run-the-axiom-audit)
[![Python 3.11+](docs/badges/python.svg)](#quickstart)
[![License: MIT](docs/badges/license.svg)](LICENSE)

`runl` combines a self-contained Lean 4.36.0 proof kernel (no Mathlib dependency, zero `sorry`, standard axioms only), a native receipt verifier (`runl-verify`), and a matching Python/PyTorch SDK for adapting frozen models at runtime without touching backbone weights or invalidating the KV cache.

---

## Motivation

Online and continual adaptation on frozen language models tends to fail in four repeatable ways:

1. Self-contamination: training on the model's own generated tokens reinforces repetition and drift.
2. Confident-token regressions: dense updates can improve high-loss domain tokens while breaking syntax, formatting, or facts the base model already got right.
3. Catastrophic forgetting: updating a single set of weights sequentially overwrites earlier tasks.
4. Unchecked commits: noisy or poisoned updates mutate live state without a statistical gate or clean rollback.

`runl` addresses these as formal kernel invariants first. The gating, shielding, quarantine, orthogonal-projection, dynamic-pool, and transactional-commit rules are proved over exact rationals in Lean 4, compiled into `runl-verify`, and mirrored in Python and PyTorch.

---

## Architecture Overview

```text
  External Evidence (user turns, tool output, retrieved docs, verified edits)
        │    [Model-generated tokens are quarantined at the update boundary]
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Logit Margin Shield  (Runl.MarginShield / LogitMarginShield)     │
  │    High top-1 margin (μ > τ_conf) ──▶ Frozen readout (bit-exact)    │
  │    Low margin (μ ≤ τ_conf)        ──▶ Adapted probability mixture   │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 2. Fixed-Share Gate     (Runl.EvidenceGate / FixedShareEvidenceGate)│
  │    Exact Herbster-Warmuth mixture over {base, slow, fast, ...}      │
  │    Shielding tightens base-floor exponent: (T - 1) -> (n_unsh - 1)  │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 3. Continual Subspace & Dynamic Skill Pool                          │
  │    (Runl.OrthogonalProjection, Runl.ContinualLearning,              │
  │     Runl.DynamicSkillPool / OrthogonalContinualLearner)             │
  │    Exact Gram-Schmidt zero forgetting + multi-epoch convergence;    │
  │    full-rank wall |Q| = d triggers transition to DynamicSkillPool   │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 4. Mistake-Gated Memory & Transactional Commit Engine               │
  │    (Runl.MistakeCache, Runl.TransactionalCommit)                    │
  │    Bounded segment-tagged cache, reuse guard D = R U (Post \ W),    │
  │    in-place undo logs, pre-state receipts, Ladder canary gate       │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼   Exact rational JSON bridge (`[num, den]`, zero float drift)
  Compiled Lean 4 Verifier (`lean/.lake/build/bin/runl-verify`)
```

---

## Quickstart

### Prerequisites

- Lean 4.36.0 via [`elan`](https://github.com/leanprover/elan) (pinned in [`lean/lean-toolchain`](lean/lean-toolchain))
- Python 3.11+ (`pytest` and `hypothesis` for tests; `torch` optional for `MarginGatedLadderAdapter`)

### 1. Build the Lean proofs and verifier binary

```bash
cd lean
lake build
```

This builds `Runl` and compiles the native verifier binary at `lean/.lake/build/bin/runl-verify` (`39` Lake build jobs, no Mathlib download).

### 2. Run the axiom audit

```bash
lake env lean Runl/Audit.lean
```

Every audited theorem reports only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`), with no `sorryAx`, `native_decide`, or custom axioms.

### 3. Install the Python SDK and run tests

```bash
cd ..
python3 -m pip install -e ".[dev,torch]"
python3 -m pytest -v
```

The test suite cross-checks Python SDK traces and receipt chains directly against `runl-verify` and exercises the PyTorch adapter, Ladder canary gate, and property-based fuzz checks.

---

## Minimal Python Example

```python
from fractions import Fraction
from runl import (
    FixedShareEvidenceGate,
    LogitMarginShield,
    OrthogonalContinualLearner,
    Provenance,
    TransactionalLearner,
    verify_with_lean,
)

# 1. Provenance-quarantined, margin-shielded Fixed-Share gate with conservative base prior
shield = LogitMarginShield(tau_conf=Fraction(2))
gate = FixedShareEvidenceGate.conservative_base_prior(
    num_experts=3,
    base_weight=Fraction(95, 100),
    alpha=Fraction(1, 1000),
)

decision = shield.inspect_logits([Fraction(7), Fraction(4), Fraction(2)])  # margin = 3 > 2 -> shielded
gate.step(
    [Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=decision.shielded,
)

# Independently certify the exact rational trace with the compiled Lean 4 binary
verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"] and verdict["bound_holds"] and verdict["simplex_ok"]

# 2. Multi-task continual learning with exact zero forgetting on prior spans
cl = OrthogonalContinualLearner(dim=3)
cl.learn_task([([1, 0, 0], +1)], eta=1)
cl.learn_task([([1, 1, 0], -1)], eta=1)  # Task 1 score stays bit-identical
assert verify_with_lean(cl.to_lean_verify_payload())["ok"]

# 3. Transactional canary-budgeted commits with Lean-checked receipt chains
tx = TransactionalLearner("v0", initial_canary_loss=Fraction(1, 2), budget_limit=Fraction(1, 10))
tx.propose("v1", candidate_canary_loss=Fraction(52, 100))
tx.commit(verifier_ok=True, canary_ok=True)
assert verify_with_lean(tx.to_lean_verify_payload())["ok"]
```

For PyTorch integration, early-exit margin gating, KL-anchored slow-skill consolidation, and undo logs, see [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md).

---

## What Is Formally Proved

`runl` contains 43 audited theorems in `lean/Runl/` (including negative mutation counterexamples in `AntiVacuity.lean`) plus proved tail-recursive evaluator equivalences (`fixedShareStepArr_eq`, `shieldedCumLikelihoodArr_eq`) in `lean/Main.lean`.

- **Evidence gate and margin shield** (`Runl.EvidenceGate`, `Runl.MarginShield`): exact multiplicative Herbster-Warmuth $k$-switching bound over `Rat`, logit margin argmax stability ($|\delta|_{\max} < \mu / 2$), and the composite theorem showing margin shielding tightens the base-floor exponent from $T - 1$ to $n_{\text{unshielded}} - 1$ (and exact zero regret when $n_{\text{unshielded}} = 0$).
- **Linear continual learning** (`Runl.OrthogonalProjection`, `Runl.ContinualLearning`): exact zero forgetting across multi-task chains $T_1, \dots, T_K$, exact rational Cauchy-Schwarz, general step-size and parameter-free Novikoff mistake bounds, multi-epoch zero-mistake convergence (`runContinualEpochs_converges`), and a Bessel-inequality proof that fixed-dimension zero-forgetting freezes completely at $|Q| = d$.
- **Dynamic skill spawning** (`Runl.DynamicSkillPool`): growing-pool Fixed-Share retention bound $w_0[j](1-\beta)^s(1-\alpha)^t L_{\text{tr}}(j) \le M_{\text{tr}}$ and post-birth retention (`spawned_skill_post_birth_retention`) for newly added skills.
- **Provenance, episodic memory, and transactional commits** (`Runl.Provenance`, `Runl.MistakeCache`, `Runl.TransactionalCommit`): 2-trace external-projection noninterference, bounded mistake-gated cache invariants, dynamic-footprint certificate reuse ($D = R \cup (\text{Post} \setminus W)$), exact in-place undo logs (`undo ∘ apply = id`), and telescoping canary budgets.
- **Native Lean verifier** (`runl-verify`): checks exact-rational JSON traces for `verify_fixed_share`, `verify_receipt_chain`, `verify_dynamic_pool`, and `verify_continual_learning`.

See [docs/THEOREMS.md](docs/THEOREMS.md) for the plain-English walkthrough of every theorem.

---

## Empirical Summary

We evaluated `runl` across 3.3M+ tokens on five post-cutoff repositories (created late 2025 through mid-2026) at `W = 4,096` using `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, and `Meta-Llama-3.1-8B-Instruct`, along with 2,000 unseen greedy code completions, 500 general Do-No-Harm prompts, and a 2×2 BF16/NF4 quantization crossover matrix:

- **Speed and memory vs. backbone Online-LoRA:** Because adaptation sits after the frozen backbone (no backbone backprop and no KV-cache invalidation), `runl` runs `4.47×` faster at 1.5B, `5.33×` faster at 7B, and `6.66×` faster at 8B, while using 48–62% less peak VRAM.
- **4-bit NF4 crossover at 7B:** On `Qwen2.5-7B-Instruct` (`W = 4,096`), immutable 4-bit NF4 weights paired with an FP32 `runl` sidecar beat frozen full-precision 7B BF16 perplexity on both tested codebases (`2.094` vs. `2.114` on `MiroFish`; `4.750` vs. `4.770` on `graphify`) at 36.3% of BF16 weight VRAM (`5.3 GB` vs. `14.6 GB`).
- **Online perplexity and selective shielding:** All 18 model-by-stream runs at `W = 4,096` produced strictly negative 95% bootstrap CIs. Adding the zero-init recalibration head pushed 7B gains to `-1.62%` through `-2.72%` while skipping 37–54% of confident tokens.
- **Slow-skill consolidation and downstream decoding:** KL-anchored consolidation (`kl_beta=1.0`) with canary early stopping passed the Ladder statistical gate on 5/5 repositories (`-0.74%` to `-3.58%` unseen test perplexity), improved unseen top-1 accuracy and 32-token edit similarity (`+0.29 pp`) on all 5 repositories, held first-line exact match neutral (`+0.05 pp`, `p = 1.0`), and kept `500/500` (`100.0%`) general prompts bit-exact when `activation_deadzone=0.10` is enabled.
- **Adversarial checks:** Fixed-Share shut down a sleeper-agent poisoned adapter (`w_adapt = 0.9986`) within 1 unshielded token, held a `10^22+` sign-flip adapter to `+0.03%`, matched float64 to `runl-verify` within `2.22e-16`, and rejected `10/10` malformed verifier payloads.

Full tables, negative findings (including why hard target-surprise gating fails via Bayes label-selection bias, and how gains taper at `W = 16,384`), and methodology live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Downstream serving and continual-learning designs enabled by these primitives are in [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md).

---

## Scope and Limitations

Formal verification is only useful when its trust boundary is explicit. Lean proves exact algebraic and state-machine invariants of the `runl` kernel given oracle inputs (provenance tags, likelihoods, margins, and canary verdicts). It does not statically guarantee:

1. **Provenance tag honesty:** Tagging `External` vs. `Generated` sits outside the kernel. Pasting model output back as user input or echoing it through a tool launders generated text into external evidence.
2. **Indirect conditioning during generation:** Model-generated tokens remain in the prompt context and still affect how the frozen model scores later external tokens.
3. **Readout ceiling and long-context tapering:** A post-backbone sidecar refines the final distribution without altering intermediate attention layers. At `W = 16,384`, pure online perplexity gains shrink to `-0.01%` to `-0.20%`; `runl` complements rather than replaces long context.
4. **Linear / frozen-feature continual learning scope:** Exact zero-forgetting proofs cover frozen-backbone linear readouts over $\mathrm{span}(Q)$, not arbitrary unseen inputs outside $\mathrm{span}(Q)$ or deep representation drift.
5. **Floating-point numerics and rational growth:** Lean reasons over exact `Rat`, while GPU inference runs in FP32/BF16. Use `FixedShareEvidenceGate.requantize_checkpoint()` across long streams to keep `runl-verify` audit windows fast and bounded.
6. **Canary overfitting and cache-only retraction:** Repeatedly querying one small fixed canary set can overfit it (use `TransactionalLearner.canary_passes_ladder()`). Purging a segment from a bounded cache cannot resurrect entries that segment previously evicted (`bounded_purge_not_counterfactual_unlearning`); use checkpoint replay for exact counterfactual unlearning.
7. **Exogenous gating and frozen gate during decoding:** Online updates must gate strictly on input-only frozen-base margin (`margin_base(h) <= tau_conf`), never hard-thresholded target loss (`base_loss(h, y) > tau_surp`). During free-running generation there are no revealed labels to update gate weights, so start unproven adapters at conservative weights (`conservative_base_prior`) and use `activation_deadzone` for greedy decoding.

---

## Repository Layout

```text
runl/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── THEOREMS.md              # Walkthrough of all Lean 4 proofs and anti-vacuity checks
│   ├── SDK_GUIDE.md             # Python & PyTorch developer guide
│   ├── BENCHMARKS.md            # Empirical results, negative findings & adversarial tests
│   ├── ARCHITECTURES.md         # Serving & continual-learning architectures enabled
│   └── badges/                  # Self-hosted status badges
├── lean/
│   ├── lakefile.toml            # Zero-Mathlib Lean 4.36.0 project (`Runl`, `runl-verify`)
│   ├── lean-toolchain
│   ├── Main.lean                # Tail-recursive O(E*T) JSON verifier CLI (`runl-verify`)
│   ├── Runl.lean                # Root library module
│   └── Runl/
│       ├── RatExtras.lean       # Exact rational sum/product/power helpers
│       ├── EvidenceGate.lean    # BMA telescoping & Herbster-Warmuth Fixed-Share
│       ├── MarginShield.lean    # Logit margin stability & composite shielded floor
│       ├── Provenance.lean      # 2-trace noninterference & causal prefix invariance
│       ├── MistakeCache.lean    # Bounded mistake-gated memory & retraction
│       ├── TransactionalCommit.lean  # Branching DSL, D=R U (Post \ W), undo logs, canary ledger
│       ├── OrthogonalProjection.lean # Gram-Schmidt, Pythagoras, Bessel dimension bound
│       ├── ContinualLearning.lean    # Continual Novikoff, multi-task chain, full-rank wall
│       ├── DynamicSkillPool.lean     # Growing-pool Fixed-Share skill spawning
│       ├── AntiVacuity.lean     # Concrete satisfiability witnesses & negative mutations
│       └── Audit.lean           # `#print axioms` CI audit across all 43 theorems
├── papers/
│   ├── README.md                # Paper overview, figures, trust boundary & BibTeX
│   ├── runl_paper.pdf           # Compiled 19-page academic manuscript
│   ├── runl_paper.tex           # Self-contained LaTeX source
│   ├── references.bib           # BibTeX bibliography
│   ├── Makefile                 # One-command figure + PDF build
│   ├── figures/                 # Vector PDF and 300-DPI PNG figures
│   └── scripts/
│       └── generate_figures.py  # Reproducible figure generator
├── python/runl/
│   ├── __init__.py
│   ├── types.py                 # Exact `Fraction` codecs & core dataclasses
│   ├── evidence_gate.py         # `FixedShareEvidenceGate` (+ conservative prior & requantize)
│   ├── margin_shield.py         # `LogitMarginShield`
│   ├── mistake_cache.py         # `MistakeGatedEditMemory`
│   ├── transactional.py         # `TrackedStore` & `TransactionalLearner` (+ Ladder gate)
│   ├── continual.py             # `OrthogonalContinualLearner` & `DynamicSkillPool`
│   ├── torch_adapter.py         # Optional PyTorch `MarginGatedLadderAdapter` & utilities
│   └── lean_bridge.py           # Subprocess bridge to compiled `runl-verify` binary
└── tests/
    └── test_runl_conformance.py # Cross-language Python <-> Lean conformance & PyTorch tests
```

---

## Documentation, Paper, and Contributing

- [papers/README.md](papers/README.md) ([PDF](papers/runl_paper.pdf), [LaTeX](papers/runl_paper.tex)) — Self-contained academic manuscript covering the Lean 4 kernel, architecture, empirical results, and negative findings
- [docs/THEOREMS.md](docs/THEOREMS.md) — Walkthrough of the Lean 4 proofs and anti-vacuity checks
- [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) — Python and PyTorch usage guide
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Verified empirical results, negative findings, and adversarial tests
- [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) — Model and serving architectures enabled by `runl`
- [CONTRIBUTING.md](CONTRIBUTING.md) — Proof hygiene rules, testing workflow, and PR checklist
- [LICENSE](LICENSE) — MIT License
