# runl

**Safe Online Router & Canary Firewall** for any LLM fleet, with a control kernel proved in Lean 4 (and optional frozen-backbone PyTorch runtime adaptation).

[![Lean 4.36.0](docs/badges/lean.svg)](#1-build-the-lean-proofs-and-verifier-binary)
[![Zero Sorry](docs/badges/proofs.svg)](#what-is-formally-proved)
[![Standard Axioms](docs/badges/axioms.svg)](#2-run-the-axiom-audit)
[![Python 3.11+](docs/badges/python.svg)](#quickstart)
[![License: MIT](docs/badges/license.svg)](LICENSE)

## At a glance

- **What it is.** Rules for moving traffic between several language models or prompts, proved in Lean 4, with a Python SDK that applies them. The SDK keeps one route as a safe baseline, shifts weight toward routes that score well on audited requests and blocks bad rollouts. A compiled program, `runl-verify`, rechecks the recorded decisions using exact fractions.
- **Program and neighbours.** Online learning and control with checked bounds. The project stands alone. The Lean kernel in [lean](lean/) uses only Lean's own `Std` library. The core SDK in [python/runl](python/runl/) has no dependencies. An optional PyTorch adapter sits on top of a frozen model.
- **Main results.**
  1. The mixed route does almost as well as any schedule of routes with few switches. This is the exact Herbster-Warmuth Fixed-Share bound over fractions, for audited rounds with positive scores. Proved in Lean: `fixed_share_k_switch_bound` in [EvidenceGate.lean](lean/Runl/EvidenceGate.lean).
  2. A checked configuration change, written in the project's small transaction language, can be reused on another state if the two states agree on the keys it read and on the inspected keys it did not write. Proved in Lean: `certificate_reuse_sound` in [TransactionalCommit.lean](lean/Runl/TransactionalCommit.lean).
  3. A linear model on fixed features that updates only in directions orthogonal to old inputs keeps every earlier score unchanged, however many tasks follow. Once the protected inputs fill the feature space it cannot correct any new mistake without forgetting. Proved in Lean: `multi_task_zero_forgetting_chain` and `full_rank_continual_impossibility` in [ContinualLearning.lean](lean/Runl/ContinualLearning.lean).
  4. The fast Fixed-Share evaluator inside `runl-verify` equals its specification. Proved in Lean: `shieldedCumLikelihoodArr_eq` in [Main.lean](lean/Main.lean).
  5. Choosing which tokens to learn from by their loss made the raw adapters worse, by 3.4% to 32.1% in perplexity. This is a negative result recorded in the [benchmark notes](docs/BENCHMARKS.md#1-summary-ledger-proved-disproved-and-measured), with no raw log in the repository.
- **What it does not show.**
  - The proofs cover the exact arithmetic of the control kernel. The serving path, the statistical rollout tests, the HTTP adapters and the PyTorch adapter are tested code. [Scope and Trust Boundary](#scope-and-trust-boundary) has the details.
  - Two of the four verifier commands, `verify_receipt_chain` and `verify_continual_learning`, use separate code that is not proved equal to the Lean library.
  - The GPU speed, memory and perplexity figures cannot be rerun from this repository. It has no script, data manifest, seeds or raw logs for them.
  - The bounds are classical. The contribution is an exact version in Lean without Mathlib. They apply to scores after the SDK's scoring functions clamp them and round them to fractions, by default on a grid of 1/1,000,000. No theorem here bounds the effect of that step.
- **Check it yourself.** `cd lean && lake build && lake env lean Runl/Audit.lean`. It needs [Elan](https://github.com/leanprover/elan), which fetches Lean 4.36.0, and no Mathlib download. Once the toolchain is installed the build takes seconds. The audit prints the axioms behind all 51 listed theorems.

Every document is listed in the [documentation map](docs/README.md).

## What `runl` does

`runl` gives any LLM fleet—OpenAI, Anthropic, vLLM, SGLang, Ollama, prompt templates, RAG pipelines, LoRA pools, or quantized local models—a **machine-checked safety envelope** for online routing and canary rollouts. Its control kernel is proved over exact rationals in Lean 4.36.0 (**51 audited theorems**, counting supporting lemmas and small counterexamples, zero Mathlib dependency, zero `sorry`, standard axioms only), compiled into a native verifier (`runl-verify`) that is tail-recursive and $O(ET)$ on Fixed-Share traces, and mirrored in a zero-dependency Python SDK.

---

## Practical Use Cases at a Glance

If you run more than one model, prompt, RAG pipeline, or LoRA in production, `runl` solves four day-to-day problems out of the box—each backed by a runnable script in [`examples/`](examples/) and detailed in [docs/USE_CASES.md](docs/USE_CASES.md):

| Practical Scenario | What `runl` Does Automatically | Try It Now |
|---|---|---|
| **Cost/quality cascade** | Shifts traffic to a 5× cheaper small/quantized model when tasks are easy, shuts down a silently corrupted "sleeper" route in 1 audit, and auto-escalates back to your flagship model when difficulty spikes. | [`examples/01_cost_quality_cascade.py`](examples/01_cost_quality_cascade.py) |
| **Safe prompt / model rollouts** | Blocks rollouts that improve global averages while breaking 1–2% JSON schemas, spiking p99 latency, regressing a critical slice (e.g., `billing`), or drifting mid-deploy (TOCTOU)—with 1-call exact rollback. | [`examples/02_canary_prompt_rollout.py`](examples/02_canary_prompt_rollout.py) |
| **Hot-spawning & outage failover** | Admits new model releases at conservative mass (`beta`), fails closed to `baseline` on HTTP 500/429/timeouts with zero dropped requests, and auto-retires routes that degrade post-deploy. | [`examples/03_dynamic_fleet_autodemote.py`](examples/03_dynamic_fleet_autodemote.py) |
| **Compliance & exact unlearning** | Quarantines unverified model-generated feedback (2-trace noninterference) and restores exact counterfactual state via checkpoint replay when deleting poisoned tenant overrides. | [`examples/04_tenant_isolation_and_unlearning.py`](examples/04_tenant_isolation_and_unlearning.py) |

---

## Why a Verified Router & Canary Firewall?

Rolling out prompts, LoRAs, quantized checkpoints, or multi-model routing policies in production breaks in five repeatable ways:

1. **Silent regressions & sleeper routes:** A challenger model or prompt looks strong on day 1, then degrades silently after an upstream change, cold KV cache, or domain shift.
2. **Bandit feedback violations:** Feeding partial single-route outcomes into full-information expert-mixing rules breaks regret bounds.
3. **Canary traps:** Mean-up / slice-down regressions (Simpson's paradox), p99 tail latency spikes, 1–2% JSON schema breaks, peeking/optional-stopping false positives, and TOCTOU config drift between canary verdict and promotion.
4. **Self-contamination:** Routing or adapting on unverified model-generated outputs reinforces drift and repetition.
5. **Unverified rollbacks:** Partial config writes leave production in split-brain states without exact undo or audit receipts.

`runl` turns these into explicit formal invariants first, and checks live traces and commit receipts independently with `runl-verify`.

---

## Architecture Overview

```text
  Incoming Request (prompt, request_id, provenance: External | Generated)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. Two-Clock Safe Online Router  (SafeFleetRouter)                      │
  │    • Serve Clock (fast path): 1 route via frozen Fixed-Share weights,   │
  │      confidence shield, activation deadzone, fail-closed base failover. │
  │    • Audit Clock (pre-committed keyed coin / audit_step): full-info     │
  │      shadow fan-out -> total exact-Q FullInfoStep -> Fixed-Share update │
  │      with auto multi-window floor-grid requantization & quarantine.     │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 2. 4-Layer Canary Firewall  (CanaryFirewall & FleetDeploymentController)│
  │    • Layer 1: Hard guardrails (schema, p99 latency, cost, refusals, SRM)│
  │    • Layer 2: Paired Ladder z-gate / scaled mSPRT + slice non-infer.    │
  │    • Layer 3: TOCTOU guard D = R U (Post \ W) + phantom-key check +     │
  │      exact in-place undo (undo o apply = id) + atomic fsync persistence │
  │    • Layer 4: Dynamic hot-spawn (DynamicSkillPool) + sleeper auto-demote│
  ├─────────────────────────────────────────────────────────────────────────┤
  │ 3. Optional Frozen-Backbone PyTorch Sidecar  (runl[torch])              │
  │    • BF16 / 4-bit NF4 immutable ROM + FP32 post-backbone sidecar RAM    │
  │      (zero backbone backprop, intact KV caches, KL-anchored slow skills)│
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼   Thread-safe exact-rational JSON bridge (`[num, den]`, zero float drift)
  Compiled Lean 4 Verifier (`lean/.lake/build/bin/runl-verify`)
```

---

## Quickstart

### Prerequisites

- Lean 4.36.0 via [`elan`](https://github.com/leanprover/elan) (pinned in [`lean/lean-toolchain`](lean/lean-toolchain))
- Python 3.11+ (zero external dependencies for core router, firewall, providers, and CLI; `pytest` + `hypothesis` for tests; `torch` optional for post-backbone sidecar adaptation)

### 1. Build the Lean proofs and verifier binary

```bash
cd lean
lake build
```

Builds `Runl` and compiles the native verifier binary at `lean/.lake/build/bin/runl-verify` (`39` Lake build jobs, no Mathlib download).

### 2. Run the axiom audit

```bash
lake env lean Runl/Audit.lean
```

All **51 audited theorems** report only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`), with zero `sorryAx`, zero `native_decide`, and zero custom axioms.

### 3. Install the SDK, run exhaustive tests, and run the built-in chaos benchmark

```bash
cd ..
python3 -m pip install -e ".[dev,torch]"
python3 -m pytest -v
python3 -m runl.cli bench
```

---

## Minimal Python Example

```python
from fractions import Fraction
from runl import (
    CallableRoute,
    CanaryExampleOutcome,
    CanaryFirewall,
    HardGuardrailConfig,
    Provenance,
    SafeFleetRouter,
    score_to_likelihood,
)

# 1. Universal Safe Online Router across any LLM fleet (OpenAI, Anthropic, vLLM, local, prompts)
base = CallableRoute("gpt_baseline", lambda p: {"text": f"base:{p}", "metadata": {"q": 0.85}})
fast = CallableRoute("fast_small", lambda p: {"text": f"fast:{p}", "metadata": {"q": 0.93}})

router = SafeFleetRouter(
    [base, fast],
    baseline="gpt_baseline",
    alpha=Fraction(1, 500),
    base_prior=Fraction(95, 100),
    activation_deadzone=0.10,
    audit_rate=1.0,  # pre-committed shadow audit rate (e.g. 0.05 in prod)
    scorer=lambda _prompt, resp: score_to_likelihood(resp.metadata["q"], temperature=0.1),
    requantize_every=256,
    rng_seed=42,
)

res = router.serve("Classify invoice #42", request_id="req-1", provenance=Provenance.EXTERNAL)
assert res.response.ok is True

# Independently certify all audit windows + cross-window continuity with Lean 4
cert = router.certify_with_lean(all_windows=True)
assert cert["ok"] and cert["continuity_ok"]

# 2. 4-Layer Transactional Canary Firewall with TOCTOU guard, exact undo, and Lean receipts
fw = CanaryFirewall(
    {"baseline_route": "gpt_baseline", "prompt_v": "v1", "tokenizer_hash": "sha256:aaa"},
    initial_canary_loss=Fraction(1, 2),
    budget_limit=Fraction(5, 100),
    guardrails=HardGuardrailConfig(max_schema_break_rate=0.005, max_p99_latency_ratio=1.5),
    use_msprt=True,
)
outcomes = [
    CanaryExampleOutcome(
        f"ex-{i}",
        baseline_loss=0.50,
        candidate_loss=0.42 + (0.01 if i % 2 == 0 else -0.01),
        baseline_latency_ms=25.0,
        candidate_latency_ms=26.0,
    )
    for i in range(60)
]
committed, verdict, _ = fw.prepare_and_commit(
    lambda tx: (tx.read("tokenizer_hash"), tx.write("prompt_v", "v2")),
    outcomes,
)
assert committed and verdict.passed
assert fw.certify_with_lean()["ok"]
```

For OpenAI/vLLM/Anthropic HTTP adapters, `FleetDeploymentController`, low-level kernel APIs, and optional PyTorch frozen-backbone sidecars, see [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md).

---

## What Is Formally Proved

`runl` contains **51 audited library theorems** in `lean/Runl/` (including negative mutation counterexamples in `AntiVacuity.lean`) plus proved tail-recursive evaluator equivalences for Fixed-Share (`fixedShareStepArr_eq`, `shieldedCumLikelihoodArr_eq`) in `lean/Main.lean`:

- **Online Fleet Routing, Multi-Window Requantization & Circuit Breakers** (`Runl.EvidenceGate`, `Runl.MarginShield`): exact multiplicative Herbster–Warmuth $k$-switching bound over `Rat`, logit margin argmax stability ($\|\delta\|_\infty < \mu / 2$), composite margin-shielded base floor tightening the exponent from $T - 1$ to $n_u - 1$, **exact floor-grid checkpoint compaction** (`requantizeWeights_base_ge`, `requantizeWeights_onSimplex`, `multiWindow_base_floor` proving that the base floor survives arbitrarily many compacted audit windows, at the cost of one extra factor $1-\alpha$), and **fail-closed circuit-breaker fallback** (`safeLikelihoods_pos`, `bayesPosterior_const`, `cb_all_tripped_zero_regret`, `cb_base_floor`).
- **Provenance Quarantine** (`Runl.Provenance`): 2-trace external-projection noninterference and causal prefix invariance.
- **Transactional Canary Firewall** (`Runl.TransactionalCommit`): dynamic-footprint certificate reuse guard $D = R \cup (\mathrm{Post} \setminus W)$, exact in-place undo logs ($\mathrm{undo} \circ \mathrm{apply} = \mathrm{id}$), and pre-state-bound receipt chains with exact telescoping canary budgets.
- **Episodic Override Memory & Unlearning** (`Runl.MistakeCache`): bounded capacity $B$, segment purge, exact checkpoint replay, and formal counterexample proving bounded in-place purge $\neq$ counterfactual unlearning.
- **Continual Learning & Dynamic Fleet Spawning** (`Runl.OrthogonalProjection`, `Runl.ContinualLearning`, `Runl.DynamicSkillPool`): exact $\mathbb{Q}^d$ Gram–Schmidt zero forgetting across multi-task chains, multi-epoch Novikoff convergence, Mathlib-free Bessel full-rank impossibility at $|Q| = d$, and growing-pool Fixed-Share spawning with post-birth retention (`spawned_skill_post_birth_retention`).

See [docs/THEOREMS.md](docs/THEOREMS.md) for the plain-English walkthrough of the audited theorems.

---

## Verification & Empirical Summary

- **Exhaustive Router & Firewall Test Suite (`38/38` passing, zero warnings):** Covers Hypothesis exact-rational scoring fuzzing, two-clock bandit-update prevention, 10+ verifier tamper mutations, adaptive switching adversary across 8 requantized windows, 16-thread concurrent hammering (1,600 requests), 10,000-step 20-window endurance (< 2 ms/step, all 20 windows + continuity certified by Lean 4), 1,000 A/A peeking rollouts under mSPRT, bad-canary zoo (schema break, p99 tail spike, Simpson's paradox slice regression, refusal increase, cost 2×, SRM, variance-hacking), phantom-key TOCTOU abort, synchronized rollback + atomic crash persistence, and live localhost TCP/HTTP OpenAI + Anthropic fault injection (500, 429, malformed JSON, socket timeouts).
- **Live Multi-Model LLM Fleet & Frozen-Backbone Benchmarks:** Evaluated both live multi-model routing (`Qwen2.5-7B-Instruct` 4-bit NF4 + `Qwen2.5-1.5B-Instruct` BF16 + sleeper route + `CanaryFirewall`) and 3.3M+ tokens of post-backbone runtime adaptation across `Qwen2.5-1.5B`, `Qwen2.5-7B`, and `Llama-3.1-8B` (`4.47×`–`6.66×` faster and `48%`–`62%` less peak VRAM than backbone Online-LoRA; 7B 4-bit NF4 ROM + FP32 `runl` RAM beating static 7B BF16 on both tested post-cutoff codebases at `36.3%` of BF16 weight VRAM; `500/500` bit-exact general Do-No-Harm via `activation_deadzone=0.10`). These are the author's own measurements. The repository has [no script or raw logs](docs/BENCHMARKS.md#what-can-be-rerun-from-this-repository) to repeat them.

Full results, negative findings (including outcome-dependent selection bias in target-loss gating and long-context tapering at `W = 16,384`), and methodology live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [papers/runl_paper.pdf](papers/runl_paper.pdf).

---

## Scope and Trust Boundary

Lean 4 verifies exact algebraic and state-machine invariants of the control kernel over $\mathbb{Q}$, and `runl-verify` independently checks logged traces and receipt chains. Outside that verified kernel:

1. **Scorer and provenance honesty:** The host application must accurately tag `External` vs. `Generated` events and supply a trustworthy outcome scorer/verifier.
2. **Audit-to-serve generalization:** Fixed-Share regret bounds hold strictly on full-information audited rounds (`audit_step` / pre-committed shadow audits); generalizing from sampled audits to un-audited serve traffic relies on standard sampling concentration outside Lean.
3. **Statistical canary tests:** `canary_passes_ladder` and `canary_passes_msprt` are empirical statistical filters (plug-in variance estimates), not distribution-free Lean theorems.
4. **Optional neural sidecar scope:** Post-backbone readout adapters refine output distributions without modifying intermediate attention routing; gains taper at `W = 16,384` (`-0.01%` to `-0.20%`).

---

## Repository Layout

```text
runl/
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml               # Zero-dep core SDK + `runl` CLI + `[torch,dev]` extras
├── docs/
│   ├── README.md                # Documentation map
│   ├── USE_CASES.md             # Plain-English mental model, 6 production playbooks & tuning guide
│   ├── THEOREMS.md              # Walkthrough of the Lean 4 theorems & anti-vacuity checks
│   ├── SDK_GUIDE.md             # SafeFleetRouter, CanaryFirewall, providers & PyTorch guide
│   ├── BENCHMARKS.md            # Fleet verification, live LLM benchmarks & negative findings
│   ├── ARCHITECTURES.md         # Downstream serving & continual-learning architectures
│   └── badges/                  # Self-hosted status badges
├── examples/
│   ├── 01_cost_quality_cascade.py           # Cost/quality cascade, escalation & sleeper shutdown
│   ├── 02_canary_prompt_rollout.py          # 4-layer CanaryFirewall, slice guard, TOCTOU & rollback
│   ├── 03_dynamic_fleet_autodemote.py       # Hot-spawning new models, failover & auto-demotion
│   └── 04_tenant_isolation_and_unlearning.py # Provenance quarantine & counterfactual unlearning
├── lean/
│   ├── lakefile.toml            # Zero-Mathlib Lean 4.36.0 project (`Runl`, `runl-verify`)
│   ├── lean-toolchain
│   ├── Main.lean                # JSON verifier CLI (`runl-verify`), O(E*T) on Fixed-Share traces
│   ├── Runl.lean                # Root library module
│   └── Runl/
│       ├── RatExtras.lean       # Exact rational sum/product/power helpers
│       ├── EvidenceGate.lean    # BMA, Fixed-Share, multi-window requantize & circuit breakers
│       ├── MarginShield.lean    # Logit margin stability & composite shielded floor
│       ├── Provenance.lean      # 2-trace noninterference & causal prefix invariance
│       ├── MistakeCache.lean    # Bounded mistake-gated memory & retraction
│       ├── TransactionalCommit.lean  # Branching DSL, D=R U (Post \ W), undo logs, canary ledger
│       ├── OrthogonalProjection.lean # Gram-Schmidt, Pythagoras, Bessel dimension bound
│       ├── ContinualLearning.lean    # Continual Novikoff, multi-task chain, full-rank wall
│       ├── DynamicSkillPool.lean     # Growing-pool Fixed-Share skill spawning
│       ├── AntiVacuity.lean     # Concrete satisfiability witnesses & negative mutations
│       └── Audit.lean           # `#print axioms` audit across all 51 theorems
├── papers/
│   ├── README.md                # Academic manuscript overview, figures & BibTeX
│   ├── runl_paper.pdf           # Compiled 19-page academic manuscript
│   ├── runl_paper.tex           # Self-contained LaTeX source
│   ├── references.bib           # BibTeX bibliography
│   ├── Makefile                 # One-command figure + PDF build
│   ├── figures/                 # Vector PDF and 300-DPI PNG figures
│   └── scripts/
│       └── generate_figures.py  # Reproducible figure generator
├── python/runl/
│   ├── __init__.py              # Public exports (router, firewall, providers, scoring & kernel)
│   ├── router.py                # Two-clock `SafeFleetRouter` (serve + full-info shadow audits)
│   ├── firewall.py              # 4-layer TOCTOU-proof `CanaryFirewall` & deployment controller
│   ├── providers.py             # OpenAI/vLLM, Anthropic, callable, timeout & chaos adapters
│   ├── scoring.py               # Exact-rational outcome/logprob/utility calibrators
│   ├── cli.py                   # `runl verify` & `runl bench` CLI
│   ├── types.py                 # Exact `Fraction` codecs & core dataclasses
│   ├── evidence_gate.py         # `FixedShareEvidenceGate` (+ conservative prior & requantize)
│   ├── margin_shield.py         # `LogitMarginShield`
│   ├── mistake_cache.py         # `MistakeGatedEditMemory`
│   ├── transactional.py         # `TrackedStore` & `TransactionalLearner` (+ Ladder gate)
│   ├── continual.py             # `OrthogonalContinualLearner` & `DynamicSkillPool`
│   ├── torch_adapter.py         # Optional PyTorch `MarginGatedLadderAdapter` & utilities
│   └── lean_bridge.py           # Thread-safe arbitrary-precision bridge to `runl-verify`
└── tests/
    ├── test_runl_conformance.py                # Core Python <-> Lean conformance & PyTorch tests
    ├── test_router_and_firewall_exhaustive.py  # Fuzz, chaos, concurrency, TOCTOU & 10k endurance
    └── test_http_providers_live.py             # Live localhost OpenAI/Anthropic HTTP fault tests
```

---

## Documentation, Examples, Paper, and Contributing

- [docs/README.md](docs/README.md): documentation map, with every document grouped by purpose
- [docs/USE_CASES.md](docs/USE_CASES.md) — Plain-English walkthrough, 6 practical production playbooks, and parameter tuning cheat sheet
- [`examples/`](examples/) — Standalone runnable scripts for cost/quality cascades, canary rollouts, dynamic failover, and tenant unlearning
- [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) — `SafeFleetRouter`, `CanaryFirewall`, HTTP providers, and optional PyTorch guide
- [docs/THEOREMS.md](docs/THEOREMS.md) — Walkthrough of the audited Lean 4 theorems and anti-vacuity checks
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Exhaustive fleet tests, live LLM benchmarks, and negative findings
- [papers/README.md](papers/README.md) ([PDF](papers/runl_paper.pdf), [LaTeX](papers/runl_paper.tex)) — Self-contained academic manuscript
- [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) — Downstream serving and continual-learning designs
- [CONTRIBUTING.md](CONTRIBUTING.md) — Proof hygiene rules, testing workflow, and PR checklist
- [LICENSE](LICENSE) — MIT License
