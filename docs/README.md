# Documentation map

Every document in this repository, grouped by what you want to do. Paths are relative to this folder. If you are new, read the [front page](../README.md) first.

## Start here

- [Front page](../README.md): what `runl` is, what is proved, what is not, and a minimal Python example.
- [Use cases and playbooks](USE_CASES.md): a plain-English model of how it works, six worked situations, tuning defaults and when not to use it.
- [Runnable examples](../examples/): four scripts that need only the core SDK. They print a result from `runl-verify`, so build the Lean project first.
  - [Cost and quality cascade](../examples/01_cost_quality_cascade.py)
  - [Canary rollout of a prompt](../examples/02_canary_prompt_rollout.py)
  - [Adding a route and retiring it when it fails](../examples/03_dynamic_fleet_autodemote.py)
  - [Tenant isolation and deletion by replay](../examples/04_tenant_isolation_and_unlearning.py)

## Results and evidence

- [Benchmarks and research notes](BENCHMARKS.md): the test matrix, the recorded GPU measurements and the ideas that failed. It opens with a table of [what can be rerun from here](BENCHMARKS.md#what-can-be-rerun-from-this-repository).
- [Tests](../tests/): Python and Lean agreement, router and firewall stress tests, and live local HTTP faults.

## Proofs

- [Formal verification guide](THEOREMS.md): the audited theorems in plain English, with the main statements in full. Two supporting lemmas, `projOrth_dot_span` and `pythagoras_projOrth`, appear only in the axiom audit.
- [Which verifier commands are proved](THEOREMS.md#8-anti-vacuity-verifier-equivalence--axiom-audit-runlantivacuity-runlaudit-mainlean): the link between each `runl-verify` command and the Lean library.
- [Axiom audit](../lean/Runl/Audit.lean): the list of 51 theorems. Print their axioms with `cd lean && lake build && lake env lean Runl/Audit.lean`.
- [Counterexamples](../lean/Runl/AntiVacuity.lean): small cases showing that the main hypotheses can be met and that dropping a guard breaks the result.

## Design and reference

- [SDK guide](SDK_GUIDE.md): router, canary firewall, HTTP providers, low-level classes and the optional PyTorch adapter.
- [Scope and trust boundary](../README.md#scope-and-trust-boundary): what the host application must get right.
- [Architectures](ARCHITECTURES.md): six designs that these parts could support, each with its open problem. These are proposals, not results.
- [Contributing](../CONTRIBUTING.md): proof rules, tests and the pull request checklist.
- [License](../LICENSE): MIT.

## Papers

- [Paper guide](../papers/README.md): abstract, figures, trust boundary, build steps and citation. It notes where the paper is older than the code.
- [Paper (PDF, 19 pages)](../papers/runl_paper.pdf), its [LaTeX source](../papers/runl_paper.tex) and [bibliography](../papers/references.bib).
- [Figures](../papers/figures/): the four figures of the paper, each as PDF and PNG.
- [Figure script](../papers/scripts/generate_figures.py): draws the figures from numbers written in the script.

The badges in [badges](badges/) are static images. They are not updated by a build.
