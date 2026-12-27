# `runl`: Machine-Checked Safety Envelopes for Runtime Adaptation of Frozen Language Models

**Anoop M**  
Independent Researcher  
Email: [amazedsaint@gmail.com](mailto:amazedsaint@gmail.com) · X: [@amazedsaint](https://x.com/amazedsaint) · Code & Proofs: [github.com/amazedsaint/runl](https://github.com/amazedsaint/runl)

- **Compiled Paper (PDF, 19 pages):** [runl_paper.pdf](runl_paper.pdf)
- **LaTeX Source:** [runl_paper.tex](runl_paper.tex)
- **Bibliography:** [references.bib](references.bib)
- **Reproducible Figure Script:** [scripts/generate_figures.py](scripts/generate_figures.py)
- **Build Instructions:** `make all` inside `papers/` (requires `pdflatex`, `bibtex`, and `matplotlib`)

> **The paper describes an earlier version of the code.** The paper and the abstract below give 43 audited theorems and 4,088 lines of Lean. The repository now has 51 audited theorems and 4,589 lines. The [axiom audit](../lean/Runl/Audit.lean) is the current list. The figure script draws from numbers written in the script itself. The raw GPU measurements are [not in the repository](../docs/BENCHMARKS.md#what-can-be-rerun-from-this-repository).

---

## Abstract

Online adaptation of pretrained language models is easy to make helpful on narrow benchmarks, but hard to make safe in deployment. Backpropagating through transformer layers invalidates key–value (KV) caches and inflates activation memory, while unchecked updates risk self-contamination on model-generated text, regressions on confident predictions, catastrophic forgetting, and adaptive overfitting to finite validation sets. We present **`runl`**, a runtime adaptation architecture that leaves the pretrained backbone as immutable read-only memory (ROM) and places all plasticity in a lightweight FP32 post-backbone sidecar governed by a machine-checked safety kernel.

The control kernel is formalized over exact rationals $\mathbb{Q}$ in Lean 4.36.0 (4,088 lines without Mathlib, 43 audited library theorems depending only on standard axioms) and compiled into a tail-recursive $O(ET)$ verifier (`runl-verify`) that certifies live gate traces and commit receipts. Combining Herbster–Warmuth Fixed-Share probability mixing with an input-only logit margin shield tightens the base-model regret exponent from $T - 1$ to $n_u - 1$, where $n_u$ is the number of unshielded tokens; companion results mechanize two-trace provenance noninterference, bounded episodic caches (including a counterexample showing that in-place purge is not counterfactual unlearning), transactional undo logs and reuse guards, exact linear continual learning with a Bessel full-rank impossibility wall, and growing-pool skill spawning.

Empirically, across 3.3M+ streaming tokens on five post-cutoff repositories and WikiText-103 (`Qwen2.5-1.5B`, `Qwen2.5-7B`, `Llama-3.1-8B`, $W = 4{,}096$), `runl` runs $4.47\times$–$6.66\times$ faster than backbone Online-LoRA with $48\%$–$62\%$ lower peak VRAM while reducing perplexity across all evaluated model–stream pairs (up to $-2.72\%$ on 7B with a recalibration head while early-exiting $36.5\%$–$53.7\%$ of tokens). On `Qwen2.5-7B`, pairing an immutable 4-bit NF4 backbone with an FP32 `runl` sidecar recovers the quantization penalty and surpasses static full-precision BF16 on both tested post-cutoff codebases at $36.3\%$ of BF16 weight VRAM ($5.3$ GB vs. $14.6$ GB). On 2,000 unseen greedy code completions, KL-anchored slow skills transfer perplexity ($-0.74\%$ to $-3.58\%$) and top-1 accuracy while leaving greedy exact match unchanged ($p = 1.0$) and preserving general prompts bit-for-bit once an activation deadzone is enabled. Finally, we document four negative empirical findings—most notably outcome-dependent selection bias when gating updates on target loss ($+3.4\%$ to $+32.1\%$ collapse)—that constrain how selective runtime adaptation should be built.

---

## Key Figures from the Paper

### Figure 1 — Architecture & Explicit Formal Trust Boundary
![runl architecture and formal trust boundary](figures/fig1_architecture.png)

### Figure 2 — Speedup, Peak VRAM, and 18-Run Perplexity Scaling ($W = 4{,}096$)
![Speedup, VRAM, and prequential perplexity scaling](figures/fig2_scaling_efficiency.png)

### Figure 3 — $2\times 2$ Quantization Comparison (4-Bit NF4 ROM + FP32 Sidecar RAM)
![2x2 Quantization Crossover](figures/fig3_quant_crossover.png)

### Figure 4 — Unseen Code Completions and Adversarial Containment
![Unseen completions and adversarial stress tests](figures/fig4_downstream_safety.png)

---

## Explicit Trust Boundary

| Statically Proved (Lean 4, $\mathbb{Q}$) | Runtime-Checked (`runl-verify`) | Empirical / Assumed at Boundary |
|---|---|---|
| Fixed-Share $k$-switch & base-floor bounds; shielded base-floor exponent $T-1 \to n_u-1$. | Exact rational simplex membership and base-floor inequality on logged traces (`verify_fixed_share`). | Accurate `External`/`Generated` provenance tagging by the host application. |
| 2-trace external-projection noninterference; argmax stability under $\|\delta\|_\infty < \mu/2$. | Dynamic pool retention and post-birth bounds across spawns (`verify_dynamic_pool`). | Float64 gate trace vs. exact $\mathbb{Q}$ (max diff $2.22 \times 10^{-16}$ on 32-token sleeper window); FP32/BF16 GPU numerics. |
| Transactional reuse guard $D = R \cup (\mathrm{Post}\setminus W)$, undo exactness ($\mathrm{undo}\circ\mathrm{apply} = \mathrm{id}$), canary telescoping. | Pre-state-bound receipt chain replay and cumulative canary budget (`verify_receipt_chain`). | Nonlinear FP32 sidecar generalization and finite-sample paired $z$-test ($z = 2.5$) canary gating. |
| Exact linear zero forgetting on $\mathrm{span}(Q)$, Novikoff convergence, Bessel full-rank wall ($\|Q\| = d$). | Step-by-step Gram–Schmidt orthogonality and zero-forgetting replay (`verify_continual_learning`). | Indirect context conditioning from prior generated tokens remaining in the prompt window. |

---

## Rebuilding the PDF and Figures

```bash
cd papers
make all    # regenerates figures/{fig1..fig4}.{pdf,png} and compiles runl_paper.pdf
make clean  # removes auxiliary LaTeX build files
```

---

## Citation

```bibtex
@misc{anoopm2026runl,
  author       = {Anoop M},
  title        = {runl: Machine-Checked Safety Envelopes for Runtime Adaptation of Frozen Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/amazedsaint/runl/tree/main/papers}},
  note         = {Email: amazedsaint@gmail.com, X: @amazedsaint}
}
```
