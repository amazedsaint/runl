# Empirical Benchmarks & Research Learnings

This document separates **what `runl` proves mathematically in Lean 4** (unconditional safety-envelope invariants) from **what we have observed empirically** (and disproved) on frozen LLMs.

> **Verification discipline:** Every benchmark below enforces bit-exact readout parity (`max |model(x).logits - lm_head(hidden_states[-1])| == 0.0`), strict prequential ordering (score chunk `k` *before* updating on chunk `k`), and disjoint train/canary/audit/revisit splits.

---

## 1. Proved vs. Disproved vs. Open Ledger

| Category | Status | Concrete Result |
|---|---|---|
| **Fixed-Share Safety Envelope** | **Proved (Lean 4) + Stress-Tested** | Cumulative log-loss on revealed tokens stays within a tight additive bound of the frozen base and any switching expert sequence. Empirically held a `10^22+` adversarial sign-flip adapter explosion to **`+0.03%`** PPL. |
| **Margin Shielding (`margin_base > τ`)** | **Proved (Lean 4) + Validated** | Bit-exact bypass on confident tokens without weakening the Fixed-Share bound on unshielded tokens. Empirically skips **35–54%** of tokens while retaining **82–99.5%** of online code gains (beating matched random skipping by **+54 pp**). |
| **Hard Target-Surprise Gating (`L_base > τ`)** | **Disproved (Negative Result)** | Filtering online gradients by hard target loss causes **Bayes label-selection bias** (`P(y \| h, L_base > τ) ≠ P(y \| h)`), degrading raw adapters by **`+3.4%` to `+32.1%`**. Selective training must gate on **input-only** features (`margin_base(h) ≤ τ`) or importance-weighted soft sampling (`1/π`). |
| **Naive Self-Training vs. Provenance Quarantine** | **Proved (Lean 4) + Validated** | Updating on 50% simulated model-generated blocks causes self-contamination collapse (`+1.52%` worse PPL); quarantining `Generated` tokens keeps loss below base. |
| **Fast vs. Slow Memory Separation** | **Validated** | Freezing a raw sequential online checkpoint directly overfits the final file (`+13%` to `+26%` worse on unseen files). Persistent skills in `DynamicSkillPool` must be consolidated via shuffled mini-batches + `TransactionalCommit` canary checks. |
| **Generation-Time Unproven Mixture Trap** | **Validated (Engineering Fix)** | Because generation has no revealed labels, Fixed-Share weights freeze mid-rollout. Giving a violently broken adapter `50/50` weight before external evidence corrupts token 1; once Fixed-Share sees external evidence (`95/5`), generation stays bit-exact fluent English. Start unproven adapters at conservative weights (`w ≤ 0.05`) or enforce a base-support trust region during decoding. |
| **Downstream Generation & 2×2 Quantized Crossover** | **In Progress / Open** | Properly powered `2,000+` completion benchmarks (with executable Pass@1) and full `{BF16, NF4} × {frozen, runl}` crossover scaling to `7B–32B` are queued next. |

---

## 2. Long-Context & Scale Survival (`W = 4,096`, 5 Post-Cutoff Repos + WikiText)

Evaluated on an NVIDIA GB10 GPU across **5 provably post-cutoff public GitHub repositories** (created Nov 2025 – May 2026: `MiroFish`, `claw-code`, `graphify`, `herdr`, `odysseus`; `200,000` source tokens each = **1,000,000 code tokens**) plus `wikitext-103-raw-v1` (`100,000` tokens) at sliding window **`W = 4,096`** (`stride = 2,048`, 3 seeds, causal prefix `τ` calibration targeting ~40% skip rate, `α = 1e-3`).

### 2.1 Speed & VRAM vs. Backbone Online-LoRA (`16k` Tokens, `W = 4,096`)

Because `runl`’s readout ladder adapter sits *after* the frozen backbone, it requires **zero backbone backpropagation** and **never invalidates the backbone KV cache**:

| Model | Backbone Online-LoRA (q/v, r=16) | `runl` Early-Exit + Fixed-Share | Speedup | VRAM Savings |
|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `22.8s` · `12.6 GB` · `-0.15%` PPL | **`5.1s`** · **`4.8 GB`** · **`-0.24%`** PPL | **`4.47×`** | **`-62%`** |
| `Qwen2.5-7B-Instruct` | `68.9s` · `34.1 GB` · `-0.29%` PPL | **`12.9s`** · **`17.3 GB`** · **`-0.41%`** PPL | **`5.33×`** | **`-49%`** |

### 2.2 Complete `Qwen2.5-1.5B-Instruct` Results (`W = 4,096`, 1.1M Tokens)

| Stream | Base PPL | Recalib (Temp+Bias) | BM25 RAG (Evicted) | Plain Dynamic Eval + FS | **`runl` Margin-Gated + FS (3 Seeds)** | 95% Paired CI | Gain Retained (Shielded %) | Early → Late Third |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MiroFish` (Py, 200k) | `2.348` | `-1.07%` | `+0.39%` | `-1.62%` | **`-1.47 ± 0.02%`** | `[-1.74, -1.25]` | `90.9%` (`47.1%`) | `-0.61% → -2.10%` |
| `claw-code` (Rs, 200k) | `2.243` | `-0.71%` | `+0.75%` | `-1.49%` | **`-1.22 ± 0.02%`** | `[-1.44, -1.05]` | `81.9%` (`52.6%`) | `-0.81% → -1.29%` |
| `graphify` (Py, 200k) | `5.914` | `-1.24%` | `+0.85%` | `-2.12%` | **`-2.02 ± 0.02%`** | `[-2.19, -1.85]` | `95.5%` (`34.9%`) | `-1.43% → -2.39%` |
| `herdr` (Rs, 200k) | `2.230` | `+0.15%` | `+0.81%` | `-0.66%` | **`-0.66 ± 0.03%`** | `[-0.81, -0.59]` | `99.5%` (`36.1%`) | `-0.56% → -0.97%` |
| `odysseus` (Py, 200k) | `3.358` | `+0.01%` | `+0.03%` | `-1.08%` | **`-0.95 ± 0.03%`** | `[-1.13, -0.81]` | `87.7%` (`45.0%`) | `-0.54% → -1.23%` |
| `wikitext103` (100k ctrl) | `8.168` | `+0.18%` | `+0.07%` | `-0.96%` | **`-0.74 ± 0.02%`** | `[-0.81, -0.63]` | `77.2%` (`38.1%`) | `-0.45% → -0.92%` |

### 2.3 Scaling to `Qwen2.5-7B-Instruct` (`W = 4,096`, First 3 Repos Completed)

Scaling 4.7× from `1.5B` to `7B` preserved **90–103%** of the relative gain:

| Stream (`7B`, 200k each) | Base PPL | Recalib (Temp+Bias) | BM25 RAG | Plain + FS | **`runl` Margin-Gated + FS (3 Seeds)** | 95% Paired CI | Gain Retained (Shielded %) | Early → Late Third |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MiroFish` | `2.114` | `-1.65%` | `+0.80%` | `-1.37%` | **`-1.32 ± 0.04%`** | `[-1.58, -1.15]` | `96.6%` (`48.1%`) | `-0.70% → -1.79%` |
| `claw-code` | `1.988` | `-1.02%` | `+0.88%` | `-1.35%` | **`-1.20 ± 0.02%`** | `[-1.42, -1.03]` | `88.8%` (`53.7%`) | `-0.78% → -1.24%` |
| `graphify` | `4.770` | `-1.75%` | `+0.96%` | `-2.28%` | **`-2.09 ± 0.01%`** | `[-2.28, -1.93]` | `91.7%` (`36.4%`) | `-1.60% → -2.47%` |

*Honest notes:*
- At **`W = 16,384`** (`65k` tokens), gains shrink to `-0.15%` to `-0.20%` (strictly negative 95% CIs on both `1.5B` and `7B`, growing into the late third). `runl` complements rather than replaces long context.
- On `7B MiroFish`, simple Temp+Bias recalibration (`-1.65%`) edged out the hidden-only ladder adapter (`-1.32%`), while hurting on `1.5B herdr`/`odysseus`/`wikitext` (`+0.01%` to `+0.18%`). Including a zero-init logit bias/scale branch inside the sidecar lets `runl` capture both recalibration and contextual refinement.
- Remaining `7B` repos and `Llama-3.1-8B-Instruct` (second model family) are currently running.

---

## 3. Continual Skill Pool, Poison Rollback & Zero-Label Auto-Routing

Across 3 disjoint domains (`A`: WikiText, `B`: Dolly QA, `C`: post-cutoff Lean 4 + Python code) plus a 4k-token label-corrupted `POISON` batch—with separate **canary** and **secret held-out audit** splits (`Qwen2.5-1.5B-Instruct`):

- **Naive single online adapter:** Poison exploded loss by **`+13,960%`**, leaving the subsequent clean WikiText revisit degraded by **`+28.04%`**.
- **`runl` Shuffled Slow-Skill Consolidation + `TransactionalCommit`:**
  - Rejected overfit `skill_A_wiki` (`+1.50%` canary / `+2.92%` secret audit), `skill_B_dolly` (`+5.53%` / `+6.63%`), and `skill_POISON` (`+1,064%` / `+2,038%`).
  - Committed `skill_C_code` (**`-8.49%` canary / `-4.21%` secret audit**).
- **Zero-Label Multi-Expert Fixed-Share Routing on Revisits (no domain tags at inference):**
  - On WikiText & Dolly revisits: automatically routed **`83–95%`** weight to `frozen_base` (**`+0.01%` to `+0.06%`**, zero forgetting).
  - On unseen code revisits: automatically switched **`84–88%`** weight to `skill_C_code` (**`-3.74%`** on 8k revisit, **`-7.58%`** on secret audit—beating the single-expert oracle `-3.01%` / `-4.11%` via probability ensembling).

---

## 4. Quantized 4-Bit NF4 ROM / FP32 RAM Prototype

Loading `Qwen2.5-1.5B-Instruct` in immutable **4-bit NF4** (`1,120 MiB` weights vs. `3,080 MiB` BF16) with a tiny FP32 `runl` readout sidecar (`32k` post-cutoff code stream, `W = 1,024`, zero 4-bit backprop, zero KV invalidation):

- **Peak GPU VRAM during live online adaptation:** **`2,395 MiB`** (less than BF16 weights alone).
- **Perplexity:** 4-bit base `4.447` → **`4.169` (`-6.25%`)** plain+FS / **`4.179` (`-6.02%`)** early-exit (`39.6%` tokens skipped), compared to frozen BF16 base `4.091` and adapted BF16 `3.896`.
- *Honest decomposition:* Pure quantization-gap shrinkage accounts for ~23% of the move (`0.356 → 0.273`), with the remainder being domain adaptation that BF16 also gets. A full `2×2` `{BF16, NF4} × {frozen, runl}` crossover suite (`1.5B / 7B / 14B–32B`) is queued to test whether `NF4 + runl` beats *unadapted* BF16 at ~1/3 the VRAM over longer streams.
