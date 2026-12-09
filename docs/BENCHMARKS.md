# Empirical Benchmarks & Research Learnings

This document separates **what `runl` proves mathematically in Lean 4** (unconditional safety-envelope invariants) from **what we have observed empirically** (and disproved) on frozen LLMs across 3.3M+ tokens, 3 models / 2 model families, 2,000 unseen greedy completions, 500 Do-No-Harm controls, and 4-bit quantized backbones.

> **Verification discipline:** Every benchmark below enforces bit-exact readout parity (`max |model(x).logits - lm_head(hidden_states[-1])| == 0.0`), strict prequential ordering (score chunk `k` *before* updating on chunk `k`), disjoint train / canary / unseen-test splits, and 95% paired block bootstrap CIs.

---

## 1. Proved vs. Disproved vs. Observed Ledger

| Area | Status | Concrete Result |
|---|---|---|
| **Fixed-Share Safety Envelope** | **Proved (Lean 4) + Stress-Tested** | Held a `10^22+` adversarial sign-flip adapter to **`+0.03%`** PPL; shut down a sleeper-agent adapter (`w_adapt = 0.9986` before sudden `20`-nat attack) in **1 unshielded token** (`+6.7` nats excess vs. `+9,249` raw). Float64 matches `runl-verify` to **`2.22e-16`**. |
| **Margin Shielding (`margin_base > τ`)** | **Proved (Lean 4) + Validated** | Skips **35–54%** of tokens while retaining **79–105%** of full online code gains across `1.5B`, `7B`, and `8B` (beating matched random skipping by **+54 pp** on code). |
| **Hard Target-Surprise Gating (`L_base > τ`)** | **Disproved (Negative Result)** | Filtering online gradients by hard target loss causes **Bayes label-selection bias** (`+3.4%` to `+32.1%` raw collapse). Selective online training must gate on **input-only** frozen-base margin (`margin_base(h) ≤ τ`). |
| **Naive Self-Training vs. Quarantine** | **Proved (Lean 4) + Validated** | Updating on 50% simulated model-generated blocks causes collapse (`+1.52%` worse PPL); quarantining `Generated` tokens keeps loss below base. |
| **Fast vs. Slow Consolidation (`v3`)** | **Validated** | Unregularized 3-epoch offline consolidation overfit `+3–14%` on unseen files (caught by `canary_passes_ladder`). Adding **KL-anchoring (`CE + β·KL(p_base \|\| p_adapt)`) + slow recalib head + canary early-stopping** flipped all **5/5** repos to `ladder=True` (**`-0.74%` to `-3.58%`** on unseen files). |
| **4-Bit NF4 ROM + FP32 `runl` RAM** | **Validated (Crossover Achieved!)** | On `Qwen2.5-7B-Instruct` (`W = 4,096`), 4-bit NF4 + FP32 `runl` sidecar **beat frozen full-precision 7B BF16** on **2/2** post-cutoff repos (`2.094` vs. `2.114` on `MiroFish`; `4.750` vs. `4.770` on `graphify`) at **36.5% weight VRAM** (`5.3 GB` vs. `14.6 GB`), zero 4-bit backprop, and zero KV invalidation. |
| **Decode Preservation (`activation_deadzone`)** | **Validated** | `500/500` (**`100.0%`**) bit-exact preservation on general WikiText + Dolly prompts (up from `76.4%` before adding `activation_deadzone=0.10`), and **`+0.29 pp`** Edit Similarity (`5/5` repos positive) with non-degrading First-Line EM (`+0.05 pp`) across 2,000 unseen completions. |
| **`min_base_prob` Scoring Trap** | **Caught & Fixed** | Passing `min_base_prob > 0` during *NLL/canary scoring* zeroes `p_adapt(y)` on rare tokens (`p_base(y) < min_base_prob`), adding `+ln(1/w_base)` fake penalty per rare token. Use `min_base_prob=0.0` for all likelihood/canary scoring. |

---

## 2. Test #1 — Long-Context & Multi-Family Scale Survival (`W = 4,096`, 3.3M Tokens)

Evaluated across **5 provably post-cutoff public GitHub repositories** (created Nov 2025 – May 2026: `MiroFish`, `claw-code`, `graphify`, `herdr`, `odysseus`; `200,000` source tokens each = `1M` code tokens per model) plus `wikitext-103-raw-v1` (`100k` control) across **3 models / 2 families** (`W = 4,096`, `stride = 2,048`, 3 seeds, causal prefix `q40` threshold, `α = 1e-3`).

### 2.1 Speed & VRAM vs. Backbone Online-LoRA (`16k` Tokens, `W = 4,096`)

| Model | Backbone Online-LoRA (q/v, r=16) | `runl` Early-Exit + Fixed-Share | Speedup | VRAM Savings |
|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `22.8s` · `12.6 GB` · `-0.15%` PPL | **`5.1s`** · **`4.8 GB`** · **`-0.24%`** PPL | **`4.47×`** | **`-62%`** |
| `Qwen2.5-7B-Instruct` | `68.9s` · `34.1 GB` · `-0.29%` PPL | **`12.9s`** · **`17.3 GB`** · **`-0.41%`** PPL | **`5.33×`** | **`-49%`** |
| `Meta-Llama-3.1-8B-Instruct` | `80.8s` · `35.0 GB` · `-0.51%` PPL | **`12.1s`** · **`18.3 GB`** · **`-0.41%`** PPL | **`6.66×`** | **`-48%`** |

### 2.2 Complete 3-Model Matrix (`W = 4,096`, 18/18 Streams Strictly Below Zero 95% CI)

| Stream | `Qwen2.5-1.5B` (v1, 3 seeds) | `Qwen2.5-7B` (v1, 3 seeds) | `Llama-3.1-8B` *(2nd family, v1)* | **`Qwen2.5-7B` (`runl` v2 `+recalib`)** |
|---|---:|---:|---:|---:|
| **`MiroFish`** (Py, 200k) | `-1.47 ± 0.02%` (`91%` ret) | `-1.32 ± 0.04%` (`97%` ret) | `-1.30 ± 0.04%` (`90%` ret) | **`-2.13%`** `[-2.38, -1.90]` (`48.1%` sh) |
| **`claw-code`** (Rs, 200k) | `-1.22 ± 0.02%` (`82%` ret) | `-1.20 ± 0.02%` (`89%` ret) | `-0.84 ± 0.02%` (`79%` ret) | **`-1.62%`** `[-1.87, -1.39]` (`53.7%` sh) |
| **`graphify`** (Py, 200k) | `-2.02 ± 0.02%` (`96%` ret) | `-2.09 ± 0.01%` (`92%` ret) | `-1.95 ± 0.04%` (`96%` ret) | **`-2.72%`** `[-2.96, -2.50]` (`36.5%` sh) |
| **`herdr`** (Rs, 200k) | `-0.66 ± 0.03%` (`100%` ret) | `-0.62 ± 0.03%` (`84%` ret) | `-0.41 ± 0.05%` (`105%` ret) | — |
| **`odysseus`** (Py, 200k) | `-0.95 ± 0.03%` (`88%` ret) | `-0.94 ± 0.07%` (`91%` ret) | `-0.72 ± 0.04%` (`82%` ret) | — |
| **`wikitext103`** (100k ctrl) | `-0.74 ± 0.02%` | `-0.45 ± 0.04%` | `-0.06 ± 0.01%` *(recal `+0.54%`)* | **`-0.74%`** |

- **Baselines beat:** Matched-window BM25 RAG over evicted chunks degraded PPL (`+0.03%` to `+1.25%` worse) on 15/18 streams by displacing local context. `runl` v2 (`use_recalib_head=True`) beat pure Temp+Bias recalibration by **+29% to +59%** on all tested 7B repos.
- **Honest `W = 16,384` bound (`65k` tok):** Gains shrink to `-0.15%` to `-0.20%` on Qwen and `-0.01%` to `-0.05%` on Llama-3.1-8B (`claw-code` CI crosses zero), confirming `runl` complements rather than replaces very long context.

---

## 3. Test #2 — 2,000 Unseen Greedy Code Completions & 500 Do-No-Harm (`runl` v3, `Qwen2.5-7B`)

Each repository was split strictly disjointly into train (150k tok), canary (16k tok), and unseen test files (`400` prompts × `32`-token greedy completions × `5` repos = **2,000 unseen completions**), consolidated with `runl` v3 (`kl_beta=1.0`, slow recalib head, canary early-stopping, `canary_passes_ladder(z=2.5)`, `activation_deadzone=0.10`):

| Repo (`Qwen2.5-7B` v3) | Ladder Canary (`z=2.5`) | Unseen Test `16k` PPL | Unseen Top-1 Acc (Uncert Δ) | First-Line EM (W/L) | 32-Tok Edit Sim Δ |
|---|---:|---:|---:|---:|---:|
| **`MiroFish`** | **`True` (`-2.34%`)** | **`-2.82%`** | `79.95% → 80.28%` (**`+0.57pp`**) | `34.8% → 36.0%` (`+1.25pp`, `6/1`) | **`+0.11pp`** |
| **`claw-code`** | **`True` (`-2.00%`)** | **`-1.85%`** | `86.59% → 86.86%` (**`+0.69pp`**) | `57.5% → 57.0%` (`-0.50pp`, `1/3`) | **`+0.37pp`** |
| **`graphify`** | **`True` (`-3.93%`)** | **`-3.58%`** | `67.39% → 67.66%` (**`+0.44pp`**) | `27.5% → 27.0%` (`-0.50pp`, `1/3`) | **`+0.49pp`** |
| **`herdr`** | **`True` (`-1.21%`)** | **`-0.74%`** | `88.40% → 88.48%` (**`+0.13pp`**) | `53.8% → 53.5%` (`-0.25pp`, `1/2`) | **`+0.01pp`** |
| **`odysseus`** | **`True` (`-1.48%`)** | **`-1.34%`** | `76.11% → 76.24%` (**`+0.23pp`**) | `37.2% → 37.5%` (`+0.25pp`, `2/1`) | **`+0.47pp`** |
| **Aggregate (2,000 prompts)** | **`5 / 5` passed** | **All negative** | **5 / 5 improved** | `42.15% → 42.20%` (`+0.05pp`, `p=1.0`) | **`+0.29pp` `[-0.01, +0.60]`** |

- **500 General "Do No Harm" Prompts (250 WikiText + 250 Dolly QA):** **`500 / 500` (`100.0%`) bit-exact** match vs. frozen `Qwen2.5-7B`.
- *Honest assessment:* KL-anchored `runl` v3 delivers consistent, zero-overfit improvements on unseen PPL (`5/5`), unseen Top-1 accuracy (`5/5`), and 32-token Edit Similarity (`5/5`, `+0.29 pp`), with `100%` Do-No-Harm preservation, while First-Line Exact Match remains essentially neutral (`+0.05 pp`) under conservative greedy decoding.

---

## 4. Test #3 — Unconfounded 2×2 Quantized ROM / RAM Crossover (`{BF16, NF4} × {frozen, runl v2}`)

Tested at `W = 4,096` (`200k` code tokens / `100k` wikitext) with **zero 4-bit backbone backpropagation and zero KV-cache invalidation**:

| Model & Stream | Frozen `BF16` | `BF16 + runl v2` | Frozen `NF4` (4-bit) | **`NF4 + runl v2` (FP32 RAM)** | `NF4` vs. `BF16` Weight / Peak VRAM |
|---|---:|---:|---:|---:|---|
| **`1.5B` `MiroFish`** | `2.348` | `2.300` (`-2.01%`) | `2.434` | **`2.378`** (`-2.31%`) | `1.1 GB` / `3.0 GB` vs. `3.0 GB` / `4.8 GB` |
| **`1.5B` `graphify`** | `5.914` | `5.775` (`-2.36%`) | `6.270` | **`6.087`** (`-2.92%`) | `1.1 GB` / `3.0 GB` vs. `3.0 GB` / `4.8 GB` |
| **`1.5B` `wikitext103`** | `8.168` | `8.134` (`-0.42%`) | `8.857` | **`8.807`** (`-0.57%`) | *(isolates `-0.15%` pure quant repair)* |
| **`7B` `MiroFish`** | `2.114` | `2.068` (`-2.13%`) | `2.142` | **`2.094`** (**beats frozen BF16!** `-2.22%`) | **`5.3 GB` / `8.0 GB`** vs. `14.6 GB` / `17.3 GB` |
| **`7B` `graphify`** | `4.770` | `4.640` (`-2.72%`) | `4.889` | **`4.750`** (**beats frozen BF16!** `-2.84%`) | **`5.3 GB` / `8.0 GB`** vs. `14.6 GB` / `17.3 GB` |
| **`7B` `wikitext103`** | `6.145` | `6.100` (`-0.74%`) | `6.382` | **`6.320`** (`-0.97%`) | *(isolates `-0.23%` pure quant repair)* |

At 7B scale, 4-bit NF4 quantization loss is small enough that **4-bit NF4 ROM + FP32 `runl` v2 RAM crosses over and beats frozen 7B BF16 on 2/2 post-cutoff codebases at 36.5% of BF16 weight VRAM and 46% of peak VRAM**.

---

## 5. Continual Skill Pool, Adversarial Fuzzing & `runl-verify` Differential Checks

- **Zero-Label Multi-Expert Routing (3 disjoint domains + 4k poison):** `TransactionalCommit` rejected overfit WikiText/Dolly skills and a `+1,064%` poisoned batch while committing the novel code skill (`-8.49%` canary / `-4.21%` secret audit). Multi-Expert Fixed-Share auto-routed **`84–88%`** weight to the code skill on unseen code revisits (**`-3.74%` to `-7.58%`**, beating the single-expert oracle) and **`83–95%`** back to `frozen_base` on prose/QA (`+0.01%` to `+0.06%`).
- **Adversarial & Verifier Hardening:**
  - **Sleeper-agent delayed poisoning:** Recovered from `w_adapt = 0.9986` in **1 unshielded token** after sudden `20`-nat corruption (`+6.7` nats excess vs. `+9,249` raw).
  - **Adaptive canary overfitting:** On `n = 50` fixed canaries, random noise degraded secret audit `+81.6%`; `canary_passes_ladder(z=2.5)` rejected `100/100` noise moves (`+0.00%` drift).
  - **Compiled `runl-verify`:** Fixed `O((E+1)^T)` closure evaluation via proved-equivalent tail-recursive `Array Rat` state (`fixedShareStepArr_eq` + `shieldedCumLikelihoodArr_eq`), verified **`2.22e-16`** float64-vs-Lean differential match, and blocked **`10/10`** crafted malicious JSON bypass payloads fail-closed.
