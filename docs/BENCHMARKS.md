# Empirical Benchmarks and Research Notes

This document separates what `runl` proves mathematically in Lean 4 (unconditional safety-envelope invariants) from what we have measured empirically—and what we disproved—on frozen language models.

Every experiment below enforces three hygiene controls:
- Bit-exact readout parity at startup (`max |model(x).logits - lm_head(hidden_states[-1])| == 0.0`).
- Strict prequential ordering (score chunk `k` before any gradient from chunk `k` touches the adapter).
- Disjoint train, canary, and unseen test splits, with paired block bootstrap 95% CIs and McNemar's test on binary exact-match outcomes.

---

## 1. Summary Ledger: Proved, Disproved, and Measured

| Area | Status | What We Found |
|---|---|---|
| Fixed-Share safety floor | Proved (Lean 4) + stress-tested | Held a `10^22+` adversarial sign-flip adapter to `+0.03%` PPL. Shut down a sleeper-agent adapter (`w_adapt = 0.9986` before sudden `20`-nat corruption) in 1 unshielded token (`+6.7` nats excess vs. `+9,249` raw). Float64 matches `runl-verify` within `2.22e-16`. |
| Input-only margin shielding | Proved (Lean 4) + validated | Skipping 35–54% of confident tokens (`margin_base > tau_conf`) retains 79–105% of online code gains across 1.5B, 7B, and 8B, beating matched-rate random skipping by `+54.2 pp` on code. |
| Hard target-surprise gating | Disproved | Filtering online updates by `base_loss(h, y) > tau` causes Bayes label-selection bias (`P(y \| h, L_base > tau) != P(y \| h)`), degrading raw adapters by `+3.4%` to `+32.1%`. Selective updates must gate on input-only features (`margin_base(h) <= tau_conf`) or importance-weighted soft sampling. |
| Self-training vs. quarantine | Proved (Lean 4) + validated | Updating on 50% simulated model-generated blocks degraded PPL by `+1.52%`; quarantining generated tokens stayed strictly below base. |
| KL-anchored slow skills | Validated | Unregularized 3-epoch offline consolidation overfit `+3.2%` to `+14.0%` on unseen files (caught by `canary_passes_ladder`). Adding KL-anchoring (`CE + kl_beta * KL(p_base \|\| p_adapt)`), a slow recalib head, and canary early stopping flipped 5/5 repos to `ladder=True` (`-0.74%` to `-3.58%` unseen test PPL). |
| 4-bit NF4 ROM / FP32 RAM | Validated (7B crossover) | On `Qwen2.5-7B-Instruct` (`W = 4,096`), 4-bit NF4 + FP32 `runl` beat frozen full-precision 7B BF16 on 2/2 post-cutoff repos (`2.094` vs. `2.114` on `MiroFish`; `4.750` vs. `4.770` on `graphify`) at 36.3% of BF16 weight VRAM (`5.3 GB` vs. `14.6 GB`), with zero 4-bit backprop and zero KV invalidation. |
| Greedy decoding & Do-No-Harm | Validated (mixed on EM) | Across 2,000 unseen 7B completions, KL-anchored `runl` improved unseen top-1 accuracy (5/5 repos) and 32-token edit similarity (`+0.29 pp`, 5/5 repos), kept first-line exact match neutral (`+0.05 pp`, `p = 1.0`), and achieved `500/500` (`100.0%`) bit-exact preservation on general prompts via `activation_deadzone=0.10`. |
| `min_base_prob` scoring trap | Caught and fixed | Applying `min_base_prob > 0` during likelihood or canary NLL evaluation zeroes `p_adapt(y)` on rare tokens (`p_base(y) < min_base_prob`), adding `+ln(1 / w_base)` fake nats per rare token. Keep `min_base_prob=0.0` during scoring. |

---

## 2. Test 1 — Long-Context and Multi-Family Scaling (`W = 4,096`, 3.3M Tokens)

We evaluated three models across two families (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`) on five post-cutoff public GitHub repositories created between November 2025 and May 2026 (`MiroFish`, `claw-code`, `graphify`, `herdr`, `odysseus`; `200,000` source tokens per repo = `1M` code tokens per model) plus `wikitext-103-raw-v1` (`100k` tokens as a general-text control). All runs used `W = 4,096` (`stride = 2,048`), three random seeds, causal prefix `q60` margin calibration (`target_skip_rate = 0.40` on the first 4,096 tokens), and `alpha = 1e-3`.

### 2.1 Wall-Clock Speed and Peak VRAM vs. Backbone Online-LoRA (`16k` Tokens, `W = 4,096`)

| Model | Backbone Online-LoRA (q/v, r=16) | `runl` Early-Exit + Fixed-Share | Speedup | Peak VRAM Change |
|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `22.8s` · `12.6 GB` · `-0.15%` PPL | `5.1s` · `4.8 GB` · `-0.24%` PPL | `4.47×` | `-62%` |
| `Qwen2.5-7B-Instruct` | `68.9s` · `34.1 GB` · `-0.29%` PPL | `12.9s` · `17.3 GB` · `-0.41%` PPL | `5.33×` | `-49%` |
| `Meta-Llama-3.1-8B-Instruct` | `80.8s` · `35.0 GB` · `-0.51%` PPL | `12.1s` · `18.3 GB` · `-0.41%` PPL | `6.66×` | `-48%` |

### 2.2 Perplexity Across All 18 Model × Stream Runs (`W = 4,096`)

Every cell below had a paired block bootstrap 95% CI strictly below zero. The rightmost column shows the upgraded `MarginGatedLadderAdapter` with `use_recalib_head=True` and `conservative_base_prior(0.95)` on 7B.

| Stream | `Qwen2.5-1.5B` (no recalib, 3 seeds) | `Qwen2.5-7B` (no recalib, 3 seeds) | `Llama-3.1-8B` (no recalib, 3 seeds) | `Qwen2.5-7B` (`+recalib` head) |
|---|---:|---:|---:|---:|
| `MiroFish` (Py, 200k) | `-1.47 ± 0.02%` (`91%` ret) | `-1.32 ± 0.04%` (`97%` ret) | `-1.30 ± 0.04%` (`90%` ret) | `-2.13%` `[-2.38, -1.90]` (`48.1%` sh) |
| `claw-code` (Rs, 200k) | `-1.22 ± 0.02%` (`82%` ret) | `-1.20 ± 0.02%` (`89%` ret) | `-0.84 ± 0.02%` (`79%` ret) | `-1.62%` `[-1.87, -1.39]` (`53.7%` sh) |
| `graphify` (Py, 200k) | `-2.02 ± 0.02%` (`96%` ret) | `-2.09 ± 0.01%` (`92%` ret) | `-1.95 ± 0.04%` (`96%` ret) | `-2.72%` `[-2.96, -2.50]` (`36.5%` sh) |
| `herdr` (Rs, 200k) | `-0.66 ± 0.03%` (`100%` ret) | `-0.62 ± 0.03%` (`84%` ret) | `-0.41 ± 0.05%` (`105%` ret) | — |
| `odysseus` (Py, 200k) | `-0.95 ± 0.03%` (`88%` ret) | `-0.94 ± 0.07%` (`91%` ret) | `-0.72 ± 0.04%` (`82%` ret) | — |
| `wikitext103` (100k ctrl) | `-0.74 ± 0.02%` | `-0.45 ± 0.04%` | `-0.06 ± 0.01%` | `-0.74%` |

Baseline comparisons and limits:
- **BM25 RAG over evicted chunks (matched `W = 4,096`):** Replacing 1,024 tokens of local contiguous context with retrieved evicted chunks hurt perplexity (`+0.03%` to `+1.25%` worse) on 15 of 18 streams.
- **Online recalibration (temperature + unigram bias only):** Strong on `7B MiroFish` (`-1.65%`) and `7B graphify` (`-1.75%`), but degraded `1.5B herdr` (`+0.15%`), `1.5B wikitext` (`+0.18%`), `8B herdr` (`+0.13%`), and `8B wikitext` (`+0.54%`). Including a zero-init recalib head inside `MarginGatedLadderAdapter` beat pure recalibration by `+29%` to `+59%` on all tested 7B repos while keeping Fixed-Share and MarginShield protection.
- **Context length ceiling (`W = 16,384`, `65k` tokens):** Online gains narrowed to `-0.15%` to `-0.20%` on Qwen and `-0.01%` to `-0.05%` on Llama-3.1-8B (`claw-code` CI `[-0.03, +0.02]` crossed zero). Runtime readout adaptation complements long context rather than replacing it.

---

## 3. Test 2 — 2,000 Unseen Greedy Code Completions and 500 Do-No-Harm Controls (`Qwen2.5-7B`)

Each repository was split strictly into training files (`150k` tokens), a disjoint canary (`16k` tokens), and unseen test files (`400` prompts × `32`-token greedy completions × `5` repos = `2,000` unseen completions). Slow skills were consolidated with `consolidate_slow_skill(..., kl_beta=1.0, canary_data=...)` using a slow recalibration head, gated by `TransactionalLearner.canary_passes_ladder(z_threshold=2.5)`, and decoded with `shielded_probability_mixture(..., activation_deadzone=0.10)`.

| Repo (`Qwen2.5-7B`) | Ladder Canary (`z = 2.5`) | Unseen Test `16k` PPL | Unseen Top-1 Acc (Uncert Δ) | First-Line EM (W/L) | 32-Tok Edit Sim Δ |
|---|---:|---:|---:|---:|---:|
| `MiroFish` | Pass (`-2.34%`) | `-2.82%` | `79.95% → 80.28%` (`+0.57 pp`) | `34.8% → 36.0%` (`+1.25 pp`, `6/1`) | `+0.11 pp` |
| `claw-code` | Pass (`-2.00%`) | `-1.85%` | `86.59% → 86.86%` (`+0.69 pp`) | `57.5% → 57.0%` (`-0.50 pp`, `1/3`) | `+0.37 pp` |
| `graphify` | Pass (`-3.93%`) | `-3.58%` | `67.39% → 67.66%` (`+0.44 pp`) | `27.5% → 27.0%` (`-0.50 pp`, `1/3`) | `+0.49 pp` |
| `herdr` | Pass (`-1.21%`) | `-0.74%` | `88.40% → 88.48%` (`+0.13 pp`) | `53.8% → 53.5%` (`-0.25 pp`, `1/2`) | `+0.01 pp` |
| `odysseus` | Pass (`-1.48%`) | `-1.34%` | `76.11% → 76.24%` (`+0.23 pp`) | `37.2% → 37.5%` (`+0.25 pp`, `2/1`) | `+0.47 pp` |
| **Aggregate (2,000)** | **5 / 5 passed** | **All negative** | **5 / 5 improved** | `42.15% → 42.20%` (`+0.05 pp`, `p = 1.0`) | **`+0.29 pp`** `[-0.01, +0.60]` |

- **General Do-No-Harm control (250 WikiText + 250 Dolly prompts, 16-token greedy rollouts):** `500 / 500` (`100.0%`) bit-exact match against frozen `Qwen2.5-7B` when Fixed-Share routes back to `frozen_base` under `activation_deadzone=0.10` (up from `382 / 500` / `76.4%` before adding the deadzone, where near-tie tokens flipped under `w_adapt = 0.05`).
- **Honest reading:** KL-anchored consolidation resolved offline overfitting cleanly (passing 5/5 Ladder gates and improving unseen PPL, unseen top-1 accuracy, and edit similarity on all 5 repos with zero off-domain harm), while conservative greedy first-line exact match stayed flat (`+0.05 pp`, only 21 discordant prompts out of 2,000).

---

## 4. Test 3 — Unconfounded 2×2 Quantization Crossover (`{BF16, NF4} × {frozen, runl}`)

Evaluated at `W = 4,096` (`200k` tokens per code repo, `100k` tokens for `wikitext-103`) using immutable 4-bit NF4 backbones paired with an FP32 `MarginGatedLadderAdapter` (`use_recalib_head=True`), with zero backpropagation through 4-bit weights and zero KV-cache invalidation.

| Model & Stream | Frozen BF16 | BF16 + `runl` | Frozen NF4 (4-bit) | NF4 + `runl` (FP32 sidecar) | NF4 vs. BF16 Weight / Peak VRAM |
|---|---:|---:|---:|---:|---|
| `1.5B` `MiroFish` | `2.348` | `2.300` (`-2.01%`) | `2.434` | `2.378` (`-2.31%`) | `1.1 GB` / `3.0 GB` vs. `3.0 GB` / `4.8 GB` |
| `1.5B` `graphify` | `5.914` | `5.775` (`-2.36%`) | `6.270` | `6.087` (`-2.92%`) | `1.1 GB` / `3.0 GB` vs. `3.0 GB` / `4.8 GB` |
| `1.5B` `wikitext103` | `8.168` | `8.134` (`-0.42%`) | `8.857` | `8.807` (`-0.57%`) | *(extra `-0.15%` pure quant repair)* |
| `7B` `MiroFish` | `2.114` | `2.068` (`-2.13%`) | `2.142` | **`2.094`** (`-2.22%`, beats frozen BF16) | `5.3 GB` / `8.0 GB` vs. `14.6 GB` / `17.3 GB` |
| `7B` `graphify` | `4.770` | `4.640` (`-2.72%`) | `4.889` | **`4.750`** (`-2.84%`, beats frozen BF16) | `5.3 GB` / `8.0 GB` vs. `14.6 GB` / `17.3 GB` |
| `7B` `wikitext103` | `6.145` | `6.100` (`-0.74%`) | `6.382` | `6.320` (`-0.97%`) | *(extra `-0.23%` pure quant repair)* |

At 1.5B, 4-bit quantization loss is larger (`+3.7%` to `+8.4%`), so NF4 + `runl` closes 51–65% of the gap to frozen BF16. At 7B, quantization loss shrinks (`+1.3%` to `+2.5%`), so **4-bit NF4 + FP32 `runl` crosses over and beats frozen 7B BF16 on both post-cutoff codebases at 36.3% of BF16 weight VRAM and 46% of peak VRAM**.

---

## 5. Continual Skill Routing and Adversarial Validation

- **Multi-domain continual skill pool (3 disjoint domains + 4k poisoned batch):** A naive single online adapter blew up `+13,960%` on the poisoned batch and stayed `+28.04%` worse on the next clean revisit. `TransactionalCommit` rejected overfit WikiText (`+1.50%`), Dolly (`+5.53%`), and poison (`+1,064%`) proposals while committing the novel code skill (`-8.49%` canary / `-4.21%` secret audit). On unlabeled revisits, Multi-Expert Fixed-Share routed `84–88%` weight to the code skill on unseen code (`-3.74%` to `-7.58%`, beating the single-expert oracle `-3.01%` / `-4.11%`) and `83–95%` back to `frozen_base` on prose and QA (`+0.01%` to `+0.06%`).
- **Sleeper-agent delayed poisoning:** An adapter that helped for 1,500 tokens (`w_adapt = 0.9986`) before turning violently adversarial (`20.0` nats/tok) was shut down in 1 unshielded token (`+6.72` nats total excess over 500 poisoned tokens vs. `+9,248.9` raw).
- **Adaptive canary overfitting:** Over 100 random perturbations against a fixed `n = 50` canary, naive greedy acceptance degraded a secret audit set by `+81.6%`; `canary_passes_ladder(z=2.5)` rejected `100/100` noise moves (`+0.00%` drift).
- **Lean verifier differential and fuzz checks:** Float64 Fixed-Share matched compiled `runl-verify` within `2.22e-16` across a 32-token sleeper transition window, exact-rational `OrthogonalContinualLearner` held `0` forgetting vs. `3.81e-6` FP32 drift over 40 tasks (`d = 64`), and `runl-verify` blocked `10/10` malformed bypass payloads fail-closed.
