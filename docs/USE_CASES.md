# Practical Use Cases and Production Playbooks

This guide explains how `runl` works in plain English and walks through six real-world LLM fleet use cases—complete with runnable scripts under [`examples/`](../examples/), real output traces, and practical tuning defaults.

---

## How `runl` Works in Plain English (60-Second Mental Model)

Most teams already have **multiple ways to answer the same LLM request**: a reliable flagship model, a 5–10× cheaper small or quantized model, a new system prompt, a RAG variant, or a fallback cloud API. The hard part is switching between them safely without waking up to silent regressions.

`runl` splits that problem into **four simple ideas** backed by Lean 4 proofs:

1. **Always keep a known-safe baseline:** Every fleet names one `baseline` route (for example, your proven production model and prompt). New routes start conservatively (e.g., `95%` weight on `baseline`, `5%` on challengers) and have to *earn* traffic through verified external outcomes.
2. **Use two clocks—fast serve vs. full-info audit:**
   - On normal **serve** requests (`router.serve()`), `runl` calls **one** model using frozen weights. If that model crashes, times out, or returns malformed JSON, `runl` immediately fails closed to `baseline` so the user still gets a good answer. Serve rounds never update weights from partial single-model feedback.
   - On pre-committed **audit** requests (say 2%–5% of traffic chosen by a secret hash of `request_id`, or explicit offline/shadow replay via `audit_step()`), `runl` fans out to all active routes, scores every route with your verifier (JSON schema check, unit test, user rating, logprob, or cost-weighted quality), and updates Fixed-Share weights.
3. **Gate rollouts with a 4-layer Canary Firewall:** Before you promote a new prompt, model version, or LoRA checkpoint, `CanaryFirewall` checks (1) hard guardrails that cannot be averaged away (schema breaks, p99 latency, cost, refusals, SRM), (2) paired statistical significance + slice-level non-inferiority, (3) TOCTOU config drift between canary and commit, and (4) atomic rollback + Lean-checked receipts.
4. **Verify the math independently:** Whenever you want proof that the routing weights stayed on the simplex, respected the worst-case base floor across compacted windows, and obeyed your canary budget, call `certify_with_lean()`. It sends the exact-rational trace to the compiled Lean 4 binary (`runl-verify`)—zero floating-point drift, zero trust in Python math.

---

## Decision Guide: Which Piece Should I Use?

| What You Are Trying to Do | Use This | Runnable Example |
|---|---|---|
| Save 50–80% inference spend by using a cheap/small model when tasks are easy, while auto-escalating to a flagship model on hard tasks | `SafeFleetRouter` + `utility_to_likelihood` | [`examples/01_cost_quality_cascade.py`](../examples/01_cost_quality_cascade.py) |
| Ship prompt, model, quantization, or RAG updates without breaking JSON schemas, p99 latency, or critical user slices | `CanaryFirewall` + `HardGuardrailConfig` | [`examples/02_canary_prompt_rollout.py`](../examples/02_canary_prompt_rollout.py) |
| Hot-add new models into production and automatically retire them if they silently degrade or suffer an outage | `FleetDeploymentController` + `TimeoutProtectedRoute` | [`examples/03_dynamic_fleet_autodemote.py`](../examples/03_dynamic_fleet_autodemote.py) |
| Prevent self-contamination on model outputs and rebuild tenant overrides as if a deleted segment had never been admitted (needs a complete log and a checkpoint from before that segment) | `Provenance.GENERATED` quarantine + `unlearn_override_segment` | [`examples/04_tenant_isolation_and_unlearning.py`](../examples/04_tenant_isolation_and_unlearning.py) |
| Route across live OpenAI, Anthropic, vLLM, SGLang, or Ollama HTTP endpoints with failover | `OpenAICompatibleRoute` + `AnthropicRoute` | [Use Case 5 below](#use-case-5--multi-provider-http-routing-openai-vllm-anthropic-ollama) |
| Adapt a local 4-bit quantized model to a private codebase without 4-bit backprop or KV invalidation | `runl[torch]` (`MarginGatedLadderAdapter`) | [Use Case 6 below](#use-case-6--local-4-bit-quantized-edge-adaptation-optional-runltorch) |

---

## Use Case 1 — Cost/Quality Model Cascade with Automatic Escalation

**The problem:** A small 8B or 1.5B model handles 80% of your tickets at 5× lower cost and latency, but fails badly when traffic shifts to harder queries. Static rules go stale, and a naive online bandit can get stuck on a model that looked great yesterday and breaks today.

**How `runl` solves it:** Score audited requests with `utility_to_likelihood(quality, latency_ms, cost_usd, ...)` and let Fixed-Share shift traffic dynamically while preserving the Lean-proved base-model floor.

Run the standalone script:

```bash
python3 examples/01_cost_quality_cascade.py
```

Observed output:

```text
Step | Regime | Served By      | flagship | fast_8b  | sleeper
----------------------------------------------------------------
   0 | EASY   | flagship_70b   |   0.8623 |   0.0648 |   0.0730
  10 | EASY   | fast_8b        |   0.0051 |   0.2129 |   0.7820
  19 | EASY   | beta_sleeper   |   0.0050 |   0.0964 |   0.8987
  20 | POISON | fast_8b        |   0.0217 |   0.9749 |   0.0034
  29 | POISON | fast_8b        |   0.0053 |   0.9914 |   0.0033
  30 | HARD   | fast_8b        |   0.1679 |   0.8288 |   0.0033
  32 | HARD   | flagship_70b   |   0.9898 |   0.0069 |   0.0033
  59 | HARD   | flagship_70b   |   0.9932 |   0.0034 |   0.0033

Lean 4 verification: {'ok': True, 'windows_verified': 2, 'continuity_ok': True}
```

What happened automatically, with zero hardcoded thresholds:
- **Step 20 (`POISON`):** `beta_sleeper` peaked at `89.9%` weight, then began emitting broken JSON. In **1 audit**, Fixed-Share slashed it to `0.34%` and moved `97.5%` traffic to the 5× cheaper `fast_8b`.
- **Steps 30–32 (`HARD`):** When tasks turned hard and `fast_8b` dropped to 55% quality, Fixed-Share escalated **`98.98%` weight back to `flagship_70b` in 2 audits**.
- **Lean 4 certification:** Both compacted audit windows and cross-window requantization continuity passed `runl-verify`.

We observed the same behavior on real GPUs (`Qwen2.5-7B-Instruct` 4-bit NF4 + `Qwen2.5-1.5B-Instruct` BF16; see [docs/BENCHMARKS.md](BENCHMARKS.md#62-live-multi-model-llm-fleet-experiment-qwen25-7b-nf4--qwen25-15b-bf16)): `SafeFleetRouter` shifted `97.97%` traffic to 1.5B on easy tasks, pinned a broken sleeper prompt to `0.0033` in 1 audit, and escalated `78.2%` back to 7B in 1 audit on the first 1.5B arithmetic error (`39/40` exact match, both windows Lean-verified).

---

## Use Case 2 — Zero-Regression Prompt, Model & LoRA Canary Rollouts

**The problem:** A new prompt improves average eval loss by `-6%`, so CI ships it—and production breaks because:
- 2.5% of tool-call JSON payloads stopped parsing, or
- a high-value `billing` slice regressed by `+7%` while general chat improved (Simpson's paradox), or
- another engineer bumped `tokenizer_hash` between canary eval and production deploy (TOCTOU race), or
- someone kept peeking at the canary dashboard until noise crossed `p < 0.05`.

**How `runl` solves it:** `CanaryFirewall` runs four layered checks before committing any config change, persists state atomically with `fsync`, supports one-call synchronized rollback, and certifies the commit ledger in Lean 4.

Run the standalone script:

```bash
python3 examples/02_canary_prompt_rollout.py
```

Observed output:

```text
1. Schema-break prompt:  committed=False failures=('schema_break_rate=0.0250>0.0050',)
2. Billing-slice drop:   committed=False failures=('slice_regression[billing]=+0.0674>0.0200',)
3. TOCTOU config drift:  committed=False failures=('toctou_config_drift:tokenizer_hash',)
4. Clean v2.0 rollout:   committed=True  active_prompt=v2.0-clean
5. After rollback_last:  active_prompt=v1.0 budget_used=0
6. Lean 4 receipt audit: ok=True
```

Notice step 3: because the promotion transaction called `tx.read("tokenizer_hash")`, `TrackedStore` automatically added `tokenizer_hash` to the reuse guard $D = R \cup (\mathrm{Post} \setminus W)$. When `tokenizer_hash` drifted before commit, the rollout aborted with zero state mutation.

---

## Use Case 3 — Hot-Spawning New Releases, Outage Failover & Auto-Demotion

**The problem:** You want to introduce a newly released model into a live fleet without restarting the service, keep users shielded if it starts returning 503s or timing out, and automatically take it out of rotation if it regresses—while ignoring untrusted self-evaluations.

**How `runl` solves it:** `FleetDeploymentController` pairs `CanaryFirewall` with a dynamic-pool `SafeFleetRouter` (`enable_dynamic_pool=True`) backed by Lean's `DynamicSkillPool` post-birth retention theorem.

Run the standalone script:

```bash
python3 examples/03_dynamic_fleet_autodemote.py
```

Observed output:

```text
1. Promoted new_release_8b: True (canary mean_diff=-0.0704)
2. After 5 GENERATED events: quarantined=5, demoted=[]
3. Live outage handled: served_by=prod_vllm_7b, ok=True, auto_demoted=['new_release_8b']
4. Lean 4 verified: router_dynamic_pool=True, firewall_receipts=True
```

Key properties demonstrated:
- `new_release_8b` enters at conservative initial mass `spawn_beta = 0.10` only after clearing `CanaryFirewall`.
- Five adversarial `Provenance.GENERATED` steps are quarantined and cannot trick the controller into demoting a healthy route.
- Once real external outage audits arrive, user traffic fails closed to `prod_vllm_7b` (`ok=True`), `new_release_8b` is automatically retired, and both Lean verifiers (`verify_dynamic_pool` + `verify_receipt_chain`) pass.

---

## Use Case 4 — Multi-Tenant Compliance, Quarantine & Exact Unlearning

**The problem:** Enterprise deployments face two subtle compliance bugs:
1. Model outputs fed back into routing or eval pipelines silently corrupt fleet weights (self-contamination).
2. Deleting a tenant's bad entries from a bounded override cache does *not* restore earlier clean entries that the bad tenant evicted—meaning naive in-place purge is **not** counterfactual unlearning (formally proved in Lean as `bounded_purge_not_counterfactual_unlearning`).

Run the standalone script:

```bash
python3 examples/04_tenant_isolation_and_unlearning.py
```

Observed output:

```text
1. Provenance noninterference: exact_weights_match=True, quarantined=3
2. After fast purge_segment(202):        lookup=None
3. After counterfactual replay drop 202: lookup=CacheEntry(seg_id=101, key='currency_format', val='USD_ISO')
4. Lean 4 trace verification:            ok=True
```

---

## Use Case 5 — Multi-Provider HTTP Routing (OpenAI, vLLM, Anthropic, Ollama)

`OpenAICompatibleRoute` and `AnthropicRoute` use only Python's standard library (`urllib.request`)—zero SDK dependency bloat—and fail closed on HTTP 500s, 429 rate limits, socket timeouts, connection resets, and malformed JSON.

```python
import os
from fractions import Fraction
from runl import (
    AnthropicRoute,
    OpenAICompatibleRoute,
    Provenance,
    SafeFleetRouter,
    TimeoutProtectedRoute,
    binary_outcome_to_likelihood,
)

# Any OpenAI-compatible server: OpenAI, vLLM, SGLang, Ollama, LiteLLM, Together, Fireworks
vllm_baseline = TimeoutProtectedRoute(
    OpenAICompatibleRoute(
        "vllm_qwen7b",
        base_url="http://localhost:8000/v1",
        model="Qwen/Qwen2.5-7B-Instruct",
        request_logprobs=True,
        input_cost_per_1k=0.0002,
        output_cost_per_1k=0.0006,
        timeout_s=10.0,
    ),
    timeout_s=11.0,
)

claude_challenger = TimeoutProtectedRoute(
    AnthropicRoute(
        "claude_sonnet",
        model="claude-sonnet-4-20250514",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        input_cost_per_1k=0.003,
        output_cost_per_1k=0.015,
        timeout_s=15.0,
    ),
    timeout_s=16.0,
)

def json_verifier(_prompt, resp):
    # Replace with your real deterministic check (JSON schema, SQL exec, unit test, human rating)
    import json
    try:
        json.loads(resp.text)
        return binary_outcome_to_likelihood(True, eps=Fraction(1, 20))
    except Exception:
        return binary_outcome_to_likelihood(False, eps=Fraction(1, 20))

router = SafeFleetRouter(
    [vllm_baseline, claude_challenger],
    baseline="vllm_qwen7b",
    alpha=Fraction(1, 500),
    base_prior=Fraction(95, 100),
    activation_deadzone=0.10,
    audit_rate=0.05,  # 5% pre-committed shadow audits; 95% fast single-route serving
    scorer=json_verifier,
    requantize_every=256,
)
```

> **Shadow side-effect rule:** If your LLM routes execute external tool calls (sending emails, mutating databases, placing orders), run shadow audits in read-only/dry-run mode so shadowed routes never double-execute side effects.

---

## Use Case 6 — Local 4-Bit Quantized Edge Adaptation (Optional `runl[torch]`)

When serving a local 7B model on a single consumer or edge GPU (8–16 GB VRAM), full-precision BF16 weights consume `14.6 GB` before KV cache, while 4-bit NF4 takes `5.3 GB` (`36.3%`) at a slight perplexity penalty. With `runl[torch]` (`MarginGatedLadderAdapter`):

- Keep the 4-bit NF4 model frozen as immutable ROM (zero 4-bit backprop, zero KV-cache invalidation).
- Attach an FP32 post-backbone sidecar (`use_recalib_head=True`) gated by frozen-base logit margin (`forward_and_loss_early_exit`, skipping `37%–54%` of confident tokens).
- Consolidate repository-specific skills offline with KL-anchoring (`consolidate_slow_skill(..., kl_beta=1.0)`) and protect general prompts with `activation_deadzone=0.10`.

In our 7B benchmark ([docs/BENCHMARKS.md](BENCHMARKS.md#4-test-3--unconfounded-22-quantization-crossover-bf16-nf4--frozen-runl)), 4-bit NF4 + FP32 `runl` crossed below static 7B BF16 on both post-cutoff codebases at `36.3%` of BF16 weight VRAM (`5.3 GB` vs. `14.6 GB`). See [docs/SDK_GUIDE.md](SDK_GUIDE.md#4-optional-pytorch-frozen-backbone-sidecar-runltorch_adapter) for the full PyTorch code snippet.

---

## Practical Production Tuning Cheat Sheet

| Parameter | Recommended Starting Value | Plain-English Effect |
|---|---|---|
| `base_prior` | `Fraction(95, 100)` | Start unproven challengers at 5% total mass so free-running outputs stay safe until external evidence arrives. |
| `activation_deadzone` | `0.10` | Emit bit-exact `baseline` whenever challenger mass is `< 10%` (eliminates near-tie flips on off-domain traffic). |
| `alpha` | `1/1000` (stable) to `1/100` (fast-shifting) | Fixed-Share switching rate. Larger `alpha` recovers faster after regime shifts or sleeper attacks, at a slightly higher linear switching tax `~alpha * T`. |
| `audit_rate` | `0.02`–`0.10` in prod (`1.0` in eval/offline) | Fraction of requests fanned out for full-info shadow audits. Extra shadow compute cost is `audit_rate * (K - 1)`. |
| `requantize_every` | `256`–`500` | Closes an audit window and floor-compacts denominators onto `1 / max_denominator` (the base floor survives with one extra factor `1 - alpha`, proved in Lean as `multiWindow_base_floor`). |
| `use_msprt` vs. `z_threshold` | `use_msprt=True` (continuous peeking) or `z_threshold=2.5` (fixed batch) | Use `mSPRT` if operators or CI poll canary dashboards repeatedly; use fixed `z = 2.5` for single-shot offline canary batches. |
| `HardGuardrailConfig` | `max_schema_break_rate=0.005`, `max_p99_latency_ratio=1.5`, `max_slice_regression=0.02` | Hard vetoes that can never be masked by a favorable global average. |

---

## When *Not* to Use `runl`

- **You only have one model and one prompt and never change them:** There is nothing to route or canary-gate.
- **You have zero external outcome signal:** Fixed-Share and `CanaryFirewall` require an exogenous verifier (schema check, test suite, human feedback, reference loss, or vetted judge). Never route purely on a model grading its own outputs.
- **You need a frozen 7B model to learn complex new multi-hop reasoning without fine-tuning:** Post-backbone readout adapters (`runl[torch]`) refine output distributions and fix quantization/domain calibration, not intermediate attention reasoning. Use full SFT/LoRA/RL for new capabilities, then roll the resulting checkpoint out safely through `CanaryFirewall` and `SafeFleetRouter`.
