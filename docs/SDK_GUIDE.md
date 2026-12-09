# Python & PyTorch SDK Guide (`python/runl/`)

`runl` provides a zero-dependency Python SDK for **Universal Safe Online Routing and Canary Firewalling across any LLM fleet** (OpenAI, Anthropic, vLLM, SGLang, Ollama, custom RAG/prompt pipelines, or local models), backed by exact `fractions.Fraction` arithmetic and the compiled Lean 4 verifier (`runl-verify`), plus an optional PyTorch post-backbone runtime adapter (`runl[torch]`).

> **New to `runl`?** Start with [docs/USE_CASES.md](USE_CASES.md) and the runnable scripts in [`examples/`](../examples/) for plain-English explanations and end-to-end production playbooks.

---

## Installation

```bash
# Core Universal Router, Canary Firewall & exact-rational SDK (zero Python dependencies)
python3 -m pip install -e .

# With optional PyTorch post-backbone adapter and full test suite
python3 -m pip install -e ".[torch,dev]"
```

Build the Lean 4 verifier binary once so `certify_with_lean()` / `verify_with_lean()` are available:

```bash
cd lean && lake build
```

Run the built-in end-to-end fleet chaos and canary firewall benchmark:

```bash
python3 -m runl.cli bench
```

---

## 1. Universal Safe Online Router (`SafeFleetRouter`)

`SafeFleetRouter` enforces a strict **Two-Clock Architecture** so Theorem 1's full-information preconditions are never silently violated by bandit feedback:

- **Serve rounds (`serve()`):** Invoke one active route using frozen Fixed-Share weights (with optional confidence shield, `activation_deadzone`, and fail-closed failover to `baseline` on errors or timeouts). Serve rounds never perform partial-vector updates.
- **Audit rounds (`audit_step()` or pre-committed shadow coin via `audit_rate`):** Fan out to all active routes, score every route into a total strictly-positive exact-rational `FullInfoStep` (timeouts/crashes receive bounded `failure_likelihood`), quarantine `Provenance.GENERATED` events, and auto-compact denominators across windows via `requantize_checkpoint` (proved in Lean 4: `multiWindow_base_floor`).

```python
from fractions import Fraction
from runl import (
    CallableRoute,
    Provenance,
    SafeFleetRouter,
    score_to_likelihood,
)

# Wrap any LLM provider, OpenAI/vLLM/Anthropic endpoint, prompt variant, or RAG pipeline
baseline = CallableRoute("gpt_baseline", lambda p: {"text": f"base:{p}", "metadata": {"q": 0.85}})
fast_draft = CallableRoute("fast_small", lambda p: {"text": f"fast:{p}", "metadata": {"q": 0.92}})
flaky = CallableRoute("flaky_beta", lambda p: (_ for _ in ()).throw(RuntimeError("503")))

router = SafeFleetRouter(
    [baseline, fast_draft, flaky],
    baseline="gpt_baseline",
    alpha=Fraction(1, 500),
    base_prior=Fraction(95, 100),
    activation_deadzone=0.10,
    audit_rate=1.0,  # set to e.g. 0.05 in production for 5% pre-committed shadow audits
    scorer=lambda _prompt, resp: score_to_likelihood(resp.metadata.get("q", 0.5), temperature=0.1),
    requantize_every=256,
    rng_seed=42,
)

res = router.serve("Summarize Q4 metrics", request_id="req-001", provenance=Provenance.EXTERNAL)
assert res.response.ok is True

# Independently certify all audit windows and cross-window continuity with Lean 4
cert = router.certify_with_lean(all_windows=True)
assert cert["ok"] and cert["continuity_ok"]
```

### Converting Fleet Signals into Exact Likelihoods (`runl.scoring`)

Every audit step needs strictly positive exact `Fraction` likelihoods across all active routes. Pick the converter that matches your verifier:

| Signal Type | Function | Typical Use |
|---|---|---|
| Pass/fail check (JSON schema, unit tests, SQL exec, thumbs up/down) | `binary_outcome_to_likelihood(passed, eps=Fraction(1, 20))` | Tool-calling, code generation, structured extraction |
| Scalar quality/judge score in `[0, 1]` | `score_to_likelihood(score, temperature=0.1, p_min=1e-4)` | Rubric grading, edit similarity, ROUGE/BLEU |
| Multi-objective quality + latency + cost | `utility_to_likelihood(quality, latency_ms=..., cost_usd=..., ...)` | Flagship-vs-cheap-draft cost/quality cascades |
| Token / sequence natural logprob (`<= 0`) | `logprob_to_likelihood(logprob, p_min=1e-6)` | Perplexity / likelihood ensembles (handles underflow `< -745` safely) |
| Partial outage / unhealthy route substitution | `safe_likelihoods(likes, healthy_mask, base_idx=0)` | Substitutes baseline likelihood so crashed arms never poison ratios |

### Connecting Real HTTP Providers (`OpenAICompatibleRoute`, `AnthropicRoute`, `TimeoutProtectedRoute`)

```python
from runl import AnthropicRoute, OpenAICompatibleRoute, TimeoutProtectedRoute

vllm_base = TimeoutProtectedRoute(
    OpenAICompatibleRoute(
        "vllm_qwen7b",
        base_url="http://localhost:8000/v1",
        model="Qwen/Qwen2.5-7B-Instruct",
        request_logprobs=True,
        timeout_s=15.0,
    ),
    timeout_s=16.0,
)

claude_route = AnthropicRoute(
    "claude_sonnet",
    model="claude-sonnet-4-20250514",
    api_key="sk-ant-...",
    timeout_s=20.0,
)
```

---

## 2. 4-Layer Transactional Canary Firewall (`CanaryFirewall`)

Before promoting a new prompt, model version, quantization config, or LoRA checkpoint, `CanaryFirewall` enforces four independent layers:

1. **Hard deterministic guardrails** (`HardGuardrailConfig`): absolute schema-break ceiling, p99 latency cap/ratio, cost ratio, refusal-rate increase, sample-ratio mismatch (SRM), duplicate-ID rejection, and finite-metric enforcement.
2. **Paired statistical & slice checks:** paired per-example comparison with slice-level non-inferiority (blocking Simpson's-paradox mean-up/slice-down rollouts) and either fixed-horizon Ladder `z`-gating (`z=2.5`) or overflow-safe scaled mSPRT (`use_msprt=True`).
3. **TOCTOU-proof transactional promotion:** captures read set $R$, write log $W$, reuse guard $D = R \cup (\mathrm{Post} \setminus W)$, and phantom-key insertions; aborts cleanly if any guarded config key drifted between canary verdict and commit; supports crash-safe atomic JSON persistence and synchronized `rollback_last()` (`undo o apply = id`).
4. **Independent Lean 4 receipt verification:** `firewall.certify_with_lean()` verifies the entire commit/rollback ledger and telescoping canary budget via `runl-verify`.

```python
from fractions import Fraction
from runl import CanaryExampleOutcome, CanaryFirewall, HardGuardrailConfig

fw = CanaryFirewall(
    {"baseline_route": "vllm_qwen7b", "prompt_v": "v1", "tokenizer_hash": "sha256:abc"},
    initial_canary_loss=Fraction(1, 2),
    budget_limit=Fraction(5, 100),
    guardrails=HardGuardrailConfig(
        max_schema_break_rate=0.005,
        max_p99_latency_ratio=1.50,
        max_refusal_rate_increase=0.01,
        max_slice_regression=0.02,
    ),
    use_msprt=True,
)

outcomes = [
    CanaryExampleOutcome(
        example_id=f"ex-{i}",
        baseline_loss=0.50,
        candidate_loss=0.42 + (0.01 if i % 2 == 0 else -0.01),
        slice_name="json_tools" if i < 15 else "general",
        baseline_latency_ms=30.0,
        candidate_latency_ms=31.0,
        baseline_cost_usd=0.002,
        candidate_cost_usd=0.002,
    )
    for i in range(60)
]

def promote_v2(tx):
    _ = tx.read("tokenizer_hash")
    tx.write("prompt_v", "v2")
    return "v2"

committed, verdict, record = fw.prepare_and_commit(promote_v2, outcomes)
assert committed and verdict.passed
assert fw.active_config["prompt_v"] == "v2"

# Exact synchronized rollback (restores store + TransactionalLearner ledger)
assert fw.rollback_last() is True
assert fw.active_config["prompt_v"] == "v1"
assert fw.certify_with_lean()["ok"]
```

To tie `CanaryFirewall` and a dynamic-pool `SafeFleetRouter` together (canary approval → hot-spawn at conservative mass `beta` → automatic demotion if a post-deployment sleeper regression hits), use `FleetDeploymentController`.

---

## 3. Low-Level Verified Kernel Primitives

All low-level kernel classes remain directly importable and 100% backwards-compatible:

### Provenance-Quarantined, Margin-Shielded Fixed-Share Gate

```python
from fractions import Fraction
from runl import FixedShareEvidenceGate, LogitMarginShield, Provenance, verify_with_lean

shield = LogitMarginShield(tau_conf=Fraction(2))
gate = FixedShareEvidenceGate.conservative_base_prior(
    num_experts=3,
    base_weight=Fraction(95, 100),
    alpha=Fraction(1, 1000),
    base_expert=0,
)

dec = shield.inspect_logits([Fraction(8), Fraction(4), Fraction(1)])
res = gate.step(
    [Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=dec.shielded,
)
assert res.used_shield is True

res_gen = gate.step(
    [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
    provenance=Provenance.GENERATED,
    shielded=False,
)
assert res_gen.quarantined is True

gate.step(
    [Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=False,
)

verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"] and verdict["bound_holds"] and verdict["simplex_ok"]

next_window = gate.requantize_checkpoint(max_denominator=1_000_000)
assert next_window.w0[0] >= gate.weights[0]
```

### Mistake-Gated Episodic Memory, Tracked Store, and Orthogonal Continual Learner

```python
from fractions import Fraction
from runl import (
    CacheEntry,
    DynamicSkillPool,
    MistakeGatedEditMemory,
    OrthogonalContinualLearner,
    TrackedStore,
)

mem = MistakeGatedEditMemory(capacity=32)
e0 = CacheEntry(seg_id=0, key="user_pref", val="metric")
e1 = CacheEntry(seg_id=1, key="temp_fact", val="draft")
mem.admit(mistake=True, entry=e0)
mem.admit(mistake=True, entry=e1)
clean_mem = MistakeGatedEditMemory.replay_without_segment(
    capacity=32, checkpoint=[], log=[(True, e0), (True, e1)], drop_seg_id=1
)
assert len(clean_mem.query(lambda k: k == "user_pref")) == 1

store = TrackedStore({"status": "pending", "count": 1})
before = store.snapshot()
_, trace = store.run_tracked(lambda tx: tx.write("count", 2) if tx.read("status") == "pending" else None)
store.apply_undo(trace)
assert store.snapshot() == before

cl = OrthogonalContinualLearner(dim=3)
cl.learn_task([([1, 0, 0], +1)], eta=1)
score_t1 = cl.predict_score([1, 0, 0])
cl.learn_task([([1, 1, 0], -1)], eta=1)
assert cl.predict_score([1, 0, 0]) == score_t1

pool = DynamicSkillPool(alpha=Fraction(1, 100), beta=Fraction(1, 10))
pool.observe([Fraction(4, 5)])
pool.spawn_skill()
pool.observe([Fraction(1, 5), Fraction(9, 10)])
```

---

## 4. Optional PyTorch Frozen-Backbone Sidecar (`runl.torch_adapter`)

For teams also adapting a frozen local transformer (BF16 or 4-bit NF4) without backbone backpropagation or KV-cache invalidation, `MarginGatedLadderAdapter` plugs directly into PyTorch and can be exposed as a route inside `SafeFleetRouter`:

```python
import torch
import torch.nn as nn
from runl.torch_adapter import MarginGatedLadderAdapter

d_model, vocab = 64, 256
head = nn.Linear(d_model, vocab, bias=False)
for p in head.parameters():
    p.requires_grad_(False)

adapter = MarginGatedLadderAdapter(
    d_model=d_model,
    r_slow=16,
    r_fast=8,
    use_mid_tap=True,
    vocab_size=vocab,
    use_recalib_head=True,
)

h_last = torch.randn(16, d_model, dtype=torch.bfloat16)
h_mid = torch.randn(16, d_model, dtype=torch.bfloat16)
assert torch.equal(adapter.refine_hidden(h_last, h_mid), h_last)

with torch.no_grad():
    base_logits = head(h_last.float())
    margins = adapter.compute_base_margin(base_logits)
adapter.calibrate_tau_conf(margins, target_skip_rate=0.40)

targets = torch.randint(0, vocab, (16,))
is_external = torch.tensor([1] * 12 + [0] * 4, dtype=torch.bool)
loss, n_admitted, shielded_mask, out_logits = adapter.forward_and_loss_early_exit(
    head, h_last, targets, is_external, h_mid=h_mid, base_logits=base_logits
)
if n_admitted > 0:
    loss.backward()

adapter.consolidate_slow_skill(
    head, h_last, targets, margins,
    h_mid=h_mid, is_external_mask=is_external,
    epochs=2, batch_size=8, kl_beta=1.0,
    canary_data=(h_last, h_mid, targets, margins),
)

with torch.no_grad():
    adapted_logits = adapter.apply_recalib(head(adapter.refine_hidden(h_last, h_mid).float()))
    probs, sh = adapter.shielded_probability_mixture(
        base_logits, adapted_logits, w_base=0.95, w_adapt=0.05, activation_deadzone=0.10
    )
```

---

## 5. Production Rules Derived from Benchmarks

1. **Keep the two clocks separate:** Never feed single-route bandit outcomes into Fixed-Share; run weight updates strictly on full-information shadow audits (`audit_rate` coin or explicit `audit_step`).
2. **Gate online neural updates on input-only frozen margin (`margin_base(h) <= tau_conf`), never target loss:** Target-loss gating introduces outcome-dependent selection bias (`+3%` to `+32%` raw adapter collapse).
3. **Check readout parity (`verify_readout_parity`) on HuggingFace models** and keep `min_base_prob=0.0` during scoring/canary evaluation.
4. **Combine hard guardrails, slice checks, TOCTOU guards, and activation deadzone:** Probability mixing alone flipped `23.6%` of off-domain greedy rollouts near ties until `activation_deadzone=0.10` brought Do-No-Harm to `500/500`.
