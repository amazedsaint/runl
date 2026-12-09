# Python & PyTorch SDK Guide (`python/runl/`)

`runl` mirrors the proved Lean 4 kernel 1-to-1 in Python using exact `fractions.Fraction` arithmetic (converting floats via `Fraction.from_float` to their exact IEEE-754 dyadic values when verifying against the Lean binary), alongside an optional PyTorch adapter module for frozen models.

---

## Installation

```bash
# Core exact-rational SDK (zero external Python dependencies)
python3 -m pip install -e .

# With PyTorch adapter + test suite
python3 -m pip install -e ".[torch,dev]"
```

Build the Lean 4 verifier binary once so `verify_with_lean(...)` is available:

```bash
cd lean && lake build
```

---

## 1. Provenance-Quarantined, Margin-Shielded Fixed-Share Gate

Use `LogitMarginShield` and `FixedShareEvidenceGate` to combine a frozen base model (expert `0`) with one or more adapted branches while keeping confident tokens untouched and quarantining model-generated tokens:

```python
from fractions import Fraction
from runl import FixedShareEvidenceGate, LogitMarginShield, Provenance, verify_with_lean

shield = LogitMarginShield(tau_conf=Fraction(2))
gate = FixedShareEvidenceGate(num_experts=3, alpha=Fraction(1, 100), base_expert=0)

# External token with high margin -> shielded to base expert, weights stay paused
dec = shield.inspect_logits([Fraction(8), Fraction(4), Fraction(1)])
res = gate.step([Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
                provenance=Provenance.EXTERNAL, shielded=dec.shielded)
assert res.used_shield is True

# Model-generated token -> strictly quarantined (weights and cum_mix unchanged)
res_gen = gate.step([Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
                    provenance=Provenance.GENERATED, shielded=False)
assert res_gen.quarantined is True

# External surprised token -> updates Fixed-Share weights
gate.step([Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)],
          provenance=Provenance.EXTERNAL, shielded=False)

# Certify the trace directly with the compiled Lean 4 kernel
verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"] and verdict["bound_holds"] and verdict["simplex_ok"]
```

---

## 2. Mistake-Gated Episodic Memory & Retraction

`MistakeGatedEditMemory` stores segment-tagged entries only when a mistake occurs, enforces a strict FIFO capacity bound, supports fast cache-only segment purge, and provides exact counterfactual unlearning via checkpoint replay:

```python
from fractions import Fraction
from runl import CacheEntry, MistakeGatedEditMemory

mem = MistakeGatedEditMemory(capacity=32)
e0 = CacheEntry(seg_id=0, key="user_pref", val="metric")
e1 = CacheEntry(seg_id=1, key="temp_fact", val="draft")

mem.admit(mistake=True, entry=e0)
mem.admit(mistake=True, entry=e1)

# Fast cache-only retraction of segment 1
mem.purge_segment(seg_id=1)

# Exact counterfactual unlearning from a PRE-SEGMENT checkpoint (must not contain seg 1)
clean_mem = MistakeGatedEditMemory.replay_without_segment(
    capacity=32,
    checkpoint=[],
    log=[(True, e0), (True, e1)],
    drop_seg_id=1,
)

# Eviction-gated mixture (exact zero perturbation when context is in-window)
p = MistakeGatedEditMemory.eviction_gated_prob(
    evicted=False, w_mem=Fraction(1, 4), p_model=Fraction(4, 5), p_mem=Fraction(1, 10)
)
assert p == Fraction(4, 5)
```

---

## 3. Transactional Commits, Dynamic Reuse Guard & Undo Logs

### Tracked Key-Value Store (`D = R ∪ (Post \ W)` + Exact Undo)

```python
from runl import TrackedStore

store = TrackedStore({"status": "pending", "count": 1, "notes": "unchanged"})
before = store.snapshot()

def update_tx(tx):
    if tx.read("status") == "pending":
        tx.write("count", 2)
    return "committed"

out, trace = store.run_tracked(update_tx)
guard = trace.reuse_guard_keys(post_keys=["count", "audit_flag"])
# guard == frozenset({"status", "audit_flag"})

# Exact in-place rollback (`undo ∘ apply = id`)
store.apply_undo(trace)
assert store.snapshot() == before
```

### Canary-Budgeted Commit Controller

```python
from fractions import Fraction
from runl import TransactionalLearner, verify_with_lean

learner = TransactionalLearner(
    initial_state="ckpt_0",
    initial_canary_loss=Fraction(1, 2),
    budget_limit=Fraction(5, 100),
)

learner.propose("ckpt_1", candidate_canary_loss=Fraction(52, 100))
receipt = learner.commit(verifier_ok=True, canary_ok=True)
assert receipt is not None

# Rolled-back or failed proposals spend zero canary budget
learner.propose("ckpt_bad", candidate_canary_loss=Fraction(99, 100))
learner.rollback()
assert learner.active_state == "ckpt_1"

# Verify receipt chain & exact canary telescoping with Lean 4
assert verify_with_lean(learner.to_lean_verify_payload())["ok"]
```

---

## 4. Exact Continual Learning & Dynamic Skill Spawning

```python
from fractions import Fraction
from runl import DynamicSkillPool, OrthogonalContinualLearner

# Multi-task exact zero-forgetting orthogonal learner
cl = OrthogonalContinualLearner(dim=3)
r1 = cl.learn_task([([1, 0, 0], +1)], eta=1)
score_t1 = cl.predict_score([1, 0, 0])

r2 = cl.learn_task([([1, 1, 0], -1)], eta=1)
assert cl.predict_score([1, 0, 0]) == score_t1  # 0% forgetting on Task 1!

r3 = cl.learn_task([([1, 1, 1], +1)], eta=1)
assert r3.capacity_exhausted  # Full rank |Q| == d reached!

# Transition to DynamicSkillPool once fixed-dimension capacity saturates
pool = DynamicSkillPool(alpha=Fraction(1, 100), beta=Fraction(1, 10))
pool.observe([Fraction(4, 5)])
new_skill_idx = pool.spawn_skill()
pool.observe([Fraction(1, 5), Fraction(9, 10)])
```

---

## 5. Frozen PyTorch Backbone Integration

`SurpriseGatedLadderAdapter` adapts a frozen model without backpropagating through the backbone:

```python
import torch
import torch.nn as nn
from runl.torch_adapter import SurpriseGatedLadderAdapter

d_model, vocab = 1024, 32000
adapter = SurpriseGatedLadderAdapter(
    d_model=d_model,
    r_slow=64,
    r_fast=8,
    use_mid_tap=True,
    tau_surp=3.0,
    tau_conf=2.0,
)

# Exact no-op at initialization (B_slow = 0, B_fast = 0)
h_last = torch.randn(8, d_model)
h_mid = torch.randn(8, d_model)
assert torch.allclose(adapter.refine_hidden(h_last, h_mid), h_last)

# During online steps, only EXTERNAL & surprised tokens produce gradient
lm_head = nn.Linear(d_model, vocab, bias=False)
base_logits = lm_head(h_last).detach()
adapted_logits = lm_head(adapter.refine_hidden(h_last, h_mid))
targets = torch.randint(0, vocab, (8,))
is_external = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool)

loss, n_admitted = adapter.surprise_gated_loss(base_logits, adapted_logits, targets, is_external)

# At decode time, high-margin tokens bypass the adapter directly
out_logits, shielded_mask = adapter.shielded_logits(base_logits, adapted_logits)
```

---

## 6. Practical Production Guidelines (Lessons from Empirical Runs)

When wiring `runl` into a live PyTorch LLM (see [docs/BENCHMARKS.md](BENCHMARKS.md) for supporting data), follow these four rules:

1. **Gate online training on input-only frozen margin (`margin_base(h) ≤ τ`), not hard target loss (`L_base > τ`):**
   - Hard-thresholding gradients by `base_loss(h, y) > τ` conditions on the target label `y` with zero selection propensity on low-loss tokens, causing severe Bayes label-selection bias (`+3%` to `+32%` raw adapter collapse).
   - Computing `margin_base(h)` strictly from the **frozen base** logits is independent of `y` given `h` (`P(y | h, margin ≤ τ) = P(y | h)`), aligns training 1-to-1 with `LogitMarginShield`, and enables **physical early-exit** (skipping both adapter forward/backward and the second `lm_head` projection on shielded tokens).
   - Because raw logit margin scales vary across model families, calibrate `τ` from a causal prefix quantile (e.g., 60th percentile → ~40% shielded) rather than hardcoding one constant across models.
2. **Verify bit-exact readout parity (`max_diff == 0.0`) before attaching a sidecar:**
   - In HuggingFace causal LMs (e.g., Qwen2, Llama), `model.model(x, output_hidden_states=True).hidden_states[-1]` is **already post-`norm`**. Never apply `model.model.norm` a second time before `lm_head`. Always assert `torch.max(torch.abs(model(x).logits - model.lm_head(hidden_states[-1]))) == 0.0` at startup.
3. **Separate Fast online adaptation from KL-anchored Slow Skills:**
   - Use a **Fast** online adapter (under Fixed-Share + MarginShield + `forward_and_loss_early_exit`) to track local document drift, and never freeze its raw last step directly as a reusable domain skill.
   - Consolidate persistent skills for `DynamicSkillPool` via **`consolidate_slow_skill(..., kl_beta=1.0, canary_data=...)`** (KL-anchored to `p_base` with slow recalib head + canary early stopping), gated through **`TransactionalLearner.canary_passes_ladder(..., z_threshold=2.5)`** to prevent adaptive canary overfitting.
4. **Use probability mixing (`Σ wᵢ pᵢ`), conservative priors, and `activation_deadzone` for decoding:**
   - The Lean Fixed-Share regret bound holds for **probability mixtures** `Σ wᵢ softmax(zᵢ)`, not logit interpolation. Use `FixedShareEvidenceGate.conservative_base_prior()` (defaults to `0.95` frozen base) and `requantize_checkpoint()` across long streams for bounded-denominator `runl-verify` windows.
   - During free-running greedy decoding, pass **`activation_deadzone=0.10`** to `shielded_probability_mixture()` so off-domain prompts where Fixed-Share routes back to `frozen_base` remain **100% bit-exact** instead of flipping near-tie tokens.
   - **Never pass `min_base_prob > 0` during likelihood / NLL / canary scoring:** zeroing `p_adapt(y)` on rare tokens where `p_base(y) < min_base_prob` artificially adds `+ln(1/w_base)` nats to every rare token. Keep `min_base_prob=0.0` for all NLL/canary evaluations.
