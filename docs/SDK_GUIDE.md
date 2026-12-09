# Python & PyTorch SDK Guide (`python/runl/`)

The Python SDK mirrors the Lean 4 kernel 1-to-1 using exact `fractions.Fraction` arithmetic (converting floats via `Fraction.from_float` to their exact IEEE-754 dyadic values when verifying against `runl-verify`), alongside an optional PyTorch adapter module for frozen models.

---

## Installation

```bash
# Core exact-rational SDK (zero external Python dependencies)
python3 -m pip install -e .

# With PyTorch adapter and full test suite
python3 -m pip install -e ".[torch,dev]"
```

Build the Lean 4 verifier binary once so `verify_with_lean(...)` is available:

```bash
cd lean && lake build
```

---

## 1. Provenance-Quarantined, Margin-Shielded Fixed-Share Gate

Use `LogitMarginShield` and `FixedShareEvidenceGate` to blend a frozen base model (expert `0`) with one or more adapted branches while leaving confident tokens untouched and quarantining generated tokens.

For live deployments, start with `conservative_base_prior()` (defaults to `0.95` on the frozen base) so unproven adapters cannot corrupt free-running generation before external evidence arrives, and call `requantize_checkpoint()` periodically on long streams to keep rational denominators bounded for `runl-verify`.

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

# External token with high margin -> shielded to base expert, weights pause
dec = shield.inspect_logits([Fraction(8), Fraction(4), Fraction(1)])
res = gate.step(
    [Fraction(4, 5), Fraction(9, 10), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=dec.shielded,
)
assert res.used_shield is True

# Model-generated token -> strictly quarantined (weights and cum_mix unchanged)
res_gen = gate.step(
    [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
    provenance=Provenance.GENERATED,
    shielded=False,
)
assert res_gen.quarantined is True

# External uncertain token -> updates Fixed-Share weights
gate.step(
    [Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)],
    provenance=Provenance.EXTERNAL,
    shielded=False,
)

# Certify the window directly with the compiled Lean 4 binary
verdict = verify_with_lean(gate.to_lean_verify_payload())
assert verdict["ok"] and verdict["bound_holds"] and verdict["simplex_ok"]

# Start a fresh bounded-denominator audit window on long streams
next_window = gate.requantize_checkpoint(max_denominator=1_000_000)
assert next_window.w0[0] >= gate.weights[0]
```

---

## 2. Mistake-Gated Episodic Memory and Retraction

`MistakeGatedEditMemory` stores segment-tagged entries only when a mistake occurs, enforces a strict FIFO capacity limit, supports cache-only segment purge, and provides exact counterfactual unlearning via pre-segment checkpoint replay:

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

# Exact counterfactual unlearning from a pre-segment checkpoint (must not contain seg 1)
clean_mem = MistakeGatedEditMemory.replay_without_segment(
    capacity=32,
    checkpoint=[],
    log=[(True, e0), (True, e1)],
    drop_seg_id=1,
)

# Eviction-gated mixture (exact zero perturbation while context stays in-window)
p = MistakeGatedEditMemory.eviction_gated_prob(
    evicted=False,
    w_mem=Fraction(1, 4),
    p_model=Fraction(4, 5),
    p_mem=Fraction(1, 10),
)
assert p == Fraction(4, 5)
```

---

## 3. Transactional Commits, Reuse Guards, Undo Logs, and Ladder Gating

### Tracked Key-Value Store (`D = R U (Post \ W)` + Exact Undo)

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
assert guard == frozenset({"status", "audit_flag"})

# Exact in-place rollback (undo o apply = id)
store.apply_undo(trace)
assert store.snapshot() == before
```

### Canary-Budgeted Commit Controller and Ladder Gate

On finite canary sets, accepting any proposal with a tiny negative mean difference leads to adaptive canary overfitting. Pair `TransactionalLearner` with `canary_passes_ladder()` so commits require improvement beyond `z_threshold * SE(diff)`:

```python
from fractions import Fraction
from runl import TransactionalLearner, verify_with_lean

learner = TransactionalLearner(
    initial_state="ckpt_0",
    initial_canary_loss=Fraction(1, 2),
    budget_limit=Fraction(5, 100),
)

# Check paired per-example canary loss diffs (candidate - current) before committing
diffs = [-0.08, -0.10, -0.09, -0.11, -0.07, -0.09, -0.10, -0.08]
canary_ok = TransactionalLearner.canary_passes_ladder(diffs, z_threshold=2.5)

learner.propose("ckpt_1", candidate_canary_loss=Fraction(41, 100))
receipt = learner.commit(verifier_ok=True, canary_ok=canary_ok)
assert receipt is not None

# Rolled-back or failed proposals spend zero canary budget
learner.propose("ckpt_bad", candidate_canary_loss=Fraction(99, 100))
learner.rollback()
assert learner.active_state == "ckpt_1"

# Verify receipt chain and exact canary telescoping with Lean 4
assert verify_with_lean(learner.to_lean_verify_payload())["ok"]
```

---

## 4. Exact Continual Learning and Dynamic Skill Spawning

```python
from fractions import Fraction
from runl import DynamicSkillPool, OrthogonalContinualLearner

# Multi-task exact zero-forgetting orthogonal learner
cl = OrthogonalContinualLearner(dim=3)
r1 = cl.learn_task([([1, 0, 0], +1)], eta=1)
score_t1 = cl.predict_score([1, 0, 0])

r2 = cl.learn_task([([1, 1, 0], -1)], eta=1)
assert cl.predict_score([1, 0, 0]) == score_t1  # 0% forgetting on Task 1

r3 = cl.learn_task([([1, 1, 1], +1)], eta=1)
assert r3.capacity_exhausted  # Full rank |Q| == d reached

# Transition to DynamicSkillPool once fixed-dimension capacity saturates
pool = DynamicSkillPool(alpha=Fraction(1, 100), beta=Fraction(1, 10))
pool.observe([Fraction(4, 5)])
new_skill_idx = pool.spawn_skill()
pool.observe([Fraction(1, 5), Fraction(9, 10)])
```

---

## 5. Frozen PyTorch Backbone Integration

`MarginGatedLadderAdapter` (aliased as `SurpriseGatedLadderAdapter` for backwards compatibility) adapts a frozen model without backpropagating through the backbone or invalidating its KV cache. It handles mixed-precision BF16/FP16 frozen activations with FP32 sidecar parameters directly.

```python
import torch
import torch.nn as nn
from runl.torch_adapter import MarginGatedLadderAdapter, verify_readout_parity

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
    use_recalib_head=True,  # zero-init slow + fast temperature scale and logit bias
)

# Step-0 identity holds bit-for-bit, including BF16 hidden states
h_last = torch.randn(16, d_model, dtype=torch.bfloat16)
h_mid = torch.randn(16, d_model, dtype=torch.bfloat16)
assert torch.equal(adapter.refine_hidden(h_last, h_mid), h_last)

# 1. Calibrate tau_conf from a causal prefix of frozen-base margins (~40% skipped)
with torch.no_grad():
    base_logits = head(h_last.float())
    margins = adapter.compute_base_margin(base_logits)
adapter.calibrate_tau_conf(margins, target_skip_rate=0.40)

# 2. Online step with physical early-exit (skips adapter + 2nd lm_head on shielded tokens)
targets = torch.randint(0, vocab, (16,))
is_external = torch.tensor([1] * 12 + [0] * 4, dtype=torch.bool)
loss, n_admitted, shielded_mask, out_logits = adapter.forward_and_loss_early_exit(
    head, h_last, targets, is_external, h_mid=h_mid, base_logits=base_logits
)
if n_admitted > 0:
    loss.backward()

# 3. Consolidate collected external tokens into a persistent Slow Skill (KL-anchored)
adapter.consolidate_slow_skill(
    head,
    h_last,
    targets,
    margins,
    h_mid=h_mid,
    is_external_mask=is_external,
    epochs=2,
    batch_size=8,
    kl_beta=1.0,
    canary_data=(h_last, h_mid, targets, margins),
)

# 4. At decode time, mix probabilities with Fixed-Share weights + activation deadzone
with torch.no_grad():
    adapted_logits = adapter.apply_recalib(head(adapter.refine_hidden(h_last, h_mid).float()))
    probs, sh = adapter.shielded_probability_mixture(
        base_logits,
        adapted_logits,
        w_base=0.95,
        w_adapt=0.05,
        activation_deadzone=0.10,  # emits bit-exact p_base when w_adapt < 0.10
    )
```

When hooking into a HuggingFace causal LM, call `verify_readout_parity(model, sample_ids)` once after loading the model.

---

## 6. Practical Production Guidelines

Four engineering rules drawn directly from empirical runs (see [docs/BENCHMARKS.md](BENCHMARKS.md)):

1. **Gate online updates on input-only frozen margin (`margin_base(h) <= tau_conf`), not target loss (`base_loss > tau_surp`).**
   Hard-thresholding gradients on target loss conditions on the target label with zero selection propensity on low-loss tokens, causing Bayes label-selection bias (`+3%` to `+32%` raw adapter collapse). Frozen-base margin depends only on `h`, keeps updates unbiased, aligns training with `LogitMarginShield`, and enables physical early-exit. Calibrate `tau_conf` from a causal prefix quantile (`calibrate_tau_conf`) because raw logit scales vary across model families.
2. **Check readout parity (`max_diff == 0.0`) at startup.**
   In HuggingFace causal LMs such as Qwen2 and Llama, `hidden_states[-1]` is already post-`norm`. Applying `model.model.norm` a second time distorts base logits and creates artificial adapter gains. Always run `verify_readout_parity(model, sample_ids)`.
3. **Separate fast online tracking from KL-anchored slow skills.**
   Use `fast_*` parameters under Fixed-Share to track local stream drift, and do not freeze the raw last online step as a persistent skill (it overfits the last file). Consolidate persistent skills into `slow_*` with `consolidate_slow_skill(..., kl_beta=1.0, canary_data=...)` and gate admission with `TransactionalLearner.canary_passes_ladder(..., z_threshold=2.5)`.
4. **Mix probabilities, use `activation_deadzone` for greedy decoding, and keep `min_base_prob=0.0` when scoring.**
   The Lean Fixed-Share regret bound applies to probability mixtures `Σ w_i softmax(z_i)`, not logit interpolation. During free-running greedy decoding, passing `activation_deadzone=0.10` keeps off-domain prompts bit-exact when Fixed-Share routes back to `frozen_base`. Never pass `min_base_prob > 0` during likelihood or canary NLL evaluation: zeroing `p_adapt(y)` on rare tokens where `p_base(y) < min_base_prob` adds `+ln(1 / w_base)` nats to every rare token.
