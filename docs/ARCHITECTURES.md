# Architectures Enabled by `runl`

Freezing the backbone and wrapping sidecar plasticity in `runl`'s verified safety envelope turns several approximate ML heuristics—KV-cache reuse, nullspace projection, rollback, unlearning, and weight merging—into exact operations.

Below are six system and model architectures enabled by these primitives. Group A focuses on serving and systems economics (useful even when perplexity gains are modest); Group B focuses on adaptive and agentic designs whose upside grows with empirical gains.

---

## Group A — Serving and Systems Designs

### 1. ROM / RAM Split: Runtime Learning on Quantized Backbones

- **Mechanism:** Treat a 4-bit quantized model (INT4 / NF4 / NVFP4) as immutable ROM, and keep all plasticity in a small FP32 post-backbone sidecar RAM trained purely on activations that inference already produces. There is no backward pass through quantized weights and no KV-cache invalidation.
- **What changed:** Standard SGD cannot backpropagate cleanly through 4-bit weights, and QLoRA still requires full-stack backprop and invalidates KV caches on every step. In our 7B NF4 benchmark ([docs/BENCHMARKS.md](BENCHMARKS.md#4-test-3--unconfounded-22-quantization-crossover-bf16-nf4--frozen-runl)), NF4 ROM + FP32 `runl` RAM beat frozen 7B BF16 at 36.3% of BF16 weight VRAM.
- **Open bottleneck:** The readout ceiling—a post-backbone head refines the output distribution without changing intermediate attention routing.

### 2. Shared-Trunk Multi-Tenant Personalization with Exact Tenant Deletion

- **Mechanism:** One frozen backbone forward pass and one shared prefix KV cache serve `N` tenants concurrently. Personalization lives in isolated per-tenant low-rank readout adapters updated mid-session with zero KV recomputation.
- **What changed:** Per-tenant LoRA fragments the KV cache by tenant and makes it stale on every update. Paired with our Lean theorem `bounded_purge_not_counterfactual_unlearning` (deleting data after shared-weight updates is not counterfactual unlearning), strict per-tenant adapter isolation makes tenant deletion exact 100% unlearning.
- **Open bottleneck:** Per-tenant adapter memory at thousands of active tenants and cold-start adaptation latency.

### 3. Conflict-Free Mergeable Skill Deltas ("Weight CRDTs")

- **Mechanism:** Because every node in a fleet shares the same immutable frozen feature space, linear skills trained on different machines in disjoint allocated orthogonal subspaces merge commutatively and bit-exactly—behaving like a Conflict-Free Replicated Data Type for weights.
- **What changed:** Heuristic model merging (Task Arithmetic, TIES, DARE) suffers interference because fine-tuning drifts internal features differently on each node. `Runl.OrthogonalProjection` and `Runl.ContinualLearning` make disjoint-subspace composition exact.
- **Open bottleneck:** Partitioning the fixed dimension budget `d` across a fleet (or lifting to a wider fixed nonlinear feature map `D >> d`) and designing a distributed subspace-allocation protocol.

---

## Group B — Adaptive and Agentic Designs

### 4. Margin-Routed Sparse Sidecar MoE

- **Mechanism:** Use the frozen backbone's own top-1/top-2 logit margin as a free, label-free router. Skip sidecar experts completely on the 35–55% of confident tokens (`forward_and_loss_early_exit`), invoke experts only on uncertain tokens, spawn new skills into `DynamicSkillPool` when fixed-subspace capacity fills up, and mix experts via Fixed-Share.
- **What changed:** Learned MoE routers are tightly coupled to training and offer no non-interference guarantee on confident predictions.
- **Open bottleneck:** Confidently-wrong tokens (novel entities or private APIs where the base model has high margin but is wrong) and ragged token-level batching. Skipping backbone layers themselves would require an early-layer margin predictor.

### 5. ACID Transactional Self-Improving Agents

- **Mechanism:** Give agent self-modification database ACID semantics: speculate an adapter update strictly on exogenously verified feedback (compiler errors, unit tests, user corrections), bound live risk a priori via Fixed-Share, check generalization with `canary_passes_ladder()`, and atomically commit or roll back via exact undo logs.
- **What changed:** Unbounded self-training loops lack a regret floor and collapse via self-contamination.
- **Open bottleneck:** Three open problems: (a) extending binary provenance into an information-flow lattice (*model-authored prompt, externally verified label*), (b) bounding adaptive canary reuse across hundreds of commits, and (c) linking token log-loss bounds to sparse multi-step task rewards.

### 6. Evidence-Certified Episodic-to-Parametric Consolidation

- **Mechanism:** Hold new facts or corrections in a provenance-tagged episodic store (`MistakeGatedEditMemory`) while distilling them into a persistent slow skill via KL-anchored consolidation (`consolidate_slow_skill`), using the Fixed-Share posterior weight as the completion certificate: evict episodic entries only once the parametric skill outscores the episodic expert over a verification window.
- **What changed:** Episodic-to-parametric distillation and model editing previously lacked a clean certificate of safe absorption without ripple regressions.
- **Open bottleneck:** Readout adapters can only store associations linearly exposed in frozen features; multi-hop relational composition requires deeper layer taps or nonlinear feature lifting.
