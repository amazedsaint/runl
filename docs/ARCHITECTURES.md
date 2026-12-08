# Architectures Enabled by `runl`

Freezing the backbone and placing `runl`’s formally verified safety envelope around lightweight sidecar plasticity turns several approximate ML heuristics (KV reuse, nullspace projection, rollback, unlearning, model merging) into **exact algebraic operations**.

Below are six system and model architectures directly enabled by these primitives—separated into **serving/systems shifts** (valuable even when perplexity gains are modest) and **adaptive/agentic shifts** (whose payoff scales with empirical learning gains).

---

## Group A — Serving & Systems Shifts

### 1. ROM / RAM Split: Runtime Learning on Quantized Backbones
- **Core shift:** Treat a large 4-bit quantized backbone (INT4 / NF4 / NVFP4) as immutable **"ROM"** and place all plasticity in a small FP16/FP32 post-backbone sidecar **"RAM"** trained strictly on activations inference already produces. Zero backward pass through quantized weights; zero KV-cache invalidation.
- **Why broken before:** Standard SGD cannot backpropagate cleanly through 4-bit weights, and QLoRA still requires full-stack backprop and invalidates KV caches on every step.
- **Unlocked by:** Frozen-backbone readout sidecar + `LogitMarginShield` + `FixedShareEvidenceGate`.
- **Main open bottleneck:** The **readout ceiling**—a post-backbone adapter refines the final distribution but cannot alter intermediate attention routing. Scaling tests (`1.5B → 7B → 14B–35B`) determine where that ceiling sits.

### 2. Shared-Trunk Multi-Tenant Personalization with Provable Tenant Deletion
- **Core shift:** One frozen backbone forward pass and **one shared prefix KV cache** serve `N` tenants simultaneously; tenant-specific adaptation lives in isolated per-tenant low-rank readout adapters updated mid-session with zero KV recomputation.
- **Why broken before:** Per-tenant LoRA fragments the KV cache across tenants and makes it stale on every update. Furthermore, our Lean theorem `bounded_purge_not_counterfactual_unlearning` proves that deleting data after shared-weight updates is *not* counterfactual unlearning—making strict per-tenant adapter isolation an exact, verifiable right-to-be-forgotten mechanism (delete the tenant’s adapter = exact 100% unlearning).
- **Unlocked by:** KV-invariant readout adapters + `Provenance` isolation + `MistakeCache` retraction theorem.
- **Main open bottleneck:** Per-tenant memory footprint at thousands of active tenants and cold-start adaptation speed.

### 3. Conflict-Free Mergeable Skill Deltas ("Weight CRDTs" for Fleet Learning)
- **Core shift:** Because every node in a fleet shares the exact same immutable frozen feature space, linear skills trained independently on different machines in **disjoint allocated orthogonal subspaces** merge commutatively and bit-exactly—behaving like a Conflict-Free Replicated Data Type (CRDT) for neural weights.
- **Why broken before:** Heuristic model merging (Task Arithmetic, TIES, DARE) suffers destructive interference because fine-tuning drifts internal feature representations differently across nodes.
- **Unlocked by:** `Runl.OrthogonalProjection` & `Runl.ContinualLearning` (exact multi-task zero-interference over frozen features).
- **Main open bottleneck:** Splitting the fixed feature dimension budget `d` across a fleet (or lifting to a wider nonlinear random/fixed feature map `D ≫ d`) and designing a distributed subspace-allocation protocol.

---

## Group B — Adaptive & Agentic Shifts

### 4. Margin-Routed Sparse Sidecar MoE
- **Core shift:** Use the frozen backbone’s own top-1/top-2 logit margin as a **free, label-free router**: skip sidecar experts completely on the 35–55% of confident tokens, invoke experts only on uncertain tokens, spawn new experts into `DynamicSkillPool` when fixed-subspace capacity saturates, and mix experts via Fixed-Share.
- **Why broken before:** Learned MoE routers are densely coupled to training and provide no non-interference guarantee on confident predictions.
- **Unlocked by:** `Runl.MarginShield` + `Runl.DynamicSkillPool` + physical pre-adapter early-exit.
- **Main open bottleneck:** Confidently-wrong tokens (novel entities/APIs where the base model has high margin but is wrong) and ragged token-level batching; backbone-level compute skipping requires an early-layer margin predictor.

### 5. ACID Transactional Self-Improving Agents
- **Core shift:** Give agent self-modification database **ACID** semantics: speculate an adapter update strictly on **exogenously verified feedback** (compiler errors, unit tests, human corrections), bound live risk *a priori* via Fixed-Share, verify against canaries, and atomically commit or roll back via exact undo logs.
- **Why broken before:** Unbounded self-training loops lack an a-priori regret floor and collapse via self-contamination.
- **Unlocked by:** `Runl.Provenance` + `Runl.EvidenceGate` + `Runl.TransactionalCommit`.
- **Main open bottleneck:** (a) Moving from binary provenance to an information-flow lattice (*model-authored input, externally verified label*), (b) bounding adaptive canary overfitting over many commits (e.g., via a Ladder/Thresholdout canary budget), and (c) linking token log-loss bounds to sparse multi-step task rewards.

### 6. Evidence-Certified Episodic-to-Parametric Memory Consolidation
- **Core shift:** Hold new facts/corrections in a provenance-tagged episodic store (`MistakeGatedEditMemory`) while distilling them into a persistent slow skill via shuffled/orthogonal updates—using the **Fixed-Share posterior weight as the completion certificate**: evict episodic entries *only* once the parametric skill provably dominates the episodic expert over a verification window.
- **Why broken before:** Model editing and episodic-to-parametric distillation lacked a formal certificate of safe absorption without ripple regressions.
- **Unlocked by:** `Runl.MistakeCache` + `Runl.EvidenceGate` + `Runl.DynamicSkillPool`.
- **Main open bottleneck:** Readout adapters can only store facts linearly exposed in frozen features; multi-hop relational composition requires deeper layer taps or nonlinear feature lifting.
