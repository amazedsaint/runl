#!/usr/bin/env python3
"""Example 2: Safe Prompt / Model Canary Rollout with CanaryFirewall.

Demonstrates blocking real production rollout failures before they reach users:
1. A prompt that improves average loss but breaks JSON schema on 2% of requests.
2. A prompt that improves average loss while regressing a critical `billing` slice.
3. A TOCTOU race where `tokenizer_hash` drifts between canary evaluation and commit.
4. A clean, genuine improvement -> atomic commit -> synchronized rollback -> Lean 4 receipt check.

Run:
    python3 examples/02_canary_prompt_rollout.py
"""

from __future__ import annotations

from fractions import Fraction
import random
import tempfile
from pathlib import Path

from runl import (
    CanaryExampleOutcome,
    CanaryFirewall,
    HardGuardrailConfig,
)


def make_canary_outcomes(
    *,
    seed: int,
    n: int = 80,
    delta: float = -0.06,
    schema_breaks: int = 0,
    billing_regression: bool = False,
) -> list[CanaryExampleOutcome]:
    rng = random.Random(seed)
    outcomes: list[CanaryExampleOutcome] = []
    for i in range(n):
        slice_name = "billing" if i < 15 else "general"
        d = (+0.07 if (billing_regression and slice_name == "billing") else delta) + rng.gauss(0.0, 0.012)
        outcomes.append(
            CanaryExampleOutcome(
                example_id=f"canary-{i}",
                baseline_loss=0.50,
                candidate_loss=max(0.01, 0.50 + d),
                slice_name=slice_name,
                baseline_schema_ok=True,
                candidate_schema_ok=(i >= schema_breaks),
                baseline_latency_ms=40.0,
                candidate_latency_ms=42.0,
                baseline_cost_usd=0.0020,
                candidate_cost_usd=0.0021,
            )
        )
    return outcomes


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        state_file = Path(tmp) / "prod_policy.json"
        fw = CanaryFirewall(
            initial_config={
                "model": "qwen2.5-7b-instruct",
                "prompt_version": "v1.0",
                "tokenizer_hash": "sha256:tok-v1",
                "temperature": 0.0,
            },
            initial_canary_loss=Fraction(1, 2),
            budget_limit=Fraction(5, 100),
            guardrails=HardGuardrailConfig(
                max_schema_break_rate=0.005,   # Hard 0.5% ceiling on JSON/tool breakage
                max_p99_latency_ratio=1.50,    # Hard 1.5x p99 tail ceiling
                max_refusal_rate_increase=0.01,
                max_slice_regression=0.02,     # Block Simpson's-paradox slice regressions
            ),
            use_msprt=True,
            state_file=state_file,
        )

        def promote_prompt(version: str):
            def _tx(tx):
                # Reading tokenizer_hash places it inside reuse guard D = R U (Post \ W)
                _ = tx.read("tokenizer_hash")
                tx.write("prompt_version", version)
                return version
            return _tx

        # 1. Schema-breaking prompt -> blocked by Layer 1 hard guardrail
        ok1, v1, _ = fw.prepare_and_commit(
            promote_prompt("v1.1-broken-json"),
            make_canary_outcomes(seed=1, delta=-0.08, schema_breaks=2),
        )
        print(f"1. Schema-break prompt:  committed={str(ok1):<5} failures={v1.failures}")
        assert not ok1

        # 2. Simpson's paradox prompt (global -0.07, billing +0.07) -> blocked by Layer 2 slice guard
        ok2, v2, _ = fw.prepare_and_commit(
            promote_prompt("v1.2-billing-regress"),
            make_canary_outcomes(seed=2, delta=-0.07, billing_regression=True),
        )
        print(f"2. Billing-slice drop:   committed={str(ok2):<5} failures={v2.failures}")
        assert not ok2

        # 3. TOCTOU race: tokenizer_hash changes mid-rollout -> aborted by Layer 3 reuse guard D
        ok3, v3, _ = fw.prepare_and_commit(
            promote_prompt("v1.3-toctou"),
            make_canary_outcomes(seed=3, delta=-0.06),
            before_commit_hook=lambda: fw.mutate_live_config_external("tokenizer_hash", "sha256:tok-v2"),
        )
        print(f"3. TOCTOU config drift:  committed={str(ok3):<5} failures={v3.failures}")
        assert not ok3

        # 4. Clean genuine improvement -> atomically committed & fsynced!
        ok4, v4, _ = fw.prepare_and_commit(
            promote_prompt("v2.0-clean"),
            make_canary_outcomes(seed=4, delta=-0.06),
        )
        print(f"4. Clean v2.0 rollout:   committed={str(ok4):<5} active_prompt={fw.active_config['prompt_version']}")
        assert ok4 and fw.active_config["prompt_version"] == "v2.0-clean"

        # 5. Instant exact rollback (store + TransactionalLearner ledger stay synchronized)
        fw.rollback_last()
        print(f"5. After rollback_last:  active_prompt={fw.active_config['prompt_version']} budget_used={fw.budget_used}")
        assert fw.active_config["prompt_version"] == "v1.0"

        # 6. Independent Lean 4 receipt-chain verification
        cert = fw.certify_with_lean()
        print(f"6. Lean 4 receipt audit: ok={cert['ok']}")
        assert cert["ok"]


if __name__ == "__main__":
    main()
