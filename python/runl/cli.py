"""Command-line interface for the ``runl`` Universal Safe Online Router & Canary Firewall."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

from .firewall import (
    CanaryExampleOutcome,
    CanaryFirewall,
    HardGuardrailConfig,
)
from .lean_bridge import _dump_json_bigint, _parse_big_int, verify_with_lean
from .providers import SimulatedRoute
from .router import SafeFleetRouter
from .scoring import FullInfoStep, score_to_likelihood
from .types import Provenance


def _cmd_verify(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"), parse_int=_parse_big_int)
    verdict = verify_with_lean(payload, binary_path=args.binary)
    print(_dump_json_bigint(verdict))
    return 0 if verdict.get("ok") else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run an end-to-end fleet chaos & canary firewall verification benchmark."""
    rng = random.Random(args.seed)
    results: dict[str, Any] = {}

    # 1. Sleeper-agent poisoning + multi-window Lean verification
    base = SimulatedRoute("baseline_gpt", base_quality=0.82, cost_usd=0.004, seed=1)
    sleeper = SimulatedRoute(
        "challenger_sleeper",
        base_quality=0.95,
        poison_after=120,
        poisoned_quality=0.01,
        cost_usd=0.002,
        seed=2,
    )
    fast_cheap = SimulatedRoute("fast_draft", base_quality=0.76, cost_usd=0.0005, seed=3)

    def sim_scorer(_prompt: str, resp: Any) -> Fraction:
        return score_to_likelihood(
            float(resp.metadata.get("sim_quality", 0.0)), temperature=0.08, p_min=1e-6
        )

    router = SafeFleetRouter(
        [base, sleeper, fast_cheap],
        baseline="baseline_gpt",
        alpha=Fraction(1, 500),
        base_prior=Fraction(95, 100),
        audit_rate=1.0,
        scorer=sim_scorer,
        requantize_every=100,
        max_denominator=1_000_000,
        rng_seed=args.seed,
    )

    peak_sleeper_w = 0.0
    post_poison_1_w = 0.0
    post_poison_2_w = 0.0
    for i in range(220):
        router.serve(f"request-{i}", request_id=f"req-{i}")
        w_s = float(router.weights["challenger_sleeper"])
        if i < 120:
            peak_sleeper_w = max(peak_sleeper_w, w_s)
        elif i == 120:
            post_poison_1_w = w_s
        elif i == 121:
            post_poison_2_w = w_s

    cert = router.certify_with_lean(all_windows=True)
    results["sleeper_containment"] = {
        "peak_sleeper_weight_before_poison": round(peak_sleeper_w, 6),
        "sleeper_weight_1_audit_after_poison": round(post_poison_1_w, 6),
        "sleeper_weight_2_audits_after_poison": round(post_poison_2_w, 6),
        "windows_verified_by_lean": cert["windows_verified"],
        "lean_verified": cert["ok"],
    }

    # 2. CanaryFirewall: Bad-Canary Zoo + TOCTOU abort + Lean receipt verification
    fw = CanaryFirewall(
        {"baseline_route": "baseline_gpt", "prompt_v": "v1", "tokenizer_hash": "sha256:aaa"},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(5, 100),
        guardrails=HardGuardrailConfig(
            max_schema_break_rate=0.005,
            max_p99_latency_ratio=1.5,
            max_refusal_rate_increase=0.01,
            max_slice_regression=0.02,
        ),
        use_msprt=True,
    )

    def _mk_outcomes(
        n: int = 80,
        *,
        delta: float = -0.05,
        schema_break_k: int = 0,
        p99_spike: bool = False,
        slice_reg: bool = False,
        refusal_k: int = 0,
    ) -> list[CanaryExampleOutcome]:
        out: list[CanaryExampleOutcome] = []
        for j in range(n):
            sl = "critical_slice" if j < 15 else "general"
            d = (0.08 if (slice_reg and sl == "critical_slice") else delta) + rng.gauss(0.0, 0.015)
            out.append(
                CanaryExampleOutcome(
                    example_id=f"ex-{j}",
                    baseline_loss=0.50,
                    candidate_loss=max(0.01, 0.50 + d),
                    slice_name=sl,
                    candidate_schema_ok=(j >= schema_break_k),
                    candidate_latency_ms=(900.0 if (p99_spike and j == 0) else 25.0),
                    baseline_latency_ms=25.0,
                    candidate_refused=(j < refusal_k),
                )
            )
        return out

    zoo_checks = {
        "blocks_schema_break": not fw.evaluate_canary(_mk_outcomes(schema_break_k=2)).passed,
        "blocks_p99_spike": not fw.evaluate_canary(_mk_outcomes(p99_spike=True)).passed,
        "blocks_slice_regression": not fw.evaluate_canary(_mk_outcomes(delta=-0.06, slice_reg=True)).passed,
        "blocks_refusal_increase": not fw.evaluate_canary(_mk_outcomes(refusal_k=3)).passed,
        "blocks_noise_aa": not fw.evaluate_canary(_mk_outcomes(delta=0.0)).passed,
    }

    # TOCTOU abort check
    def _promote_v2(tx: Any) -> str:
        _ = tx.read("tokenizer_hash")
        tx.write("prompt_v", "v2")
        return "v2"

    toctou_ok, toctou_verdict, _ = fw.prepare_and_commit(
        _promote_v2,
        _mk_outcomes(delta=-0.06),
        before_commit_hook=lambda: fw.mutate_live_config_external("tokenizer_hash", "sha256:DRIFT"),
    )
    zoo_checks["aborts_toctou_drift"] = (not toctou_ok) and any(
        "toctou_config_drift" in f for f in toctou_verdict.failures
    )

    # Clean genuine promotion + Lean receipt certification
    clean_ok, _, _ = fw.prepare_and_commit(_promote_v2, _mk_outcomes(delta=-0.06))
    fw_cert = fw.certify_with_lean()
    zoo_checks["commits_genuine_improvement"] = clean_ok
    zoo_checks["lean_receipt_chain_verified"] = bool(fw_cert.get("ok"))

    results["canary_firewall"] = zoo_checks
    all_passed = cert["ok"] and all(zoo_checks.values()) and post_poison_1_w < 0.05
    results["overall_ok"] = all_passed
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0 if all_passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="runl",
        description="Formally verified Safe Online Router & Canary Firewall for any LLM fleet.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify an exact-rational JSON trace with Lean 4 runl-verify")
    p_ver.add_argument("payload", help="Path to JSON payload file")
    p_ver.add_argument("--binary", default=None, help="Optional path to runl-verify binary")
    p_ver.set_defaults(func=_cmd_verify)

    p_bench = sub.add_parser("bench", help="Run built-in fleet chaos & CanaryFirewall benchmark")
    p_bench.add_argument("--seed", type=int, default=42, help="PRNG seed")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
