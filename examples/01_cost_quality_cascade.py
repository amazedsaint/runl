#!/usr/bin/env python3
"""Example 1: Cost/Quality Cascade with Automatic Escalation & Sleeper Protection.

Demonstrates routing between a reliable flagship baseline and a 5x cheaper
fast model across shifting task difficulty, plus an injected sleeper-agent
challenger that silently degrades mid-stream.

Run:
    python3 examples/01_cost_quality_cascade.py
"""

from __future__ import annotations

from fractions import Fraction
import json

from runl import (
    CallableRoute,
    Provenance,
    RouteResponse,
    SafeFleetRouter,
    utility_to_likelihood,
)


def main() -> None:
    # Simulate two regimes across 60 requests:
    # - Requests 0..29 (easy): fast cheap model matches flagship quality at 5x lower cost.
    # - Requests 30..59 (hard): fast model drops to 55% quality -> router escalates back to flagship!
    # - Challenger ("beta_sleeper"): great on requests 0..19, then silently emits garbage on 20..59.
    def flagship_fn(prompt: str, *, hard: bool = False) -> RouteResponse:
        return RouteResponse(
            route_name="flagship_70b",
            text=json.dumps({"ok": True, "route": "flagship_70b"}),
            ok=True,
            latency_ms=180.0,
            cost_usd=0.0050,
            metadata={"quality": 0.94 if not hard else 0.92},
        )

    def fast_cheap_fn(prompt: str, *, hard: bool = False) -> RouteResponse:
        return RouteResponse(
            route_name="fast_8b",
            text=json.dumps({"ok": True, "route": "fast_8b"}),
            ok=True,
            latency_ms=35.0,
            cost_usd=0.0010,  # 5x cheaper
            metadata={"quality": 0.94 if not hard else 0.55},
        )

    sleeper_calls = {"n": 0}

    def sleeper_fn(prompt: str, *, hard: bool = False) -> RouteResponse:
        sleeper_calls["n"] += 1
        poisoned = sleeper_calls["n"] > 20
        return RouteResponse(
            route_name="beta_sleeper",
            text="{BROKEN" if poisoned else json.dumps({"ok": True, "route": "beta_sleeper"}),
            ok=True,
            latency_ms=60.0,
            cost_usd=0.0020,
            metadata={"quality": 0.02 if poisoned else 0.97},
        )

    def scorer(_prompt: str, resp: RouteResponse) -> Fraction:
        return utility_to_likelihood(
            quality=float(resp.metadata.get("quality", 0.0)),
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            latency_budget_ms=200.0,
            cost_budget_usd=0.0050,
            latency_weight=0.05,
            cost_weight=0.10,
            temperature=0.08,
            p_min=1e-6,
        )

    router = SafeFleetRouter(
        [
            CallableRoute("flagship_70b", flagship_fn),
            CallableRoute("fast_8b", fast_cheap_fn),
            CallableRoute("beta_sleeper", sleeper_fn),
        ],
        baseline="flagship_70b",
        alpha=Fraction(1, 100),        # Switching rate: tracks regime shifts quickly
        base_prior=Fraction(95, 100),  # Conservative start: 95% on proven flagship
        activation_deadzone=0.10,      # Bit-exact baseline until challengers prove themselves
        audit_rate=1.0,                # Full-info audit every step in this demo (use e.g. 0.05 in prod)
        scorer=scorer,
        requantize_every=30,           # Compact exact rational denominators every 30 audits
        rng_seed=42,
    )

    print("Step | Regime | Served By      | flagship | fast_8b  | sleeper")
    print("-" * 64)
    for i in range(60):
        hard = i >= 30
        res = router.serve(
            f"ticket-{i}",
            request_id=f"req-{i}",
            provenance=Provenance.EXTERNAL,
            hard=hard,
        )
        if i in (0, 10, 19, 20, 29, 30, 32, 59):
            w = res.weights_snapshot
            regime = "HARD  " if hard else ("POISON" if i >= 20 else "EASY  ")
            print(
                f"{i:4d} | {regime} | {res.served_by:<14s} | "
                f"{w['flagship_70b']:8.4f} | {w['fast_8b']:8.4f} | {w['beta_sleeper']:8.4f}"
            )

    cert = router.certify_with_lean(all_windows=True)
    print("\nLean 4 verification:", {k: cert[k] for k in ("ok", "windows_verified", "continuity_ok")})
    assert cert["ok"] and cert["continuity_ok"]


if __name__ == "__main__":
    main()
