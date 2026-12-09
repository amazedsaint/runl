#!/usr/bin/env python3
"""Example 3: Multi-Provider High-Availability Failover, Hot-Spawning & Auto-Demotion.

Demonstrates ``FleetDeploymentController`` combining ``CanaryFirewall`` and a
dynamic-pool ``SafeFleetRouter``:
1. Starts with a proven baseline route.
2. Evaluates and hot-spawns a new model release into the live fleet at conservative mass beta.
3. Isolates unverified model-generated feedback via Provenance quarantine (zero demotion).
4. Automatically retires the challenger when a post-deployment outage/sleeper hits.
5. Certifies both DynamicSkillPool and TransactionalCommit ledgers with Lean 4.

Run:
    python3 examples/03_dynamic_fleet_autodemote.py
"""

from __future__ import annotations

from fractions import Fraction
import random

from runl import (
    CallableRoute,
    CanaryExampleOutcome,
    CanaryFirewall,
    FleetDeploymentController,
    FullInfoStep,
    Provenance,
    SafeFleetRouter,
    TimeoutProtectedRoute,
)


def main() -> None:
    baseline = CallableRoute("prod_vllm_7b", lambda p: f"[baseline] {p}")
    # New challenger works during canary, then starts timing out / failing in live traffic
    challenger_outage = {"down": False}

    def new_model_fn(prompt: str) -> str:
        if challenger_outage["down"]:
            raise RuntimeError("Upstream 503 Service Unavailable")
        return f"[new_release] {prompt}"

    challenger = TimeoutProtectedRoute(CallableRoute("new_release_8b", new_model_fn), timeout_s=2.0)

    router = SafeFleetRouter(
        [baseline],
        baseline="prod_vllm_7b",
        enable_dynamic_pool=True,
        alpha=Fraction(1, 100),
        spawn_beta=Fraction(1, 10),   # New model enters at 10% mass (post-birth floor proved in Lean)
        activation_deadzone=0.05,
        selection_mode="argmax",
    )
    firewall = CanaryFirewall(
        {"baseline_route": "prod_vllm_7b", "active_tier": "stable"},
        initial_canary_loss=Fraction(1, 2),
        budget_limit=Fraction(5, 100),
    )
    controller = FleetDeploymentController(
        router,
        firewall,
        demote_threshold=0.01,
        min_post_deploy_audits=3,
    )

    # 1. Canary-gate and hot-spawn the new release
    rng = random.Random(7)
    canary_outcomes = [
        CanaryExampleOutcome(
            f"c-{i}", 0.50, 0.43 + rng.gauss(0.0, 0.01),
            baseline_latency_ms=30.0, candidate_latency_ms=28.0,
        )
        for i in range(60)
    ]
    promoted, verdict = controller.promote_route(challenger, canary_outcomes)
    print(f"1. Promoted new_release_8b: {promoted} (canary mean_diff={verdict.mean_diff:+.4f})")
    assert promoted

    # 2. Unverified GENERATED feedback is quarantined (never alters weights or demotes)
    for _ in range(5):
        demoted = controller.audit_and_monitor(
            FullInfoStep(likelihoods=(Fraction(9, 10), Fraction(1, 1000))),
            provenance=Provenance.GENERATED,
        )
        assert demoted == []
    print(f"2. After 5 GENERATED events: quarantined={router.total_quarantined}, demoted={controller.auto_demoted}")

    # 3. Real outage hits new_release_8b -> serve fails closed to baseline + live audits auto-demote!
    challenger_outage["down"] = True
    demoted_all: list[str] = []
    for step in range(4):
        demoted_all.extend(
            controller.audit_and_monitor(
                FullInfoStep(likelihoods=(Fraction(85, 100), Fraction(1, 10000))),
                provenance=Provenance.EXTERNAL,
            )
        )
    res = router.serve("Answer customer question", request_id="live-99")
    print(f"3. Live outage handled: served_by={res.served_by}, ok={res.response.ok}, auto_demoted={demoted_all}")
    assert res.response.ok and res.served_by == "prod_vllm_7b"
    assert "new_release_8b" in demoted_all

    # 4. Certify BOTH dynamic-pool and firewall receipt chains with Lean 4
    r_cert = router.certify_with_lean()
    f_cert = firewall.certify_with_lean()
    print(f"4. Lean 4 verified: router_dynamic_pool={r_cert['ok']}, firewall_receipts={f_cert['ok']}")
    assert r_cert["ok"] and f_cert["ok"]


if __name__ == "__main__":
    main()
