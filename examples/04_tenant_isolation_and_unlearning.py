#!/usr/bin/env python3
"""Example 4: Provenance Quarantine & Exact Counterfactual Tenant Unlearning.

Demonstrates two enterprise compliance guarantees:
1. Provenance quarantine: injecting arbitrary unverified GENERATED feedback
   leaves exact router weights bit-identical to a clean external-only trace.
2. Exact counterfactual unlearning: on a bounded incident-override cache, a
   poisoned tenant entry can evict an earlier clean tenant entry. Fast in-place
   purge removes the poisoned entry but cannot resurrect the evicted entry
   (proved in Lean: ``bounded_purge_not_counterfactual_unlearning``); checkpoint
   replay restores the exact counterfactual state bit-for-bit.

Run:
    python3 examples/04_tenant_isolation_and_unlearning.py
"""

from __future__ import annotations

from fractions import Fraction

from runl import CacheEntry, CallableRoute, Provenance, SafeFleetRouter


def main() -> None:
    r0 = CallableRoute("baseline", lambda p: p)
    r1 = CallableRoute("challenger", lambda p: p)

    # 1. Provenance quarantine (2-trace noninterference)
    clean_router = SafeFleetRouter([r0, r1], baseline="baseline", requantize_every=0)
    noisy_router = SafeFleetRouter([r0, r1], baseline="baseline", requantize_every=0)

    external_trace = [
        [Fraction(3, 5), Fraction(4, 5)],
        [Fraction(7, 10), Fraction(1, 5)],
        [Fraction(1, 2), Fraction(9, 10)],
    ]
    for likes in external_trace:
        clean_router.audit_step(likes, provenance=Provenance.EXTERNAL)
        noisy_router.audit_step(likes, provenance=Provenance.EXTERNAL)
        # Adversarial self-evaluation / echoed model output -> strictly quarantined
        noisy_router.audit_step(
            [Fraction(1, 10000), Fraction(9999, 10000)],
            provenance=Provenance.GENERATED,
        )

    assert clean_router.weights == noisy_router.weights
    print(
        "1. Provenance noninterference: exact_weights_match="
        f"{clean_router.weights == noisy_router.weights}, quarantined={noisy_router.total_quarantined}"
    )

    # 2. Cache-only purge vs. exact counterfactual unlearning on bounded override cache
    # Capacity = 1 so Tenant B's poisoned override evicts Tenant A's clean override
    router = SafeFleetRouter([r0, r1], baseline="baseline", override_cache_capacity=1)
    tenant_a = CacheEntry(seg_id=101, key="currency_format", val="USD_ISO")
    tenant_b_poison = CacheEntry(seg_id=202, key="currency_format", val="CORRUPT")

    router.admit_override(mistake=True, seg_id=101, key="currency_format", val="USD_ISO")
    router.admit_override(mistake=True, seg_id=202, key="currency_format", val="CORRUPT")

    # Fast cache-only purge deletes Tenant B, leaving cache empty (Tenant A stayed evicted)
    router.purge_override_segment(202)
    print(f"2. After fast purge_segment(202):        lookup={router.lookup_override('currency_format')}")
    assert router.lookup_override("currency_format") is None

    # Exact counterfactual replay without segment 202 restores Tenant A bit-for-bit!
    router.unlearn_override_segment(
        checkpoint=[],
        log=[(True, tenant_a), (True, tenant_b_poison)],
        drop_seg_id=202,
    )
    restored = router.lookup_override("currency_format")
    print(f"3. After counterfactual replay drop 202: lookup={restored}")
    assert restored is not None and restored.val == "USD_ISO"

    assert clean_router.certify_with_lean()["ok"]
    assert noisy_router.certify_with_lean()["ok"]
    print("4. Lean 4 trace verification:            ok=True")


if __name__ == "__main__":
    main()
