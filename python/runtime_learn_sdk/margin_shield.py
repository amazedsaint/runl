"""FastWeave Logit Margin Shield mirroring `RuntimeLearn.MarginShield`."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from .types import to_exact_fraction


@dataclass(frozen=True)
class MarginDecision:
    top1_index: int
    top2_index: int
    margin: Fraction
    shielded: bool


class FastWeaveMarginShield:
    """Causal per-token logit margin shield.

    Mirrors `RuntimeLearn.MarginShield.argmax_stable_under_margin`:
    whenever top-1 logit margin `mu = z[i*] - max_{j != i*} z[j] > tau_conf`,
    the token is shielded (emits frozen base readout directly, zero low-loss giveback).
    Additionally certifies that any perturbation `delta` with `max_k |delta[k]| < mu / 2`
    strictly preserves the unique argmax `i*`.
    """

    def __init__(self, tau_conf: Fraction | int | float) -> None:
        self.tau_conf = to_exact_fraction(tau_conf)

    def inspect_logits(self, logits: Sequence[Fraction | int | float]) -> MarginDecision:
        if len(logits) < 2:
            raise ValueError("logits must contain at least 2 classes")
        zs = [to_exact_fraction(x) for x in logits]
        indexed = sorted(enumerate(zs), key=lambda kv: kv[1], reverse=True)
        i1, z1 = indexed[0]
        i2, z2 = indexed[1]
        margin = z1 - z2
        return MarginDecision(
            top1_index=i1,
            top2_index=i2,
            margin=margin,
            shielded=(margin > self.tau_conf),
        )

    @staticmethod
    def perturbation_preserves_argmax(
        logits: Sequence[Fraction | int | float],
        delta: Sequence[Fraction | int | float],
    ) -> bool:
        """Sufficient condition proved in `argmax_stable_under_margin`:
        `max_k |delta[k]| < margin / 2` implies `argmax(z + delta) == argmax(z)`."""
        if len(logits) != len(delta) or len(logits) < 2:
            raise ValueError("logits and delta must have equal length >= 2")
        zs = [to_exact_fraction(x) for x in logits]
        ds = [to_exact_fraction(x) for x in delta]
        indexed = sorted(enumerate(zs), key=lambda kv: kv[1], reverse=True)
        margin = indexed[0][1] - indexed[1][1]
        half_margin = margin / Fraction(2)
        return all(abs(d) < half_margin for d in ds)
