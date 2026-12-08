"""Exact-rational Herbster-Warmuth Fixed-Share Evidence Gate with Margin Shielding.

Directly mirrors `Runl.EvidenceGate` and `Runl.MarginShield`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from .types import Provenance, StreamEvent, _is_strict_int, frac_to_pair, to_exact_fraction


@dataclass(frozen=True)
class GateStepResult:
    mixture_likelihood: Fraction
    used_shield: bool
    quarantined: bool
    weights_after: tuple[Fraction, ...]


class FixedShareEvidenceGate:
    """Provenance-quarantined, margin-shielded Fixed-Share mixture over `E` experts.

    Guarantees proved in Lean 4 (`Runl.EvidenceGate` & `Runl.MarginShield`):
    - Generated tokens (`Provenance.GENERATED`) never mutate `weights` or `cum_mix`.
    - Shielded external tokens emit `p[base_expert]` directly and do NOT advance `weights`.
    - Cumulative shielded mixture likelihood satisfies:
        `cum_mix >= w0[base] * (1 - alpha)^(n_unshielded - 1) * cum_base`
      (or exact equality `cum_mix == cum_base` when `n_unshielded == 0`).
    """

    def __init__(
        self,
        num_experts: int,
        alpha: Fraction | int | float = Fraction(1, 1000),
        base_expert: int = 0,
        w0: Sequence[Fraction | int | float] | None = None,
    ) -> None:
        if not _is_strict_int(num_experts) or num_experts < 1:
            raise ValueError("num_experts must be a strict int >= 1")
        if not _is_strict_int(base_expert) or not (0 <= base_expert < num_experts):
            raise ValueError("base_expert out of range")
        self.num_experts = num_experts
        self.alpha = to_exact_fraction(alpha)
        if not (Fraction(0) <= self.alpha <= Fraction(1)):
            raise ValueError("alpha must lie in [0, 1]")
        self.base_expert = base_expert
        if w0 is None:
            init = tuple(Fraction(1, num_experts) for _ in range(num_experts))
        else:
            init = tuple(to_exact_fraction(x) for x in w0)
            if len(init) != num_experts:
                raise ValueError("len(w0) must equal num_experts")
            if sum(init, Fraction(0)) != Fraction(1) or any(x < 0 for x in init):
                raise ValueError("w0 must lie on the exact probability simplex")
        self.w0: tuple[Fraction, ...] = init
        self.weights: tuple[Fraction, ...] = init
        self.cum_mix: Fraction = Fraction(1)
        self.cum_base: Fraction = Fraction(1)
        self.n_external: int = 0
        self.n_generated_quarantined: int = 0
        self.n_unshielded: int = 0
        self.trace: list[StreamEvent] = []

    @classmethod
    def conservative_base_prior(
        cls,
        num_experts: int,
        base_weight: Fraction | int | float = Fraction(95, 100),
        alpha: Fraction | int | float = Fraction(1, 1000),
        base_expert: int = 0,
    ) -> "FixedShareEvidenceGate":
        """Construct a gate that starts with high weight on the frozen base expert.

        Prevents unproven adapters from corrupting free-running generation before
        external evidence is observed, while tightening the initial base-floor
        regret term from `ln(E)` down to `ln(1 / base_weight)`.
        """
        if not _is_strict_int(num_experts) or num_experts < 1:
            raise ValueError("num_experts must be a strict int >= 1")
        if not _is_strict_int(base_expert) or not (0 <= base_expert < num_experts):
            raise ValueError("base_expert out of range")
        bw = to_exact_fraction(base_weight)
        if not (Fraction(0) < bw <= Fraction(1)):
            raise ValueError("base_weight must lie in (0, 1]")
        if num_experts == 1:
            if bw != Fraction(1):
                raise ValueError("base_weight must equal 1 when num_experts == 1")
            w0 = [Fraction(1)]
        else:
            rem = (Fraction(1) - bw) / Fraction(num_experts - 1)
            w0 = [bw if i == base_expert else rem for i in range(num_experts)]
        return cls(num_experts=num_experts, alpha=alpha, base_expert=base_expert, w0=w0)

    def requantize_checkpoint(self, max_denominator: int = 1_000_000) -> "FixedShareEvidenceGate":
        """Start a fresh verifiable audit window from bounded-denominator simplex weights.

        Quantizes all non-base experts onto the `1 / max_denominator` grid via exact
        integer floor and assigns the remainder to `base_expert`. This guarantees:
        - exact probability simplex (`sum(w0) == 1`, `w0[i] >= 0`),
        - EVERY weight (including `base_expert`) has denominator `<= max_denominator`,
        - `w0[base_expert] >= self.weights[base_expert]` (never wipes out base weight!).
        """
        if not _is_strict_int(max_denominator) or max_denominator < self.num_experts:
            raise ValueError("max_denominator must be an int >= num_experts")
        scaled = [0] * self.num_experts
        non_base_total = 0
        for i, w in enumerate(self.weights):
            if i == self.base_expert:
                continue
            s_i = int(w * max_denominator)  # exact floor since w >= 0
            scaled[i] = s_i
            non_base_total += s_i
        scaled[self.base_expert] = max_denominator - non_base_total
        q = [Fraction(s, max_denominator) for s in scaled]
        return FixedShareEvidenceGate(
            num_experts=self.num_experts,
            alpha=self.alpha,
            base_expert=self.base_expert,
            w0=q,
        )

    def step(
        self,
        likelihoods: Sequence[Fraction | int | float],
        provenance: Provenance = Provenance.EXTERNAL,
        shielded: bool = False,
        obs: object = None,
    ) -> GateStepResult:
        if not isinstance(provenance, Provenance):
            raise TypeError(f"provenance must be a Provenance enum, got {provenance!r}")
        if not isinstance(shielded, bool):
            raise TypeError(f"shielded must be a bool, got {shielded!r}")

        p = tuple(to_exact_fraction(x) for x in likelihoods)
        if len(p) != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} likelihoods, got {len(p)}")
        if any(x <= 0 for x in p):
            raise ValueError("All expert likelihoods must be strictly positive")

        ev = StreamEvent(provenance=provenance, shielded=shielded, likelihoods=p, obs=obs)

        if provenance == Provenance.GENERATED:
            self.trace.append(ev)
            self.n_generated_quarantined += 1
            return GateStepResult(
                mixture_likelihood=p[self.base_expert],
                used_shield=False,
                quarantined=True,
                weights_after=self.weights,
            )

        if shielded:
            m = p[self.base_expert]
            self.trace.append(ev)
            self.n_external += 1
            self.cum_base *= m
            self.cum_mix *= m
            return GateStepResult(
                mixture_likelihood=m,
                used_shield=True,
                quarantined=False,
                weights_after=self.weights,
            )

        # Compute all new state before mutating atomically
        m = sum((w * pi for w, pi in zip(self.weights, p)), Fraction(0))
        one_minus_alpha = Fraction(1) - self.alpha
        share = self.alpha / Fraction(self.num_experts)
        new_weights = tuple(
            one_minus_alpha * (w * pi / m) + share
            for w, pi in zip(self.weights, p)
        )
        self.trace.append(ev)
        self.n_external += 1
        self.n_unshielded += 1
        self.cum_base *= p[self.base_expert]
        self.cum_mix *= m
        self.weights = new_weights
        return GateStepResult(
            mixture_likelihood=m,
            used_shield=False,
            quarantined=False,
            weights_after=self.weights,
        )

    def certified_floor_bound(self) -> Fraction:
        """Exact Lean-proved lower bound on `cum_mix` relative to `cum_base`."""
        if self.n_unshielded == 0:
            return self.cum_base
        return (
            self.w0[self.base_expert]
            * ((Fraction(1) - self.alpha) ** (self.n_unshielded - 1))
            * self.cum_base
        )

    def log_loss_regret_upper_bound_nats(self) -> float:
        """Human-readable upper bound in nats: `Loss_mix - Loss_base <= bound`.

        Returns `math.inf` safely when `w0[base] == 0` or (`n_unshielded > 1` and `alpha == 1`).
        """
        if self.n_unshielded == 0:
            return 0.0
        w_base = float(self.w0[self.base_expert])
        if w_base <= 0.0:
            return math.inf
        base_term = math.log(1.0 / w_base)
        if self.n_unshielded == 1:
            return base_term
        one_minus_a = float(Fraction(1) - self.alpha)
        if one_minus_a <= 0.0:
            return math.inf
        return base_term + (self.n_unshielded - 1) * math.log(1.0 / one_minus_a)

    def to_lean_verify_payload(self) -> dict:
        """Serialize the exact session trace for `runl-verify`."""
        return {
            "cmd": "verify_fixed_share",
            "alpha": frac_to_pair(self.alpha),
            "base_expert": self.base_expert,
            "w0": [frac_to_pair(x) for x in self.w0],
            "events": [
                {
                    "provenance": ev.provenance.value,
                    "shielded": ev.shielded,
                    "likelihoods": [frac_to_pair(x) for x in ev.likelihoods],
                }
                for ev in self.trace
            ],
        }
