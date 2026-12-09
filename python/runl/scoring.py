"""Exact-rational outcome-to-likelihood calibrators for LLM fleet routing.

Bridges real-world LLM fleet signals (token/sequence log-likelihoods, binary
verifier pass/fail outcomes, bounded quality scores, latency/cost-adjusted
utilities) into strictly positive exact ``fractions.Fraction`` vectors on a
bounded denominator grid so every audit step satisfies the exact preconditions
of ``Runl.EvidenceGate`` and ``runl-verify``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence


def _require_finite_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def quantize_positive_likelihood(
    prob: float,
    *,
    p_min: float = 1e-6,
    p_max: float = 1.0,
    grid: int = 1_000_000,
) -> Fraction:
    """Clamp a finite probability to ``[p_min, p_max]`` and snap to an exact rational grid.

    Guarantees ``0 < result <= 1`` and reduced denominator dividing ``grid`` (or ``<= grid``
    when ``p_min`` requires a finer floor), preventing floating-point underflow to ``0.0``
    and keeping rational denominators bounded for ``runl-verify``.
    """
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 2:
        raise ValueError(f"grid must be an integer >= 2, got {grid!r}")
    p = _require_finite_float(prob, "prob")
    lo = _require_finite_float(p_min, "p_min")
    hi = _require_finite_float(p_max, "p_max")
    if not (0.0 < lo <= hi <= 1.0):
        raise ValueError(f"Require 0 < p_min <= p_max <= 1, got [{lo}, {hi}]")
    clamped = min(max(p, lo), hi)
    lo_f = Fraction.from_float(lo)
    hi_f = Fraction.from_float(hi)
    min_num = max(1, math.ceil(lo_f * grid))
    max_num = min(grid, math.floor(hi_f * grid))
    if min_num > max_num:
        raise ValueError(
            f"No grid point on 1/{grid} lies within [{lo}, {hi}]; increase grid"
        )
    num = int(round(Fraction.from_float(clamped) * grid))
    num = min(max(num, min_num), max_num)
    return Fraction(num, grid)


def logprob_to_likelihood(
    logprob: float,
    *,
    p_min: float = 1e-6,
    grid: int = 1_000_000,
) -> Fraction:
    """Convert a natural log-likelihood (``<= 0``) into a strictly positive exact ``Fraction``.

    Handles extreme negative log-likelihoods (e.g., ``logprob < -745`` where ``math.exp``
    underflows to ``0.0``) safely by clamping at ``p_min``.
    """
    lp = _require_finite_float(logprob, "logprob")
    if lp > 1e-9:
        raise ValueError(f"logprob must be <= 0, got {lp}")
    lp = min(0.0, lp)
    prob = math.exp(lp) if lp > -700.0 else 0.0
    return quantize_positive_likelihood(prob, p_min=p_min, p_max=1.0, grid=grid)


def binary_outcome_to_likelihood(
    passed: bool,
    *,
    eps: Fraction | float = Fraction(1, 20),
    grid: int = 1_000_000,
) -> Fraction:
    """Map a deterministic verifier outcome (pass/fail) to an exact positive likelihood.

    Pass maps to ``1 - eps`` and fail maps to ``eps`` with ``0 < eps < 1/2``.
    """
    if not isinstance(passed, bool):
        raise TypeError(f"passed must be bool, got {type(passed).__name__}")
    if isinstance(eps, Fraction):
        if not (0 < eps < Fraction(1, 2)):
            raise ValueError(f"eps must lie in (0, 1/2), got {eps}")
        return (1 - eps) if passed else eps
    e = _require_finite_float(eps, "eps")
    if not (0.0 < e < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {e}")
    return quantize_positive_likelihood(1.0 - e if passed else e, p_min=e, p_max=1.0, grid=grid)


def score_to_likelihood(
    score: float,
    *,
    temperature: float = 1.0,
    p_min: float = 1e-4,
    grid: int = 1_000_000,
) -> Fraction:
    """Convert a bounded quality score ``score in [0, 1]`` to an exact likelihood via
    ``exp((score - 1) / temperature)``, clamped to ``[p_min, 1]``.
    """
    s = _require_finite_float(score, "score")
    t = _require_finite_float(temperature, "temperature")
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"score must lie in [0, 1], got {s}")
    if t <= 0.0:
        raise ValueError(f"temperature must be > 0, got {t}")
    loss = (1.0 - s) / t
    prob = math.exp(-loss) if loss < 700.0 else 0.0
    return quantize_positive_likelihood(prob, p_min=p_min, p_max=1.0, grid=grid)


def utility_to_likelihood(
    quality: float,
    *,
    latency_ms: float = 0.0,
    cost_usd: float = 0.0,
    latency_budget_ms: float = 1000.0,
    cost_budget_usd: float = 0.01,
    latency_weight: float = 0.0,
    cost_weight: float = 0.0,
    temperature: float = 1.0,
    p_min: float = 1e-4,
    grid: int = 1_000_000,
) -> Fraction:
    """Map multi-objective (quality, latency, cost) into a bounded exact likelihood.

    ``loss = (1 - quality) + latency_weight * max(0, latency_ms / latency_budget_ms - 1)
             + cost_weight * (cost_usd / cost_budget_usd)``.
    """
    q = _require_finite_float(quality, "quality")
    lat = _require_finite_float(latency_ms, "latency_ms")
    cost = _require_finite_float(cost_usd, "cost_usd")
    l_bud = _require_finite_float(latency_budget_ms, "latency_budget_ms")
    c_bud = _require_finite_float(cost_budget_usd, "cost_budget_usd")
    lw = _require_finite_float(latency_weight, "latency_weight")
    cw = _require_finite_float(cost_weight, "cost_weight")
    t = _require_finite_float(temperature, "temperature")

    if not (0.0 <= q <= 1.0):
        raise ValueError(f"quality must lie in [0, 1], got {q}")
    if lat < 0.0 or cost < 0.0 or l_bud <= 0.0 or c_bud <= 0.0:
        raise ValueError("latency/cost must be >= 0 and budgets > 0")
    if lw < 0.0 or cw < 0.0 or t <= 0.0:
        raise ValueError("weights must be >= 0 and temperature > 0")

    lat_term = lw * max(0.0, (lat / l_bud) - 1.0) if lw > 0.0 else 0.0
    cost_term = cw * (cost / c_bud) if cw > 0.0 else 0.0
    loss = ((1.0 - q) + lat_term + cost_term) / t
    prob = math.exp(-loss) if (math.isfinite(loss) and loss < 700.0) else 0.0
    return quantize_positive_likelihood(prob, p_min=p_min, p_max=1.0, grid=grid)


def safe_likelihoods(
    likelihoods: Sequence[Fraction],
    healthy: Sequence[bool],
    *,
    base_idx: int = 0,
) -> list[Fraction]:
    """Exact mirror of Lean ``Runl.EvidenceGate.safeLikelihoods``.

    Substitutes ``likelihoods[base_idx]`` for any route marked unhealthy so crashed
    or skipped routes never poison posterior weight ratios.
    """
    if len(likelihoods) == 0:
        raise ValueError("likelihoods must be non-empty")
    if len(likelihoods) != len(healthy):
        raise ValueError(f"Length mismatch: {len(likelihoods)} likelihoods vs {len(healthy)} healthy flags")
    if not (0 <= base_idx < len(likelihoods)):
        raise ValueError(f"base_idx={base_idx} out of range [0, {len(likelihoods)})")
    p_base = likelihoods[base_idx]
    if p_base <= 0:
        raise ValueError(f"Baseline likelihood must be strictly positive, got {p_base}")
    out: list[Fraction] = []
    for idx, (p, ok) in enumerate(zip(likelihoods, healthy)):
        if ok:
            if p <= 0:
                raise ValueError(f"Healthy route {idx} has non-positive likelihood {p}")
            out.append(p)
        else:
            out.append(p_base)
    return out


@dataclass(frozen=True)
class FullInfoStep:
    """Type-checked total likelihood vector for an audited full-information round.

    Enforces Theorem 1's precondition: every active route must supply a strictly
    positive exact ``Fraction`` likelihood (no missing bandit arms).
    """

    likelihoods: tuple[Fraction, ...]
    healthy: tuple[bool, ...] | None = None
    tripped: bool = False

    def __post_init__(self) -> None:
        if len(self.likelihoods) == 0:
            raise ValueError("FullInfoStep requires at least 1 route")
        for idx, p in enumerate(self.likelihoods):
            if not isinstance(p, Fraction):
                raise TypeError(f"likelihood[{idx}] must be Fraction, got {type(p).__name__}")
            if p <= 0:
                raise ValueError(f"likelihood[{idx}] must be strictly positive, got {p}")
        if self.healthy is not None:
            if len(self.healthy) != len(self.likelihoods):
                raise ValueError("healthy mask length must match likelihoods")
            if not all(isinstance(h, bool) for h in self.healthy):
                raise TypeError("healthy entries must be bool")

    @classmethod
    def from_scores(
        cls,
        scores: Iterable[float],
        *,
        temperature: float = 1.0,
        p_min: float = 1e-4,
        grid: int = 1_000_000,
        healthy: Sequence[bool] | None = None,
        tripped: bool = False,
    ) -> "FullInfoStep":
        fracs = tuple(
            score_to_likelihood(s, temperature=temperature, p_min=p_min, grid=grid)
            for s in scores
        )
        return cls(
            likelihoods=fracs,
            healthy=tuple(healthy) if healthy is not None else None,
            tripped=tripped,
        )

    @classmethod
    def from_logprobs(
        cls,
        logprobs: Iterable[float],
        *,
        p_min: float = 1e-6,
        grid: int = 1_000_000,
        healthy: Sequence[bool] | None = None,
        tripped: bool = False,
    ) -> "FullInfoStep":
        fracs = tuple(logprob_to_likelihood(lp, p_min=p_min, grid=grid) for lp in logprobs)
        return cls(
            likelihoods=fracs,
            healthy=tuple(healthy) if healthy is not None else None,
            tripped=tripped,
        )
