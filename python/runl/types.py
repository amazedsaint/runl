"""Core types and exact rational codecs mirroring the Lean 4 `Runl` kernel."""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from typing import Any


class Provenance(str, Enum):
    """Token provenance tag mirroring `Runl.Provenance.Provenance`."""

    EXTERNAL = "external"
    GENERATED = "generated"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def to_exact_fraction(value: Fraction | int | float | Decimal | tuple[int, int]) -> Fraction:
    """Convert numeric input to an exact `Fraction` without silent truncation.

    - Booleans are explicitly rejected (`TypeError`).
    - Non-finite floats (`NaN`, `inf`, `-inf`) are rejected (`ValueError`).
    - Finite IEEE-754 floats are converted via `Fraction.from_float` to their exact
      dyadic rational value so the Lean CLI checks the exact input bit-pattern.
    - `(num, den)` tuples must contain strict non-bool `int` elements with `den != 0`.
    """
    if isinstance(value, bool):
        raise TypeError("bool is not a valid rational value")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is not allowed: {value!r}")
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not allowed: {value!r}")
        return Fraction.from_float(value)
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if not (_is_strict_int(num) and _is_strict_int(den)):
            raise TypeError(f"Rational tuple must contain strict ints, got {value!r}")
        if den == 0:
            raise ZeroDivisionError("Rational denominator cannot be zero")
        return Fraction(num, den)
    raise TypeError(f"Unsupported rational input: {type(value)!r}")


def frac_to_pair(x: Fraction) -> list[int]:
    """Encode an exact `Fraction` as `[numerator, denominator]` for `runl-verify`."""
    return [int(x.numerator), int(x.denominator)]


def pair_to_frac(pair: list[int]) -> Fraction:
    """Decode `[numerator, denominator]` returned by `runl-verify`."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"Expected [num, den] pair of length 2, got {pair!r}")
    num, den = pair
    if not (_is_strict_int(num) and _is_strict_int(den)):
        raise TypeError(f"Expected strict int [num, den], got {pair!r}")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in rational pair")
    return Fraction(num, den)


@dataclass(frozen=True)
class StreamEvent:
    """A provenance-tagged event with exact per-expert likelihoods."""

    provenance: Provenance
    shielded: bool
    likelihoods: tuple[Fraction, ...]
    obs: Any = None


@dataclass(frozen=True)
class CacheEntry:
    """Segment-tagged episodic memory entry mirroring `Runl.MistakeCache.CacheEntry`."""

    seg_id: int
    key: Any
    val: Any


@dataclass(frozen=True)
class CommitReceipt:
    """Pre-state-bound commit receipt mirroring `Runl.TransactionalCommit.CommitReceipt`."""

    pre_state: str
    post_state: str
    post_canary_loss: Fraction
    canary_delta: Fraction
    verifier_ok: bool
    canary_ok: bool

    def to_lean_json(self) -> dict[str, Any]:
        return {
            "pre_state": self.pre_state,
            "post_state": self.post_state,
            "post_canary_loss": frac_to_pair(self.post_canary_loss),
            "canary_delta": frac_to_pair(self.canary_delta),
            "verifier_ok": self.verifier_ok,
            "canary_ok": self.canary_ok,
        }
