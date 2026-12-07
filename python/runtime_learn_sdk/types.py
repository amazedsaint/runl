"""Core types and exact rational codecs mirroring the Lean 4 `RuntimeLearn` kernel."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any


class Provenance(str, Enum):
    """Token provenance tag mirroring `RuntimeLearn.Provenance.Provenance`."""

    EXTERNAL = "external"
    GENERATED = "generated"


def to_exact_fraction(value: Fraction | int | float | tuple[int, int]) -> Fraction:
    """Convert numeric input to an exact `Fraction` without decimal string rounding.

    IEEE-754 floats are converted via `Fraction.from_float` to their exact dyadic
    rational value so the Lean CLI verifies the exact input bit-pattern.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        return Fraction.from_float(value)
    if isinstance(value, tuple) and len(value) == 2:
        return Fraction(int(value[0]), int(value[1]))
    raise TypeError(f"Unsupported rational input: {type(value)!r}")


def frac_to_pair(x: Fraction) -> list[int]:
    """Encode an exact `Fraction` as `[numerator, denominator]` for `runtime-learn-verify`."""
    return [int(x.numerator), int(x.denominator)]


def pair_to_frac(pair: list[int]) -> Fraction:
    """Decode `[numerator, denominator]` returned by `runtime-learn-verify`."""
    return Fraction(int(pair[0]), int(pair[1]))


@dataclass(frozen=True)
class StreamEvent:
    """A provenance-tagged event with exact per-expert likelihoods."""

    provenance: Provenance
    shielded: bool
    likelihoods: tuple[Fraction, ...]
    obs: Any = None


@dataclass(frozen=True)
class CacheEntry:
    """Segment-tagged episodic memory entry mirroring `RuntimeLearn.MistakeCache.CacheEntry`."""

    seg_id: int
    key: Any
    val: Any


@dataclass(frozen=True)
class CommitReceipt:
    """Pre-state-bound commit receipt mirroring `RuntimeLearn.TransactionalCommit.CommitReceipt`."""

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
