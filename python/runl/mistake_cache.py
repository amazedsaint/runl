"""Mistake-gated, segment-tagged episodic memory mirroring `Runl.MistakeCache`."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Iterable

from .types import CacheEntry, _is_strict_int, to_exact_fraction


class MistakeGatedEditMemory:
    """Bounded FIFO mistake-gated episodic memory with segment-tagged retraction.

    Formal properties proved in `Runl.MistakeCache`:
    - `len(entries) <= capacity` under arbitrary sequences of `admit`, `purge_segment`, `clear`.
    - `purge_segment(seg_id)` eliminates all entries from `seg_id` from the active cache
      (cache-only retraction; does NOT undo prior capacity evictions).
    - `replay_without_segment(ckpt, log, seg_id)` replays from a pre-segment checkpoint
      over the filtered log with zero entries from `seg_id`.
    - `eviction_gated_prob(evicted=False, ...)` equals `p_model` identically.
    """

    def __init__(self, capacity: int) -> None:
        if not _is_strict_int(capacity) or capacity < 0:
            raise ValueError("capacity must be a strict int >= 0")
        self.capacity = capacity
        self._entries: list[CacheEntry] = []

    @property
    def entries(self) -> tuple[CacheEntry, ...]:
        return tuple(self._entries)

    def snapshot(self) -> list[CacheEntry]:
        return list(self._entries)

    def admit(self, mistake: bool, entry: CacheEntry) -> bool:
        """Admit `entry` iff `mistake=True` and `capacity > 0`, trimming to `self.capacity`."""
        if not isinstance(mistake, bool):
            raise TypeError(f"mistake must be a bool, got {mistake!r}")
        if not mistake or self.capacity == 0:
            return False
        self._entries = [entry, *self._entries][: self.capacity]
        return True

    def purge_segment(self, seg_id: int) -> int:
        """Cache-only retraction: drop all active entries belonging to `seg_id`."""
        if not _is_strict_int(seg_id):
            raise TypeError(f"seg_id must be a strict int, got {seg_id!r}")
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.seg_id != seg_id]
        return before - len(self._entries)

    def clear(self) -> None:
        self._entries = []

    def query(self, pred: Callable[[object], bool]) -> list[CacheEntry]:
        return [e for e in self._entries if pred(e.key)]

    @classmethod
    def replay_without_segment(
        cls,
        capacity: int,
        checkpoint: Iterable[CacheEntry],
        log: Iterable[tuple[bool, CacheEntry]],
        drop_seg_id: int,
    ) -> "MistakeGatedEditMemory":
        """Replay from a pre-segment checkpoint over `log` with `drop_seg_id` filtered out.

        Raises `ValueError` if `checkpoint` already contains entries from `drop_seg_id`
        or exceeds `capacity` (enforcing the Lean precondition `∀ e ∈ ckpt, e.segId ≠ s`).
        """
        if not _is_strict_int(drop_seg_id):
            raise TypeError(f"drop_seg_id must be a strict int, got {drop_seg_id!r}")
        ckpt_list = list(checkpoint)
        if len(ckpt_list) > capacity:
            raise ValueError(f"checkpoint length {len(ckpt_list)} exceeds capacity {capacity}")
        if any(e.seg_id == drop_seg_id for e in ckpt_list):
            raise ValueError(
                f"checkpoint already contains entries from segment {drop_seg_id}; "
                "counterfactual replay requires a pre-segment checkpoint"
            )
        mem = cls(capacity)
        mem._entries = list(ckpt_list)
        for mistake, entry in log:
            if entry.seg_id != drop_seg_id:
                mem.admit(mistake, entry)
        return mem

    @staticmethod
    def eviction_gated_prob(
        evicted: bool,
        w_mem: Fraction | int | float,
        p_model: Fraction | int | float,
        p_mem: Fraction | int | float,
    ) -> Fraction:
        """Eviction-gated mixture probability (`Runl.MistakeCache.evictionGatedProb`)."""
        if not isinstance(evicted, bool):
            raise TypeError(f"evicted must be a bool, got {evicted!r}")
        w = to_exact_fraction(w_mem)
        pm = to_exact_fraction(p_model)
        pc = to_exact_fraction(p_mem)
        if not (Fraction(0) <= w <= Fraction(1)):
            raise ValueError("w_mem must lie in [0, 1]")
        if not (Fraction(0) <= pm <= Fraction(1)) or not (Fraction(0) <= pc <= Fraction(1)):
            raise ValueError("p_model and p_mem must lie in [0, 1]")
        if not evicted:
            return pm
        return (Fraction(1) - w) * pm + w * pc
