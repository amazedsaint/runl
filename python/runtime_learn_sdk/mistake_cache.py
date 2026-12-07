"""Mistake-gated, segment-tagged episodic memory mirroring `RuntimeLearn.MistakeCache`."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Iterable

from .types import CacheEntry, to_exact_fraction


class MistakeGatedEditMemory:
    """Bounded FIFO mistake-gated episodic memory with segment-tagged retraction.

    Formal properties proved in `RuntimeLearn.MistakeCache`:
    - `len(entries) <= capacity` under arbitrary sequences of `admit`, `purge_segment`, `clear`.
    - `purge_segment(seg_id)` eliminates all entries from `seg_id` from the active cache
      (cache-only retraction; does NOT undo prior capacity evictions).
    - `replay_without_segment(ckpt, log, seg_id)` performs exact counterfactual unlearning.
    - `eviction_gated_prob(evicted=False, ...)` equals `p_model` identically.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._entries: list[CacheEntry] = []

    @property
    def entries(self) -> tuple[CacheEntry, ...]:
        return tuple(self._entries)

    def snapshot(self) -> list[CacheEntry]:
        return list(self._entries)

    def admit(self, mistake: bool, entry: CacheEntry) -> bool:
        """Admit `entry` iff `mistake=True`, trimming to `self.capacity` most-recent entries."""
        if not mistake:
            return False
        self._entries = [entry, *self._entries][: self.capacity]
        return True

    def purge_segment(self, seg_id: int) -> int:
        """Cache-only retraction: drop all active entries belonging to `seg_id`."""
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
        """Counterfactual unlearning: replay pre-segment checkpoint over log without `drop_seg_id`."""
        mem = cls(capacity)
        mem._entries = [e for e in checkpoint if e.seg_id != drop_seg_id][:capacity]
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
        """Eviction-gated mixture probability (`RuntimeLearn.MistakeCache.evictionGatedProb`)."""
        pm = to_exact_fraction(p_model)
        if not evicted:
            return pm
        w = to_exact_fraction(w_mem)
        pc = to_exact_fraction(p_mem)
        return (Fraction(1) - w) * pm + w * pc
