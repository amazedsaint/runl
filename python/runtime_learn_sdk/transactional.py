"""Transactional commit engine, dynamic-footprint certificate reuse, and undo-log rollback.

Mirrors `RuntimeLearn.TransactionalCommit`:
- `TrackedStore`: key-value store with dynamic read/write tracking (`R`, `W`),
  minimal sufficient reuse guard `D = R U (Post \\ W)`, and exact in-place undo log
  (`apply_with_undo` / `rollback_undo`, proved `undo o apply = id`).
- `TransactionalRuntimeLearner`: interleaved `propose` / `commit` / `rollback`
  engine with pre-state-bound receipt chain and telescoping canary budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterable

from .types import CommitReceipt, frac_to_pair, to_exact_fraction


@dataclass(frozen=True)
class TxExecutionTrace:
    reads: frozenset[str]
    writes: tuple[tuple[str, Any], ...]
    undo_log: tuple[tuple[str, Any], ...]

    @property
    def written_keys(self) -> frozenset[str]:
        return frozenset(k for k, _ in self.writes)

    def reuse_guard_keys(self, post_keys: Iterable[str]) -> frozenset[str]:
        """Minimal sufficient recheck guard `D = R U (Post \\ W)`."""
        return self.reads | (frozenset(post_keys) - self.written_keys)


class TrackedStore:
    """In-place mutable key-value store with exact undo logs and footprint tracking."""

    _MISSING = object()

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(initial or {})

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)

    def get(self, key: str) -> Any:
        return self._data.get(key, None)

    def run_tracked(self, fn: Callable[["_TxHandle"], Any]) -> tuple[Any, TxExecutionTrace]:
        reads: set[str] = set()
        writes: list[tuple[str, Any]] = []
        undo: list[tuple[str, Any]] = []
        handle = _TxHandle(self._data, reads, writes, undo)
        result = fn(handle)
        trace = TxExecutionTrace(
            reads=frozenset(reads),
            writes=tuple(writes),
            undo_log=tuple(reversed(undo)),
        )
        return result, trace

    def apply_undo(self, trace: TxExecutionTrace) -> None:
        """Apply recorded reverse undo log in place (`applyUndoLog_applyWithUndo_eq_id`)."""
        for key, old_val in trace.undo_log:
            if old_val is self._MISSING:
                self._data.pop(key, None)
            else:
                self._data[key] = old_val

    def agrees_on(self, keys: Iterable[str], other: dict[str, Any]) -> bool:
        return all(self._data.get(k, None) == other.get(k, None) for k in keys)


class _TxHandle:
    def __init__(
        self,
        data: dict[str, Any],
        reads: set[str],
        writes: list[tuple[str, Any]],
        undo: list[tuple[str, Any]],
    ) -> None:
        self._data = data
        self._reads = reads
        self._writes = writes
        self._undo = undo

    def read(self, key: str) -> Any:
        self._reads.add(key)
        return self._data.get(key, None)

    def write(self, key: str, value: Any) -> None:
        old_val = self._data[key] if key in self._data else TrackedStore._MISSING
        self._undo.append((key, old_val))
        self._writes.append((key, value))
        if value is None:
            self._data.pop(key, None)
        else:
            self._data[key] = value


class TransactionalRuntimeLearner:
    """`propose -> verify -> receipt -> commit | rollback` runtime adapter controller.

    Mirrors `RuntimeLearn.TransactionalCommit.stepEngine` and
    `reachable_receipt_chain_and_canary_budget`:
    - Active state can only advance via a pre-state-bound receipt where BOTH
      `verifier_ok` and `canary_ok` pass and `budget_used + delta <= budget_limit`.
    - Rolled-back and rejected proposals leave active state untouched and spend
      zero canary budget.
    - Cumulative canary drift satisfies `canary(active) - canary(s0) == budget_used <= budget_limit`.
    """

    def __init__(
        self,
        initial_state: str,
        initial_canary_loss: Fraction | int | float,
        budget_limit: Fraction | int | float,
    ) -> None:
        self.initial_state = initial_state
        self.initial_canary_loss = to_exact_fraction(initial_canary_loss)
        self.budget_limit = to_exact_fraction(budget_limit)
        if self.budget_limit < 0:
            raise ValueError("budget_limit must be >= 0")

        self.active_state: str = initial_state
        self.active_canary_loss: Fraction = self.initial_canary_loss
        self.budget_used: Fraction = Fraction(0)
        self._pending: tuple[str, Fraction] | None = None
        self.ledger: list[CommitReceipt] = []

    def propose(self, candidate_state: str, candidate_canary_loss: Fraction | int | float) -> None:
        self._pending = (candidate_state, to_exact_fraction(candidate_canary_loss))

    def rollback(self) -> None:
        """Drop pending proposal with zero active mutation and zero budget spent."""
        self._pending = None

    def commit(self, verifier_ok: bool, canary_ok: bool) -> CommitReceipt | None:
        if self._pending is None:
            return None
        cand_state, cand_canary = self._pending
        self._pending = None
        delta = cand_canary - self.active_canary_loss
        if not (verifier_ok and canary_ok):
            return None
        if self.budget_used + delta > self.budget_limit:
            return None
        receipt = CommitReceipt(
            pre_state=self.active_state,
            post_state=cand_state,
            post_canary_loss=cand_canary,
            canary_delta=delta,
            verifier_ok=True,
            canary_ok=True,
        )
        self.active_state = cand_state
        self.active_canary_loss = cand_canary
        self.budget_used += delta
        self.ledger.append(receipt)
        return receipt

    def to_lean_verify_payload(self) -> dict[str, Any]:
        """Serialize the receipt ledger for independent verification by `runtime-learn-verify`."""
        return {
            "cmd": "verify_receipt_chain",
            "initial_state": self.initial_state,
            "initial_canary_loss": frac_to_pair(self.initial_canary_loss),
            "budget_limit": frac_to_pair(self.budget_limit),
            "receipts": [r.to_lean_json() for r in self.ledger],
        }
