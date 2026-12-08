"""Transactional commit engine, dynamic-footprint certificate reuse, and undo-log rollback.

Mirrors `Runl.TransactionalCommit`:
- `TrackedStore`: key-value store with dynamic read/write tracking (`R`, `W`),
  sufficient reuse guard `D = R U (Post \\ W)`, deepcopy-safe in-place undo log
  (`apply_undo`, proved `undo o apply = id`), and automatic exception rollback.
- `TransactionalLearner`: interleaved `propose` / `commit` / `rollback`
  engine with pre-state-bound receipt chain, functional `state -> canary_loss`
  consistency (blocking canary laundering), and telescoping canary budget.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterable, Sequence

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
        """Sufficient recheck guard `D = R U (Post \\ W)` (minimal for read-before-write)."""
        return self.reads | (frozenset(post_keys) - self.written_keys)


class TrackedStore:
    """In-place mutable key-value store with exact deepcopy-safe undo logs and footprint tracking.

    Normalized to match Lean `Store K V := K -> Option V`: `None` represents an absent
    key consistently in `__init__`, `write(k, None)`, `snapshot()`, and `agrees_on()`.
    """

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = {
            k: copy.deepcopy(v)
            for k, v in (initial or {}).items()
            if v is not None
        }

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def get(self, key: str) -> Any:
        return copy.deepcopy(self._data.get(key, None))

    def run_tracked(self, fn: Callable[["_TxHandle"], Any]) -> tuple[Any, TxExecutionTrace]:
        """Execute `fn(tx)` while tracking reads/writes; automatically rolls back on exception."""
        reads: set[str] = set()
        writes: list[tuple[str, Any]] = []
        undo: list[tuple[str, Any]] = []
        handle = _TxHandle(self._data, reads, writes, undo)
        try:
            result = fn(handle)
        except Exception:
            for key, old_val in reversed(undo):
                if old_val is None:
                    self._data.pop(key, None)
                else:
                    self._data[key] = copy.deepcopy(old_val)
            raise
        trace = TxExecutionTrace(
            reads=frozenset(reads),
            writes=tuple(writes),
            undo_log=tuple(reversed(undo)),
        )
        return result, trace

    def apply_undo(self, trace: TxExecutionTrace) -> None:
        """Apply recorded reverse undo log in place (`applyUndoLog_applyWithUndo_eq_id`)."""
        for key, old_val in trace.undo_log:
            if old_val is None:
                self._data.pop(key, None)
            else:
                self._data[key] = copy.deepcopy(old_val)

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
        return copy.deepcopy(self._data.get(key, None))

    def write(self, key: str, value: Any) -> None:
        old_val = copy.deepcopy(self._data.get(key, None))
        stored_val = None if value is None else copy.deepcopy(value)
        self._undo.append((key, old_val))
        self._writes.append((key, stored_val))
        if stored_val is None:
            self._data.pop(key, None)
        else:
            self._data[key] = stored_val


class TransactionalLearner:
    """`propose -> verify -> receipt -> commit | rollback` runtime adapter controller.

    Mirrors `Runl.TransactionalCommit.stepEngine` and
    `reachable_receipt_chain_and_canary_budget`:
    - Active state advances ONLY via a pre-state-bound receipt where BOTH
      `verifier_ok is True` and `canary_ok is True` and `budget_used + delta <= budget_limit`.
    - Enforces functional consistency of `canaryLoss : State -> Rat` so revisiting
      a previously seen state with a lower fake canary loss cannot launder budget.
    - Rolled-back and rejected proposals leave active state untouched and spend
      zero canary budget.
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
        self._state_canary: dict[str, Fraction] = {initial_state: self.initial_canary_loss}
        self._pending: tuple[str, Fraction] | None = None
        self.ledger: list[CommitReceipt] = []

    def propose(self, candidate_state: str, candidate_canary_loss: Fraction | int | float) -> None:
        self._pending = (candidate_state, to_exact_fraction(candidate_canary_loss))

    def rollback(self) -> None:
        """Drop pending proposal with zero active mutation and zero budget spent."""
        self._pending = None

    @staticmethod
    def canary_passes_ladder(
        per_example_diffs: Sequence[float | int | Fraction],
        z_threshold: float = 2.5,
        min_improvement: float = 0.0,
    ) -> bool:
        """Ladder-style statistical gate preventing adaptive canary overfitting.

        Given paired per-example loss deltas `diff_i = loss_cand_i - loss_cur_i`
        (negative means candidate is better), accepts only if the mean improvement
        exceeds BOTH `min_improvement` and `z_threshold * SE(diff)`.
        Fails closed on zero/near-zero variance unless `min_improvement > 0`
        (preventing constant-noise `[-1e-16, -1e-16]` bypasses).
        """
        if isinstance(z_threshold, bool) or isinstance(min_improvement, bool):
            raise TypeError("z_threshold and min_improvement must not be booleans")
        if z_threshold < 0.0 or not math.isfinite(z_threshold):
            raise ValueError("z_threshold must be finite and >= 0")
        if min_improvement < 0.0 or not math.isfinite(min_improvement):
            raise ValueError("min_improvement must be finite and >= 0")
        vals: list[float] = []
        for x in per_example_diffs:
            if isinstance(x, bool):
                raise TypeError("per_example_diffs elements must not be booleans")
            try:
                fx = float(x)
            except OverflowError:
                return False
            if not math.isfinite(fx):
                return False
            vals.append(fx)
        n = len(vals)
        if n < 2:
            return False
        # Overflow-safe scaling for mean and standard error
        max_abs = max(abs(v) for v in vals)
        if max_abs == 0.0:
            return False
        scaled = [v / max_abs for v in vals]
        mean_s = sum(scaled) / n
        var_s = sum((v - mean_s) ** 2 for v in scaled) / (n - 1)
        mean_d = mean_s * max_abs
        se = math.sqrt(var_s / n) * max_abs
        if se <= 1e-15 * max(1.0, max_abs):
            return min_improvement > 0.0 and mean_d < -min_improvement
        return mean_d < -max(min_improvement, z_threshold * se)

    def commit(self, verifier_ok: bool, canary_ok: bool) -> CommitReceipt | None:
        if not isinstance(verifier_ok, bool) or not isinstance(canary_ok, bool):
            raise TypeError("verifier_ok and canary_ok must be strict booleans")
        if self._pending is None:
            return None
        cand_state, cand_canary = self._pending
        self._pending = None
        if not (verifier_ok and canary_ok):
            return None
        # Functional consistency check for `canaryLoss : State -> Rat`
        if cand_state in self._state_canary and self._state_canary[cand_state] != cand_canary:
            return None
        delta = cand_canary - self.active_canary_loss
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
        self._state_canary[cand_state] = cand_canary
        self.active_state = cand_state
        self.active_canary_loss = cand_canary
        self.budget_used += delta
        self.ledger.append(receipt)
        return receipt

    def to_lean_verify_payload(self) -> dict[str, Any]:
        """Serialize the receipt ledger for independent verification by `runl-verify`."""
        return {
            "cmd": "verify_receipt_chain",
            "initial_state": self.initial_state,
            "initial_canary_loss": frac_to_pair(self.initial_canary_loss),
            "budget_limit": frac_to_pair(self.budget_limit),
            "receipts": [r.to_lean_json() for r in self.ledger],
        }
