"""Exact-rational orthogonal-subspace continual learner and dynamic skill pool.

Directly mirrors:
- `Runl.OrthogonalProjection` (exact Gram-Schmidt basis & `projOrth`)
- `Runl.ContinualLearning` (multi-epoch orthogonal perceptron with exact zero forgetting)
- `Runl.DynamicSkillPool` (growing-pool Fixed-Share skill spawning)
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from .types import _is_strict_int, frac_to_pair, to_exact_fraction

Vec = tuple[Fraction, ...]


def _check_same_dim(u: Vec, v: Vec) -> None:
    if len(u) != len(v):
        raise ValueError(f"Vector dimension mismatch: {len(u)} != {len(v)}")


def dot(u: Vec, v: Vec) -> Fraction:
    _check_same_dim(u, v)
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def norm_sq(v: Vec) -> Fraction:
    return dot(v, v)


def v_add(u: Vec, v: Vec) -> Vec:
    _check_same_dim(u, v)
    return tuple(a + b for a, b in zip(u, v))


def v_sub(u: Vec, v: Vec) -> Vec:
    _check_same_dim(u, v)
    return tuple(a - b for a, b in zip(u, v))


def v_scale(c: Fraction, v: Vec) -> Vec:
    return tuple(c * a for a in v)


def _parse_binary_label(y: Any) -> int:
    if not _is_strict_int(y) or y not in (-1, 1):
        raise ValueError(f"Binary label y must be strict int 1 or -1, got {y!r}")
    return int(y)


@dataclass(frozen=True)
class TaskRunResult:
    mistakes: int
    converged: bool
    basis_rank_before: int
    basis_rank_after: int
    capacity_exhausted: bool


class OrthogonalContinualLearner:
    """Exact-rational multi-task orthogonal-projected continual learner.

    Proved guarantees (`Runl.ContinualLearning.runContinualEpochs_converges`,
    `continual_learning_full_chain`, `full_rank_continual_impossibility`):
    - Every update during Task `k` stays strictly in `Q^perp`, preserving exact
      predictions `dot(w, x) == dot(w_prev, x)` on ALL prior tasks `1..k-1`.
    - All task inputs are validated upfront before any state mutation (atomic).
    - After Task `k` finishes, exact Gram-Schmidt extends `basis` to protect all
      Task `k` inputs from all future tasks.
    - When `rank == dim`, fixed-dimension zero-forgetting capacity is exhausted
      (`capacity_exhausted == True`); transition to `DynamicSkillPool` explicitly.
    """

    def __init__(self, dim: int) -> None:
        if not _is_strict_int(dim) or dim < 1:
            raise ValueError("dim must be a strict int >= 1")
        self.dim = dim
        self.w: Vec = tuple(Fraction(0) for _ in range(dim))
        self.basis: list[Vec] = []
        self._task_history: list[dict[str, Any]] = []

    @property
    def rank(self) -> int:
        return len(self.basis)

    @property
    def capacity_exhausted(self) -> bool:
        return len(self.basis) >= self.dim

    def _parse_vec(self, v: Sequence[Fraction | int | float]) -> Vec:
        vec = tuple(to_exact_fraction(x) for x in v)
        if len(vec) != self.dim:
            raise ValueError(f"Expected vector of dim {self.dim}, got {len(vec)}")
        return vec

    def proj_orth(self, v: Sequence[Fraction | int | float]) -> Vec:
        vec = self._parse_vec(v)
        out = vec
        for q in self.basis:
            coeff = dot(vec, q) / norm_sq(q)
            out = v_sub(out, v_scale(coeff, q))
        return out

    def predict_score(self, x: Sequence[Fraction | int | float]) -> Fraction:
        return dot(self.w, self._parse_vec(x))

    def learn_task(
        self,
        examples: Sequence[tuple[Sequence[Fraction | int | float], int]],
        eta: Fraction | int | float = Fraction(1),
        max_epochs: int = 20,
    ) -> TaskRunResult:
        """Train atomically on one task (in `Q^perp`), then protect its inputs."""
        step = to_exact_fraction(eta)
        if step <= 0:
            raise ValueError("eta must be > 0")
        if not _is_strict_int(max_epochs) or max_epochs < 1:
            raise ValueError("max_epochs must be a strict int >= 1")

        # Validate ALL examples upfront before touching self.w or self.basis
        parsed: list[tuple[Vec, int]] = [
            (self._parse_vec(x), _parse_binary_label(y)) for x, y in examples
        ]

        rank_before = self.rank
        dw: Vec = tuple(Fraction(0) for _ in range(self.dim))
        total_mistakes = 0
        converged = False
        for _ in range(max_epochs):
            epoch_mistakes = 0
            for x, y_int in parsed:
                y = Fraction(y_int)
                if y * dot(v_add(self.w, dw), x) <= 0:
                    dw = v_add(dw, v_scale(step * y, self.proj_orth(x)))
                    epoch_mistakes += 1
                    total_mistakes += 1
            if epoch_mistakes == 0:
                converged = True
                break

        # Atomic commit of weight update + Gram-Schmidt basis extension
        new_w = v_add(self.w, dw)
        new_basis = list(self.basis)
        for x, _ in parsed:
            r = x
            for q in new_basis:
                r = v_sub(r, v_scale(dot(x, q) / norm_sq(q), q))
            if norm_sq(r) > 0:
                new_basis.append(r)

        self.w = new_w
        self.basis = new_basis
        self._task_history.append(
            {
                "eta": frac_to_pair(step),
                "max_epochs": max_epochs,
                "examples": [
                    {"x": [frac_to_pair(v) for v in x], "y": y_int}
                    for x, y_int in parsed
                ],
            }
        )
        return TaskRunResult(
            mistakes=total_mistakes,
            converged=converged,
            basis_rank_before=rank_before,
            basis_rank_after=self.rank,
            capacity_exhausted=self.capacity_exhausted,
        )

    def to_lean_verify_payload(self) -> dict[str, Any]:
        """Serialize the multi-task history for independent verification by `runl-verify`."""
        return {
            "cmd": "verify_continual_learning",
            "dim": self.dim,
            "tasks": list(self._task_history),
        }


class DynamicSkillPool:
    """Dynamically growing Fixed-Share expert pool mirroring `Runl.DynamicSkillPool`.

    Proved guarantees (`dynamic_pool_retention_bound`, `spawned_skill_post_birth_retention`):
    Across arbitrary interleavings of `s` skill spawns (`beta`) and `t` Fixed-Share
    observations (`alpha`), every existing skill `j` satisfies:
      `w_0[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) <= cum_mix`,
    and every newly spawned skill immediately inherits the bound from birth with weight `beta`.
    """

    def __init__(
        self,
        alpha: Fraction | int | float = Fraction(1, 100),
        beta: Fraction | int | float = Fraction(1, 10),
        initial_weights: Sequence[Fraction | int | float] | None = None,
    ) -> None:
        self.alpha = to_exact_fraction(alpha)
        self.beta = to_exact_fraction(beta)
        if not (Fraction(0) <= self.alpha <= Fraction(1)):
            raise ValueError("alpha must lie in [0, 1]")
        if not (Fraction(0) <= self.beta <= Fraction(1)):
            raise ValueError("beta must lie in [0, 1]")
        if initial_weights is None:
            ws = [Fraction(1)]
        else:
            ws = [to_exact_fraction(x) for x in initial_weights]
            if not ws or sum(ws, Fraction(0)) != Fraction(1) or any(x < 0 for x in ws):
                raise ValueError("initial_weights must be a non-empty exact simplex")
        self.w0: tuple[Fraction, ...] = tuple(ws)
        self.weights: list[Fraction] = list(ws)
        self.cum_mix: Fraction = Fraction(1)
        self.n_spawns: int = 0
        self.n_observes: int = 0
        self._events: list[dict[str, Any]] = []

    def spawn_skill(self) -> int:
        """Spawn a new skill with initial mass `beta`, returning its index."""
        one_minus_beta = Fraction(1) - self.beta
        self.weights = [one_minus_beta * w for w in self.weights] + [self.beta]
        self.n_spawns += 1
        self._events.append({"kind": "spawn"})
        return len(self.weights) - 1

    def observe(self, likelihoods: Sequence[Fraction | int | float]) -> Fraction:
        ps = [to_exact_fraction(x) for x in likelihoods]
        if len(ps) != len(self.weights):
            raise ValueError(f"Expected {len(self.weights)} likelihoods, got {len(ps)}")
        if any(p <= 0 for p in ps):
            raise ValueError("All likelihoods must be strictly positive")
        # Compute atomically before mutating state
        m = sum((w * p for w, p in zip(self.weights, ps)), Fraction(0))
        one_minus_alpha = Fraction(1) - self.alpha
        share = self.alpha / Fraction(len(self.weights))
        new_weights = [
            one_minus_alpha * (w * p / m) + share
            for w, p in zip(self.weights, ps)
        ]
        self.cum_mix *= m
        self.weights = new_weights
        self.n_observes += 1
        self._events.append({"kind": "observe", "likelihoods": [frac_to_pair(p) for p in ps]})
        return m

    def to_lean_verify_payload(self) -> dict[str, Any]:
        """Serialize the dynamic pool trace for independent verification by `runl-verify`."""
        return {
            "cmd": "verify_dynamic_pool",
            "alpha": frac_to_pair(self.alpha),
            "beta": frac_to_pair(self.beta),
            "w0": [frac_to_pair(w) for w in self.w0],
            "events": list(self._events),
        }
