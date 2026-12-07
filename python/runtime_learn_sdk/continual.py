"""Exact-rational orthogonal-subspace continual learner and dynamic skill pool.

Directly mirrors:
- `RuntimeLearn.OrthogonalProjection` (exact Gram-Schmidt basis & `projOrth`)
- `RuntimeLearn.ContinualLearning` (multi-task orthogonal perceptron with exact zero forgetting)
- `RuntimeLearn.DynamicSkillPool` (growing-pool Fixed-Share skill spawning)
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from .types import to_exact_fraction

Vec = tuple[Fraction, ...]


def dot(u: Vec, v: Vec) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def norm_sq(v: Vec) -> Fraction:
    return dot(v, v)


def v_add(u: Vec, v: Vec) -> Vec:
    return tuple(a + b for a, b in zip(u, v))


def v_sub(u: Vec, v: Vec) -> Vec:
    return tuple(a - b for a, b in zip(u, v))


def v_scale(c: Fraction, v: Vec) -> Vec:
    return tuple(c * a for a in v)


@dataclass(frozen=True)
class TaskRunResult:
    mistakes: int
    basis_rank_before: int
    basis_rank_after: int
    capacity_exhausted: bool


class OrthogonalContinualLearner:
    """Exact-rational multi-task orthogonal-projected continual learner.

    Proved guarantees (`RuntimeLearn.ContinualLearning.continual_learning_full_chain`):
    - Every update during Task `k` stays strictly in `Q^perp`, preserving exact
      predictions `dot(w, x) == dot(w_prev, x)` on ALL prior tasks `1..k-1`.
    - After Task `k` finishes, `extend_basis` protects all Task `k` inputs via exact
      Gram-Schmidt so ALL future tasks preserve Task `k` identically as well.
    - When `rank == d`, fixed-dimension zero-forgetting capacity is exhausted
      (`full_rank_continual_impossibility`), signaling the caller to spawn a new
      skill in `DynamicSkillPool`.
    """

    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self.w: Vec = tuple(Fraction(0) for _ in range(dim))
        self.basis: list[Vec] = []

    @property
    def rank(self) -> int:
        return len(self.basis)

    @property
    def capacity_exhausted(self) -> bool:
        return len(self.basis) >= self.dim

    def proj_orth(self, v: Sequence[Fraction | int | float]) -> Vec:
        vec = tuple(to_exact_fraction(x) for x in v)
        if len(vec) != self.dim:
            raise ValueError(f"Expected vector of dim {self.dim}, got {len(vec)}")
        out = vec
        for q in self.basis:
            coeff = dot(vec, q) / norm_sq(q)
            out = v_sub(out, v_scale(coeff, q))
        return out

    def predict_score(self, x: Sequence[Fraction | int | float]) -> Fraction:
        vec = tuple(to_exact_fraction(v) for v in x)
        return dot(self.w, vec)

    def learn_task(
        self,
        examples: Sequence[tuple[Sequence[Fraction | int | float], int]],
        eta: Fraction | int | float = Fraction(1),
        max_epochs: int = 20,
    ) -> TaskRunResult:
        """Train sequentially on one task (in `Q^perp`), then protect its inputs."""
        step = to_exact_fraction(eta)
        parsed = [
            (tuple(to_exact_fraction(v) for v in x), Fraction(1 if y > 0 else -1))
            for x, y in examples
        ]
        rank_before = self.rank
        dw: Vec = tuple(Fraction(0) for _ in range(self.dim))
        total_mistakes = 0
        for _ in range(max_epochs):
            epoch_mistakes = 0
            for x, y in parsed:
                if y * dot(v_add(self.w, dw), x) <= 0:
                    dw = v_add(dw, v_scale(step * y, self.proj_orth(x)))
                    epoch_mistakes += 1
                    total_mistakes += 1
            if epoch_mistakes == 0:
                break
        self.w = v_add(self.w, dw)
        # Exact Gram-Schmidt protection of all task feature vectors
        for x, _ in parsed:
            r = self.proj_orth(x)
            if norm_sq(r) > 0:
                self.basis.append(r)
        return TaskRunResult(
            mistakes=total_mistakes,
            basis_rank_before=rank_before,
            basis_rank_after=self.rank,
            capacity_exhausted=self.capacity_exhausted,
        )


class DynamicSkillPool:
    """Dynamically growing Fixed-Share expert pool mirroring `RuntimeLearn.DynamicSkillPool`.

    Proved guarantee (`dynamic_pool_retention_bound`):
    Across arbitrary interleavings of `s` skill spawns (`beta`) and `t` Fixed-Share
    observations (`alpha`), every existing skill `j` satisfies:
      `w_0[j] * (1 - beta)^s * (1 - alpha)^t * L_tr(j) <= cum_mix`.
    """

    def __init__(
        self,
        alpha: Fraction | int | float = Fraction(1, 100),
        beta: Fraction | int | float = Fraction(1, 10),
        initial_weights: Sequence[Fraction | int | float] | None = None,
    ) -> None:
        self.alpha = to_exact_fraction(alpha)
        self.beta = to_exact_fraction(beta)
        if initial_weights is None:
            self.weights: list[Fraction] = [Fraction(1)]
        else:
            ws = [to_exact_fraction(x) for x in initial_weights]
            if not ws or sum(ws, Fraction(0)) != Fraction(1) or any(x < 0 for x in ws):
                raise ValueError("initial_weights must be a non-empty exact simplex")
            self.weights = ws
        self.cum_mix: Fraction = Fraction(1)
        self.n_spawns: int = 0
        self.n_observes: int = 0

    def spawn_skill(self) -> int:
        """Spawn a new skill with initial mass `beta`, returning its index."""
        one_minus_beta = Fraction(1) - self.beta
        self.weights = [one_minus_beta * w for w in self.weights] + [self.beta]
        self.n_spawns += 1
        return len(self.weights) - 1

    def observe(self, likelihoods: Sequence[Fraction | int | float]) -> Fraction:
        ps = [to_exact_fraction(x) for x in likelihoods]
        if len(ps) != len(self.weights):
            raise ValueError(f"Expected {len(self.weights)} likelihoods, got {len(ps)}")
        if any(p <= 0 for p in ps):
            raise ValueError("All likelihoods must be strictly positive")
        m = sum((w * p for w, p in zip(self.weights, ps)), Fraction(0))
        self.cum_mix *= m
        one_minus_alpha = Fraction(1) - self.alpha
        share = self.alpha / Fraction(len(self.weights))
        self.weights = [
            one_minus_alpha * (w * p / m) + share
            for w, p in zip(self.weights, ps)
        ]
        self.n_observes += 1
        return m
