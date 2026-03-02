"""Allocation methods and constraint enforcement."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize
except Exception:  # pragma: no cover - exercised only in missing-dependency environments.
    minimize = None


@dataclass(slots=True)
class Constraints:
    """Allocation constraints."""

    max_weight: float
    allow_short: bool = False


@dataclass(slots=True)
class AllocationContext:
    """Allocation input context for one rebalance."""

    returns_window: pd.DataFrame
    cov: pd.DataFrame
    constraints: Constraints
    method: str
    cov_jitter_eps: float = 1e-8


def constrained_equal_weight(index: pd.Index, max_weight: float) -> pd.Series:
    """Build an equal-style feasible long-only weight vector under a cap."""

    n_assets = len(index)
    if n_assets == 0:
        raise ValueError("Cannot allocate with zero assets.")
    if max_weight <= 0:
        raise ValueError("max_weight must be > 0.")
    if n_assets * max_weight < 1:
        raise ValueError("Infeasible cap: len(assets) * max_weight must be >= 1.")

    weights = np.zeros(n_assets, dtype=float)
    remaining = 1.0
    free_indices = list(range(n_assets))
    tol = 1e-12

    while free_indices:
        target = remaining / len(free_indices)
        if target <= max_weight + tol:
            for idx in free_indices:
                weights[idx] = target
            remaining = 0.0
            break
        idx = free_indices.pop()
        weights[idx] = max_weight
        remaining -= max_weight
        if remaining < -tol:
            raise ValueError("Failed to construct feasible constrained equal weights.")

    if remaining > tol:
        headroom = max_weight - weights
        headroom[headroom < 0] = 0.0
        if headroom.sum() <= tol:
            raise ValueError("Failed to exhaust budget under cap.")
        weights += remaining * (headroom / headroom.sum())

    return pd.Series(weights, index=index, dtype=float)


def enforce_constraints(weights: pd.Series, constraints: Constraints, tol: float = 1e-10) -> pd.Series:
    """Enforce long-only and per-asset cap using iterative redistribution."""

    w = weights.fillna(0.0).astype(float).copy()
    index = w.index

    if not constraints.allow_short:
        w = w.clip(lower=0.0)

    if w.sum() <= tol:
        return constrained_equal_weight(index, constraints.max_weight)
    w = w / w.sum()

    n_assets = len(w)
    fixed = np.zeros(n_assets, dtype=bool)
    arr = w.values.copy()

    for _ in range(max(10, 5 * n_assets)):
        over = arr > constraints.max_weight + tol
        if np.any(over):
            fixed = fixed | over
            arr[over] = constraints.max_weight

        free = ~fixed
        fixed_budget = float(arr[fixed].sum())
        remaining = 1.0 - fixed_budget
        if remaining < -tol:
            return constrained_equal_weight(index, constraints.max_weight)
        if not np.any(free):
            break

        base = arr[free]
        if not constraints.allow_short:
            base = np.clip(base, a_min=0.0, a_max=None)
        base_sum = float(base.sum())
        if base_sum <= tol:
            base = np.ones(np.sum(free), dtype=float) / np.sum(free)
        else:
            base = base / base_sum

        proposal = base * remaining
        over_proposal = proposal > constraints.max_weight + tol
        free_idx = np.where(free)[0]
        if not np.any(over_proposal):
            arr[free] = proposal
            break

        overflow_idx = free_idx[over_proposal]
        fixed[overflow_idx] = True
        arr[overflow_idx] = constraints.max_weight

    if not constraints.allow_short and np.any(arr < -tol):
        return constrained_equal_weight(index, constraints.max_weight)

    arr = np.clip(arr, a_min=0.0 if not constraints.allow_short else None, a_max=constraints.max_weight)
    delta = 1.0 - float(arr.sum())
    if abs(delta) > 1e-8:
        if delta > 0:
            headroom = constraints.max_weight - arr
            headroom[headroom < 0] = 0.0
            if headroom.sum() <= tol:
                return constrained_equal_weight(index, constraints.max_weight)
            arr += delta * (headroom / headroom.sum())
        else:
            reducible = arr.copy()
            if reducible.sum() <= tol:
                return constrained_equal_weight(index, constraints.max_weight)
            arr += delta * (reducible / reducible.sum())
            if np.any(arr < -tol):
                return constrained_equal_weight(index, constraints.max_weight)

    out = pd.Series(arr, index=index, dtype=float)
    out = out.clip(lower=0.0, upper=constraints.max_weight)
    if out.sum() <= tol:
        return constrained_equal_weight(index, constraints.max_weight)
    out = out / out.sum()
    if np.any(out > constraints.max_weight + 1e-8):
        return constrained_equal_weight(index, constraints.max_weight)
    return out


class Allocator:
    """Dispatch allocator for v1 methods."""

    def __init__(self, method: str):
        self.method = method

    def allocate(self, context: AllocationContext) -> pd.Series:
        """Allocate portfolio weights for one rebalance."""

        if self.method == "equal_weight":
            raw = constrained_equal_weight(context.cov.index, context.constraints.max_weight)
            return enforce_constraints(raw, context.constraints)

        try:
            cov_stable = self._stable_cov(context.cov, context.cov_jitter_eps)
            if self.method == "min_variance":
                raw = self._allocate_min_variance(cov_stable, context.constraints)
            elif self.method == "risk_parity":
                raw = self._allocate_risk_parity(cov_stable, context.constraints)
            else:
                raise ValueError(f"Unsupported allocation method '{self.method}'.")
            return enforce_constraints(raw, context.constraints)
        except Exception as exc:
            warnings.warn(
                f"{self.method} optimization failed; using constrained equal-weight fallback. Cause: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return constrained_equal_weight(context.cov.index, context.constraints.max_weight)

    @staticmethod
    def _stable_cov(cov: pd.DataFrame, eps: float) -> pd.DataFrame:
        jitter = np.eye(len(cov), dtype=float) * eps
        return pd.DataFrame(cov.values + jitter, index=cov.index, columns=cov.columns)

    @staticmethod
    def _allocate_min_variance(cov: pd.DataFrame, constraints: Constraints) -> pd.Series:
        if minimize is None:
            raise ImportError("scipy is required for min_variance allocation.")
        n = len(cov)
        x0 = constrained_equal_weight(cov.index, constraints.max_weight).values
        bounds = [(0.0, constraints.max_weight) for _ in range(n)]
        matrix = cov.values

        def objective(x: np.ndarray) -> float:
            return float(x @ matrix @ x)

        res = minimize(
            objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}],
            options={"maxiter": 300, "ftol": 1e-12, "disp": False},
        )
        if not res.success:
            raise RuntimeError(res.message)
        return pd.Series(res.x, index=cov.index, dtype=float)

    @staticmethod
    def _allocate_risk_parity(cov: pd.DataFrame, constraints: Constraints) -> pd.Series:
        if minimize is None:
            raise ImportError("scipy is required for risk_parity allocation.")
        n = len(cov)
        x0 = constrained_equal_weight(cov.index, constraints.max_weight).values
        bounds = [(0.0, constraints.max_weight) for _ in range(n)]
        matrix = cov.values

        def objective(x: np.ndarray) -> float:
            portfolio_var = float(x @ matrix @ x)
            if portfolio_var <= 0:
                return 1e6
            portfolio_vol = np.sqrt(portfolio_var)
            marginal = matrix @ x
            risk_contrib = (x * marginal) / portfolio_vol
            target = portfolio_vol / len(x)
            return float(np.sum((risk_contrib - target) ** 2))

        res = minimize(
            objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}],
            options={"maxiter": 500, "ftol": 1e-12, "disp": False},
        )
        if not res.success:
            raise RuntimeError(res.message)
        return pd.Series(res.x, index=cov.index, dtype=float)
