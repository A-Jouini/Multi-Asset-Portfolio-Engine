from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.allocation import (
    AllocationContext,
    Allocator,
    Constraints,
    constrained_equal_weight,
    enforce_constraints,
)


def _context(method: str, cov: pd.DataFrame, max_weight: float = 0.7) -> AllocationContext:
    dummy_returns = pd.DataFrame(0.0, index=pd.RangeIndex(10), columns=cov.columns)
    return AllocationContext(
        returns_window=dummy_returns,
        cov=cov,
        constraints=Constraints(max_weight=max_weight, allow_short=False),
        method=method,
        cov_jitter_eps=1e-8,
    )


def test_equal_weight_sums_to_one_and_respects_cap() -> None:
    cov = pd.DataFrame(np.eye(4), columns=list("ABCD"), index=list("ABCD"))
    allocator = Allocator("equal_weight")
    w = allocator.allocate(_context("equal_weight", cov, max_weight=0.4))
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w.values <= 0.4 + 1e-12)


def test_min_variance_identity_cov_is_near_equal() -> None:
    cov = pd.DataFrame(np.eye(3), columns=list("ABC"), index=list("ABC"))
    allocator = Allocator("min_variance")
    w = allocator.allocate(_context("min_variance", cov, max_weight=0.8))
    assert np.allclose(w.values, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-2)


def test_risk_parity_diagonal_cov_sanity() -> None:
    cov = pd.DataFrame(np.diag([1.0, 4.0, 9.0]), columns=list("ABC"), index=list("ABC"))
    allocator = Allocator("risk_parity")
    w = allocator.allocate(_context("risk_parity", cov, max_weight=0.9))

    inv_vol = np.array([1.0, 0.5, 1.0 / 3.0])
    expected = inv_vol / inv_vol.sum()

    assert w["A"] > w["B"] > w["C"]
    assert np.allclose(w.values, expected, atol=0.05)


def test_iterative_cap_redistribution_with_binding_caps() -> None:
    weights = pd.Series({"A": 0.9, "B": 0.1, "C": 0.0})
    constrained = enforce_constraints(weights, Constraints(max_weight=0.4, allow_short=False))
    assert constrained.sum() == pytest.approx(1.0)
    assert np.all(constrained.values <= 0.4 + 1e-12)
    assert constrained["A"] == pytest.approx(0.4)


def test_optimizer_failure_falls_back_to_constrained_equal_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    cov = pd.DataFrame(np.eye(3), columns=list("ABC"), index=list("ABC"))
    allocator = Allocator("min_variance")
    ctx = _context("min_variance", cov, max_weight=0.6)

    def _fake_minimize(*args, **kwargs):  # noqa: ANN002, ANN003
        return SimpleNamespace(success=False, message="forced fail", x=np.array([0.8, 0.1, 0.1]))

    monkeypatch.setattr("portfolio_engine.allocation.minimize", _fake_minimize)
    w = allocator.allocate(ctx)
    expected = constrained_equal_weight(cov.index, 0.6)
    assert np.allclose(w.values, expected.values, atol=1e-10)
