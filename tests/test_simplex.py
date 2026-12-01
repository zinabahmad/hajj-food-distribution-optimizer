"""The from-scratch Simplex solver is checked against SciPy's HiGHS solver."""

import numpy as np
import pytest
from scipy.optimize import linprog

from hajj_optimizer.problem import VARIANT_B3
from hajj_optimizer.simplex import (
    INFEASIBLE, ITERATION_LIMIT, OPTIMAL, UNBOUNDED, solve_lp,
)


def test_variant_b3_lp_matches_scipy():
    c, A_ub, b_ub, A_eq, b_eq = VARIANT_B3.matrices()
    ours = solve_lp(c, A_ub, b_ub, A_eq, b_eq)
    ref = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, method="highs")
    assert ours.status == OPTIMAL
    assert ours.objective == pytest.approx(ref.fun) == pytest.approx(4340)
    assert np.allclose(A_eq @ ours.x, b_eq) and np.all(A_ub @ ours.x <= b_ub + 1e-9)


@pytest.mark.parametrize("seed", range(150))
def test_random_lps_match_scipy(seed):
    rng = np.random.default_rng(seed)
    n, m_ub, m_eq = rng.integers(2, 8), rng.integers(1, 5), rng.integers(0, 3)
    x_feasible = rng.uniform(0, 5, n)  # guarantees the LP is feasible
    A_ub = rng.uniform(-3, 6, (m_ub, n))
    b_ub = A_ub @ x_feasible + rng.uniform(0, 3, m_ub)
    A_eq = rng.uniform(-2, 4, (m_eq, n))
    b_eq = A_eq @ x_feasible
    c = rng.uniform(-5, 5, n)
    lb = np.where(rng.random(n) < 0.3, np.floor(x_feasible * 0.5), 0)
    ub = np.where(rng.random(n) < 0.7, np.ceil(x_feasible) + 2, np.inf)

    ref = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq if m_eq else None,
                  b_eq=b_eq if m_eq else None, bounds=list(zip(lb, ub)), method="highs")
    ours = solve_lp(c, A_ub, b_ub, A_eq, b_eq, lb=lb, ub=ub)

    if ref.status == 3:
        assert ours.status == UNBOUNDED
    else:
        assert ref.status == 0
        assert ours.status == OPTIMAL
        assert ours.objective == pytest.approx(ref.fun, abs=1e-6, rel=1e-7)


def test_detects_infeasible():
    # x1 + x2 == 10 but x1 + x2 <= 5
    result = solve_lp([1, 1], A_ub=[[1, 1]], b_ub=[5], A_eq=[[1, 1]], b_eq=[10])
    assert result.status == INFEASIBLE


def test_detects_infeasible_bounds():
    assert solve_lp([1], lb=[3], ub=[2]).status == INFEASIBLE


def test_detects_unbounded():
    assert solve_lp([-1, 0], A_ub=[[0, 1]], b_ub=[4]).status == UNBOUNDED


def test_iteration_limit_is_not_reported_as_optimal():
    c, A_ub, b_ub, A_eq, b_eq = VARIANT_B3.matrices()
    assert solve_lp(c, A_ub, b_ub, A_eq, b_eq, max_iterations=1).status == ITERATION_LIMIT


def test_bounds_only_problem():
    result = solve_lp([2, -1], lb=[1, 0], ub=[4, 3])
    assert result.status == OPTIMAL
    assert result.objective == pytest.approx(2 * 1 - 3)
