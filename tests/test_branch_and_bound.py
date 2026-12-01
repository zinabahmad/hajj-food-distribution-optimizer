"""Branch and Bound is checked against SciPy's MILP solver."""

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from hajj_optimizer.branch_and_bound import (
    INTEGER, BranchAndBoundSolver, SolverError,
)
from hajj_optimizer.problem import VARIANT_B3, TruckloadProblem


def reference(c, A_ub, b_ub, A_eq=None, b_eq=None):
    constraints = [LinearConstraint(A_ub, -np.inf, b_ub)]
    if A_eq is not None and len(A_eq):
        constraints.append(LinearConstraint(A_eq, b_eq, b_eq))
    return milp(c, constraints=constraints, integrality=np.ones(len(c)),
                bounds=Bounds(0, np.inf))


def solve(problem, strategy="dfs"):
    c, A_ub, b_ub, A_eq, b_eq = problem.matrices()
    return BranchAndBoundSolver(c, A_ub, b_ub, A_eq, b_eq, strategy=strategy).solve()


def test_variant_b3_optimum():
    result = solve(VARIANT_B3)
    assert result.objective == pytest.approx(4340)
    assert result.nodes_explored == 1  # LP relaxation is already integral
    assert result.nodes[0].status == INTEGER
    plan = VARIANT_B3.plan(result.x)
    assert np.allclose(plan.sum(axis=0), VARIANT_B3.demand)
    assert np.all(plan.sum(axis=1) <= VARIANT_B3.supply)


@pytest.mark.parametrize("problem, expected", [
    (VARIANT_B3.with_cost_factor(0, 0, 1.2), 4520),
    (VARIANT_B3.with_demand_factor(2, 1.2), 4742),
])
def test_sensitivity_scenarios(problem, expected):
    c, A_ub, b_ub, A_eq, b_eq = problem.matrices()
    assert reference(c, A_ub, b_ub, A_eq, b_eq).fun == pytest.approx(expected)
    assert solve(problem).objective == pytest.approx(expected)


@pytest.mark.parametrize("strategy", ["dfs", "best_first"])
def test_truckload_extension_branches_and_matches_scipy(strategy):
    problem = TruckloadProblem(VARIANT_B3)
    c, A_ub, b_ub, A_eq, b_eq = problem.matrices()
    result = solve(problem, strategy)
    assert result.objective == pytest.approx(reference(c, A_ub, b_ub, A_eq, b_eq).fun)
    assert result.objective == pytest.approx(5540)
    assert result.nodes_explored > 1
    assert result.root_lp_value < result.objective  # positive integrality gap
    x = result.x
    assert np.all(A_ub @ x <= b_ub + 1e-9) and np.allclose(A_eq @ x, b_eq)
    assert np.allclose(x, np.round(x))


@pytest.mark.parametrize("seed", range(120))
@pytest.mark.parametrize("strategy", ["dfs", "best_first"])
def test_random_integer_programs_match_scipy(seed, strategy):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(3, 7), rng.integers(2, 5)
    A = rng.integers(1, 10, (m, n)).astype(float)
    b = rng.integers(10, 40, m).astype(float)
    c = -rng.integers(1, 10, n).astype(float)  # maximize value = minimize -value
    ref = reference(c, A, b)
    result = BranchAndBoundSolver(c, A, b, strategy=strategy).solve()
    assert result.objective == pytest.approx(ref.fun)
    assert np.all(A @ result.x <= b + 1e-9)


def test_infeasible_integer_program_returns_none():
    # 2x == 3 has no integer solution
    result = BranchAndBoundSolver([1], A_eq=[[2]], b_eq=[3]).solve()
    assert result.x is None and result.objective is None


def test_unbounded_relaxation_raises():
    with pytest.raises(SolverError, match="unbounded"):
        BranchAndBoundSolver([-1, 0], A_ub=[[0, 1]], b_ub=[4]).solve()


def test_node_limit_raises():
    problem = TruckloadProblem(VARIANT_B3)
    c, A_ub, b_ub, A_eq, b_eq = problem.matrices()
    with pytest.raises(SolverError, match="Node limit"):
        BranchAndBoundSolver(c, A_ub, b_ub, A_eq, b_eq, max_nodes=5).solve()


def test_invalid_strategy():
    with pytest.raises(ValueError):
        BranchAndBoundSolver([1], strategy="random")
