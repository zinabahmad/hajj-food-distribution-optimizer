"""Linear-programming solver: revised Simplex with the Big-M method.

Written from scratch with NumPy only (no optimization libraries).

Solves::

    minimize    c @ x
    subject to  A_ub @ x <= b_ub
                A_eq @ x == b_eq
                lb <= x <= ub
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BIG_M = 1_000_000.0  # penalty on artificial variables
TOL = 1e-9

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"
UNBOUNDED = "unbounded"
ITERATION_LIMIT = "iteration_limit"
NUMERICAL_ERROR = "numerical_error"


@dataclass
class LPResult:
    status: str
    x: np.ndarray | None = None
    objective: float | None = None
    iterations: int = 0

    @property
    def is_optimal(self) -> bool:
        return self.status == OPTIMAL


def _as_matrix(A, n: int) -> np.ndarray:
    if A is None:
        return np.zeros((0, n))
    A = np.asarray(A, dtype=float)
    return A.reshape(0, n) if A.size == 0 else A


def _as_vector(b) -> np.ndarray:
    return np.zeros(0) if b is None else np.asarray(b, dtype=float).reshape(-1)


def solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, lb=None, ub=None,
             max_iterations: int = 5000) -> LPResult:
    """Solve an LP with the Big-M revised Simplex method.

    Steps:
      1. Shift variables, x = x' + lb, so that x' >= 0.
      2. Turn finite upper bounds into extra <= rows.
      3. Add a slack to every <= row with a non-negative right-hand side; rows
         with a negative right-hand side become >= rows with surplus and
         artificial variables; equality rows get an artificial variable.
         Artificial variables cost BIG_M, so the method drives them out.
      4. Iterate: reduced costs -> entering column -> ratio test -> pivot.
         Dantzig's rule (most negative reduced cost) is used by default;
         after a run of degenerate pivots the solver switches to Bland's
         rule (lowest index), which provably prevents cycling.
      5. If an artificial variable is still positive, the LP is infeasible.
    """
    c = np.asarray(c, dtype=float).reshape(-1)
    n = len(c)
    A_ub, b_ub = _as_matrix(A_ub, n), _as_vector(b_ub)
    A_eq, b_eq = _as_matrix(A_eq, n), _as_vector(b_eq)
    lb = np.zeros(n) if lb is None else np.asarray(lb, dtype=float)
    ub = np.full(n, np.inf) if ub is None else np.asarray(ub, dtype=float)

    if np.any(lb > ub + TOL):
        return LPResult(INFEASIBLE)

    # 1. Shift lower bounds into the right-hand sides.
    b_ub_adj = b_ub - A_ub @ lb
    b_eq_adj = b_eq - A_eq @ lb
    ub_adj = ub - lb

    # 2. Finite upper bounds become rows  x'_k <= ub_k - lb_k.
    bounded = np.flatnonzero(np.isfinite(ub_adj))
    if bounded.size:
        bound_rows = np.zeros((bounded.size, n))
        bound_rows[np.arange(bounded.size), bounded] = 1.0
        A_ub = np.vstack([A_ub, bound_rows])
        b_ub_adj = np.concatenate([b_ub_adj, ub_adj[bounded]])

    # 3. Standard form with slack / surplus / artificial columns.
    rows, rhs, kinds = [], [], []
    for row, b in zip(A_ub, b_ub_adj):
        if b >= -1e-10:
            rows.append(row); rhs.append(max(b, 0.0)); kinds.append("le")
        else:
            rows.append(-row); rhs.append(-b); kinds.append("ge")
    for row, b in zip(A_eq, b_eq_adj):
        sign = 1.0 if b >= -1e-10 else -1.0
        rows.append(sign * row); rhs.append(abs(b)); kinds.append("eq")

    m = len(kinds)
    if m == 0:  # only bounds: each variable sits at its cheapest bound
        if np.any((c < -TOL) & ~np.isfinite(ub)):
            return LPResult(UNBOUNDED)
        x = np.where(c < 0, ub, lb)
        return LPResult(OPTIMAL, x, float(c @ x))

    n_slack = kinds.count("le")
    n_surplus = kinds.count("ge")
    n_art = kinds.count("ge") + kinds.count("eq")
    n_total = n + n_slack + n_surplus + n_art

    A = np.zeros((m, n_total))
    b = np.array(rhs, dtype=float)
    cost = np.zeros(n_total)
    cost[:n] = c
    basis: list[int] = []
    col_slack, col_surplus = n, n + n_slack
    col_art = art_start = n + n_slack + n_surplus

    for i, kind in enumerate(kinds):
        A[i, :n] = rows[i]
        if kind == "le":
            A[i, col_slack] = 1.0
            basis.append(col_slack)
            col_slack += 1
        else:
            if kind == "ge":
                A[i, col_surplus] = -1.0
                col_surplus += 1
            A[i, col_art] = 1.0
            cost[col_art] = BIG_M
            basis.append(col_art)
            col_art += 1

    # 4. Simplex iterations.
    degenerate_streak = 0
    for iteration in range(1, max_iterations + 1):
        B = A[:, basis]
        try:
            x_B = np.linalg.solve(B, b)
            duals = np.linalg.solve(B.T, cost[basis])
        except np.linalg.LinAlgError:
            return LPResult(NUMERICAL_ERROR, iterations=iteration)
        x_B[np.abs(x_B) < 1e-10] = 0.0

        reduced = cost - duals @ A
        reduced[basis] = 0.0
        candidates = np.flatnonzero(reduced < -1e-8)
        if candidates.size == 0:
            break  # optimal
        use_bland = degenerate_streak >= 50
        entering = int(candidates[0] if use_bland else candidates[np.argmin(reduced[candidates])])

        try:
            direction = np.linalg.solve(B, A[:, entering])
        except np.linalg.LinAlgError:
            return LPResult(NUMERICAL_ERROR, iterations=iteration)

        leaving, best_ratio = -1, np.inf
        for i in np.flatnonzero(direction > 1e-10):
            ratio = x_B[i] / direction[i]
            if ratio < best_ratio - 1e-10 or (
                abs(ratio - best_ratio) <= 1e-10 and basis[i] < basis[leaving]
            ):
                leaving, best_ratio = int(i), ratio
        if leaving == -1:
            return LPResult(UNBOUNDED, iterations=iteration)

        degenerate_streak = degenerate_streak + 1 if best_ratio <= 1e-10 else 0
        basis[leaving] = entering
    else:
        return LPResult(ITERATION_LIMIT, iterations=max_iterations)

    # 5. Read the solution and check the artificial variables.
    x_full = np.zeros(n_total)
    x_full[basis] = np.maximum(x_B, 0.0)
    if np.any(x_full[art_start:] > 1e-6):
        return LPResult(INFEASIBLE, iterations=iteration)

    x = x_full[:n] + lb
    return LPResult(OPTIMAL, x, float(c @ x), iteration)
