"""Branch and Bound for integer linear programs, built on the Simplex solver."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

from .simplex import INFEASIBLE, OPTIMAL, UNBOUNDED, solve_lp

INTEGER_TOL = 1e-6

# Node outcomes
BRANCHED = "branched"
INTEGER = "integer"
PRUNED_INFEASIBLE = "pruned_infeasible"
PRUNED_BOUND = "pruned_bound"


class SolverError(RuntimeError):
    """The LP solver failed at a node, so optimality cannot be guaranteed."""


@dataclass
class Node:
    id: int
    depth: int
    lb: np.ndarray = field(repr=False)
    ub: np.ndarray = field(repr=False)
    parent_id: int | None = None
    branch_desc: str = "Root (LP relaxation)"
    lp_value: float | None = None
    lp_solution: np.ndarray | None = field(default=None, repr=False)
    status: str | None = None
    children: list[int] = field(default_factory=list)
    improved_incumbent: bool = False


@dataclass
class BranchAndBoundResult:
    x: np.ndarray | None
    objective: float | None
    root_lp_value: float | None
    nodes: list[Node]
    best_node_id: int | None

    def count(self, status: str) -> int:
        return sum(node.status == status for node in self.nodes)

    @property
    def nodes_explored(self) -> int:
        return len(self.nodes)

    @property
    def integrality_gap(self) -> float | None:
        if self.objective is None or not self.root_lp_value:
            return None
        return (self.objective - self.root_lp_value) / abs(self.root_lp_value)


class BranchAndBoundSolver:
    """Minimize c @ x subject to A_ub x <= b_ub, A_eq x == b_eq, x >= 0, x integer.

    Search strategies:
      * ``"dfs"``: depth-first (stack). Reaches integer solutions quickly,
        which then prune other branches; low memory.
      * ``"best_first"``: always expands the open node with the lowest LP
        bound (priority queue), which tends to prove optimality in fewer nodes.

    Branching rule: the most fractional variable (fractional part closest to
    0.5) creates two children, ``x_k <= floor(v)`` and ``x_k >= ceil(v)``.
    """

    def __init__(self, c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                 var_names: list[str] | None = None, strategy: str = "dfs",
                 max_nodes: int = 100_000):
        if strategy not in ("dfs", "best_first"):
            raise ValueError("strategy must be 'dfs' or 'best_first'")
        self.c = np.asarray(c, dtype=float)
        self.n = len(self.c)
        self.A_ub, self.b_ub, self.A_eq, self.b_eq = A_ub, b_ub, A_eq, b_eq
        self.var_names = var_names or [f"x{i}" for i in range(self.n)]
        self.strategy = strategy
        self.max_nodes = max_nodes

    @staticmethod
    def _most_fractional(x: np.ndarray) -> int | None:
        distance = np.abs(x - np.round(x))  # 0 = integer, 0.5 = most fractional
        index = int(np.argmax(distance))
        return index if distance[index] > INTEGER_TOL else None

    def solve(self) -> BranchAndBoundResult:
        ids = itertools.count(1)
        root = Node(next(ids), 0, np.zeros(self.n), np.full(self.n, np.inf))
        open_nodes: list = []
        tie = itertools.count()

        def push(node: Node, bound: float) -> None:
            if self.strategy == "dfs":
                open_nodes.append(node)
            else:
                heapq.heappush(open_nodes, (bound, next(tie), node))

        def pop() -> Node:
            return open_nodes.pop() if self.strategy == "dfs" else heapq.heappop(open_nodes)[2]

        push(root, -np.inf)
        explored: list[Node] = []
        best_x, best_value, best_id = None, np.inf, None

        while open_nodes:
            if len(explored) >= self.max_nodes:
                raise SolverError(f"Node limit of {self.max_nodes} reached")
            node = pop()
            explored.append(node)

            lp = solve_lp(self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq,
                          lb=node.lb, ub=node.ub)
            if lp.status == INFEASIBLE:
                node.status = PRUNED_INFEASIBLE
                continue
            if lp.status == UNBOUNDED:
                raise SolverError("The LP relaxation is unbounded")
            if lp.status != OPTIMAL:
                raise SolverError(f"LP solver returned '{lp.status}' at node {node.id}")

            node.lp_value, node.lp_solution = lp.objective, lp.x
            if lp.objective >= best_value - 1e-8:
                node.status = PRUNED_BOUND
                continue

            k = self._most_fractional(lp.x)
            if k is None:
                node.status = INTEGER
                node.improved_incumbent = True
                best_x, best_value, best_id = np.round(lp.x), lp.objective, node.id
                continue

            node.status = BRANCHED
            value, name = lp.x[k], self.var_names[k]
            down_ub = node.ub.copy(); down_ub[k] = np.floor(value)
            up_lb = node.lb.copy(); up_lb[k] = np.ceil(value)
            down = Node(next(ids), node.depth + 1, node.lb.copy(), down_ub, node.id,
                        f"{name} <= {int(np.floor(value))}")
            up = Node(next(ids), node.depth + 1, up_lb, node.ub.copy(), node.id,
                      f"{name} >= {int(np.ceil(value))}")
            node.children = [down.id, up.id]
            push(up, lp.objective)    # DFS: pushed first, explored second
            push(down, lp.objective)

        root_value = explored[0].lp_value if explored else None
        if best_x is None:
            return BranchAndBoundResult(None, None, root_value, explored, None)
        return BranchAndBoundResult(best_x, float(self.c @ best_x), root_value, explored, best_id)
