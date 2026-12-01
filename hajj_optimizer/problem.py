"""Problem definitions: the Variant B3 transportation model and its extension."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class TransportationProblem:
    """Ship meals from kitchens (supply <= capacity) to camps (demand met exactly).

    Decision variables x_ij = meals from kitchen i to camp j, flattened row by
    row: index = i * n_camps + j.
    """

    costs: np.ndarray  # SAR per meal, shape (n_kitchens, n_camps)
    supply: np.ndarray  # daily kitchen capacity
    demand: np.ndarray  # exact daily camp requirement

    def __post_init__(self):
        object.__setattr__(self, "costs", np.asarray(self.costs, dtype=float))
        object.__setattr__(self, "supply", np.asarray(self.supply, dtype=float))
        object.__setattr__(self, "demand", np.asarray(self.demand, dtype=float))
        if self.costs.shape != (len(self.supply), len(self.demand)):
            raise ValueError("costs must have shape (len(supply), len(demand))")

    @property
    def n_kitchens(self) -> int:
        return len(self.supply)

    @property
    def n_camps(self) -> int:
        return len(self.demand)

    @property
    def var_names(self) -> list[str]:
        return [f"x_{i + 1}{j + 1}" for i in range(self.n_kitchens) for j in range(self.n_camps)]

    def matrices(self):
        """Return (c, A_ub, b_ub, A_eq, b_eq)."""
        k, m = self.n_kitchens, self.n_camps
        c = self.costs.flatten()
        A_ub = np.kron(np.eye(k), np.ones(m))  # sum_j x_ij <= supply_i
        A_eq = np.tile(np.eye(m), k)  # sum_i x_ij == demand_j
        return c, A_ub, self.supply.copy(), A_eq, self.demand.copy()

    def with_cost_factor(self, kitchen: int, camp: int, factor: float) -> "TransportationProblem":
        costs = self.costs.copy()
        costs[kitchen, camp] *= factor
        return replace(self, costs=costs)

    def with_demand_factor(self, camp: int, factor: float) -> "TransportationProblem":
        demand = self.demand.copy()
        demand[camp] = round(demand[camp] * factor)
        return replace(self, demand=demand)

    def plan(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x[: self.n_kitchens * self.n_camps]).reshape(self.n_kitchens, self.n_camps)


# AI382 Variant B3: three kitchens, four camps.
VARIANT_B3 = TransportationProblem(
    costs=[[9, 14, 18, 22],
           [13, 10, 15, 19],
           [17, 16, 11, 12]],
    supply=[200, 150, 150],
    demand=[100, 80, 120, 90],
)


@dataclass(frozen=True)
class TruckloadProblem:
    """Post-course extension: meals travel in trucks with a per-trip cost.

    Adds integer variables y_ij = trucks sent on route (i, j) and the linking
    constraints x_ij <= capacity * y_ij. The objective becomes
    sum c_ij x_ij + trip_cost * sum y_ij. Unlike the plain transportation
    problem, this constraint matrix is not totally unimodular, so the LP
    relaxation is fractional and Branch and Bound has to branch.

    The truck capacity and trip cost are illustrative assumptions, not data
    from the course specification.
    """

    base: TransportationProblem
    truck_capacity: float = 60
    trip_cost: float = 150

    @property
    def var_names(self) -> list[str]:
        trucks = [f"y_{i + 1}{j + 1}" for i in range(self.base.n_kitchens)
                  for j in range(self.base.n_camps)]
        return self.base.var_names + trucks

    def matrices(self):
        c0, A_ub0, b_ub0, A_eq0, b_eq0 = self.base.matrices()
        r = len(c0)
        c = np.concatenate([c0, np.full(r, float(self.trip_cost))])
        link = np.hstack([np.eye(r), -self.truck_capacity * np.eye(r)])  # x - Q*y <= 0
        A_ub = np.vstack([np.hstack([A_ub0, np.zeros((len(b_ub0), r))]), link])
        b_ub = np.concatenate([b_ub0, np.zeros(r)])
        A_eq = np.hstack([A_eq0, np.zeros((len(b_eq0), r))])
        return c, A_ub, b_ub, A_eq, b_eq0

    def trucks(self, x: np.ndarray) -> np.ndarray:
        r = self.base.n_kitchens * self.base.n_camps
        return np.asarray(x[r:]).reshape(self.base.n_kitchens, self.base.n_camps)
