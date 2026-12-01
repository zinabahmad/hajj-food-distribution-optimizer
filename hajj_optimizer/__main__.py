"""Command-line runner: ``python -m hajj_optimizer [--out DIR] [--quiet-nodes]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .branch_and_bound import BranchAndBoundSolver
from .plotting import draw_tree
from .problem import VARIANT_B3, TransportationProblem, TruckloadProblem
from .simplex import solve_lp

LINE = "=" * 72


def solve_ilp(problem, strategy: str = "dfs"):
    c, A_ub, b_ub, A_eq, b_eq = problem.matrices()
    return BranchAndBoundSolver(c, A_ub, b_ub, A_eq, b_eq, var_names=problem.var_names,
                                strategy=strategy).solve()


def print_formulation(p: TransportationProblem) -> None:
    print(LINE + "\n  MODEL: Variant B3 (3 kitchens -> 4 camps)\n" + LINE)
    print("  minimize   Z = sum_ij c_ij * x_ij")
    print("  subject to sum_j x_ij <= supply_i   (kitchen capacity)")
    print("             sum_i x_ij  = demand_j   (camp demand)")
    print("             x_ij >= 0, integer\n")
    header = "".join(f"{f'Camp {j + 1}':>9}" for j in range(p.n_camps))
    print(f"  {'cost (SAR/meal)':<16}{header}  | capacity")
    for i in range(p.n_kitchens):
        row = "".join(f"{p.costs[i, j]:>9.0f}" for j in range(p.n_camps))
        print(f"  {f'Kitchen {i + 1}':<16}{row}  | {p.supply[i]:>5.0f}")
    print(f"  {'demand':<16}" + "".join(f"{d:>9.0f}" for d in p.demand))


def print_plan(p: TransportationProblem, x: np.ndarray, title: str) -> None:
    plan = p.plan(x)
    print(f"\n  {title}")
    print(f"  {'':<12}" + "".join(f"{f'Camp {j + 1}':>9}" for j in range(p.n_camps)) + "   total")
    for i in range(p.n_kitchens):
        print(f"  {f'Kitchen {i + 1}':<12}" + "".join(f"{v:>9.0f}" for v in plan[i])
              + f"   {plan[i].sum():>5.0f}/{p.supply[i]:.0f}")
    routes = [(i, j) for i in range(p.n_kitchens) for j in range(p.n_camps) if plan[i, j] > 0]
    for i, j in routes:
        print(f"    K{i + 1} -> C{j + 1}: {plan[i, j]:>4.0f} meals x {p.costs[i, j]:>5.1f} "
              f"= {plan[i, j] * p.costs[i, j]:>8,.0f} SAR")


def print_nodes(result, limit: int) -> None:
    print(f"\n  {'node':>5} {'depth':>5} {'parent':>6}  {'branch':<14} {'LP value':>10}  status")
    for node in result.nodes[:limit]:
        lp = f"{node.lp_value:,.2f}" if node.lp_value is not None else "-"
        parent = node.parent_id if node.parent_id is not None else "-"
        print(f"  {node.id:>5} {node.depth:>5} {parent:>6}  {node.branch_desc[:14]:<14} "
              f"{lp:>10}  {node.status}")
    if len(result.nodes) > limit:
        print(f"  ... {len(result.nodes) - limit} more nodes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hajj food distribution optimizer")
    parser.add_argument("--out", default="outputs", help="folder for generated figures")
    parser.add_argument("--node-rows", type=int, default=15,
                        help="rows of the node table to print (default 15)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    p = VARIANT_B3

    print_formulation(p)

    # 1. LP relaxation
    c, A_ub, b_ub, A_eq, b_eq = p.matrices()
    lp = solve_lp(c, A_ub, b_ub, A_eq, b_eq)
    print(f"\n{LINE}\n  LP RELAXATION (from-scratch Big-M Simplex)\n{LINE}")
    print(f"  status: {lp.status}, objective: {lp.objective:,.2f} SAR, "
          f"iterations: {lp.iterations}")
    fractional = np.abs(lp.x - np.round(lp.x)) > 1e-6
    print("  fractional variables: " + (", ".join(np.array(p.var_names)[fractional])
                                        if fractional.any() else "none (already integer)"))

    # 2. Branch and Bound
    result = solve_ilp(p)
    print(f"\n{LINE}\n  BRANCH AND BOUND (depth-first, most-fractional branching)\n{LINE}")
    print(f"  optimal cost: {result.objective:,.2f} SAR   nodes explored: "
          f"{result.nodes_explored}   integrality gap: {result.integrality_gap:.2%}")
    print_nodes(result, args.node_rows)
    print_plan(p, result.x, "Optimal delivery plan (meals/day)")

    # 3. Sensitivity analysis
    print(f"\n{LINE}\n  SENSITIVITY ANALYSIS\n{LINE}")
    scenarios = [
        ("Cost K1->C1 +20% (9 -> 10.8 SAR)", p.with_cost_factor(0, 0, 1.2)),
        ("Demand Camp 3 +20% (120 -> 144 meals)", p.with_demand_factor(2, 1.2)),
    ]
    for name, scenario in scenarios:
        res = solve_ilp(scenario)
        change = (res.objective - result.objective) / result.objective
        print(f"\n  {name}: {res.objective:,.2f} SAR ({change:+.2%})")
        print_plan(scenario, res.x, "Re-optimized plan")

    # 4. Post-course extension: truckload model
    truck = TruckloadProblem(p)
    print(f"\n{LINE}\n  EXTENSION: truckload model (capacity {truck.truck_capacity:.0f} meals, "
          f"{truck.trip_cost:.0f} SAR per trip)\n{LINE}")
    dfs = solve_ilp(truck, "dfs")
    best = solve_ilp(truck, "best_first")
    print(f"  root LP bound: {dfs.root_lp_value:,.2f} SAR   optimum: {dfs.objective:,.2f} SAR   "
          f"gap: {dfs.integrality_gap:.2%}")
    print(f"  nodes explored: depth-first {dfs.nodes_explored}, "
          f"best-first {best.nodes_explored} (same optimum: "
          f"{abs(dfs.objective - best.objective) < 1e-6})")
    print_plan(p, dfs.x, "Meals per route")
    print("  trucks per route:\n" + "\n".join(
        "    " + " ".join(f"{v:>3.0f}" for v in row) for row in truck.trucks(dfs.x)))

    figure = draw_tree(dfs, out / "bb_tree_truckload.png",
                       "Branch and Bound tree: truckload extension (depth-first)")
    print(f"\n  tree saved to {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
