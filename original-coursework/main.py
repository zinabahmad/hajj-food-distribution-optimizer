# ================================================================
# main.py
# ================================================================
# AI382 — Introduction to Artificial Intelligence
# Course Project: Hajj Food Distribution Optimization
# Variant B3 — Three Kitchens, Four Camps
#
# HOW TO RUN:
#   python main.py
#
# WHAT THIS FILE DOES:
#   1. Defines the problem data (costs, capacities, demands)
#   2. Prints the full mathematical formulation
#   3. Solves and displays the LP relaxation
#   4. Runs the full Branch-and-Bound algorithm
#   5. Displays a node exploration table
#   6. Performs sensitivity analysis (cost +20%)
#   7. Draws the B&B tree using matplotlib
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # Non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Import our custom solver (no scipy / pulp / cvxpy !)
from optimizer import solve_lp_relaxation, BranchAndBoundSolver, Node


# ================================================================
#  SECTION A — PROBLEM DATA
#  Variant B3: 3 Kitchens × 4 Camps
# ================================================================

# ----------------------------------------------------------------
# Cost matrix C[i][j] = cost in SAR to deliver 1 meal
#                       from Kitchen i+1 to Camp j+1
#
#           Camp1  Camp2  Camp3  Camp4
# Kitchen1 [  9,    14,    18,    22 ]
# Kitchen2 [ 13,    10,    15,    19 ]
# Kitchen3 [ 17,    16,    11,    12 ]
# ----------------------------------------------------------------
COST_MATRIX = np.array([
    [ 9, 14, 18, 22],   # Kitchen 1 costs to Camp 1,2,3,4
    [13, 10, 15, 19],   # Kitchen 2 costs to Camp 1,2,3,4
    [17, 16, 11, 12],   # Kitchen 3 costs to Camp 1,2,3,4
], dtype=float)

# ----------------------------------------------------------------
# Supply: maximum meals each kitchen can produce per day
# ----------------------------------------------------------------
SUPPLY = [200, 150, 150]   # K1=200, K2=150, K3=150  (total = 500 meals)

# ----------------------------------------------------------------
# Demand: exact meals each camp needs per day
# ----------------------------------------------------------------
DEMAND = [100, 80, 120, 90]   # C1=100, C2=80, C3=120, C4=90  (total = 390 meals)

# Number of kitchens and camps
NUM_KITCHENS = 3
NUM_CAMPS    = 4
NUM_VARS     = NUM_KITCHENS * NUM_CAMPS   # 12 decision variables total

# ----------------------------------------------------------------
# Decision variable names: x_ij means Kitchen i → Camp j
# We flatten row-by-row:
#   Index 0 = x_11, 1 = x_12, 2 = x_13, 3 = x_14
#   Index 4 = x_21, 5 = x_22, 6 = x_23, 7 = x_24
#   Index 8 = x_31, 9 = x_32, 10= x_33, 11= x_34
# ----------------------------------------------------------------
VAR_NAMES = [f'x_{i+1}{j+1}' for i in range(NUM_KITCHENS)
                              for j in range(NUM_CAMPS)]
# Result: ['x_11','x_12','x_13','x_14','x_21',...,'x_34']


# ================================================================
#  SECTION B — BUILD THE ILP MATRICES
#  We need to express the problem as:
#    Minimize  c @ x
#    s.t.      A_ub @ x <= b_ub   (supply constraints)
#              A_eq @ x == b_eq   (demand constraints)
#              x >= 0, x integer
# ================================================================

def build_problem_matrices():
    """
    Build the LP/ILP matrices from the problem data.

    SUPPLY CONSTRAINTS (inequality <=):
      For each kitchen i: sum over j of x_ij <= SUPPLY[i]
      "Kitchen i cannot produce more than its capacity."
      → 3 rows in A_ub (one per kitchen)

    DEMAND CONSTRAINTS (equality ==):
      For each camp j: sum over i of x_ij == DEMAND[j]
      "Camp j must receive exactly its daily demand."
      → 4 rows in A_eq (one per camp)

    Returns
    -------
    c     : cost vector (length 12)
    A_ub  : supply constraint matrix (3 × 12)
    b_ub  : supply limits (length 3)
    A_eq  : demand constraint matrix (4 × 12)
    b_eq  : demand requirements (length 4)
    """

    # ---- Objective: flatten cost matrix row by row ----
    c = COST_MATRIX.flatten()   # Shape: (12,)
    # c = [9,14,18,22, 13,10,15,19, 17,16,11,12]

    # ---- Supply constraints: A_ub (3 × 12) ----
    A_ub = np.zeros((NUM_KITCHENS, NUM_VARS))
    for i in range(NUM_KITCHENS):
        # Variables for kitchen i are at columns [i*4 ... i*4+3]
        A_ub[i, i * NUM_CAMPS : (i + 1) * NUM_CAMPS] = 1.0
    b_ub = np.array(SUPPLY, dtype=float)

    # ---- Demand constraints: A_eq (4 × 12) ----
    A_eq = np.zeros((NUM_CAMPS, NUM_VARS))
    for j in range(NUM_CAMPS):
        # Variable x_ij is at column i*4 + j
        for i in range(NUM_KITCHENS):
            A_eq[j, i * NUM_CAMPS + j] = 1.0
    b_eq = np.array(DEMAND, dtype=float)

    return c, A_ub, b_ub, A_eq, b_eq


# ================================================================
#  SECTION C — PRINT MATHEMATICAL FORMULATION
# ================================================================

def print_mathematical_formulation():
    """
    Print the full mathematical formulation of the ILP.
    This section explains the problem in standard notation.
    """
    print("\n" + "=" * 70)
    print("       AI382 — HAJJ FOOD DISTRIBUTION — VARIANT B3")
    print("       Mathematical Formulation")
    print("=" * 70)

    # ---- Problem Description ----
    print("""
PROBLEM STATEMENT:
  3 central kitchens prepare meals for 4 pilgrim camps during Hajj.
  Each kitchen has a daily production limit.
  Each camp has an exact daily meal requirement.
  We want to MINIMIZE the total delivery cost.
  Meals must be delivered in WHOLE NUMBERS (integers).

DECISION VARIABLES:
  x_ij = number of meals delivered from Kitchen i to Camp j
         where i ∈ {1,2,3} and j ∈ {1,2,3,4}
  Total: 12 variables (3 kitchens × 4 camps)

  Variable layout:
    x_11, x_12, x_13, x_14  ← Kitchen 1 to each camp
    x_21, x_22, x_23, x_24  ← Kitchen 2 to each camp
    x_31, x_32, x_33, x_34  ← Kitchen 3 to each camp
""")

    # ---- Cost Table ----
    print("COST MATRIX (SAR per meal):")
    print("  " + "-" * 50)
    print(f"  {'':12s} {'Camp 1':>8s} {'Camp 2':>8s} {'Camp 3':>8s} {'Camp 4':>8s}")
    print("  " + "-" * 50)
    kitchen_labels = ["Kitchen 1", "Kitchen 2", "Kitchen 3"]
    for i, label in enumerate(kitchen_labels):
        row = "  ".join(f"{COST_MATRIX[i,j]:6.0f} SAR" for j in range(NUM_CAMPS))
        print(f"  {label:12s}   {row}")
    print("  " + "-" * 50)

    # ---- Objective Function ----
    print("""
OBJECTIVE FUNCTION (Minimize total delivery cost):

  min Z = 9·x_11 + 14·x_12 + 18·x_13 + 22·x_14
        + 13·x_21 + 10·x_22 + 15·x_23 + 19·x_24
        + 17·x_31 + 16·x_32 + 11·x_33 + 12·x_34
""")

    # ---- Supply Constraints ----
    print("SUPPLY CONSTRAINTS (each kitchen cannot exceed its capacity):")
    for i in range(NUM_KITCHENS):
        vars_i = ' + '.join(f'x_{i+1}{j+1}' for j in range(NUM_CAMPS))
        print(f"  [{i+1}] {vars_i}  <=  {SUPPLY[i]}   (Kitchen {i+1} capacity)")

    # ---- Demand Constraints ----
    print("\nDEMAND CONSTRAINTS (each camp must receive exactly its requirement):")
    for j in range(NUM_CAMPS):
        vars_j = ' + '.join(f'x_{i+1}{j+1}' for i in range(NUM_KITCHENS))
        print(f"  [{j+1}] {vars_j}  ==  {DEMAND[j]}   (Camp {j+1} daily demand)")

    # ---- Non-negativity & Integrality ----
    print("""
NON-NEGATIVITY:
  x_ij >= 0  for all i, j  (cannot deliver negative meals)

INTEGRALITY:
  x_ij ∈ ℤ  for all i, j  (meals must be whole numbers)

TOTALS CHECK:
  Total supply capacity  = 200 + 150 + 150 = 500 meals/day
  Total demand required  = 100 +  80 + 120 +  90 = 390 meals/day
  Slack (unused capacity): 500 - 390 = 110 meals (feasible — supply > demand)
""")
    print("=" * 70)


# ================================================================
#  SECTION D — DISPLAY LP RELAXATION RESULT
# ================================================================

def display_lp_relaxation(c, A_ub, b_ub, A_eq, b_eq):
    """
    Solve and display the LP relaxation result.

    The LP RELAXATION removes the integrality constraint (x_ij ∈ ℤ)
    and allows fractional solutions (x_ij ∈ ℝ, x_ij >= 0).

    Since LP allows fractions, its optimal cost is ALWAYS ≤ the ILP cost.
    This is why LP gives us a LOWER BOUND for the B&B algorithm.

    Returns the LP solution for comparison with the ILP solution.
    """
    print("\n" + "=" * 70)
    print("  STEP 1 — LP RELAXATION (fractional solution allowed)")
    print("=" * 70)
    print("  Solving the LP relaxation (ignoring integrality constraint)...")
    print("  Using Big-M Simplex method (implemented from scratch)\n")

    # Solve LP with our custom solver
    x_lp, obj_lp, status_lp = solve_lp_relaxation(c, A_ub, b_ub, A_eq, b_eq)

    if status_lp != 'optimal':
        print(f"  ✗ LP Relaxation status: {status_lp}")
        return None, None

    print(f"  LP Relaxation Status  : OPTIMAL")
    print(f"  LP Optimal Objective  : {obj_lp:,.4f} SAR")
    print(f"\n  LP Solution (x_ij values — may be fractional):")
    print("  " + "-" * 55)

    # Display as a matrix table
    print(f"  {'':12s} {'Camp 1':>10s} {'Camp 2':>10s} {'Camp 3':>10s} {'Camp 4':>10s}  | Total")
    print("  " + "-" * 72)
    for i in range(NUM_KITCHENS):
        row_vals = [x_lp[i * NUM_CAMPS + j] for j in range(NUM_CAMPS)]
        row_str  = ''.join(f'{v:10.4f}' for v in row_vals)
        total_i  = sum(row_vals)
        print(f"  Kitchen {i+1:1d}   {row_str}  | {total_i:6.2f}  (cap: {SUPPLY[i]})")
    print("  " + "-" * 72)
    col_totals = [sum(x_lp[i * NUM_CAMPS + j] for i in range(NUM_KITCHENS))
                  for j in range(NUM_CAMPS)]
    col_str = ''.join(f'{v:10.4f}' for v in col_totals)
    print(f"  Total     {col_str}")
    demand_str = ''.join(f'{v:10.0f}' for v in DEMAND)
    print(f"  Demand    {demand_str}")
    print("  " + "-" * 72)

    # Check if any values are fractional
    fractional_vars = [(VAR_NAMES[k], x_lp[k])
                       for k in range(NUM_VARS) if abs(x_lp[k] - round(x_lp[k])) > 1e-6]

    if fractional_vars:
        print(f"\n  ⚠ FRACTIONAL VALUES DETECTED — Branch & Bound is required!")
        print(f"  Fractional variables:")
        for name, val in fractional_vars:
            print(f"    {name} = {val:.6f}  (not integer)")
    else:
        print(f"\n  ✓ LP solution is already integer — no branching needed.")

    print(f"\n  → LP objective = {obj_lp:,.4f} SAR is a LOWER BOUND for the ILP.")
    print(f"    The true integer optimum cannot be cheaper than this.")
    print("=" * 70)

    return x_lp, obj_lp


# ================================================================
#  SECTION E — NODE EXPLORATION TABLE
# ================================================================

def print_node_table(solver):
    """
    Print a formatted table of all nodes explored during B&B.
    Shows: node ID, depth, branching decision, LP value, final status.
    """
    print("\n" + "=" * 70)
    print("  NODE EXPLORATION TABLE")
    print("=" * 70)

    # Column headers
    header = f"{'Node':>5s}  {'Depth':>5s}  {'Parent':>6s}  {'Branch Decision':20s}  {'LP Value':>12s}  {'Status':20s}"
    print("  " + header)
    print("  " + "-" * 80)

    # Status → symbol mapping for quick visual reading
    status_symbol = {
        'branched'          : '🔀 Branched',
        'integer'           : '★ Integer',
        'pruned_infeasible' : '✗ Pruned (Infeas)',
        'pruned_bound'      : '✗ Pruned (Bound)',
        None                : '? Unknown',
    }

    for node in solver.all_nodes:
        lp_str     = f"{node.lp_value:>12,.2f}" if node.lp_value is not None else f"{'N/A':>12s}"
        parent_str = str(node.parent_id) if node.parent_id is not None else "None"
        status_str = status_symbol.get(node.final_status, node.final_status)
        desc       = node.branch_desc[:20]   # Truncate for table width

        row = f"{node.id:>5d}  {node.depth:>5d}  {parent_str:>6s}  {desc:20s}  {lp_str}  {status_str}"
        print("  " + row)

    print("  " + "-" * 80)
    print(f"\n  Summary:")
    print(f"    Total nodes explored : {solver.nodes_explored}")
    print(f"    Nodes branched       : {solver.nodes_branched}")
    print(f"    Pruned (infeasible)  : {solver.nodes_pruned_inf}")
    print(f"    Pruned (bound)       : {solver.nodes_pruned_bnd}")
    print(f"    Integer solutions    : {solver.nodes_integer}")
    print("=" * 70)


# ================================================================
#  SECTION F — SENSITIVITY ANALYSIS
#  What happens if we increase one cost by 20%?
# ================================================================

def sensitivity_analysis(c, A_ub, b_ub, A_eq, b_eq, original_solution, original_cost):
    """
    Sensitivity analysis: change the cost of one route by +20%
    and see how the optimal solution changes.

    We choose to increase cost c_11 (Kitchen 1 → Camp 1) by 20%
    because it's one of the most-used routes in the optimal solution.
    """
    print("\n" + "=" * 70)
    print("  SENSITIVITY ANALYSIS — Cost Change of +20%")
    print("=" * 70)

    # Choose the route to perturb: Kitchen 1 → Camp 1 (index 0)
    perturb_idx  = 0          # x_11 is at index 0
    original_val = c[perturb_idx]
    new_val      = original_val * 1.20    # +20%

    print(f"\n  Original cost for x_11 (K1→C1): {original_val:.0f} SAR/meal")
    print(f"  New cost after +20% increase   : {new_val:.1f} SAR/meal")
    print(f"\n  Re-solving ILP with modified cost matrix...")

    # Create modified cost vector
    c_new    = c.copy()
    c_new[0] = new_val

    # Re-run Branch and Bound with the new costs (silent mode)
    solver_new = BranchAndBoundSolver(
        c_new, A_ub, b_ub, A_eq, b_eq,
        var_names = VAR_NAMES
    )
    new_solution, new_cost = solver_new.solve(verbose=False)

    print(f"\n  COMPARISON:")
    print(f"  {'':30s}  {'ORIGINAL':>12s}  {'AFTER +20%':>12s}  {'CHANGE':>10s}")
    print("  " + "-" * 72)
    print(f"  {'x_11 unit cost':30s}  {original_val:12.1f}  {new_val:12.1f}  {'+20.0%':>10s}")
    print(f"  {'Total optimal cost (SAR)':30s}  {original_cost:12.0f}  {new_cost:12.0f}  {(new_cost-original_cost)/original_cost*100:+9.2f}%")
    print()

    print(f"  Solution comparison (non-zero variables):")
    print(f"  {'Variable':8s} {'Route':15s}  {'Original':>10s}  {'New':>10s}  {'Change':>8s}")
    print("  " + "-" * 58)

    all_vars = sorted(set(range(NUM_VARS)))
    for k in all_vars:
        orig_v = int(round(original_solution[k])) if original_solution is not None else 0
        new_v  = int(round(new_solution[k]))       if new_solution      is not None else 0
        if orig_v > 0 or new_v > 0:
            ki    = k // NUM_CAMPS + 1
            cj    = k %  NUM_CAMPS + 1
            route = f"K{ki}→C{cj}"
            delta = new_v - orig_v
            delta_str = f"{delta:+d}" if delta != 0 else "—"
            print(f"  {VAR_NAMES[k]:8s} {route:15s}  {orig_v:10d}  {new_v:10d}  {delta_str:>8s}")

    print()
    if abs(new_cost - original_cost) < 1e-3:
        print("  INSIGHT: The optimal cost did NOT change despite the 20% cost increase.")
        print("  This means x_11 is NOT used in the optimal solution — the solution")
        print("  is INSENSITIVE to this particular cost parameter.")
    else:
        gap = new_cost - original_cost
        print(f"  INSIGHT: Increasing K1→C1 cost by 20% raised total cost by {gap:,.0f} SAR.")
        print(f"  The solver adapted by rerouting some meals to cheaper alternatives.")

    print("\n  INTEGRALITY GAP ANALYSIS:")
    # Solve LP relaxation of original problem
    _, lp_obj, _ = solve_lp_relaxation(c, A_ub, b_ub, A_eq, b_eq)
    gap_abs  = original_cost - lp_obj
    gap_pct  = gap_abs / lp_obj * 100
    print(f"  LP relaxation value  (lower bound)  : {lp_obj:>10,.4f} SAR")
    print(f"  ILP optimal value    (integer soln) : {original_cost:>10,.4f} SAR")
    print(f"  Integrality gap      (absolute)     : {gap_abs:>10,.4f} SAR")
    print(f"  Integrality gap      (relative)     : {gap_pct:>9.4f}%")
    print(f"\n  INTERPRETATION:")
    if gap_pct < 0.01:
        print("  The integrality gap is essentially ZERO.")
        print("  The LP relaxation gave a solution that was already integer (or nearly so).")
        print("  B&B found the optimum with minimal overhead.")
    elif gap_pct < 1.0:
        print("  The integrality gap is very small (< 1%).")
        print("  The LP relaxation was almost integer — B&B converged quickly.")
    else:
        print(f"  The integrality gap is {gap_pct:.2f}%.")
        print("  B&B had to branch significantly to find the true integer optimum.")
    print("=" * 70)


# ================================================================
#  SECTION G — DRAW BRANCH-AND-BOUND TREE (matplotlib)
# ================================================================

def draw_bb_tree(solver, lp_obj, ilp_obj, filename="bb_tree.png"):
    """
    Draw the Branch-and-Bound tree using matplotlib.

    Each node is a box showing:
      - Node ID and depth
      - Branching decision (e.g., x_11 ≤ 79)
      - LP value at that node
      - Final status (branched / integer / pruned)

    Color coding:
      Blue    = root node
      Green   = integer solution found
      Red     = pruned (infeasible or bound)
      Orange  = branched (still exploring)
    """

    nodes = solver.all_nodes
    if not nodes:
        print("  No nodes to draw.")
        return

    # ---- Layout: assign (x, y) coordinates to each node ----
    # Strategy: BFS level-by-level, space nodes evenly at each depth.

    # Build parent → children mapping
    children_map = {}    # node_id → [left_child_id, right_child_id]
    node_by_id   = {}    # node_id → Node object
    for n in nodes:
        node_by_id[n.id] = n
        if n.final_status == 'branched':
            children_map[n.id] = []
            if n.left_child_id  and n.left_child_id  in node_by_id:
                children_map[n.id].append(n.left_child_id)
            if n.right_child_id and n.right_child_id in node_by_id:
                children_map[n.id].append(n.right_child_id)

    # Rebuild node_by_id after full population
    for n in nodes:
        node_by_id[n.id] = n

    # Group nodes by depth
    depth_groups = {}
    for n in nodes:
        depth_groups.setdefault(n.depth, []).append(n)
    max_depth = max(depth_groups.keys())

    # Assign x positions within each depth level
    pos = {}   # node_id → (x, y)
    for depth, group in depth_groups.items():
        count = len(group)
        for idx, n in enumerate(group):
            x_pos = (idx + 0.5) / count     # Normalized 0..1
            y_pos = 1.0 - depth / (max_depth + 1)
            pos[n.id] = (x_pos, y_pos)

    # ---- Color map ----
    STATUS_COLOR = {
        'branched'          : '#FFA500',   # Orange  — still branching
        'integer'           : '#2ECC71',   # Green   — integer solution
        'pruned_infeasible' : '#E74C3C',   # Red     — pruned infeasible
        'pruned_bound'      : '#E74C3C',   # Red     — pruned by bound
        None                : '#AAAAAA',   # Grey    — unknown
    }
    ROOT_COLOR = '#3498DB'    # Blue for root node

    # ---- Figure setup ----
    fig, ax = plt.subplots(figsize=(max(14, len(nodes) * 1.5), 10))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 1.1)
    ax.axis('off')
    ax.set_facecolor('#F8F9FA')
    fig.patch.set_facecolor('#F8F9FA')

    ax.set_title(
        "Branch and Bound Tree — Hajj Food Distribution (Variant B3)\n"
        f"LP Lower Bound: {lp_obj:,.2f} SAR   |   ILP Optimal: {ilp_obj:,.2f} SAR   |   "
        f"Integrality Gap: {(ilp_obj - lp_obj)/lp_obj*100:.4f}%",
        fontsize=13, fontweight='bold', pad=15, color='#2C3E50'
    )

    box_w = 0.13   # Node box width (normalized)
    box_h = 0.08   # Node box height (normalized)

    # ---- Draw edges first (so boxes appear on top) ----
    for n in nodes:
        if n.id not in pos:
            continue
        x0, y0 = pos[n.id]
        for child_id in children_map.get(n.id, []):
            if child_id in pos:
                x1, y1 = pos[child_id]
                ax.annotate(
                    "",
                    xy     = (x1, y1 + box_h / 2),   # Arrow tip (top of child)
                    xytext = (x0, y0 - box_h / 2),   # Arrow base (bottom of parent)
                    arrowprops = dict(
                        arrowstyle = "->",
                        color      = '#7F8C8D',
                        lw         = 1.5,
                        connectionstyle = "arc3,rad=0.0"
                    )
                )

    # ---- Draw node boxes ----
    for n in nodes:
        if n.id not in pos:
            continue
        cx, cy = pos[n.id]

        # Pick box color
        if n.parent_id is None:           # Root node
            color = ROOT_COLOR
        else:
            color = STATUS_COLOR.get(n.final_status, '#AAAAAA')

        # Draw rounded box
        box = FancyBboxPatch(
            (cx - box_w / 2, cy - box_h / 2),
            box_w, box_h,
            boxstyle   = "round,pad=0.01",
            linewidth  = 1.5,
            edgecolor  = '#2C3E50',
            facecolor  = color,
            alpha      = 0.92,
            zorder     = 2
        )
        ax.add_patch(box)

        # ---- Node text content ----
        # Line 1: Node ID
        ax.text(cx, cy + box_h * 0.30, f"Node {n.id}",
                ha='center', va='center', fontsize=7.5,
                fontweight='bold', color='white', zorder=3)

        # Line 2: LP value
        lp_str = f"{n.lp_value:,.1f} SAR" if n.lp_value is not None else "Infeasible"
        ax.text(cx, cy + box_h * 0.00, lp_str,
                ha='center', va='center', fontsize=6.8,
                color='white', zorder=3)

        # Line 3: Branching decision (short)
        desc = n.branch_desc
        if len(desc) > 18:
            desc = desc[:17] + "…"
        ax.text(cx, cy - box_h * 0.28, desc,
                ha='center', va='center', fontsize=5.8,
                color='white', style='italic', zorder=3)

        # Status badge below box
        status_labels = {
            'branched'          : '→ BRANCHED',
            'integer'           : '★ INTEGER',
            'pruned_infeasible' : '✗ INFEASIBLE',
            'pruned_bound'      : '✗ PRUNED',
        }
        badge = status_labels.get(n.final_status, '')
        badge_color = '#ECF0F1' if n.final_status == 'integer' else '#BDC3C7'
        if badge:
            ax.text(cx, cy - box_h * 0.65, badge,
                    ha='center', va='center', fontsize=5.5,
                    color='#2C3E50', fontweight='bold', zorder=3,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=badge_color,
                              edgecolor='none', alpha=0.85))

    # ---- Legend ----
    legend_items = [
        mpatches.Patch(color=ROOT_COLOR,  label='Root Node (LP Relaxation)'),
        mpatches.Patch(color='#FFA500',   label='Branched (fractional → split)'),
        mpatches.Patch(color='#2ECC71',   label='Integer Solution Found  ★'),
        mpatches.Patch(color='#E74C3C',   label='Pruned (infeasible or bounded)'),
    ]
    ax.legend(
        handles   = legend_items,
        loc       = 'lower center',
        ncol      = 4,
        fontsize  = 9,
        framealpha= 0.9,
        edgecolor = '#BDC3C7',
        bbox_to_anchor = (0.5, -0.10)
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✓ B&B tree saved to: {filename}")


# ================================================================
#  SECTION H — SOLUTION DISPLAY
# ================================================================

def print_final_solution(solution, cost, lp_cost):
    """
    Print the optimal integer solution in a clear, formatted table.
    """
    print("\n" + "=" * 70)
    print("  OPTIMAL INTEGER SOLUTION — BRANCH AND BOUND RESULT")
    print("=" * 70)

    if solution is None:
        print("  ✗ No feasible integer solution found!")
        return

    # Build delivery matrix
    sol_matrix = solution.reshape(NUM_KITCHENS, NUM_CAMPS)

    print(f"\n  DELIVERY PLAN (meals per day):")
    print("  " + "-" * 65)
    print(f"  {'':12s} {'Camp 1':>10s} {'Camp 2':>10s} {'Camp 3':>10s} {'Camp 4':>10s}  | Total")
    print("  " + "-" * 65)

    total_cost = 0
    for i in range(NUM_KITCHENS):
        row_vals  = sol_matrix[i]
        row_total = int(sum(row_vals))
        row_str   = ''.join(f'{int(v):10d}' for v in row_vals)
        row_cost  = sum(int(round(sol_matrix[i,j])) * COST_MATRIX[i,j]
                        for j in range(NUM_CAMPS))
        total_cost += row_cost
        print(f"  Kitchen {i+1:1d}   {row_str}  | {row_total:6d}  (cost: {row_cost:,.0f} SAR)")

    print("  " + "-" * 65)
    col_totals = [int(sum(sol_matrix[:, j])) for j in range(NUM_CAMPS)]
    col_str    = ''.join(f'{v:10d}' for v in col_totals)
    print(f"  Total     {col_str}")
    demand_str = ''.join(f'{v:10d}' for v in DEMAND)
    print(f"  Demand    {demand_str}")

    print(f"\n  COST BREAKDOWN (route by route):")
    print(f"  {'Route':10s} {'Meals':>8s}  {'Unit Cost':>10s}  {'Line Cost':>12s}")
    print("  " + "-" * 48)
    for i in range(NUM_KITCHENS):
        for j in range(NUM_CAMPS):
            qty = int(round(sol_matrix[i, j]))
            if qty > 0:
                unit  = COST_MATRIX[i, j]
                line  = qty * unit
                route = f"K{i+1} → C{j+1}"
                print(f"  {route:10s} {qty:8d}  {unit:10.0f} SAR  {line:12,.0f} SAR")

    print("  " + "-" * 48)
    print(f"  {'TOTAL':>32s}  {cost:12,.2f} SAR")
    print(f"\n  LP Relaxation (lower bound)  : {lp_cost:>10,.4f} SAR")
    print(f"  ILP Optimal  (integer soln) : {cost:>10,.4f} SAR")
    print(f"  Integrality gap             : {cost - lp_cost:>10,.4f} SAR  "
          f"({(cost - lp_cost) / lp_cost * 100:.4f}%)")
    print("=" * 70)


# ================================================================
#  MAIN ENTRY POINT
# ================================================================

def main():
    """
    Main function — runs the complete project pipeline:
    1. Print mathematical formulation
    2. Solve LP relaxation
    3. Run Branch and Bound
    4. Print node exploration table
    5. Run sensitivity analysis
    6. Draw B&B tree
    """

    print("\n" + "╔" + "═"*68 + "╗")
    print("║" + "  AI382 — HAJJ FOOD DISTRIBUTION OPTIMIZER — VARIANT B3     ".center(68) + "║")
    print("║" + "  Three Kitchens, Four Camps | Branch and Bound (from scratch)".center(68) + "║")
    print("╚" + "═"*68 + "╝")

    # ── Step 1: Build matrices ──────────────────────────────────────
    c, A_ub, b_ub, A_eq, b_eq = build_problem_matrices()

    # ── Step 2: Print formulation ───────────────────────────────────
    print_mathematical_formulation()

    # ── Step 3: LP Relaxation ───────────────────────────────────────
    x_lp, lp_cost = display_lp_relaxation(c, A_ub, b_ub, A_eq, b_eq)

    # ── Step 4: Branch and Bound ────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 2 — BRANCH AND BOUND (integer solution)")
    print("=" * 70)
    print("  Running B&B with DFS strategy and most-fractional branching rule...\n")

    solver = BranchAndBoundSolver(
        c, A_ub, b_ub, A_eq, b_eq,
        var_names = VAR_NAMES
    )
    best_solution, best_cost = solver.solve(verbose=True)

    # ── Step 5: Node table ──────────────────────────────────────────
    print_node_table(solver)

    # ── Step 6: Final solution display ─────────────────────────────
    print_final_solution(best_solution, best_cost, lp_cost)

    # ── Step 7: Sensitivity analysis ───────────────────────────────
    sensitivity_analysis(c, A_ub, b_ub, A_eq, b_eq, best_solution, best_cost)

    # ── Step 8: Draw B&B tree ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 3 — DRAWING BRANCH AND BOUND TREE")
    print("=" * 70)
    draw_bb_tree(solver, lp_cost, best_cost, filename="/mnt/user-data/outputs/bb_tree.png")

    # ── Done ─────────────────────────────────────────────────────────
    print("\n" + "╔" + "═"*68 + "╗")
    print("║" + "  PROJECT COMPLETE — All results printed above.              ".center(68) + "║")
    print("║" + f"  Optimal Cost: {best_cost:,.2f} SAR".center(68) + "║")
    print("╚" + "═"*68 + "╝\n")


# ── Run the program ───────────────────────────────────────────────
if __name__ == "__main__":
    main()
