# ================================================================
# optimizer.py
# ================================================================
# Branch-and-Bound Solver for Integer Linear Programming
# Course: AI382 — Introduction to Artificial Intelligence
# Variant: B3 — Three Kitchens, Four Camps (Hajj Food Distribution)
#
# WHAT THIS FILE DOES:
#   1. Implements the Big-M Simplex method from scratch (no scipy!)
#      to solve LP relaxations.
#   2. Implements the full Branch-and-Bound algorithm to find
#      the optimal INTEGER solution.
#
# ALLOWED LIBRARIES: numpy, pandas  (NO optimization solvers!)
# ================================================================

import numpy as np
import pandas as pd

# ----------------------------------------------------------------
# CONSTANT: Big-M penalty value for artificial variables.
# When we force a variable to start in the basis with a huge cost,
# the Simplex tries hard to remove it. If it can't, the LP is
# infeasible. Must be much larger than any real objective value.
# ----------------------------------------------------------------
BIG_M = 1_000_000.0   # 1 million SAR per artificial variable


# ================================================================
#  SECTION 1 — LP SOLVER (Big-M Simplex Method)
# ================================================================

def solve_lp_relaxation(c, A_ub, b_ub, A_eq, b_eq, lb=None, ub=None):
    """
    Solve a LINEAR PROGRAM (LP) using the Big-M Simplex method.

    Minimize:    c @ x
    Subject to:  A_ub @ x  <=  b_ub     (inequality constraints)
                 A_eq @ x  ==  b_eq     (equality constraints)
                 lb  <=  x  <=  ub      (variable bounds)

    ----------- HOW IT WORKS (Big-M Method) -----------
    Step 1 — Variable shift: substitute x = x' + lb so x' >= 0.
             This handles lower bounds cleanly.
    Step 2 — Add slack variables for <= rows (s_i >= 0).
    Step 3 — Add artificial variables (a_i >= 0) with huge cost M
             for >= rows and = rows, to create the first feasible basis.
    Step 4 — Run Simplex: at each iteration:
               a. Compute reduced costs (rc_j = c_j - c_B @ B^{-1} @ A_j)
               b. Entering variable: most negative rc (improves objective)
               c. Leaving variable:  minimum ratio test (maintains feasibility)
               d. Pivot (swap entering/leaving in basis)
             Stop when all rc >= 0 (optimal) or no leaving variable (unbounded).
    Step 5 — After Simplex: if any artificial > 0, problem is infeasible.
    -------------------------------------------------------

    Parameters
    ----------
    c    : 1D array, shape (n,)   — objective coefficients
    A_ub : 2D array, shape (m1,n) — inequality constraint matrix  (can be 0 rows)
    b_ub : 1D array, shape (m1,)  — inequality right-hand sides
    A_eq : 2D array, shape (m2,n) — equality constraint matrix    (can be 0 rows)
    b_eq : 1D array, shape (m2,)  — equality right-hand sides
    lb   : 1D array, shape (n,)   — lower bounds (default: all zeros)
    ub   : 1D array, shape (n,)   — upper bounds (default: all +inf)

    Returns
    -------
    x_opt  : optimal solution (original x, after shifting back), or None
    obj    : optimal objective value, or None
    status : 'optimal' | 'infeasible' | 'unbounded' | 'numerical_error'
    """

    # ---- Convert everything to numpy float arrays ----
    c    = np.array(c,    dtype=float)
    A_ub = np.array(A_ub, dtype=float)
    b_ub = np.array(b_ub, dtype=float)
    A_eq = np.array(A_eq, dtype=float)
    b_eq = np.array(b_eq, dtype=float)

    n    = len(c)           # Number of ORIGINAL decision variables
    m_ub = A_ub.shape[0]    # Number of inequality constraints
    m_eq = A_eq.shape[0]    # Number of equality constraints

    # ---- Handle variable bounds (defaults) ----
    # lb = lower bound on each x_i (default = 0, non-negativity)
    # ub = upper bound on each x_i (default = infinity)
    if lb is None:
        lb = np.zeros(n)
    else:
        lb = np.array(lb, dtype=float)

    if ub is None:
        ub = np.full(n, np.inf)
    else:
        ub = np.array(ub, dtype=float)

    # Check feasibility of bounds themselves
    if np.any(lb > ub + 1e-9):
        return None, None, 'infeasible'   # lb > ub is impossible

    # ================================================================
    #  STEP 1: Variable substitution to handle lower bounds
    #  Let x' = x - lb   (so x' >= 0 always)
    #  Then:  x = x' + lb
    #  Obj:   c @ x = c @ (x' + lb) = c @ x' + constant
    #  Constr: A @ (x' + lb) <= b  →  A @ x' <= b - A @ lb
    # ================================================================
    lb_shift   = lb.copy()                  # Store the shift amount
    b_ub_adj   = b_ub - A_ub @ lb_shift    # Adjusted inequality RHS
    b_eq_adj   = b_eq - A_eq @ lb_shift    # Adjusted equality RHS
    obj_offset = float(c @ lb_shift)        # Constant term in objective

    ub_adj = ub - lb_shift    # Adjusted upper bounds for x' (x' <= ub - lb)

    # ================================================================
    #  STEP 2: Add upper-bound constraints as new <= rows
    #  For each variable with a finite upper bound: x'_k <= ub_adj_k
    # ================================================================
    ub_constraint_rows = []
    ub_constraint_rhs  = []

    for k in range(n):
        if np.isfinite(ub_adj[k]):                  # If there IS an upper bound
            row = np.zeros(n)
            row[k] = 1.0                            # x'_k <= ub_adj_k
            ub_constraint_rows.append(row)
            ub_constraint_rhs.append(ub_adj[k])

    # Combine original inequalities with upper-bound constraints
    if ub_constraint_rows:
        A_ub_full = np.vstack([A_ub, np.array(ub_constraint_rows)])
        b_ub_full = np.concatenate([b_ub_adj, np.array(ub_constraint_rhs)])
    else:
        A_ub_full = A_ub.copy()
        b_ub_full = b_ub_adj.copy()

    # ================================================================
    #  STEP 3: Classify constraints and build standard form
    #
    #  Each constraint row will become one equality row in standard form.
    #  We need to decide which auxiliary variables to add:
    #
    #  Type A — inequality (<=) with b >= 0:
    #            Add a SLACK variable: A_row @ x' + s = b
    #            → Slack s enters basis at value b >= 0 (valid BFS)
    #
    #  Type B — inequality (<=) with b < 0  (flipped to >= after * -1):
    #            Multiply by -1 → -A_row @ x' >= -b (> 0)
    #            Add SURPLUS  (negative slack):  -A_row @ x' - surplus + artificial = -b
    #            → Artificial a enters basis at value -b > 0
    #
    #  Type C — equality (=) with any b:
    #            If b < 0, multiply by -1.
    #            Add ARTIFICIAL: A_row @ x' + a = b
    #            → Artificial a enters basis at value b > 0
    # ================================================================
    constraint_types = []     # Track each row's type
    A_std_rows       = []     # Processed constraint rows
    b_std_rows       = []     # Processed RHS values (all >= 0 after processing)

    # Classify inequality rows
    for i in range(A_ub_full.shape[0]):
        row = A_ub_full[i].copy()
        rhs = b_ub_full[i]
        if rhs >= -1e-10:                   # b >= 0: standard slack case
            constraint_types.append('le')
            A_std_rows.append(row)
            b_std_rows.append(max(0.0, rhs))
        else:                               # b < 0: flip to >= and add artificial
            constraint_types.append('ge')
            A_std_rows.append(-row)         # Negate row to get RHS positive
            b_std_rows.append(-rhs)         # -b is now positive

    # Classify equality rows
    for i in range(m_eq):
        row = A_eq[i].copy()
        rhs = b_eq_adj[i]
        if rhs >= -1e-10:
            constraint_types.append('eq')
            A_std_rows.append(row)
            b_std_rows.append(max(0.0, rhs))
        else:                               # Negative RHS: multiply by -1
            constraint_types.append('eq')
            A_std_rows.append(-row)
            b_std_rows.append(-rhs)

    m_total = len(constraint_types)        # Total number of constraints

    # Count how many of each type we have
    n_slack      = constraint_types.count('le')   # One slack per '<=' row
    n_surplus    = constraint_types.count('ge')   # One surplus per '>=' row
    n_art_ge     = constraint_types.count('ge')   # One artificial per '>=' row
    n_art_eq     = constraint_types.count('eq')   # One artificial per '=' row
    n_artificial = n_art_ge + n_art_eq            # Total artificials

    # Total variables in extended problem
    n_total = n + n_slack + n_surplus + n_artificial

    # ================================================================
    #  STEP 4: Build extended matrices A_ext, b_ext, c_ext
    # ================================================================
    A_ext = np.zeros((m_total, n_total))    # Extended constraint matrix
    b_ext = np.array(b_std_rows, dtype=float)  # RHS vector (all >= 0)
    c_ext = np.zeros(n_total)               # Extended cost vector
    c_ext[:n] = c                           # Original costs for real variables
    # Artificial variables get huge cost BIG_M (assigned below in loop)

    basis = []        # List of column indices for initial basis variables

    # Column indices for auxiliary variables
    col_slack     = n                        # Slack variables start here
    col_surplus   = n + n_slack              # Surplus variables start here
    col_art       = n + n_slack + n_surplus  # Artificial variables start here

    # Fill A_ext row by row, adding the right auxiliary variable for each row
    for i, ctype in enumerate(constraint_types):
        A_ext[i, :n] = A_std_rows[i]        # Original variable columns

        if ctype == 'le':
            # Slack variable: coefficient +1, enters basis
            A_ext[i, col_slack] = 1.0
            basis.append(col_slack)          # Slack is initial basic variable
            col_slack += 1

        elif ctype == 'ge':
            # Surplus variable: coefficient -1 (it LEAVES when we increase x)
            # Artificial variable: coefficient +1, enters basis
            A_ext[i, col_surplus]  = -1.0   # Surplus (not in initial basis)
            A_ext[i, col_art]      =  1.0   # Artificial (in initial basis)
            c_ext[col_art]         = BIG_M  # Big-M penalty
            basis.append(col_art)            # Artificial is initial basic variable
            col_surplus += 1
            col_art     += 1

        elif ctype == 'eq':
            # Artificial variable: coefficient +1, enters basis
            A_ext[i, col_art]  = 1.0
            c_ext[col_art]     = BIG_M      # Big-M penalty
            basis.append(col_art)
            col_art += 1

    # ================================================================
    #  STEP 5: Run Simplex Iterations
    # ================================================================
    MAX_ITERATIONS = 5000   # Safety limit to prevent infinite loops

    for _iteration in range(MAX_ITERATIONS):

        # ---- 5a: Get the basis matrix B ----
        # B is the m x m submatrix of A_ext corresponding to basis columns
        B = A_ext[:, basis]                 # Shape: (m_total, m_total)

        # ---- 5b: Solve for basic variable values: B @ x_B = b_ext ----
        try:
            x_B = np.linalg.solve(B, b_ext)   # More stable than B_inv @ b
        except np.linalg.LinAlgError:
            return None, None, 'numerical_error'

        # Clip tiny negative values to zero (floating point noise)
        x_B = np.where(np.abs(x_B) < 1e-10, 0.0, x_B)

        # ---- 5c: Compute dual variables (shadow prices) ----
        # Dual: pi = c_B @ B^{-1}
        # Equivalent to: B^T @ pi = c_B
        c_B = c_ext[basis]                  # Cost of current basic variables
        try:
            pi = np.linalg.solve(B.T, c_B)  # Dual variables
        except np.linalg.LinAlgError:
            return None, None, 'numerical_error'

        # ---- 5d: Compute REDUCED COSTS for all variables ----
        # rc_j = c_j - pi @ A_j
        # A negative rc means we can IMPROVE the objective by increasing x_j
        rc = c_ext - pi @ A_ext             # Reduced costs for ALL columns

        # ---- 5e: Find ENTERING variable ----
        # Most negative reduced cost (steepest descent)
        basis_set = set(basis)              # Fast membership lookup
        non_basis = [j for j in range(n_total) if j not in basis_set]

        entering  = -1
        min_rc    = -1e-8                   # Only enter if rc is significantly negative

        for j in non_basis:
            if rc[j] < min_rc:
                min_rc   = rc[j]
                entering = j

        if entering == -1:
            break                           # ✓ ALL reduced costs >= 0 → OPTIMAL!

        # ---- 5f: Find LEAVING variable (Minimum Ratio Test) ----
        # Compute direction: d = B^{-1} @ A[:, entering]
        # (how x_B changes as we increase x_entering)
        try:
            d = np.linalg.solve(B, A_ext[:, entering])
        except np.linalg.LinAlgError:
            return None, None, 'numerical_error'

        # Ratio test: find smallest ratio x_B[i] / d[i] for d[i] > 0
        # This keeps all basic variables non-negative after the pivot
        min_ratio  = np.inf
        leaving_i  = -1

        for i in range(m_total):
            if d[i] > 1e-10:               # Only consider positive pivot elements
                ratio = x_B[i] / d[i]
                if ratio < min_ratio - 1e-10:
                    min_ratio = ratio
                    leaving_i = i
                elif abs(ratio - min_ratio) < 1e-10:
                    # Bland's anti-cycling rule: prefer smallest column index
                    if basis[i] < basis[leaving_i]:
                        leaving_i = i

        if leaving_i == -1:
            return None, None, 'unbounded'  # No positive d[i] → problem is unbounded

        # ---- 5g: PIVOT — swap entering and leaving variables ----
        basis[leaving_i] = entering        # Update basis list

    # ================================================================
    #  STEP 6: Extract and return the optimal solution
    # ================================================================

    # Build full solution vector (n_total elements, most are 0)
    x_full = np.zeros(n_total)
    for i, j in enumerate(basis):
        x_full[j] = max(0.0, float(x_B[i]))    # Clip tiny negatives

    # ---- Check for artificial variables still positive (infeasibility) ----
    art_start = n + n_slack + n_surplus         # Where artificials begin
    artificial_values = x_full[art_start:]
    if np.any(artificial_values > 1e-6):
        return None, None, 'infeasible'         # LP has no feasible solution

    # ---- Recover original x from shifted x' ----
    # Remember: x = x' + lb_shift
    x_prime = x_full[:n]                        # Solution for x' >= 0
    x_opt   = x_prime + lb_shift               # Shift back to original x

    # ---- Compute objective value ----
    obj_val = float(c @ x_opt)                  # = c @ x' + c @ lb = obj_prime + offset

    return x_opt, obj_val, 'optimal'


# ================================================================
#  SECTION 2 — NODE CLASS for Branch-and-Bound tree
# ================================================================

class Node:
    """
    Represents ONE node in the Branch-and-Bound search tree.

    Each node is an LP subproblem that differs from the root LP only
    by having tighter variable bounds (x_k <= floor or x_k >= ceil).

    The root node (depth=0) has the original LP relaxation.
    Every time we BRANCH on a fractional variable x_k, we create TWO
    child nodes:
        - Left child:  x_k <=  floor(x_k*)   (tighter upper bound)
        - Right child: x_k >=  ceil(x_k*)    (tighter lower bound)
    """

    # Class-level counter to give each node a unique ID
    _id_counter = 0

    def __init__(self, lb, ub, parent_id=None, depth=0, branch_desc="Root (LP Relaxation)"):
        """
        Parameters
        ----------
        lb          : lower bounds on each variable  (array of size n)
        ub          : upper bounds on each variable  (array of size n)
        parent_id   : ID of parent node (None for root)
        depth       : level in the tree (root = 0)
        branch_desc : human-readable branching decision, e.g. "x_22 ≤ 3"
        """
        Node._id_counter += 1
        self.id           = Node._id_counter    # Unique node ID
        self.parent_id    = parent_id           # Parent's ID (for tree drawing)
        self.depth        = depth               # Tree depth level
        self.branch_desc  = branch_desc         # What constraint was added

        self.lb = lb.copy()   # Lower bounds for LP at this node
        self.ub = ub.copy()   # Upper bounds for LP at this node

        # Results (filled after solving LP at this node)
        self.lp_solution  = None    # numpy array of x values
        self.lp_value     = None    # float — LP objective
        self.lp_status    = None    # 'optimal', 'infeasible', ...
        self.final_status = None    # See STATUS CODES below
        self.is_integer   = False   # True if lp_solution has all-integer values

        # Child node IDs (filled when this node branches)
        self.left_child_id  = None   # child with x_k <= floor
        self.right_child_id = None   # child with x_k >= ceil
        self.branch_var_idx = None   # which variable was branched on
        self.branch_val     = None   # fractional value that triggered branching

    # STATUS CODES for final_status:
    #   'integer'           — LP gave all-integer solution (fathomed by integrality)
    #   'pruned_infeasible' — LP subproblem is infeasible (pruned)
    #   'pruned_bound'      — LP bound >= best known integer (pruned)
    #   'branched'          — Node was branched on; exploration continues via children
    #   'root_integer'      — Special case: root LP was already integer

    def __repr__(self):
        return (f"Node(id={self.id}, depth={self.depth}, "
                f"status={self.final_status}, lp_val={self.lp_value})")


# ================================================================
#  SECTION 3 — BRANCH AND BOUND SOLVER
# ================================================================

class BranchAndBoundSolver:
    """
    Solves an INTEGER LINEAR PROGRAM (ILP) using Branch and Bound.

    The ILP being solved:
        Minimize:    c @ x
        Subject to:  A_ub @ x <= b_ub   (supply constraints)
                     A_eq @ x == b_eq   (demand constraints)
                     x >= 0             (non-negativity)
                     x integer          (integrality — what makes this an ILP!)

    ---- BRANCH AND BOUND: THE BIG PICTURE ----

    Imagine you're looking for the cheapest integer solution.
    Instead of checking ALL integer solutions (which could be billions!),
    we cleverly skip most of them using BOUNDS:

    1. RELAX: Solve the LP (allow fractional solutions).
       This gives a LOWER BOUND on the true integer optimum.

    2. BRANCH: If LP solution has fractional x_k, split into:
               • Subproblem 1: x_k <= floor(x_k*)
               • Subproblem 2: x_k >= ceil(x_k*)

    3. PRUNE: Skip subproblems that CANNOT improve on the best
              integer solution found so far:
               • If LP is infeasible → prune (no solution exists)
               • If LP value >= best integer so far → prune (too expensive)

    4. Repeat on remaining subproblems until none are left.

    The best integer solution found throughout is the OPTIMUM.

    ---- SEARCH STRATEGY: DEPTH-FIRST SEARCH (DFS) ----
    We use a stack (LIFO). This goes deep quickly, finding integer
    solutions fast, which helps prune other branches early.
    """

    def __init__(self, c, A_ub, b_ub, A_eq, b_eq, var_names=None):
        """
        Parameters
        ----------
        c, A_ub, b_ub, A_eq, b_eq : LP problem data (see solve_lp_relaxation)
        var_names                  : list of names like ['x_11', 'x_12', ...]
        """
        self.c    = np.array(c,    dtype=float)
        self.A_ub = np.array(A_ub, dtype=float)
        self.b_ub = np.array(b_ub, dtype=float)
        self.A_eq = np.array(A_eq, dtype=float)
        self.b_eq = np.array(b_eq, dtype=float)
        self.n    = len(c)           # Number of decision variables

        # Variable names for display (e.g., 'x_11' = K1→C1)
        if var_names:
            self.var_names = var_names
        else:
            self.var_names = [f'x{i}' for i in range(self.n)]

        # ---- B&B State Variables ----
        self.best_integer_value    = np.inf   # Best integer objective seen so far
        self.best_integer_solution = None     # Best integer solution vector so far

        # Records of all nodes (for reporting and tree drawing)
        self.all_nodes         = []

        # Statistics
        self.nodes_explored    = 0    # Total nodes processed
        self.nodes_pruned_inf  = 0    # Pruned: infeasible LP
        self.nodes_pruned_bnd  = 0    # Pruned: LP bound too weak
        self.nodes_integer     = 0    # Nodes where LP was already integer
        self.nodes_branched    = 0    # Nodes that required branching

        # Reset the Node ID counter each time a new solver is created
        Node._id_counter = 0

    # ----------------------------------------------------------------
    #  Helper: check if a solution vector is all-integer
    # ----------------------------------------------------------------
    def _is_integer(self, x):
        """
        Return True if every element of x is within 1e-6 of an integer.
        Example: x = [100.0, 80.0, 59.9999997] → True (last rounds to 60)
                 x = [100.0, 79.5, 60.0]       → False (79.5 is fractional)
        """
        return all(abs(xi - round(xi)) <= 1e-6 for xi in x)

    # ----------------------------------------------------------------
    #  Helper: find the best variable to branch on
    # ----------------------------------------------------------------
    def _choose_branch_variable(self, x):
        """
        Find the most fractional variable to branch on.

        Strategy: pick the variable whose fractional part is CLOSEST
        to 0.5. This is the 'most fractional' variable and tends to
        create the most balanced branches, reducing total nodes.

        Example: x = [100.0, 79.5, 60.3, 90.0]
                 79.5 has fractional part 0.5  ← most fractional
                 60.3 has fractional part 0.3
                 → branch on index 1 (value 79.5)

        Returns: (index, value) of the chosen variable, or (-1, None)
        """
        best_idx   = -1
        best_frac  = 1e-6     # Minimum fraction to count as 'fractional'

        for i, xi in enumerate(x):
            frac_part = abs(xi - round(xi))   # Distance from nearest integer
            if frac_part > best_frac:
                best_frac = frac_part
                best_idx  = i

        return best_idx, (x[best_idx] if best_idx >= 0 else None)

    # ----------------------------------------------------------------
    #  Main solve method
    # ----------------------------------------------------------------
    def solve(self, verbose=True):
        """
        Execute the Branch-and-Bound algorithm.

        Parameters
        ----------
        verbose : If True, print a step-by-step tree exploration log.

        Returns
        -------
        best_solution : optimal integer solution vector (numpy array)
        best_value    : optimal integer objective value (float)
        """

        if verbose:
            self._print_header()

        # ---- Create the ROOT NODE ----
        # The root node has the ORIGINAL variable bounds:
        #   lb = 0 (non-negativity), ub = +inf (no upper limit)
        init_lb = np.zeros(self.n)
        init_ub = np.full(self.n, np.inf)

        root = Node(init_lb, init_ub,
                    parent_id   = None,
                    depth       = 0,
                    branch_desc = "Root: LP Relaxation (no integer constraints)")

        # ---- Depth-First Search Stack ----
        # We use a Python list as a stack (pop() takes from the END).
        # Push right child before left so left is explored first.
        stack = [root]

        # ================================================================
        #  MAIN B&B LOOP: keep exploring nodes until stack is empty
        # ================================================================
        while stack:

            # Take the next node off the stack
            node = stack.pop()
            self.all_nodes.append(node)
            self.nodes_explored += 1

            # Indentation string for visual tree display
            indent = "  " * node.depth

            if verbose:
                self._print_node_header(node, indent)

            # ============================================================
            #  SOLVE LP RELAXATION at this node
            #  (using the adjusted bounds lb and ub for this subproblem)
            # ============================================================
            x, obj, status = solve_lp_relaxation(
                self.c,
                self.A_ub, self.b_ub,
                self.A_eq, self.b_eq,
                lb = node.lb,
                ub = node.ub
            )

            # Store results in the node
            node.lp_solution = x
            node.lp_value    = obj
            node.lp_status   = status

            # ============================================================
            #  CASE 1: LP INFEASIBLE → Prune this branch
            #  Reason: the added bounds have made the problem unsolvable.
            #  No integer solution can come from this subproblem.
            # ============================================================
            if status != 'optimal':
                node.final_status = 'pruned_infeasible'
                self.nodes_pruned_inf += 1
                if verbose:
                    print(f"{indent}│  LP Status  : {status.upper()}")
                    print(f"{indent}└─ ✗ PRUNED (Infeasible — added bounds have no solution)")
                continue    # Skip to next node in stack

            if verbose:
                print(f"{indent}│  LP Value   : {obj:,.2f} SAR")
                nonzero = [(self.var_names[i], x[i])
                           for i in range(self.n) if x[i] > 1e-8]
                vals = ', '.join(f'{nm}={v:.3f}' for nm, v in nonzero)
                print(f"{indent}│  LP Solution: {vals}")

            # ============================================================
            #  CASE 2: LP BOUND EXCEEDS BEST KNOWN INTEGER → Prune
            #  Reason: even the LP (fractional) optimum is no better than
            #  what we've already found. The integer solution here can
            #  only be WORSE (LP is a relaxation, so LP <= IP).
            #  No point exploring further.
            # ============================================================
            if obj >= self.best_integer_value - 1e-8:
                node.final_status = 'pruned_bound'
                self.nodes_pruned_bnd += 1
                if verbose:
                    print(f"{indent}│  LP bound {obj:,.2f} >= best integer {self.best_integer_value:,.2f}")
                    print(f"{indent}└─ ✗ PRUNED (Bound — cannot improve current best)")
                continue

            # ============================================================
            #  CASE 3: LP SOLUTION IS ALL INTEGER → Feasible Integer Found!
            #  This node gives a valid INTEGER solution for the ILP.
            #  Update best solution if this is better.
            # ============================================================
            if self._is_integer(x):
                node.final_status = 'integer'
                node.is_integer   = True
                self.nodes_integer += 1

                if obj < self.best_integer_value:
                    self.best_integer_value    = obj
                    self.best_integer_solution = x.copy()
                    if verbose:
                        print(f"{indent}│  ✓ All variable values are integers!")
                        print(f"{indent}└─ ★ NEW BEST INTEGER SOLUTION: {obj:,.2f} SAR")
                else:
                    if verbose:
                        print(f"{indent}│  ✓ All integer, but not better than best ({self.best_integer_value:,.2f})")
                        print(f"{indent}└─ Fathomed (integer but not improving)")
                continue

            # ============================================================
            #  CASE 4: LP SOLUTION HAS FRACTIONAL VALUES → BRANCH!
            #  We need to explore further. Choose the most fractional
            #  variable and create two child nodes with tighter bounds.
            # ============================================================
            branch_idx, branch_val = self._choose_branch_variable(x)
            floor_val = int(np.floor(branch_val))   # e.g., floor(79.5) = 79
            ceil_val  = int(np.ceil(branch_val))    # e.g., ceil(79.5)  = 80
            var_name  = self.var_names[branch_idx]

            node.final_status   = 'branched'
            node.branch_var_idx = branch_idx
            node.branch_val     = branch_val
            self.nodes_branched += 1

            if verbose:
                print(f"{indent}│  Fractional: {var_name} = {branch_val:.6f}")
                print(f"{indent}│  ─ Branch Left : {var_name} ≤ {floor_val}")
                print(f"{indent}│  ─ Branch Right: {var_name} ≥ {ceil_val}")
                print(f"{indent}└─ Branching into 2 child nodes...")

            # ---- Create LEFT CHILD: add upper bound x_k <= floor_val ----
            lb_left = node.lb.copy()
            ub_left = node.ub.copy()
            # Tighten the upper bound on the branching variable
            ub_left[branch_idx] = min(node.ub[branch_idx], float(floor_val))

            left_child = Node(
                lb_left, ub_left,
                parent_id   = node.id,
                depth       = node.depth + 1,
                branch_desc = f"{var_name} ≤ {floor_val}"
            )

            # ---- Create RIGHT CHILD: add lower bound x_k >= ceil_val ----
            lb_right = node.lb.copy()
            ub_right = node.ub.copy()
            # Tighten the lower bound on the branching variable
            lb_right[branch_idx] = max(node.lb[branch_idx], float(ceil_val))

            right_child = Node(
                lb_right, ub_right,
                parent_id   = node.id,
                depth       = node.depth + 1,
                branch_desc = f"{var_name} ≥ {ceil_val}"
            )

            # Record which children were created
            node.left_child_id  = left_child.id
            node.right_child_id = right_child.id

            # Push children onto the stack
            # Push RIGHT first so LEFT is explored first (DFS goes left)
            stack.append(right_child)
            stack.append(left_child)

        # ================================================================
        #  B&B COMPLETE — print final summary
        # ================================================================
        if verbose:
            self._print_summary()

        return self.best_integer_solution, self.best_integer_value

    # ----------------------------------------------------------------
    #  Pretty-print helpers
    # ----------------------------------------------------------------
    def _print_header(self):
        print("\n" + "=" * 70)
        print("        BRANCH AND BOUND — HAJJ FOOD DISTRIBUTION (B3)")
        print("=" * 70)
        print(f"  Decision variables   : {self.n}")
        print(f"  Inequality constraints: {self.A_ub.shape[0]}  (supply/capacity)")
        print(f"  Equality constraints  : {self.A_eq.shape[0]}  (demand/delivery)")
        print(f"  Search strategy       : Depth-First Search (DFS)")
        print("=" * 70)

    def _print_node_header(self, node, indent):
        print(f"\n{indent}┌─ Node {node.id}  [Depth {node.depth}]  ── {node.branch_desc}")
        if node.lb is not None:
            active_lb = [(self.var_names[i], node.lb[i])
                         for i in range(self.n) if node.lb[i] > 1e-8]
            active_ub = [(self.var_names[i], node.ub[i])
                         for i in range(self.n) if np.isfinite(node.ub[i])]
            if active_lb:
                print(f"{indent}│  Added lower bounds: " +
                      ', '.join(f'{nm}≥{v:.0f}' for nm, v in active_lb))
            if active_ub:
                print(f"{indent}│  Added upper bounds: " +
                      ', '.join(f'{nm}≤{v:.0f}' for nm, v in active_ub))

    def _print_summary(self):
        print("\n" + "=" * 70)
        print("                 BRANCH AND BOUND — RESULTS SUMMARY")
        print("=" * 70)
        print(f"  Nodes explored        : {self.nodes_explored}")
        print(f"  Nodes branched        : {self.nodes_branched}")
        print(f"  Nodes pruned (infeas) : {self.nodes_pruned_inf}")
        print(f"  Nodes pruned (bound)  : {self.nodes_pruned_bnd}")
        print(f"  Integer nodes found   : {self.nodes_integer}")
        print(f"  ─────────────────────────────────────────────")
        if self.best_integer_solution is not None:
            print(f"  ★ OPTIMAL INTEGER COST : {self.best_integer_value:,.2f} SAR")
            print(f"  Optimal solution:")
            for i, xi in enumerate(self.best_integer_solution):
                if xi > 1e-8:
                    ki = i // 4 + 1   # Kitchen index
                    cj = i %  4 + 1   # Camp index
                    print(f"    {self.var_names[i]:6s} (K{ki}→C{cj}): "
                          f"{int(round(xi)):4d} meals  × {self.c[i]:2.0f} SAR "
                          f"= {int(round(xi)) * self.c[i]:,.0f} SAR")
            print(f"  ─────────────────────────────────────────────")
            print(f"  Total optimal cost : {self.best_integer_value:,.2f} SAR")
        else:
            print("  ✗ No integer feasible solution found!")
        print("=" * 70)
