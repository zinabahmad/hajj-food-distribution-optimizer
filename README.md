<div align="center">

# 🕋 Hajj Food Distribution Optimizer

**Integer-programming model for delivering meals from central kitchens to pilgrim camps at minimum cost, solved with a Simplex LP solver and Branch and Bound written from scratch in NumPy.**

[![tests](https://github.com/zinabahmad/hajj-food-distribution-optimizer/actions/workflows/tests.yml/badge.svg)](https://github.com/zinabahmad/hajj-food-distribution-optimizer/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only%20(no%20solver%20libraries)-013243?logo=numpy)
![Course](https://img.shields.io/badge/AI382-group%20coursework-6C3483)

<img src="docs/bb_tree_truckload.png" alt="Branch and Bound search tree" width="860">

</div>

## Overview

During Hajj, millions of pilgrims must be fed every day, and meals are cooked
in a few central kitchens and delivered to camps around Makkah. This project
answers a concrete planning question:

> *How many meals should each kitchen send to each camp so every camp gets
> exactly what it needs, no kitchen exceeds its capacity, and the total
> delivery cost is as low as possible?*

The problem is modelled as an **integer linear program** (meals come in whole
numbers) and solved with:

- a **revised Simplex solver using the Big-M method** for the LP relaxations, and
- a **Branch and Bound search** that turns LP solutions into a proven integer optimum.

Both are implemented from scratch with NumPy. No optimization libraries are
used: SciPy appears only in the test suite, as an independent check.

## Project background and contributions

This repository mixes work from three sources, kept separate below.

### 1. My contribution to the coursework: the optimization part

This was a **group coursework project** for *AI382 Introduction to Artificial
Intelligence* (problem Variant B3: three kitchens, four camps). Within the
group, **I was responsible for the optimization part**:
- the **optimization model**: decision variables and the integer-programming formulation
- the **objective function**: minimizing total delivery cost
- the **constraints**: kitchen capacity, exact camp demand, non-negativity and integrality
- the **optimization-related implementation**

### 2. The original group project

The submitted program (`main.py` and `optimizer.py`) was the group's combined
work. It included the Big-M Simplex solver, a depth-first Branch and Bound,
results tables, a cost-sensitivity scenario and a tree plot. Parts outside the
optimization work were completed by my teammates. The code is kept **unchanged**
in [`original-coursework/`](original-coursework/).

### 3. Post-course improvements (not part of the coursework)

Made after the course was finished. None of this was part of the graded
submission:
- **solver changes:** iteration-limit and solver-failure reporting, Bland's anti-cycling rule, support for any number of kitchens and camps, a configurable output folder
- **best-first search** alongside the original depth-first search
- the **demand-sensitivity scenario** and the **truckload extension**
- the package structure, tree-layout figure, **406 automated tests**, CI and this README

See [Original coursework vs. improvements](#original-coursework-vs-improvements)
for an item-by-item comparison.

## The optimization model

**Data (Variant B3)**

| Cost (SAR / meal) | Camp 1 | Camp 2 | Camp 3 | Camp 4 | Capacity (meals/day) |
|---|---:|---:|---:|---:|---:|
| **Kitchen 1** | 9 | 14 | 18 | 22 | 200 |
| **Kitchen 2** | 13 | 10 | 15 | 19 | 150 |
| **Kitchen 3** | 17 | 16 | 11 | 12 | 150 |
| **Demand (meals/day)** | 100 | 80 | 120 | 90 | *total 390 / 500* |

**Decision variables.** $x_{ij}$ is the number of meals sent from kitchen $i \in \{1,2,3\}$ to camp $j \in \{1,2,3,4\}$, giving 12 variables.

**Objective: minimize total delivery cost**

$$
\min \; Z = \sum_{i=1}^{3} \sum_{j=1}^{4} c_{ij}\, x_{ij}
$$

**Constraints**

$$
\begin{aligned}
\sum_{j=1}^{4} x_{ij} &\le s_i && i = 1,2,3 && \text{(kitchen capacity)}\\
\sum_{i=1}^{3} x_{ij} &= d_j && j = 1,\dots,4 && \text{(camp demand, met exactly)}\\
x_{ij} &\ge 0,\; x_{ij} \in \mathbb{Z} && \forall\, i,j && \text{(whole meals)}
\end{aligned}
$$

Total capacity (500) exceeds total demand (390), so the problem is feasible and
up to 110 meals of capacity remain unused.

## Results

### Optimal delivery plan: **4,340 SAR per day**

| Meals / day | Camp 1 | Camp 2 | Camp 3 | Camp 4 | Used / capacity |
|---|---:|---:|---:|---:|---:|
| **Kitchen 1** | 100 | 0 | 0 | 0 | 100 / 200 |
| **Kitchen 2** | 0 | 80 | 60 | 0 | 140 / 150 |
| **Kitchen 3** | 0 | 0 | 60 | 90 | 150 / 150 |
| **Delivered** | 100 ✔ | 80 ✔ | 120 ✔ | 90 ✔ | 390 |

Cost by route: K1→C1 900 + K2→C2 800 + K2→C3 900 + K3→C3 660 + K3→C4 1,080 = **4,340 SAR**.
Kitchen 3 runs at full capacity, and Camp 3 is the only camp supplied by two kitchens.

### Why Branch and Bound needs only one node here

The LP relaxation already returns this whole-number plan, so the integrality gap
is **0%** and Branch and Bound stops at the root node. This is expected: the
constraint matrix of a transportation problem is **totally unimodular**, so
with whole-number capacities and demands every vertex of the LP feasible
region is whole-number. This holds even though capacity exceeds demand, because
the slack variables keep the matrix totally unimodular. The
[truckload extension](#extension-truckload-model) adds a constraint that breaks
this property, and the search then has to branch.

### Sensitivity analysis

| Scenario | Optimal cost | Change | What the model does |
|---|---:|---:|---|
| Base case | 4,340 SAR | | |
| Cost K1→C1 +20% (9 → 10.8 SAR) | 4,520 SAR | +4.15% | Same routes. K1→C1 is still cheapest for Camp 1, so the full increase is absorbed. |
| Demand Camp 3 +20% (120 → 144 meals) | 4,742 SAR | +9.26% | Kitchen 2 fills to capacity (70 meals to Camp 3) and Kitchen 1 sends 14 meals to Camp 3 at 18 SAR. |

All values are produced by `python -m hajj_optimizer` and cross-checked against
SciPy in the tests.

## Extension: truckload model

*Post-course extension. The truck capacity and trip cost are illustrative
assumptions, not course data.*

Meals actually travel in trucks. Add integer variables $y_{ij}$ (trucks sent on
route $i \to j$), each carrying up to $Q = 60$ meals at a fixed $F = 150$ SAR per trip:

$$
\min \sum_{i,j} c_{ij}\,x_{ij} + F \sum_{i,j} y_{ij}
\quad\text{s.t.}\quad
x_{ij} \le Q\, y_{ij},\;\; y_{ij} \in \mathbb{Z}_{\ge 0}
\;\;\text{plus the original constraints.}
$$

The linking constraint breaks total unimodularity, so the LP relaxation is
fractional (it "rents" fractions of trucks) and Branch and Bound does real work:

| | Value |
|---|---:|
| Root LP bound | 5,315 SAR |
| Integer optimum | **5,540 SAR** (8 trips) |
| Integrality gap | 4.23% |
| Nodes, depth-first search | 95 (47 branched, 31 pruned by bound, 10 infeasible, 7 incumbent updates) |
| Nodes, best-first search | **19** |

Both strategies prove the same optimum. Best-first search always expands the
open node with the lowest LP bound, so it closes the gap with five times fewer
nodes. Depth-first search uses less memory and finds feasible solutions early.
The tree at the top of this page is the depth-first run.

## How the solver works

**LP relaxation: revised Simplex with Big-M** ([`simplex.py`](hajj_optimizer/simplex.py))
1. Shift variables by their lower bounds ($x = x' + \ell$) and turn finite upper bounds into extra rows.
2. Add slack variables for `≤` rows. Add artificial variables, with penalty cost $M = 10^6$, for `=` rows and for rows with a negative right-hand side.
3. Each iteration: solve for the basic solution and the dual values, compute reduced costs, choose the entering column, run the minimum-ratio test, and pivot.
4. The entering column follows Dantzig's rule (most negative reduced cost). After 50 consecutive degenerate pivots it switches to **Bland's rule**, which guarantees termination.
5. If an artificial variable stays positive, the LP is **infeasible**. A missing ratio-test row means **unbounded**. Running out of iterations is reported as such, never as "optimal".

**Integer optimum: Branch and Bound** ([`branch_and_bound.py`](hajj_optimizer/branch_and_bound.py))
- **Bound:** solve the LP at each node. Prune if it is infeasible, or if its value cannot beat the best integer solution found so far (the incumbent).
- **Branch:** on the *most fractional* variable $x_k = v$, create the children $x_k \le \lfloor v \rfloor$ and $x_k \ge \lceil v \rceil$.
- **Search:** depth-first (stack) or best-first (priority queue on the LP bound).
- Solver failures raise an error instead of silently pruning a node, which could otherwise skip the true optimum.

## Verification

The test suite has **406 tests** and runs in about 5 seconds:
- **Simplex vs. SciPy:** 150 random LPs with inequality and equality constraints and variable bounds, plus infeasible, unbounded, bounds-only and iteration-limit cases.
- **Branch and Bound vs. SciPy:** 120 random integer programs that require branching, each solved with both search strategies.
- **Problem checks:** the Variant B3 optimum, both sensitivity scenarios, and the truckload extension (feasibility, integrality, positive gap).
- **End to end:** the command-line run prints the expected figures and writes the tree image.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Getting started

```bash
git clone https://github.com/zinabahmad/hajj-food-distribution-optimizer.git
cd hajj-food-distribution-optimizer
python -m venv .venv
```

Activate the virtual environment, using the command for your system:

```bash
source .venv/bin/activate
```

```powershell
.venv\Scripts\Activate.ps1
```

Then install the dependencies and run the analysis:

```bash
pip install -r requirements.txt
python -m hajj_optimizer
```

This prints the model, the LP relaxation, the Branch and Bound node table, the
optimal plan, both sensitivity scenarios and the truckload extension, and saves
the search tree to `outputs/bb_tree_truckload.png` (use `--out` to change the folder).

## Project structure

```
hajj-food-distribution-optimizer/
├── hajj_optimizer/
│   ├── simplex.py            # Big-M revised Simplex LP solver (NumPy only)
│   ├── branch_and_bound.py   # Branch and Bound: DFS / best-first, most-fractional branching
│   ├── problem.py            # Variant B3 data, matrix construction, truckload extension
│   ├── plotting.py           # search-tree figure (Matplotlib)
│   └── __main__.py           # command-line analysis
├── tests/                    # 406 tests; SciPy used only as a reference
├── docs/                     # figures used in this README
├── original-coursework/      # submitted code, unchanged
├── requirements.txt          # numpy, matplotlib
└── requirements-dev.txt      # + pytest, scipy
```

## Original coursework vs. improvements

The left column is the original group submission. The right column lists the
post-course improvements described in
[Project background and contributions](#project-background-and-contributions).

| Area | Submitted group coursework | Post-course improvements |
|---|---|---|
| Structure | `main.py` + `optimizer.py` scripts | Installable package with separate solver, model, plotting and CLI modules |
| Running it | Tree image saved to a fixed `/mnt/user-data/outputs/` path, which fails on most machines | `--out` option; folder created automatically |
| Iteration limit | Returned as "optimal" without converging | Separate `iteration_limit` status. Branch and Bound raises an error instead of pruning. |
| Anti-cycling | Only the leaving-variable tie-break followed Bland's rule | Full Bland's rule after a run of degenerate pivots |
| Search | Depth-first only | Depth-first or best-first |
| Generality | Summary assumed exactly 4 camps | Any number of kitchens and camps |
| Tree figure | One node (the LP was already integral) | Tidy tree layout and a model that really branches |
| Sensitivity | Cost +20% on one route | Cost and demand scenarios, both verified |
| Testing | Manual runs | 406 automated tests against SciPy, plus CI |

## Limitations

- The dense revised Simplex re-solves the basis every iteration. That is fine for teaching-sized models, but large instances would need LU updates or a production solver.
- The data is a single-day, deterministic course scenario. Real Hajj logistics involve time windows, vehicle routing and uncertain demand.
- The truckload parameters are illustrative.
