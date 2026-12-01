# Original coursework submission (AI382, group project)

The code submitted for *AI382 Introduction to Artificial Intelligence*,
Variant B3, kept exactly as submitted. It is **not** used by the package in
the repository root.

| File | Description |
|---|---|
| [`main.py`](main.py) | Problem data, formulation printout, results tables, sensitivity analysis, tree drawing |
| [`optimizer.py`](optimizer.py) | Big-M Simplex LP solver and depth-first Branch and Bound |
| [`bb_tree_original.png`](bb_tree_original.png) | Tree produced by this version (a single node, because the LP was already integral) |

The group's written report is not included.

## Running it

```bash
pip install numpy pandas matplotlib
python main.py
```

`main.py` saves the tree to `/mnt/user-data/outputs/bb_tree.png`. That folder
does not exist on most machines, so create it or change the path first. This is
fixed in the main package.

## Known issues (fixed in the main package)

- The Simplex loop reports `optimal` even when it stops at the iteration limit.
- The fixed output path described above.
- The results summary assumes exactly four camps (`i // 4`).
- `pandas` is imported but not used.
