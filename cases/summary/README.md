# Summary of the cases

`python tab_cases.py` (from this folder) writes `cases.csv` and `cases.tex`:
one row per case (model, intermediate quantity `chi`, `D -> d`, source of
`p_xi`, QoIs, baselines). Dimensions, QoIs and BNN methods are read from the
recipes of the cases; separators inside cells are `;`.

## Solutions of the Lorenz 63, Burgers and SA cases

From this folder:

| Command | What it does | Outputs |
|---|---|---|
| `bash run.sh` | figures from the full-model ensembles of the HPC results (`../../hpc_results/cases/<case>/5.propagation/propagation/full_A.npz`) | `../../hpc_results/cases/summary/figures/solutions_{lorenz63,burgers,sa}.{pdf,png}` |
| `bash run.sh scratch` | recomputes the full-model ensembles of the four cases (`propagate_reference.py` of each `5.propagation` step: recipes only, no training, ~4 s per case), then makes the figures | `../<case>/5.propagation/propagation/{full_A,full_B,collapsed}.npz`, `figures/solutions_{lorenz63,burgers}.{pdf,png}` |

`fig_solutions.py` plots the first 50 successful solves of ensemble A
(random draws of xi from p_xi, seed 7, the same draws for both closures):
x, y, z against t for Lorenz 63 and u against x for Burgers, linear closure
in blue and nonlinear closure in red on the same axes. Recomputed ensembles
have the same xi as the HPC ones and the same 50 plotted solves; the
solutions differ only at round-off level (Lorenz 63 up to 0.02 at t = 15,
amplified by the chaos), and one linear Burgers solve (xi = (2.85, 3.30))
fails on Kestrel but converges locally.

`solutions_sa`: U+ (solver grid) and nu_tilde* (the local features: solver
state on 100 points equally spaced in log y+) against y+, side by side, for
the first 50 solves of the SA ensemble A (draws of xi from the posterior).
Made when `sa_channel/5.propagation/propagation/full_A.npz` exists; `bash
run.sh scratch` does not recompute it (hundreds of RANS solves), so the SA
figure comes from the HPC results only.
