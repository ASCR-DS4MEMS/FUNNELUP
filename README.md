# FUNNELUP: <ins>F</ins>ewer <ins>U</ins>ncertain inputs via <ins>N</ins>on-intrusive <ins>N</ins>eural <ins>E</ins>mbedding of <ins>L</ins>ocal intermediate quantities, for <ins>U</ins>ncertainty <ins>P</ins>ropagation

## Installing

```
conda create -n funnelup python=3.14
conda activate funnelup
git clone https://github.com/ASCR-DS4MEMS/FUNNELUP.git FUNNELUP
cd FUNNELUP
pip install -e .
```

`pip install -e .` installs the library `funnelup` and makes the experiment
code of `demo/` and `paper_cases/` importable by their scripts (an editable
install is needed for them). The SA channel cases also use ChannelRANS1D,
installed with the other dependencies.

## Method

The uncertain input `xi` of a model affects it only through an intermediate
quantity `chi(s, xi)` (e.g. a closure term), evaluated from local features
`s` of the state. An encoder `g` and a decoder `g_dagger` embed `xi` into a
space of lower dimension `d`, trained so that `chi(s, g_dagger(g(xi)))`
matches `chi(s, xi)` over the features visited by a few full-model solves.
The unmodified solver then propagates the uncertainty of `g_dagger(g(xi))`.

## Repository

| Folder | Contents |
|---|---|
| `funnelup/` | the library: the encoder/decoder model and its training (`model/`), the intermediate quantities `chi` of the cases (`functions/`), the Lorenz 63 and Burgers solvers (`simulators/`), hyperparameter search |
| `demo/` | the method applied to the Lorenz 63, Burgers and SA channel cases, step by step, with `run_all.sh` per case and a regression test (`run_reg.sh`); see `demo/README.md` |
| `paper_cases/` | the runs of the manuscript: recipes, best hyperparameters, the scripts of every figure and table (`make_paper_figures.sh`), and reruns that never overwrite the stored results (`rerun.py`); see `paper_cases/README.md`. The stored data and results (`paper_cases/data_resources/`) are available on request |
| `tests/` | unit tests of the library (`pytest tests`) |

## Quick start

    bash demo/burgers_lin/run_all.sh                 # a few minutes
    N_FEAT=1 bash demo/lorenz63_nl/run_all.sh        # embedding from one solve
    bash demo/run_reg.sh                             # every case, tiny settings


## Reference

SWR 17-016
