# bnn_utils — posterior extraction

`extract_posterior.py` is a one-time script that reads a TF/TFP checkpoint of the
`checkpoint` variational BNN and writes the posterior parameters to
`paper_cases/data_resources/bnn_utils/bestLRM10D_posterior.npz`.  The `.npz` is then consumed by the pure-PyTorch
`BNN_CHI` class without any TensorFlow dependency at inference time.

## Separate environment needed

```bash
conda create -n tfenv python=3.11 -y
conda activate tfenv

pip install tensorflow-macos tensorflow-metal tensorflow_probability==0.24.0 tf-keras
pip install "numpy<2.0"   # TF 2.16 requires numpy<2; pip may have upgraded it

conda deactivate
```

## Running the extraction

```bash
conda activate tfenv

python paper_cases/data_resources/bnn_utils/extract_posterior.py \
    --checkpoint  paper_cases/data_resources/bnn_utils/checkpoint/best/best/best

conda deactivate
```

### Output

`paper_cases/data_resources/bnn_utils/bestLRM10D_posterior.npz` — four arrays, all shape `(1501,)`:

`w_mean_mu` | posterior mean of the mu-head weights |
`w_std_mu` | posterior std of the mu-head weights |
`w_mean_sigma` | posterior mean of the sigma-head weights |
`w_std_sigma` | posterior std of the sigma-head weights |

`BNN_CHI.from_file()` reads `w_mean_mu` and `w_std_mu` (the epistemic mu-head).

