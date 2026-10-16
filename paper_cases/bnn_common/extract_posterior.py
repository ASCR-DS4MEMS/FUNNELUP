"""
One-time extraction script: reads the bestLRM10D TF/TFP checkpoint and writes
the variational posterior parameters to a single .npz file.

All TF/TFP model-building logic is self-contained — no mluqprop dependency.

The checkpoint was saved with an "unsplit" BNN whose output layer maps
D_H -> params_size(D_Y) = 2 (one mu, one sigma per output dimension).
The flat posterior vector for that layer has shape (2*(D_H+1),) = (42,) and is
interleaved as:
    [k_mu_0, k_sigma_0, k_mu_1, k_sigma_1, ..., k_mu_{D_H-1}, k_sigma_{D_H-1},
     b_mu,   b_sigma]
so even indices [::2] are the mu-head weights and odd indices [1::2] are the
sigma-head weights.

Output (written next to this script):
    paper_cases/data_resources/bnn_utils/bestLRM10D_posterior.npz
        w_mean_mu    (1501,)  posterior mean  of mu-head    weights
        w_std_mu     (1501,)  posterior std   of mu-head    weights
        w_mean_sigma (1501,)  posterior mean  of sigma-head weights
        w_std_sigma  (1501,)  posterior std   of sigma-head weights
"""

import argparse
import os

import numpy as np
import tensorflow_probability as tfp
import tf_keras

tfpl = tfp.layers
tfd = tfp.distributions

# -- architecture (hardcoded compared to mluqprop)
D_X, D_H, N_H, D_Y = 10, 20, 4, 1
N_TRAIN = 100000  # only affects kl_weight; does not change posterior params
KL_WEIGHT = 1.0 / N_TRAIN


# -- posterior / prior factories ------------------------------


def _isotropic_posterior(kernel_size, bias_size, dtype=None):
    n = kernel_size + bias_size
    return tf_keras.Sequential(
        [
            tfpl.VariableLayer(
                tfpl.IndependentNormal.params_size(n), dtype=dtype
            ),
            tfpl.IndependentNormal(n),
        ]
    )


def _prior_trainable(kernel_size, bias_size=0, dtype=None):
    n = kernel_size + bias_size
    return tf_keras.Sequential(
        [
            tfpl.VariableLayer(n, dtype=dtype),
            tfpl.DistributionLambda(
                lambda t: tfd.Independent(
                    tfd.Normal(loc=t, scale=1), reinterpreted_batch_ndims=1
                )
            ),
        ]
    )


# -- model build


def _build_unsplit_bnn():
    """Matches the architecture the checkpoint was saved with."""
    model = tf_keras.Sequential(name="BNN")
    model.add(tf_keras.Input(shape=(D_X,)))
    for i in range(N_H):
        model.add(
            tfpl.DenseVariational(
                units=D_H,
                activation="sigmoid",
                make_prior_fn=_prior_trainable,
                make_posterior_fn=_isotropic_posterior,
                kl_use_exact=False,
                kl_weight=KL_WEIGHT,
                name=f"hidden{i}",
            )
        )
    model.add(
        tfpl.DenseVariational(
            units=tfpl.IndependentNormal.params_size(D_Y),
            make_prior_fn=_prior_trainable,
            make_posterior_fn=_isotropic_posterior,
            kl_use_exact=False,
            kl_weight=KL_WEIGHT,
            name="output",
        )
    )
    model.add(tfpl.IndependentNormal(D_Y, name="aleatoric"))
    return model


# -- posterior extraction


def _extract_from_unsplit(
    model,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract mu/sigma head weights directly from the unsplit model.

    Hidden layers are shared between both heads; the output layer's flat
    posterior vector is de-interleaved with [::2] (mu) and [1::2] (sigma).

    Returns
    -------
    w_mean_mu, w_std_mu, w_mean_sigma, w_std_sigma  each of shape (1501,)
    """
    dummy = np.zeros((1, D_X), dtype=np.float32)

    # Hidden layers -- identical for both heads
    hidden_means, hidden_stds = [], []
    for i in range(N_H):
        post = model.get_layer(f"hidden{i}")._posterior(dummy)
        hidden_means.append(post.mean().numpy().flatten())
        hidden_stds.append(post.stddev().numpy().flatten())

    # Output layer -- interleaved [mu, sigma] weights, shape (2*(D_H+1),) = (42,)
    out_post = model.get_layer("output")._posterior(dummy)
    out_mean = out_post.mean().numpy().flatten()
    out_std = out_post.stddev().numpy().flatten()

    out_mean_mu = out_mean[::2]  # (D_H+1,) = (21,)
    out_mean_sigma = out_mean[1::2]
    out_std_mu = out_std[::2]
    out_std_sigma = out_std[1::2]

    w_mean_mu = np.concatenate(hidden_means + [out_mean_mu]).astype(np.float32)
    w_std_mu = np.concatenate(hidden_stds + [out_std_mu]).astype(np.float32)
    w_mean_sigma = np.concatenate(hidden_means + [out_mean_sigma]).astype(
        np.float32
    )
    w_std_sigma = np.concatenate(hidden_stds + [out_std_sigma]).astype(
        np.float32
    )

    return w_mean_mu, w_std_mu, w_mean_sigma, w_std_sigma


# Where the BNN recipes read the posterior (p_xi):
# paper_cases/data_resources/bnn_utils
DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_resources",
    "bnn_utils",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BNN posterior from a TF/TFP checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the TF checkpoint prefix (without .index / .data extension).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="Folder of bestLRM10D_posterior.npz (default: "
        "paper_cases/data_resources/bnn_utils, read by the BNN recipes).",
    )
    args = parser.parse_args()

    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    print("Building model ...")
    model = _build_unsplit_bnn()

    dummy = np.zeros((1, D_X), dtype=np.float32)
    model(dummy)

    print(f"Loading checkpoint from {args.checkpoint} ...")
    model.load_weights(args.checkpoint)

    print("Extracting posteriors ...")
    w_mean_mu, w_std_mu, w_mean_sigma, w_std_sigma = _extract_from_unsplit(
        model
    )

    print(f"mu-head    weights: mean {w_mean_mu.shape}, std {w_std_mu.shape}")
    print(
        f"sigma-head weights: mean {w_mean_sigma.shape}, std {w_std_sigma.shape}"
    )

    out_path = os.path.join(out_dir, "bestLRM10D_posterior.npz")
    np.savez(
        out_path,
        w_mean_mu=w_mean_mu,
        w_std_mu=w_std_mu,
        w_mean_sigma=w_mean_sigma,
        w_std_sigma=w_std_sigma,
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
