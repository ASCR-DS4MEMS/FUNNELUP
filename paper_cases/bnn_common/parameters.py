import numpy as np

# Inputs of the BNN (scaled 10D features), in column order
INPUT_NAMES = [
    "FC",
    "FCvar",
    "ChicF",
    "alpha",
    "beta",
    "gamma",
    "GradAlphaGradC",
    "GradBetaGradC",
    "GradGammaGradC",
    "FD",
]
# Architecture of the bestLRM10D BNN: 10 inputs, 4 hidden layers of 20
D_X, D_H, N_H, D_Y = 10, 20, 4, 1


def mlp_parameter_labels() -> np.ndarray:
    """Label each of the 1501 weights of the MLP as "kernel" or "bias", in
    the order of the weight vector of BNN_CHI (per layer: the kernel, then
    the bias). The labels color the bars of the parameter-space figures.

    Returns
    -------
    labels : np.ndarray
        One label per weight, shape (1501,).
    """
    labels = []
    layer_sizes = [D_X] + [D_H] * N_H + [D_Y]
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        labels += ["kernel"] * (n_in * n_out) + ["bias"] * n_out
    return np.array(labels)


def epistemic_parameter_labels() -> np.ndarray:
    """Label each of the 1501 stochastic parameters of the epistemic case
    (the weights of the MLP) as "kernel" or "bias"."""
    return mlp_parameter_labels()


def aleatoric_parameter_labels() -> np.ndarray:
    """Label each of the 1523 stochastic parameters of the epistemic +
    aleatoric case as "kernel", "bias" or "w_ale". The parameters are, in
    order: the shared hidden weights (1480), the output layer of the mean
    head (21), the output layer of the sigma head (21) and w_ale (1).

    Returns
    -------
    labels : np.ndarray
        One label per parameter, shape (1523,).
    """
    mlp = mlp_parameter_labels()
    output_layer = mlp[-(D_H + 1) :]
    labels = np.concatenate(
        (mlp[: -(D_H + 1)], output_layer, output_layer, ["w_ale"])
    )
    return labels
