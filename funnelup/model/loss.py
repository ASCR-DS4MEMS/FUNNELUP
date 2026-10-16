import torch


def _mse(output, target):
    """
    Custom mean squared error loss function.
    output: Predicted values.
    target: Ground truth labels.
    """
    loss = torch.mean((output - target) ** 2)
    return loss


def _mae(output, target):
    """
    Custom mean squared error loss function.
    output: Predicted values.
    target: Ground truth labels.
    """
    loss = torch.mean(torch.abs(output - target))
    return loss


def moment_match_loss(
    batch_feature_parameters,
    batch_stochastic_parameters,
    predicted_stochastic_parameters,
    functional_rhs,
    weights=[1.0, 1.0, 1.0, 1.0],
):
    recons_par = _mse(
        batch_stochastic_parameters, predicted_stochastic_parameters
    )
    func_true = functional_rhs(
        batch_stochastic_parameters, batch_feature_parameters
    )
    func_pred = functional_rhs(
        predicted_stochastic_parameters, batch_feature_parameters
    )
    recons_out = _mse(func_true, func_pred)
    recons_mom1 = _mse(
        torch.mean(func_true, dim=0), torch.mean(func_pred, dim=0)
    )
    recons_mom2 = _mse(
        torch.std(func_true, dim=0), torch.std(func_pred, dim=0)
    )

    loss = (
        recons_par * weights[0]
        + recons_out * weights[1]
        + recons_mom1 * weights[2]
        + recons_mom2 * weights[3]
    )
    return (
        loss,
        recons_par * weights[0],
        recons_out * weights[1],
        recons_mom1 * weights[2],
        recons_mom2 * weights[3],
        recons_par,
        recons_out,
        recons_mom1,
        recons_mom2,
    )


def wass_loss(
    batch_feature_parameters,
    batch_stochastic_parameters,
    predicted_stochastic_parameters,
    functional_rhs,
    weights=[1.0, 1.0, 1.0],
):
    recons_par = _mse(
        batch_stochastic_parameters, predicted_stochastic_parameters
    )
    func_true = functional_rhs(
        batch_stochastic_parameters, batch_feature_parameters
    )
    func_pred = functional_rhs(
        predicted_stochastic_parameters, batch_feature_parameters
    )
    recons_out = _mse(func_true, func_pred)

    pred_sorted, _ = torch.sort(func_pred, dim=0)
    target_sorted, _ = torch.sort(func_true, dim=0)
    wass_loss = torch.nn.functional.mse_loss(pred_sorted, target_sorted)

    loss = (
        recons_par * weights[0]
        + recons_out * weights[1]
        + wass_loss * weights[2]
    )
    return (
        loss,
        recons_par * weights[0],
        recons_out * weights[1],
        wass_loss * weights[2],
        recons_par,
        recons_out,
        wass_loss,
    )


def mse_loss(
    batch_feature_parameters,
    batch_stochastic_parameters,
    predicted_stochastic_parameters,
    functional_rhs,
    weights=[0.0, 1.0],
):
    recons_par = _mse(
        batch_stochastic_parameters, predicted_stochastic_parameters
    )
    func_true = functional_rhs(
        batch_stochastic_parameters, batch_feature_parameters
    )
    func_pred = functional_rhs(
        predicted_stochastic_parameters, batch_feature_parameters
    )
    recons_out = _mse(func_true, func_pred)

    loss = recons_par * weights[0] + recons_out * weights[1]
    return (
        loss,
        recons_par * weights[0],
        recons_out * weights[1],
        recons_par,
        recons_out,
    )
