import numpy as np
import torch

from funnelup.functions.polynomial import Poly_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import (
    FunctionalParametersEncoder,
    _collect_lbfgs_feature_parameters,
    learning_rate_schedule,
)
from funnelup.model.loss import mse_loss


def make_model(dtype):
    return FunctionalParametersEncoder(
        data_dim=5,
        latent_dim=1,
        hidden_units=[16, 8],
        activation_name="tanh",
        loss_fn=mse_loss,
        dtype=dtype,
    )


def make_sampler(dtype):
    posterior = np.random.uniform(low=-1.0, high=1.0, size=(200, 5))
    return StochasticParametersSamplerArray(posterior, dtype=dtype)


def make_input_loader(dtype, num_data=256, batch_size=64):
    x = torch.from_numpy(np.random.uniform(0, 1, size=(num_data, 1))).to(dtype)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )


def read_train_log(log_folder):
    with open(f"{log_folder}/train_loss.csv") as f:
        lines = f.read().strip().split("\n")[1:]
    steps = [int(line.split(";")[0]) for line in lines]
    losses = [float(line.split(";")[1]) for line in lines]
    return steps, losses


def run_two_stage(dtype, log_folder, num_steps_lbfgs=2):
    model = make_model(dtype)
    sampler = make_sampler(dtype)
    loader = make_input_loader(dtype)
    model.train_model(
        train_data_loader=loader,
        num_epochs=2,
        learning_rate=1e-3,
        batch_size_stochastic_parameters=32,
        functional_rhs=Poly_RHS(),
        stochastic_parameters_sampler=sampler,
        log_folder=log_folder,
        log_freq=2,
        save_freq=1000,
        enable_mps=False,
        loss_weights=[1.0, 1.0],
        num_steps_lbfgs=num_steps_lbfgs,
        lbfgs_num_data=64,
    )
    return model


def test_model_dtype():
    for dtype in [torch.float32, torch.float64]:
        model = make_model(dtype)
        assert next(model.parameters()).dtype == dtype
        # float32 input must be cast to the model dtype
        func_par = torch.rand(4, 5, dtype=torch.float32)
        assert model(func_par).dtype == dtype
        assert model.attributes_dict["dtype"] == dtype
        sampler = make_sampler(dtype)
        assert sampler.sample(4).dtype == dtype


def test_two_stage_float64(tmp_path):
    log_folder = str(tmp_path)
    model = run_two_stage(torch.float64, log_folder)
    # 2 epochs x 4 batches = 8 adamax steps, then 2 lbfgs steps
    steps, losses = read_train_log(log_folder)
    assert max(steps) == 10
    assert all(np.isfinite(losses))
    assert next(model.parameters()).dtype == torch.float64
    # pre-LBFGS checkpoint must exist
    assert (tmp_path / "model_pre_lbfgs.pt").is_file()


def test_two_stage_float32(tmp_path):
    log_folder = str(tmp_path)
    model = run_two_stage(torch.float32, log_folder)
    steps, losses = read_train_log(log_folder)
    assert max(steps) == 10
    assert all(np.isfinite(losses))
    assert next(model.parameters()).dtype == torch.float32


def test_lbfgs_reduces_loss(tmp_path):
    torch.manual_seed(0)
    np.random.seed(0)
    log_folder = str(tmp_path)
    run_two_stage(torch.float64, log_folder, num_steps_lbfgs=5)
    steps, losses = read_train_log(log_folder)
    loss_end_adamax = losses[steps.index(8)]
    loss_end_lbfgs = losses[-1]
    assert loss_end_lbfgs < loss_end_adamax


def test_lbfgs_disabled_by_default(tmp_path):
    log_folder = str(tmp_path)
    model = make_model(torch.float32)
    sampler = make_sampler(torch.float32)
    loader = make_input_loader(torch.float32)
    model.train_model(
        train_data_loader=loader,
        num_epochs=2,
        learning_rate=1e-3,
        batch_size_stochastic_parameters=32,
        functional_rhs=Poly_RHS(),
        stochastic_parameters_sampler=sampler,
        log_folder=log_folder,
        log_freq=2,
        save_freq=1000,
        enable_mps=False,
        loss_weights=[1.0, 1.0],
    )
    steps, _ = read_train_log(log_folder)
    assert max(steps) == 8
    assert not (tmp_path / "model_pre_lbfgs.pt").is_file()


def test_learning_rate_schedule_single_epoch():
    # num_epochs=1 gives epoch_end = 1 * 3 // 4 = 0
    # and used to raise ZeroDivisionError
    assert learning_rate_schedule(0, 0, 1e-3, 1e-5) == 1e-3
    assert learning_rate_schedule(1, 0, 1e-3, 1e-5) == 1e-5


if __name__ == "__main__":
    test_model_dtype()
    test_learning_rate_schedule_single_epoch()


def test_collect_lbfgs_feature_parameters():
    # 10 entries in batches of 4 with drop_last: a pass over the loader
    # yields only 8 of them
    dataset_values = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(dataset_values),
        batch_size=4,
        shuffle=True,
        drop_last=True,
    )
    all_entries = _collect_lbfgs_feature_parameters(loader, None)
    assert torch.equal(all_entries, dataset_values)
    # an integer not smaller than the dataset also gives every entry
    for lbfgs_num_data in [10, 50]:
        all_entries = _collect_lbfgs_feature_parameters(loader, lbfgs_num_data)
        assert torch.equal(all_entries, dataset_values)

    # an integer keeps lbfgs_num_data distinct entries of a shuffled pass
    torch.manual_seed(0)
    subset = _collect_lbfgs_feature_parameters(loader, 6)
    assert subset.shape == (6, 1)
    assert torch.unique(subset).shape[0] == 6
    assert not torch.equal(subset, dataset_values[:6])
