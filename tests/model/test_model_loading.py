import os

import torch

from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import mse_loss
from funnelup.utils.torch_utils import find_best_checkpoint, save_model


def _write_test_loss(log_folder, rows):
    with open(os.path.join(log_folder, "test_loss.csv"), "w") as f:
        f.write("step;loss\n")
        for step, loss in rows:
            f.write(f"{step};{loss}\n")


def _touch_checkpoints(log_folder, names):
    for name in names:
        open(os.path.join(log_folder, name), "w").close()


def test_find_best_checkpoint_prefers_final(tmp_path):
    """Best loss at the last test step -> model_final.pt."""
    log = str(tmp_path)
    _write_test_loss(log, [(1000, 3.0), (2000, 2.0), (3000, 1.0)])
    _touch_checkpoints(
        log, ["model_1000.pt", "model_2000.pt", "model_final.pt"]
    )
    assert find_best_checkpoint(log).endswith("model_final.pt")


def test_find_best_checkpoint_intermediate_step(tmp_path):
    """Best loss at an intermediate step -> closest numbered checkpoint."""
    log = str(tmp_path)
    _write_test_loss(log, [(1000, 3.0), (2100, 1.0), (3000, 2.0)])
    _touch_checkpoints(
        log, ["model_1000.pt", "model_2000.pt", "model_3000.pt"]
    )
    assert find_best_checkpoint(log).endswith("model_2000.pt")


def test_find_best_checkpoint_interrupted_training(tmp_path):
    """No model_final.pt (interrupted run) -> latest numbered checkpoint.
    Non-numeric checkpoints such as model_pre_lbfgs.pt are ignored."""
    log = str(tmp_path)
    _write_test_loss(log, [(1000, 2.0), (2000, 1.0)])
    _touch_checkpoints(
        log, ["model_1000.pt", "model_2000.pt", "model_pre_lbfgs.pt"]
    )
    assert find_best_checkpoint(log).endswith("model_2000.pt")


def test_from_log_folder_round_trip(tmp_path):
    """Save a model with save_model, reload it, check identical outputs."""
    log = str(tmp_path)
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=12,
        latent_dim=2,
        hidden_units=[8, 4],
        activation_name="tanh",
        loss_fn=mse_loss,
    )
    save_model(
        step=0,
        model=model,
        log_folder=log,
        save_model_attributes=True,
        attributes_dict=model.attributes_dict,
    )
    save_model(
        step=0,
        model=model,
        log_folder=log,
        suffix_bypass="final",
        save_model_attributes=False,
    )
    _write_test_loss(log, [(0, 1.0)])

    reloaded = FunctionalParametersEncoder.from_log_folder(
        log, loss_fn=mse_loss
    )
    assert not reloaded.training  # eval mode
    w = torch.randn(5, 12)
    with torch.no_grad():
        assert torch.allclose(model(w), reloaded(w), atol=1e-7)


def test_checkpoint_carries_standardization(tmp_path):
    """The moments of p_xi are buffers: a reloaded model standardizes with
    them without any other file."""
    log = str(tmp_path)
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=3,
        latent_dim=1,
        hidden_units=[8],
        activation_name="tanh",
        loss_fn=mse_loss,
        stochastic_mean=torch.tensor([1.0, -2.0, 50.0]),
        stochastic_std=torch.tensor([0.1, 3.0, 20.0]),
    )
    save_model(
        step=0,
        model=model,
        log_folder=log,
        save_model_attributes=True,
        attributes_dict=model.attributes_dict,
    )
    save_model(
        step=0,
        model=model,
        log_folder=log,
        suffix_bypass="final",
        save_model_attributes=False,
    )
    _write_test_loss(log, [(0, 1.0)])

    checkpoint = torch.load(
        os.path.join(log, "model_final.pt"), weights_only=True
    )
    assert torch.equal(
        checkpoint["encoder.standardizer.std"], torch.tensor([0.1, 3.0, 20.0])
    )
    assert torch.equal(
        checkpoint["decoder.bounder.mean"], torch.tensor([1.0, -2.0, 50.0])
    )
    reloaded = FunctionalParametersEncoder.from_log_folder(
        log, loss_fn=mse_loss
    )
    w = torch.randn(5, 3) * 10
    with torch.no_grad():
        assert torch.allclose(model(w), reloaded(w), atol=1e-6)
