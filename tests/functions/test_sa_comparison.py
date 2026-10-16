"""
Rigorous comparison test between PyTorch (sa.py) and NumPy (channelrans1d.sa) implementations.

Variables use explicit _star (wall units: normalised by nu/u_tau) and _plus (inner units:
normalised by u_tau) suffixes throughout to match the naming convention in both implementations.
"""

import sys

import numpy as np
import pytest
import torch
from channelrans1d.sa import SpalartAllmaras

from funnelup.functions.sa import SpalartAllmaras_RHS


class TestSAComparison:
    """Rigorous comparison between PyTorch and NumPy SA implementations"""

    @pytest.fixture
    def setup_models(self):
        """Setup both models with the same Re_tau"""
        Re_tau = 5200
        torch_model = SpalartAllmaras_RHS(Re_tau_round=Re_tau)
        numpy_model = SpalartAllmaras(Re_tau_round=Re_tau)
        eps = 1e-8
        return torch_model, numpy_model, eps

    @pytest.fixture
    def setup_test_data(self, setup_models):
        torch_model, numpy_model, eps = setup_models

        y_star = numpy_model.y_star
        U_plus = numpy_model.get_U_plus_init()
        nu_tilde_star = numpy_model.get_nu_tilde_star_init()

        state = np.hstack([U_plus, nu_tilde_star])
        dyU_plus, dyyU_plus, dynu_star, dyynu_star, dynuT_star, nuT_star = (
            numpy_model.get_spatial_derivatives(state)
        )

        return {
            "y_star": y_star,
            "U_plus": U_plus,
            "nu_tilde_star": nu_tilde_star,
            "dyU_plus": dyU_plus,
            "dyyU_plus": dyyU_plus,
            "dynu_star": dynu_star,
            "dyynu_star": dyynu_star,
            "dynuT_star": dynuT_star,
            "nuT_star": nuT_star,
        }

    def test_get_nuT_star(self, setup_models, setup_test_data):
        """get_nuT_star should be identical - same formula"""
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        nu_tilde_star = data["nu_tilde_star"]

        nuT_star_numpy = numpy_model.get_nuT_star(nu_tilde_star=nu_tilde_star)
        nu_tilde_star_torch = torch.from_numpy(nu_tilde_star).double()
        nuT_star_torch = (
            torch_model.get_nuT_star(nu_tilde_star=nu_tilde_star_torch)
            .detach()
            .numpy()
        )

        np.testing.assert_allclose(
            nuT_star_torch,
            nuT_star_numpy,
            rtol=1e-14,
            atol=1e-16,
            err_msg="get_nuT_star should be identical",
        )

    def test_get_dUdt_plus(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU_plus = data["dyU_plus"]
        dyyU_plus = data["dyyU_plus"]
        nu_tilde_star = data["nu_tilde_star"]
        dynuT_star = data["dynuT_star"]
        nuT_star = data["nuT_star"]
        y_star = data["y_star"]

        dUdt_plus_numpy = numpy_model.get_dUdt_plus(
            dyU_plus=dyU_plus,
            dyyU_plus=dyyU_plus,
            nu_tilde_star=nu_tilde_star,
            dynuT_star=dynuT_star,
            nuT_star=nuT_star,
        )

        dUdt_plus_torch = (
            torch_model.get_dUdt_plus(
                dyU_plus=torch.from_numpy(dyU_plus).double(),
                dyyU_plus=torch.from_numpy(dyyU_plus).double(),
                nu_tilde_star=torch.from_numpy(nu_tilde_star).double(),
                y_star=torch.from_numpy(y_star).double(),
                dynuT_star=torch.from_numpy(dynuT_star).double(),
                nuT_star=torch.from_numpy(nuT_star).double(),
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            dUdt_plus_torch[mask],
            dUdt_plus_numpy[mask],
            rtol=1e-14,
            atol=1e-15,
        )

    def test_get_S_tilde_star(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU_plus = data["dyU_plus"]
        nu_tilde_star = data["nu_tilde_star"]
        nuT_star = data["nuT_star"]
        y_star = data["y_star"]

        Stilde_star_numpy = numpy_model.get_Stilde_star(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            nuT_star=nuT_star,
        )

        Stilde_star_torch = (
            torch_model.get_S_tilde_star(
                dyU_plus=torch.from_numpy(dyU_plus).double(),
                nu_tilde_star=torch.from_numpy(nu_tilde_star).double(),
                y_star=torch.from_numpy(y_star).double(),
                nuT_star=torch.from_numpy(nuT_star).double(),
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            Stilde_star_torch[mask],
            Stilde_star_numpy[mask],
            rtol=1e-14,
            atol=1e-15,
        )

    def test_get_Pnu_star(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU_plus = data["dyU_plus"]
        nu_tilde_star = data["nu_tilde_star"]
        nuT_star = data["nuT_star"]
        y_star = data["y_star"]
        cb1 = numpy_model.sa_coeffs.cb1

        Stilde_star_numpy = numpy_model.get_Stilde_star(
            dyU_plus=dyU_plus, nu_tilde_star=nu_tilde_star, nuT_star=nuT_star
        )
        Pnu_star_numpy = numpy_model.get_Pnu_star(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            S_tilde_star=Stilde_star_numpy,
        )

        y_star_torch = torch.from_numpy(y_star).double()
        dyU_plus_torch = torch.from_numpy(dyU_plus).double()
        nu_tilde_star_torch = torch.from_numpy(nu_tilde_star).double()
        nuT_star_torch = torch.from_numpy(nuT_star).double()
        cb1_torch = torch.tensor(cb1).double()

        S_tilde_star_torch = torch_model.get_S_tilde_star(
            dyU_plus=dyU_plus_torch,
            nu_tilde_star=nu_tilde_star_torch,
            y_star=y_star_torch,
            nuT_star=nuT_star_torch,
        )
        Pnu_star_torch = (
            torch_model.get_Pnu_star(
                cb1=cb1_torch,
                dyU_plus=dyU_plus_torch,
                nu_tilde_star=nu_tilde_star_torch,
                y_star=y_star_torch,
                S_tilde_star=S_tilde_star_torch,
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            Pnu_star_torch[mask], Pnu_star_numpy[mask], rtol=1e-8, atol=1e-12
        )

    def test_get_Dnu_star(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU_plus = data["dyU_plus"]
        nu_tilde_star = data["nu_tilde_star"]
        nuT_star = data["nuT_star"]
        y_star = data["y_star"]

        sigmav = numpy_model.sa_coeffs.sigmav
        cb1 = numpy_model.sa_coeffs.cb1
        cb2 = numpy_model.sa_coeffs.cb2
        cw2 = numpy_model.sa_coeffs.cw2
        cw3 = numpy_model.sa_coeffs.cw3

        Stilde_star_numpy = numpy_model.get_Stilde_star(
            dyU_plus=dyU_plus, nu_tilde_star=nu_tilde_star, nuT_star=nuT_star
        )
        Dnu_star_numpy = numpy_model.get_Dnu_star(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            S_tilde_star=Stilde_star_numpy,
        )

        y_star_torch = torch.from_numpy(y_star).double()
        dyU_plus_torch = torch.from_numpy(dyU_plus).double()
        nu_tilde_star_torch = torch.from_numpy(nu_tilde_star).double()
        nuT_star_torch = torch.from_numpy(nuT_star).double()
        sigmav_torch = torch.tensor(sigmav).double()
        cb1_torch = torch.tensor(cb1).double()
        cb2_torch = torch.tensor(cb2).double()
        cw2_torch = torch.tensor(cw2).double()
        cw3_torch = torch.tensor(cw3).double()

        cw1_torch = torch_model.get_cw1(
            sigmav=sigmav_torch, cb1=cb1_torch, cb2=cb2_torch
        )
        S_tilde_star_torch = torch_model.get_S_tilde_star(
            dyU_plus=dyU_plus_torch,
            nu_tilde_star=nu_tilde_star_torch,
            y_star=y_star_torch,
            nuT_star=nuT_star_torch,
        )
        Dnu_star_torch = (
            torch_model.get_Dnu_star(
                cw1=cw1_torch,
                cw2=cw2_torch,
                cw3=cw3_torch,
                dyU_plus=dyU_plus_torch,
                nu_tilde_star=nu_tilde_star_torch,
                y_star=y_star_torch,
                S_tilde_star=S_tilde_star_torch,
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            Dnu_star_torch[mask], Dnu_star_numpy[mask], rtol=1e-7, atol=1e-9
        )

    def test_get_Tnu_star(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        nu_tilde_star = data["nu_tilde_star"]
        dynu_star = data["dynu_star"]
        dyynu_star = data["dyynu_star"]
        y_star = data["y_star"]

        sigmav = numpy_model.sa_coeffs.sigmav
        cb2 = numpy_model.sa_coeffs.cb2

        Tnu_star_numpy = numpy_model.get_Tnu_star(
            nu_tilde_star=nu_tilde_star,
            dynu_star=dynu_star,
            dyynu_star=dyynu_star,
        )

        Tnu_star_torch = (
            torch_model.get_Tnu_star(
                sigmav=torch.tensor(sigmav).double(),
                cb2=torch.tensor(cb2).double(),
                nu_tilde_star=torch.from_numpy(nu_tilde_star).double(),
                y_star=torch.from_numpy(y_star).double(),
                dynu_star=torch.from_numpy(dynu_star).double(),
                dyynu_star=torch.from_numpy(dyynu_star).double(),
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            Tnu_star_torch[mask], Tnu_star_numpy[mask], rtol=1e-7, atol=1e-8
        )

    def test_get_dnudt_star(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU_plus = data["dyU_plus"]
        nu_tilde_star = data["nu_tilde_star"]
        dynu_star = data["dynu_star"]
        dyynu_star = data["dyynu_star"]
        nuT_star = data["nuT_star"]
        y_star = data["y_star"]

        sigmav = numpy_model.sa_coeffs.sigmav
        cb1 = numpy_model.sa_coeffs.cb1
        cb2 = numpy_model.sa_coeffs.cb2
        cw2 = numpy_model.sa_coeffs.cw2
        cw3 = numpy_model.sa_coeffs.cw3

        dnudt_star_numpy = numpy_model.get_dnudt_star(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            dynu_star=dynu_star,
            dyynu_star=dyynu_star,
            nuT_star=nuT_star,
        )

        dnudt_star_torch = (
            torch_model.get_dnudt_star(
                sigmav=torch.tensor(sigmav).double(),
                cb1=torch.tensor(cb1).double(),
                cb2=torch.tensor(cb2).double(),
                cw2=torch.tensor(cw2).double(),
                cw3=torch.tensor(cw3).double(),
                dyU_plus=torch.from_numpy(dyU_plus).double(),
                nu_tilde_star=torch.from_numpy(nu_tilde_star).double(),
                dynu_star=torch.from_numpy(dynu_star).double(),
                dyynu_star=torch.from_numpy(dyynu_star).double(),
                y_star=torch.from_numpy(y_star).double(),
            )
            .detach()
            .numpy()
        )

        mask = y_star > 0
        np.testing.assert_allclose(
            dnudt_star_torch[mask],
            dnudt_star_numpy[mask],
            rtol=1e-7,
            atol=1e-8,
        )
