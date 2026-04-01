"""
Rigorous comparison test between PyTorch (sa.py) and NumPy (channelrans1d.sa) implementations.

This test compares the unstable versions of the functions (without numerical stability modifications)
to verify mathematical equivalence.
"""

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "submods/ChannelRANS1D")
from channelrans1d.sa import SpalartAllmaras

from gonue.functions.sa import SpalartAllmaras_RHS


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

        Y = numpy_model.Y
        U = numpy_model.get_U_init()
        nu_tilde = numpy_model.get_nu_tilde_init()

        state = np.hstack([U, nu_tilde])
        dyU, dyyU, dynu, dyynu, dynuT = numpy_model.get_spatial_derivatives(
            state
        )

        return {
            "Y": Y,
            "U": U,
            "nu_tilde": nu_tilde,
            "dyU": dyU,
            "dyyU": dyyU,
            "dynu": dynu,
            "dyynu": dyynu,
            "dynuT": dynuT,
        }

    def test_get_nuT_exact_match(self, setup_models, setup_test_data):
        """get_nuT should be identical - same formula"""
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        nu_tilde = data["nu_tilde"]

        nuT_numpy = numpy_model.get_nuT(nu_tilde)
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        nuT_torch = torch_model.get_nuT(nu_tilde_torch).detach().numpy()

        np.testing.assert_allclose(
            nuT_torch,
            nuT_numpy,
            rtol=1e-10,
            atol=1e-14,
            err_msg="get_nuT should be identical",
        )

    def test_get_dUdt(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        U = data["U"]
        dyU = data["dyU"]
        dyyU = data["dyyU"]
        nu_tilde = data["nu_tilde"]
        dynuT = data["dynuT"]

        dUdt_numpy = numpy_model.get_dUdt(U, dyU, dyyU, nu_tilde, dynuT)

        dyU_torch = torch.from_numpy(dyU).double()
        dyyU_torch = torch.from_numpy(dyyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        dynuT_torch = torch.from_numpy(dynuT).double()

        dUdt_torch = (
            torch_model.get_dUdt(
                dyU=dyU_torch,
                dyyU=dyyU_torch,
                nu_tilde=nu_tilde_torch,
                dynuT=dynuT_torch,
            )
            .detach()
            .numpy()
        )

        mask = data["Y"] > 0
        np.testing.assert_allclose(
            dUdt_torch[mask], dUdt_numpy[mask], rtol=1e-8, atol=1e-12
        )

    def test_get_S_tilde(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        Y = data["Y"]

        Stilde_numpy = numpy_model.get_Stilde(dyU, nu_tilde)

        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        Y_torch = torch.from_numpy(Y).double()

        nuT = torch_model.get_nuT(nu_tilde_torch)
        S_tilde_torch = (
            dyU_torch
            + (-(nu_tilde_torch**2) / (torch_model.nu + nuT) + nu_tilde_torch)
            / (torch_model.kappa * Y_torch) ** 2
        )

        mask = Y > 0
        np.testing.assert_allclose(
            S_tilde_torch[mask].detach().numpy(),
            Stilde_numpy[mask],
            rtol=1e-10,
            atol=1e-14,
        )

    def test_get_Pnu_unstable(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        Y = data["Y"]
        cb1 = numpy_model.cb1

        Pnu_numpy = numpy_model.get_Pnu(dyU, nu_tilde)

        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        Y_torch = torch.from_numpy(Y).double()
        cb1_torch = torch.tensor(cb1).double()

        Pnu_torch = (
            torch_model.get_Pnu_unstable(
                cb1=cb1_torch,
                dyU=dyU_torch,
                nu_tilde=nu_tilde_torch,
                y=Y_torch,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            Pnu_torch[mask], Pnu_numpy[mask], rtol=1e-8, atol=1e-12
        )

    @pytest.mark.xfail(
        reason="Stable version intentionally differs from reference due to numerical stability modifications"
    )
    def test_get_Pnu_stable_differs(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        Y = data["Y"]
        cb1 = numpy_model.cb1

        Pnu_numpy = numpy_model.get_Pnu(dyU, nu_tilde)

        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        Y_torch = torch.from_numpy(Y).double()
        cb1_torch = torch.tensor(cb1).double()

        Pnu_torch = (
            torch_model.get_Pnu(
                cb1=cb1_torch,
                dyU=dyU_torch,
                nu_tilde=nu_tilde_torch,
                y=Y_torch,
                eps=eps,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            Pnu_torch[mask], Pnu_numpy[mask], rtol=1e-8, atol=1e-12
        )

    def test_get_Enu_unstable(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        Y = data["Y"]

        sigmav = numpy_model.sigmav
        cb1 = numpy_model.cb1
        cb2 = numpy_model.cb2
        cw2 = numpy_model.cw2
        cw3 = numpy_model.cw3

        Enu_numpy = numpy_model.get_Enu(dyU, nu_tilde)

        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        Y_torch = torch.from_numpy(Y).double()

        Enu_torch = (
            torch_model.get_Enu_unstable(
                sigmav=torch.tensor(sigmav).double(),
                cb1=torch.tensor(cb1).double(),
                cb2=torch.tensor(cb2).double(),
                cw2=torch.tensor(cw2).double(),
                cw3=torch.tensor(cw3).double(),
                dyU=dyU_torch,
                nu_tilde=nu_tilde_torch,
                y=Y_torch,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            Enu_torch[mask], Enu_numpy[mask], rtol=1e-6, atol=1e-8
        )

    @pytest.mark.xfail(
        reason="Stable version intentionally differs from reference due to numerical stability modifications"
    )
    def test_get_Enu_stable_differs(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        Y = data["Y"]

        sigmav = numpy_model.sigmav
        cb1 = numpy_model.cb1
        cb2 = numpy_model.cb2
        cw2 = numpy_model.cw2
        cw3 = numpy_model.cw3

        Enu_numpy = numpy_model.get_Enu(dyU, nu_tilde)

        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        Y_torch = torch.from_numpy(Y).double()

        Enu_torch = (
            torch_model.get_Enu(
                sigmav=torch.tensor(sigmav).double(),
                cb1=torch.tensor(cb1).double(),
                cb2=torch.tensor(cb2).double(),
                cw2=torch.tensor(cw2).double(),
                cw3=torch.tensor(cw3).double(),
                dyU=dyU_torch,
                nu_tilde=nu_tilde_torch,
                y=Y_torch,
                eps=eps,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            Enu_torch[mask], Enu_numpy[mask], rtol=1e-6, atol=1e-8
        )

    def test_get_dnudt_unstable(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        U = data["U"]
        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        dynu = data["dynu"]
        dyynu = data["dyynu"]
        Y = data["Y"]

        sigmav = numpy_model.sigmav
        cb1 = numpy_model.cb1
        cb2 = numpy_model.cb2
        cw2 = numpy_model.cw2
        cw3 = numpy_model.cw3

        dnudt_numpy = numpy_model.get_dnudt(U, dyU, nu_tilde, dynu, dyynu)

        U_torch = torch.from_numpy(U).double()
        dyU_torch = torch.from_numpy(dyU).double()
        nu_tilde_torch = torch.from_numpy(nu_tilde).double()
        dynu_torch = torch.from_numpy(dynu).double()
        dyynu_torch = torch.from_numpy(dyynu).double()
        Y_torch = torch.from_numpy(Y).double()

        dnudt_torch = (
            torch_model.get_dnudt_unstable(
                sigmav=torch.tensor(sigmav).double(),
                cb1=torch.tensor(cb1).double(),
                cb2=torch.tensor(cb2).double(),
                cw2=torch.tensor(cw2).double(),
                cw3=torch.tensor(cw3).double(),
                U=U_torch,
                dyU=dyU_torch,
                nu_tilde=nu_tilde_torch,
                dynu=dynu_torch,
                dyynu=dyynu_torch,
                y=Y_torch,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            dnudt_torch[mask], dnudt_numpy[mask], rtol=1e-6, atol=1e-8
        )

    @pytest.mark.xfail(
        reason="Stable version intentionally differs from reference due to numerical stability modifications"
    )
    def test_get_dnudt_stable_differs(self, setup_models, setup_test_data):
        torch_model, numpy_model, eps = setup_models
        data = setup_test_data

        U = data["U"]
        dyU = data["dyU"]
        nu_tilde = data["nu_tilde"]
        dynu = data["dynu"]
        dyynu = data["dyynu"]
        Y = data["Y"]

        sigmav = numpy_model.sigmav
        cb1 = numpy_model.cb1
        cb2 = numpy_model.cb2
        cw2 = numpy_model.cw2
        cw3 = numpy_model.cw3

        dnudt_numpy = numpy_model.get_dnudt(U, dyU, nu_tilde, dynu, dyynu)

        dnudt_torch = (
            torch_model.get_dnudt(
                sigmav=torch.tensor(sigmav).double(),
                cb1=torch.tensor(cb1).double(),
                cb2=torch.tensor(cb2).double(),
                cw2=torch.tensor(cw2).double(),
                cw3=torch.tensor(cw3).double(),
                U=torch.from_numpy(U).double(),
                dyU=torch.from_numpy(dyU).double(),
                nu_tilde=torch.from_numpy(nu_tilde).double(),
                dynu=torch.from_numpy(dynu).double(),
                dyynu=torch.from_numpy(dyynu).double(),
                y=torch.from_numpy(Y).double(),
                eps=eps,
            )
            .detach()
            .numpy()
        )

        mask = Y > 0
        np.testing.assert_allclose(
            dnudt_torch[mask], dnudt_numpy[mask], rtol=1e-6, atol=1e-8
        )
