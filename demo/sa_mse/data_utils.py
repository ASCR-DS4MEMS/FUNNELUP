import os
import pickle

import numpy as np
from prettyPlot.progressBar import print_progress_bar

from funnelup import logger


def from_param_to_surrogate_data(X_data):
    X_data = np.array(X_data).astype("float32")  # (N, 6, npoints)
    assert len(X_data.shape) == 3
    assert X_data.shape[1] == 5

    # Make data surrogate style
    for i in range(X_data.shape[1]):
        if i == 0:
            new_x_data = np.reshape(X_data[:, 0, :], (-1, 1))
        else:
            new_x_data = np.hstack(
                (new_x_data, np.reshape(X_data[:, i, :], (-1, 1)))
            )

    return new_x_data


def from_sol_der_dict_to_xy(
    sol_dict, der_dict, combined_sols, combined_ders, key, n_points
):

    y = sol_dict["y+"][1:]
    logy = np.log(y)
    logy_int = np.linspace(logy.min(), logy.max(), 100)
    y_int = np.exp(logy_int)
    u_int = np.interp(y_int, y, sol_dict["u+"][1:])
    dyU_int = np.interp(y_int, y, der_dict["dyU"][1:])
    nu_tilde_int = np.interp(y_int, y, der_dict["nu_tilde"][1:])
    dynu_int = np.interp(y_int, y, der_dict["dynu"][1:])
    dyynu_int = np.interp(y_int, y, der_dict["dyynu"][1:])

    sol_dict["y+"] = y_int
    sol_dict["u+"] = u_int
    der_dict["dyU"] = dyU_int
    der_dict["nu_tilde"] = nu_tilde_int
    der_dict["dynu"] = dynu_int
    der_dict["dyynu"] = dyynu_int
    try:
        assert sol_dict["y+"].max() < 1e5
        assert sol_dict["y+"].min() > 0
        assert sol_dict["u+"].max() < 100
        assert sol_dict["u+"].min() > 0
    except Exception as err:
        return None, None
    # sol_dict["y+"] = sol_dict["y+"][1:200]
    # sol_dict["u+"] = sol_dict["u+"][1:200]
    # der_dict["dyU"] = der_dict["dyU"][1:200]
    # der_dict["nu_tilde"] = der_dict["nu_tilde"][1:200]
    # der_dict["dynu"] = der_dict["dynu"][1:200]
    # der_dict["dyynu"] = der_dict["dyynu"][1:200]
    # try:
    #    assert sol_dict["y+"].max()<1e5
    #    assert sol_dict["y+"].min()>0
    #    assert sol_dict["u+"].max()<100
    #    assert sol_dict["u+"].min()>0
    # except Exception as err:
    #    return None, None

    x = np.reshape(der_dict["dyU"], (1, -1))
    x = np.vstack((x, np.reshape(der_dict["nu_tilde"], (1, -1))))
    x = np.vstack((x, np.reshape(sol_dict["y+"], (1, -1))))
    x = np.vstack((x, np.reshape(der_dict["dynu"], (1, -1))))
    x = np.vstack((x, np.reshape(der_dict["dyynu"], (1, -1))))
    y = combined_sols[key]["params"]
    assert y == combined_ders[key]["params"]
    return x, y


def from_combined_sols_ders_to_data(
    combined_sols, combined_ders, key, n_points
):
    sol_dict = combined_sols[key]["sol"]
    der_dict = combined_ders[key]["derivatives"]
    x, y = from_sol_der_dict_to_xy(
        sol_dict, der_dict, combined_sols, combined_ders, key, n_points
    )
    return x, y


def assemble_data(
    sols_pickle_filename,
    ders_pickle_filename,
    n_points=768,
    save_data=True,
    save_path=".",
):

    logger.info("Assembling raw dataset")
    with open(sols_pickle_filename, "rb") as f:
        combined_sols = pickle.load(f)
    with open(ders_pickle_filename, "rb") as f:
        combined_ders = pickle.load(f)

    list_sols_files = list(combined_sols.keys())
    list_sols_files.sort()
    n_sol_files = len(list_sols_files)
    assert n_sol_files > 1
    list_ders_files = list(combined_ders.keys())
    list_ders_files.sort()
    n_ders_files = len(list_ders_files)
    assert n_ders_files > 1
    assert n_ders_files == n_sol_files
    assert list_sols_files == list_ders_files

    print_progress_bar(
        0,
        n_sol_files,
        prefix=f"Create DS File 0 / {n_sol_files} ",
        suffix="Complete",
        length=50,
    )

    X_data = []
    Y_data = []
    for ifile, file in enumerate(list_sols_files):
        x, y = from_combined_sols_ders_to_data(
            combined_sols, combined_ders, file, n_points
        )
        if x is not None or y is not None:
            X_data.append(x)
            Y_data.append(y)
        print_progress_bar(
            ifile + 1,
            n_sol_files,
            prefix=f"Create DS File {ifile+1} / {n_sol_files} ",
            suffix="Complete",
            length=50,
        )

    X_data = np.array(X_data).astype("float32")
    Y_data = np.array(Y_data).astype("float32")
    new_x_data = from_param_to_surrogate_data(X_data)

    if save_data:
        np.savez(
            assembled_data_filename,
            X_data=new_x_data,
        )

    return new_x_data
