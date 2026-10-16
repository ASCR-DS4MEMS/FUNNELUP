import os
import pickle

import numpy as np
import torch
import torch.nn as nn
from prettyPlot.progressBar import print_progress_bar
from sklearn import preprocessing
from sklearn.model_selection import train_test_split

from funnelup import logger


class CustomScaler:
    def __init__(self):
        self.means = None
        self.stds = None
        self.fitted = False

    def transform(self, data):
        assert self.fitted
        assert len(data.shape) == len(self.means.shape)
        assert len(data.shape) == len(self.stds.shape)
        transformed_data = (data - self.means) / self.stds
        assert transformed_data.shape == data.shape
        return transformed_data

    def inverse_transform(self, transformed_data):
        assert self.fitted
        assert len(transformed_data.shape) == len(self.means.shape)
        assert len(transformed_data.shape) == len(self.stds.shape)
        data = transformed_data * self.stds + self.means
        assert transformed_data.shape == data.shape
        return data

    def fit(self, data_train):
        self.means = np.mean(data_train, axis=0, keepdims=True)
        self.stds = np.std(data_train, axis=0, keepdims=True)
        # print(data_train.shape)
        # print(self.means)
        # print(self.stds)
        # breakpoint()
        self.fitted = True


def split_dataset_from_np(
    np_data: np.ndarray[np.float32] | None = None,
    np_data_label: np.ndarray[np.float32] | None = None,
    test_split: float = 0.1,
    save: bool = True,
    save_path: str = ".",
):

    # If data is already splitted, don't do it again
    data_split_filename = os.path.join(save_path, "data_split.npz")
    if os.path.isfile(data_split_filename):
        logger.warning("Data already splitted, loading it only")
        tmp = np.load(data_split_filename)
        return (
            tmp["X_train"],
            tmp["Y_train"],
            tmp["X_test"],
            tmp["Y_test"],
        )

    logger.info(
        f"Splitting the data with train/test split ({1-test_split:.2f}/{test_split:.2f})"
    )

    assert np_data is not None
    assert np_data_label is not None
    assert test_split >= 0

    # Split in train and test
    X_train, X_test, Y_train, Y_test = train_test_split(
        np_data, np_data_label, test_size=test_split, shuffle=True
    )

    if save:
        logger.info(f"Saving data at {data_split_filename}")
        np.savez(
            data_split_filename,
            X_train=X_train.astype("float32"),
            Y_train=Y_train.astype("float32"),
            X_test=X_test.astype("float32"),
            Y_test=Y_test.astype("float32"),
        )

    return (
        X_train.astype("float32"),
        Y_train.astype("float32"),
        X_test.astype("float32"),
        Y_test.astype("float32"),
    )


def scale_dataset_from_np(
    np_data_train: np.ndarray[np.float32] | None = None,
    np_data_train_label: np.ndarray[np.float32] | None = None,
    np_data_test: np.ndarray[np.float32] | None = None,
    np_data_test_label: np.ndarray[np.float32] | None = None,
    save: bool = True,
    save_path: str = ".",
    scale_in=True,
    scale_out=True,
):

    # If data is already scaled, don't do it again
    do_scale = False
    data_scaled_filename = os.path.join(save_path, "data_scaled.npz")
    scaler_in_filename = os.path.join(save_path, "scaler_in.pkl")
    scaler_out_filename = os.path.join(save_path, "scaler_out.pkl")

    if scale_in and os.path.isfile(scaler_in_filename):
        with open(scaler_in_filename, "rb") as f:
            scaler_in = pickle.load(f)
    elif scale_in is False:
        scaler_in = None
    else:
        do_scale = True

    if scale_out and os.path.isfile(scaler_out_filename):
        with open(scaler_out_filename, "rb") as f:
            scaler_out = pickle.load(f)
    elif scale_out is False:
        scaler_out = None
    else:
        do_scale = True

    if (not do_scale) and os.path.isfile(data_scaled_filename):
        logger.warning("Data already scaled, loading it only")
        tmp = np.load(data_scaled_filename)
        return (
            tmp["X_train"],
            tmp["Y_train"],
            tmp["X_test"],
            tmp["Y_test"],
            scaler_in,
            scaler_out,
        )

    # Not scaled data found, do the scaling
    assert np_data_train is not None
    assert np_data_test is not None
    assert np_data_train_label is not None
    assert np_data_test_label is not None
    if scale_in:
        scaler_in = CustomScaler()
        scaler_in.fit(np_data_train)
        X_train_scaled = scaler_in.transform(np_data_train)
        X_test_scaled = scaler_in.transform(np_data_test)
        # X_train_scaled = np_data_train
        # X_test_scaled = np_data_test
    else:
        scaler_in = None
        X_train_scaled = np_data_train
        X_test_scaled = np_data_test

    if scale_out:
        scaler_out = CustomScaler()
        scaler_out.fit(np_data_train_label)
        Y_train_scaled = scaler_out.transform(np_data_train_label)
        Y_test_scaled = scaler_out.transform(np_data_test_label)
        # Y_train_scaled = np_data_train_label
        # Y_test_scaled = np_data_test_label
    else:
        scaler_out = None
        Y_train_scaled = np_data_train_label
        Y_test_scaled = np_data_test_label

    # Save
    if save:
        np.savez(
            data_scaled_filename,
            X_train=X_train_scaled.astype("float32"),
            Y_train=Y_train_scaled.astype("float32"),
            X_test=X_test_scaled.astype("float32"),
            Y_test=Y_test_scaled.astype("float32"),
        )
        if scale_in:
            with open(scaler_in_filename, "wb") as f:
                pickle.dump(scaler_in, f)
        if scale_out:
            with open(scaler_out_filename, "wb") as f:
                pickle.dump(scaler_out, f)

    return (
        X_train_scaled.astype("float32"),
        Y_train_scaled.astype("float32"),
        X_test_scaled.astype("float32"),
        Y_test_scaled.astype("float32"),
        scaler_in,
        scaler_out,
    )


def make_dataset_from_np(
    batch_size: int = 16,
    shuffle: bool = True,
    np_data: np.ndarray[np.float32] | None = None,
    np_data_label: np.ndarray[np.float32] | None = None,
    test_split: float = 0.1,
    save_path: str = ".",
    scale_in: bool = True,
    scale_out: bool = True,
):

    # First : split
    X_train, Y_train, X_test, Y_test = split_dataset_from_np(
        np_data=np_data,
        np_data_label=np_data_label,
        test_split=test_split,
        save=True,
        save_path=save_path,
    )

    # Second : scale
    (
        X_train_scaled,
        Y_train_scaled,
        X_test_scaled,
        Y_test_scaled,
        scaler_in,
        scaler_out,
    ) = scale_dataset_from_np(
        X_train,
        Y_train,
        X_test,
        Y_test,
        save=True,
        save_path=save_path,
        scale_in=scale_in,
        scale_out=scale_out,
    )

    # Third: make datasets
    train_data_X = torch.from_numpy(X_train_scaled)
    train_data_Y = torch.from_numpy(Y_train_scaled)
    train_dataset = torch.utils.data.TensorDataset(train_data_X, train_data_Y)
    logger.info(f"Train on {train_data_X.shape[0]} samples")

    test_data_X = torch.from_numpy(X_test_scaled)
    test_data_Y = torch.from_numpy(Y_test_scaled)
    test_dataset = torch.utils.data.TensorDataset(test_data_X, test_data_Y)
    logger.info(f"Test on {test_data_X.shape[0]} samples")

    # Make into a DataLoader
    train_data_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
    )
    test_data_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )

    return (
        train_data_loader,
        test_data_loader,
        scaler_in,
        scaler_out,
    )
