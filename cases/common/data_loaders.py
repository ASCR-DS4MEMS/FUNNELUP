import numpy as np
import torch

from funnelup import logger


def make_data_loader(
    feature_parameters: np.ndarray, batch_size: int, shuffle: bool
) -> torch.utils.data.DataLoader:
    """Data loader of feature parameters.

    Parameters
    ----------
    feature_parameters : np.ndarray
        Features, shape (n_points, n_s).
    batch_size : int
        Batch size.
    shuffle : bool
        True for training, False for testing.

    Returns
    -------
    data_loader : torch.utils.data.DataLoader
        Loader of float32 feature batches.
    """
    n_points = feature_parameters.shape[0]
    if shuffle and batch_size > n_points:
        # A training loader drops its last incomplete batch: cap the batch
        # size so that small feature sets still give one (full) batch
        logger.info(f"\tBatch size {batch_size} capped to {n_points} points")
        batch_size = n_points
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(feature_parameters).float()
    )
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle
    )
    return data_loader
