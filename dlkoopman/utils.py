"""Utilities"""


import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

__pdoc__ = {
    'stable_svd': False,
    'tensorize': False,
    'scale': False,
    'shift': False,
    'extract_item': False,
    'moving_avg': False,
    'is_torch_2': False
}


def _safe_inverse(x, epsilon=1e-12):
    pass

class _SVD(torch.autograd.Function):
    @staticmethod
    def forward(self, A):
        pass

    @staticmethod
    def backward(self, dU, dS, dV):
        pass

def stable_svd(x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable Singular Value Decomposition (courtesy [this](https://github.com/wangleiphy/tensorgrad/blob/master/tensornets/adlib/svd.py), in response to [this](https://github.com/google/jax/issues/2311#issuecomment-984131512)) alternative to [`torch.linalg.svd`](https://pytorch.org/docs/stable/generated/torch.linalg.svd.html), which may encounter NaNs in gradients.

    The other solution is to zero out the NaN gradients as described [here](https://github.com/tensorflow/tensorflow/issues/17476#issue-302663705), however, we don't use this technique.

    ## Parameters
    **x** (*torch.Tensor*) - Matrix whose SVD will be computed. Assume shape to be (m,n).

    ## Returns
    - **U** (*torch.Tensor, shape=(m, min(m,n))*)
    - **Sigma** (*torch.Tensor, shape=(min(m,n),)*)
    - **V** (*torch.Tensor, shape=(n, min(m,n))*)
    """
    pass


def plot_stats(model, perfs=['pred_anae'], start_epoch=1, fontsize=12):
    """Plot stats from a model.

    ## Parameters
    - **model** (*StatePred* or *TrajPred*) - A model with `stats` populated.

    - **perfs** (*list[str]*) - Which performance variables from `stats` to plot. For each variable, training data and validation data stats are plotted vs epochs, and the title of the plot is the test data stats value. Options for variables are:
        - `'recon_loss'`
        - `'lin_loss'`
        - `'pred_loss'`
        - `'total_loss'`
        - `'recon_anae'`
        - `'lin_anae'`
        - `'pred_anae'`
    
    - **start_epoch** (*int*) - Start plotting from this epoch. Setting this to higher than 1 may be useful when the first few epochs have weird values that skew the y axis scale.

    - **fontsize** (*int*) - Font size of plot title. Other font sizes are automatically adjusted relative to this.

    ## Effects
    Creates plots for each `perf` and saves their png file(s) to `"./plot_<model.uuid>_<perf>.png"`.
    """
    pass


def set_seed(seed):
    """Set a random seed to make results reproducible.

    ## Parameters
    **seed** (*int*) - The seed to be set.

    ## Effects
    Sets the random seed to `seed`.
    """
    pass


def tensorize(arg, dtype, device) -> Any:
    pass

def scale(arg, scale) -> Any:
    pass

def shift(arg, shift) -> Any:
    pass


def extract_item(v) -> Any:
    """ Given input, return its `.item()` if it can be extracted, otherwise return input. """
    pass


def moving_avg(inp, window_size = 3):
    """Compute moving average of the elements of an ordered iterable.

    ## Parameters
    **inp** (*Ordered Array, e.g. list, tuple*) - Input ordered iterable.
    **window_size** (*int*) - How many elements to consider in each moving average.

    ## Return
    out (*Ordered Array, same type as input*) - Moving averaged elements of `inp`.

    Throws a `ValueError` if `window_size` > `len(inp)`.

    ## Example
    ```python
    inp = [1,2,3,5,7]
    out = moving_avg(inp, 3)
    # out = [2, 10/3, 5]
    ```
    """
    pass


def is_torch_2() -> bool:
    """
    Check if the major version of torch being used is 2 or not.
    Return False if major version cannot be determined.
    """
    try:
        return int(torch.__version__[0]) == 2
    except ValueError:
        return False
