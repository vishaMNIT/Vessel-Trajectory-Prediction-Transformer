import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _build_column_names(n_in, n_out, n_vars):
    column_names = []
    for i in range(n_in, 0, -1):
        for j in range(n_vars):
            column_names.append(f'var{j+1}(t-{i})')
    for i in range(0, n_out):
        for j in range(n_vars):
            if i == 0:
                column_names.append(f'var{j+1}(t)')
            else:
                column_names.append(f'var{j+1}(t+{i})')
    return column_names


def series_to_supervised(data, indexes, n_in, n_out, dropnan=True):
    """
    Vectorized replacement for the original implementation.

    The original version called `group.iloc[i-n_in:i]` / `group.iloc[i:i+n_out]`
    inside a per-row Python loop across the *entire* dataset (hundreds of
    thousands of rows) - each call carrying pandas' per-access overhead. On a
    dataset this size that loop is the actual reason preprocessing "hangs" and
    eats RAM before training/GPU is even reached; it is not a GPU/model-size
    problem. This version builds all sliding windows for a trajectory in one
    vectorized numpy call (`sliding_window_view`) instead of looping row by
    row. Output values, column names, and dropna behavior are unchanged.
    """
    data = np.asarray(data, dtype=np.float64)
    n_vars = data.shape[1]
    window_len = n_in + n_out

    column_names = _build_column_names(n_in, n_out, n_vars)

    all_rows = []
    for index in range(1, len(indexes)):
        group = data[indexes[index - 1]:indexes[index]]
        L = group.shape[0]

        # Skip groups with insufficient rows (same condition as original)
        if L <= n_in + n_out - 1:
            continue

        # windows.shape -> (L - window_len + 1, n_vars, window_len)
        windows = sliding_window_view(group, window_shape=window_len, axis=0)
        # -> (num_windows, window_len, n_vars), so flattening each window
        # row-major reproduces `group.iloc[a:b].values.flatten()` exactly.
        windows = np.moveaxis(windows, -1, 1)
        flat = windows.reshape(windows.shape[0], window_len * n_vars)
        all_rows.append(flat)

    if not all_rows:
        return pd.DataFrame(columns=column_names)

    out = np.concatenate(all_rows, axis=0)
    agg = pd.DataFrame(out, columns=column_names)

    if dropnan:
        agg.dropna(inplace=True)

    return agg
