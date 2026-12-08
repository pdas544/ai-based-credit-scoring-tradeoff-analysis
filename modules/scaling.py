"""Per-fold scaling utilities (no data leakage).

Fit RobustScaler + MinMaxScaler on the training fold only, then transform both
train and validation folds. This prevents information leakage from validation
into training that occurs when scaling is fit on the full dataset before folds.
"""

import numpy as np
from sklearn.preprocessing import RobustScaler, MinMaxScaler

from .utils import get_scale_cols


def fit_scaler(df, target_col="target", protected_col=None, log_cols=None):
    """Fit RobustScaler + MinMaxScaler on df's scale columns.

    Returns (robust_scaler, minmax_scaler, scale_cols). The scalers are fitted
    only on the provided dataframe (intended to be a training fold).
    """
    df = df.copy()
    scale_cols, log_cols_applied = get_scale_cols(df, target_col, protected_col, log_cols)

    if log_cols_applied:
        for col in log_cols_applied:
            if col in df.columns:
                df[col] = np.log1p(np.maximum(0, df[col]))

    robust = RobustScaler()
    minmax = MinMaxScaler()
    robust.fit(df[scale_cols])
    minmax.fit(robust.transform(df[scale_cols]))
    return robust, minmax, scale_cols


def transform_scaler(df, scale_cols, robust, minmax, log_cols=None):
    """Transform df using pre-fitted scalers. Returns a transformed copy."""
    df = df.copy()
    if log_cols:
        for col in log_cols:
            if col in df.columns:
                df[col] = np.log1p(np.maximum(0, df[col]))
    scaled = minmax.transform(robust.transform(df[scale_cols]))
    df[scale_cols] = scaled
    return df