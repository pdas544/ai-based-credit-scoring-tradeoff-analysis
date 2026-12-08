"""Shared imports, constants, and helper functions for the credit scoring project."""

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, MinMaxScaler

# Reproducibility
SEED = 42
np.random.seed(SEED)

# Per-dataset log-transform columns (right-skewed financial features)
LOG_COLS = {
    "heloc": [],
    "german": [],
    "lending_club": ["annual_inc", "revol_bal", "loan_amnt"],
}

# LGD / EAD assumptions per dataset (for Expected Credit Loss)
LGD_EAD_ASSUMPTIONS = {
    "heloc": {"lgd": 0.45, "ead": 1.0},
    "german": {"lgd": 1.0, "ead": 1.0},
    "lending_club": {"lgd": 0.85, "ead": 1.0},
}


def safe_feature_names(cols):
    """Sanitize one-hot column names so XGBoost/LightGBM accept them.

    XGBoost/LightGBM reject feature names containing `[`, `]`, `<`, `>`, `/`, `:`,
    spaces, and other special characters. This function replaces any non-alphanumeric
    character (except underscore) with `_` and ensures uniqueness.
    """
    seen, out = set(), []
    for c in cols:
        s = re.sub(r"[^0-9A-Za-z_]+", "_", str(c)).strip("_")
        if not s:
            s = "f"
        base, i = s, 1
        while s in seen:
            s = f"{base}_{i}"
            i += 1
        seen.add(s)
        out.append(s)
    return out


def get_scale_cols(df, target_col="target", protected_col=None, log_cols=None):
    """Return (scale_cols, log_cols_applied) excluding target, protected, and binary columns."""
    df = df.copy()
    if log_cols:
        for col in log_cols:
            if col in df.columns:
                df[col] = np.log1p(np.maximum(0, df[col]))
    exclude_cols = [target_col] + ([protected_col] if isinstance(protected_col, str) else list(protected_col or []))
    binary_cols = [c for c in df.columns if df[c].nunique() <= 2]
    scale_cols = [c for c in df.columns if c not in exclude_cols + binary_cols]
    return scale_cols, log_cols or []