"""Dataset loading and preprocessing for credit scoring benchmarks."""

import os
import re
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from .utils import SEED, LOG_COLS


# ── Lending Club protected-state proxy ──────────────────────────────────────
MAJORITY_MINORITY_STATES = ["CA", "TX", "NM", "NV", "HI", "MD", "DC"]
LC_PROTECTED = ["protected_state", "protected_cr_age"]


def _one_hot(df, cat_cols):
    """One-hot encode categorical columns, dropping first category to avoid collinearity."""
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
    return pd.DataFrame(
        ohe.fit_transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=df.index,
    )


def create_joint_stratified_folds(df, target_col="target", protected_col="protected_age", n_splits=5):
    """Create 5-Fold Stratified splits preserving both target AND protected group balance.

    Returns df with 'fold' column added (0..n_splits-1).
    """
    df = df.copy()
    key_cols = [target_col] + ([protected_col] if isinstance(protected_col, str) else list(protected_col or []))
    missing = [c for c in key_cols if c not in df.columns]
    assert not missing, f"Missing columns {missing}; pass the preprocessed dataframe"
    assert df[key_cols].notna().all().all(), "Target/protected columns contain NaN"

    # Composite stratification key: Target (+ Protected when available)
    df["strat_key"] = df[key_cols].astype(str).agg("_".join, axis=1)

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_ids = np.full(len(df), -1, dtype=int)

    X = df.drop(columns=["strat_key"])
    y_strat = df["strat_key"]

    # split() yields positional indices, so assign positionally (index-safe)
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_strat)):
        fold_ids[val_idx] = fold
    df["fold"] = fold_ids

    df = df.drop(columns=["strat_key"])
    return df


def generate_table(datasets_metadata):
    """Generates publication-ready Table 1 summarizing raw vs. processed datasets."""
    table_data = []

    for meta in datasets_metadata:
        df_raw = meta["raw_df"]
        df_processed = meta["processed_df"]
        target_col = meta["target_col"]
        protected_col = meta["protected_col"]

        raw_n = len(df_raw)
        # exclude target, fold and the protected attribute (if any)
        n_protected = 1 if isinstance(protected_col, str) else len(protected_col or [])
        proc_features = df_processed.shape[1] - 2 - n_protected

        default_rate = df_processed[target_col].mean() * 100

        base = {
            "Dataset Name": meta["name"],
            "Raw Sample (N)": f"{raw_n:,}",
            "Processed Features": proc_features,
            "Default Rate (%)": f"{default_rate:.2f}%",
        }

        # One row per protected attribute; protected_name may be a str or a {column: label} dict
        cols = [protected_col] if isinstance(protected_col, str) else list(protected_col or [])
        names = meta["protected_name"]
        if not cols:
            table_data.append({**base, "Protected Attribute": names,
                               "Protected Group (n, %)": "–",
                               "Default Rate Protected (%)": "–",
                               "Default Rate Non-protected (%)": "–"})
            continue
        for col in cols:
            label = names.get(col, col) if isinstance(names, dict) else names
            grp = df_processed[col] == 1
            table_data.append({**base, "Protected Attribute": label,
                               "Protected Group (n, %)": f"{grp.sum():,} ({grp.mean() * 100:.1f}%)",
                               "Default Rate Protected (%)": f"{df_processed.loc[grp, target_col].mean() * 100:.2f}%",
                               "Default Rate Non-protected (%)": f"{df_processed.loc[~grp, target_col].mean() * 100:.2f}%"})

    summary_df = pd.DataFrame(table_data)
    return summary_df


def get_xay(name, unaware=False):
    """Return X, A, y, folds for a given dataset name.

    Parameters
    ----------
    name : str
        One of 'heloc', 'german', 'lending_club'
    unaware : bool
        If True, drop protected columns and proxies from X.

    Returns
    -------
    X : pd.DataFrame
    A : pd.Series or None
    y : pd.Series
    folds : pd.Series
    mutable : list of feature names not in immutable set
    """
    from .utils import SEED

    from .models import DATASET_CONFIG

    cfg = DATASET_CONFIG[name]
    df = cfg["df"]
    drop = ["target", "fold"] + list(cfg["protected"]) + (cfg["proxies"] if unaware else [])
    X = df.drop(columns=[c for c in drop if c in df.columns])
    A = df[list(cfg["protected"])] if cfg["protected"] else None
    y = df["target"]
    folds = df["fold"]

    # Match immutable columns (handles trailing _ prefixes)
    def _match(cols, names):
        return [c for c in cols if any(c == n or (n.endswith("_") and c.startswith(n)) for n in names)]

    mutable = [c for c in X.columns if c not in _match(X.columns, cfg["immutable"])]
    return X, A, y, folds, mutable


def _one_hot(df, cat_cols):
    """One-hot encode categorical columns, dropping first category to avoid collinearity."""
    ohe = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
    return pd.DataFrame(
        ohe.fit_transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=df.index,
    )


# ── HELOC ──────────────────────────────────────────────────────────────────
def load_heloc(path="data/heloc_dataset_v1.csv"):
    """Load and preprocess the FICO HELOC dataset.

    Returns a processed DataFrame with target encoded (0=Good, 1=Bad),
    special bureau codes handled as indicator flags + median imputation,
    but NO scaling and NO folds (those are applied per-fold in models/).
    """
    df = pd.read_csv(path)
    target_col = "RiskPerformance"
    df["target"] = df[target_col].map({"Bad": 1, "Good": 0})
    df = df.drop(columns=[target_col])

    feature_cols = [c for c in df.columns if c != "target"]

    # Isolate special bureau codes into binary indicators
    for code, flag_name in [(-9, "flag_no_record"), (-8, "flag_no_usable_record"), (-7, "flag_cond_not_satisfied")]:
        for col in feature_cols:
            if (df[col] == code).any():
                df[f"{col}_{flag_name}"] = (df[col] == code).astype(int)

    # Replace negative bureau codes with NaN for median imputation
    df[feature_cols] = df[feature_cols].map(lambda x: np.nan if x < 0 else x)

    # Median imputation
    imputer = SimpleImputer(strategy="median")
    df[feature_cols] = imputer.fit_transform(df[feature_cols])

    return df


# ── German Credit (South German Credit) ─────────────────────────────────────
def load_german_credit(asc_path="german_credit_main/SouthGermanCredit.asc",
                       codetable_path="german_credit_main/codetable.txt",
                       young_age_threshold=25):
    """Load and preprocess the German Credit dataset.

    Reads the raw ASCII file, decodes labels via codetable.txt, encodes the target
    (0=Good/creditworthy, 1=Bad/default), and creates the protected attribute
    `protected_age` = (age < young_age_threshold).
    """
    df = pd.read_csv(asc_path, sep=r"\s+", encoding="latin-1")

    # Build German→English column mapping from codetable.txt
    var_pattern = re.compile(r"\$`(\w+)\s*=\s*(\w+)`")
    german_to_english = {}
    with open(codetable_path, "r", encoding="latin-1") as f:
        german_to_english = dict(m.groups() for m in map(var_pattern.search, f) if m)

    rename_map = {de: en for de, en in german_to_english.items() if de in df.columns}
    df = df.rename(columns=rename_map)

    # Encode target
    def _encode_risk(s):
        values = set(s.dropna().unique())
        if values <= {0, 1}:
            return s.map({1: 0, 0: 1})
        if values <= {1, 2}:
            return s.map({1: 0, 2: 1})
        raise ValueError(f"Unexpected credit risk codes: {sorted(values)}")

    if "credit_risk" in df.columns:
        df["target"] = _encode_risk(df["credit_risk"])
        df = df.drop(columns=["credit_risk"])
    elif "target" not in df.columns:
        df["target"] = _encode_risk(df.iloc[:, -1])
    assert df["target"].notna().all(), "Target contains NaN after encoding"

    # One-hot encode categorical columns (do NOT add protected_age here —
    # keep the raw dataset pristine at 21 cols; protected_age is added
    # separately in the notebook preprocessing step)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols + ["target"]]
    ohe_encoded = _one_hot(df, cat_cols)

    df_processed = pd.concat([df[num_cols + ["target"]], ohe_encoded], axis=1)
    return df_processed


# ── Lending Club ────────────────────────────────────────────────────────────
def load_lending_club(path="data/lending_club_v1.csv",
                      sample_size=100_000,
                      protected_states=MAJORITY_MINORITY_STATES,
                      young_history_years=10):
    """Load and preprocess the Lending Club dataset.

    Returns a processed DataFrame with target encoded (0=Paid, 1=Default),
    protected-state proxy, credit-history-age proxy, and median imputation.
    Scaling and folds are applied per-fold in models/.
    """
    df = pd.read_csv(path)

    # Target
    df["target"] = df["loan_status"].isin(["Charged Off", "Default", "Late (31-120 days)"]).astype(int)
    df = df.drop(columns=["loan_status"])

    # State-based protected proxy
    state = df["address"].str.extract(r"([A-Z]{2})\s+\d{5}\s*$")[0]
    df = df[~state.isin(["AA", "AE", "AP"]) & state.notna()].copy()
    df["protected_state"] = state.loc[df.index].isin(protected_states).astype(int)

    # Drop high-cardinality / lender-assigned columns
    df = df.drop(columns=["emp_title", "title", "address", "grade", "sub_grade", "int_rate"], errors="ignore")

    # Date strings → numeric years
    df["earliest_cr_year"] = pd.to_numeric(df["earliest_cr_line"].str[-4:])
    df["issue_year"] = pd.to_numeric(df["issue_d"].str[-4:])
    df["protected_cr_age"] = ((df["issue_year"] - df["earliest_cr_year"]) < young_history_years).astype(int)
    df = df.drop(columns=["earliest_cr_line", "issue_d"])

    # Missingness indicators
    for col in ["emp_length", "mort_acc"]:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    # Drop rows with missing revol_util / pub_rec_bankruptcies
    df = df.dropna(subset=["revol_util", "pub_rec_bankruptcies"])

    # Stratified subsample on target × protected groups
    if sample_size and sample_size < len(df):
        df = (df.groupby(["target", "protected_state", "protected_cr_age"], group_keys=False)
                .sample(frac=sample_size / len(df), random_state=SEED))
    df = df.reset_index(drop=True)

    # Median-impute numerics, label missing categoricals as 'Unknown'
    num_cols = df.select_dtypes(include=[np.number]).columns.difference(["target", "protected_state", "protected_cr_age"]).tolist()
    df[num_cols] = SimpleImputer(strategy="median").fit_transform(df[num_cols])

    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    ohe_encoded = _one_hot(df, cat_cols)
    num_cols = num_cols  # already computed above

    df_processed = pd.concat([df[num_cols + ["target", "protected_state", "protected_cr_age"]], ohe_encoded], axis=1)
    return df_processed