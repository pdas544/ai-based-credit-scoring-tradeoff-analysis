"""Model training for credit scoring benchmarks.

Provides a generic `train_model` function that handles Logistic Regression,
XGBoost, LightGBM, and MLP with class-imbalance handling and per-fold scaling.

All models use class imbalance handling:
- Logistic Regression: class_weight='balanced'
- XGBoost: scale_pos_weight = n_neg / n_pos
- LightGBM: class_weight='balanced'
- MLP: sample_weight via compute_sample_weight('balanced')
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

import xgboost as xgb
import lightgbm as lgb

from .utils import LOG_COLS, safe_feature_names, SEED
from .scaling import fit_scaler, transform_scaler


# Per-dataset experiment config: one dataframe per dataset, X/A/y selected per experiment
DATASET_CONFIG = {
    "heloc": {
        "df": None,  # set at runtime by notebook
        "protected": [],
        "proxies": [],
        "immutable": ["MSinceOldestTradeOpen", "AverageMInFile", "MaxDelqEver",
                      "NumTrades60Ever2DerogPubRec", "NumTrades90Ever2DerogPubRec"],
        "young_threshold": None,
    },
    "german": {
        "df": None,
        "protected": ["protected_age"],
        "proxies": ["age"],
        "immutable": ["age", "personal_status_sex_", "foreign_worker_", "credit_history_"],
        "young_threshold": ("young_age_threshold", [25, 30, 35]),
    },
    "lending_club": {
        "df": None,
        "protected": ["protected_state", "protected_cr_age"],
        "proxies": ["earliest_cr_year", "issue_year"],
        "immutable": ["earliest_cr_year", "issue_year", "protected_", "application_type_"],
        "young_threshold": ("young_history_years", [5, 10, 15]),
    },
}


def _match(cols, names):
    """Match column names with prefix patterns (trailing _ means prefix match)."""
    return [c for c in cols if any(c == n or (n.endswith("_") and c.startswith(n)) for n in names)]


def set_dataset_config(name, df):
    """Set the dataframe for a dataset config entry."""
    if name not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset {name}")
    DATASET_CONFIG[name]["df"] = df


def train_model(X, y, fold_series, label, model_kind="lr", class_weight="balanced"):
    """Train a model on joint stratified folds with per-fold scaling (no leakage).

    Parameters
    ----------
    X : pd.DataFrame
        Feature dataframe (will have column names sanitized for XGB/LGBM).
    y : pd.Series or array-like
        Target labels (0/1).
    fold_series : pd.Series
        Fold assignment (0..n_folds-1) for each row.
    label : str
        Display label for printed results.
    model_kind : str
        One of 'lr', 'xgb', 'lgb', 'mlp'.
    class_weight : str or None
        Imbalance handling (passed to model where applicable).

    Returns
    -------
    accs, aucs, f1s, baccs, ece, brier : lists/floats
        Per-fold metrics and out-of-fold calibration metrics.
    """
    folds = np.sort(np.unique(np.asarray(fold_series)))
    X.columns = safe_feature_names(X.columns)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    accs, aucs, f1s, baccs = [], [], [], []
    oof_probas, oof_labels = [], []

    log_cols = LOG_COLS.get("lending_club" if "lending" in label.lower() else
                            "german" if "german" in label.lower() else
                            "heloc", [])

    for k in folds:
        tr_mask = fold_series != k
        te_mask = fold_series == k

        # Per-fold scaling — fit on train, transform both
        robust, minmax, scale_cols = fit_scaler(X[tr_mask], log_cols=log_cols)
        X_tr = transform_scaler(X[tr_mask].copy(), scale_cols, robust, minmax, log_cols)
        X_te = transform_scaler(X[te_mask].copy(), scale_cols, robust, minmax, log_cols)

        # Instantiate model
        if model_kind == "lr":
            model = LogisticRegression(max_iter=1000, random_state=SEED, class_weight=class_weight)
        elif model_kind == "xgb":
            model = xgb.XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                scale_pos_weight=scale_pos_weight, random_state=SEED,
                n_jobs=-1, eval_metric="logloss",
            )
        elif model_kind == "lgb":
            model = lgb.LGBMClassifier(
                n_estimators=100, num_leaves=31, learning_rate=0.1,
                class_weight="balanced", random_state=SEED,
                n_jobs=-1, verbosity=-1,
            )
        elif model_kind == "mlp":
            model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32), activation="relu",
                solver="adam", alpha=0.001, batch_size="auto",
                learning_rate="constant", max_iter=300,
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=10, random_state=SEED,
            )
        else:
            raise ValueError(f"Unknown model kind: {model_kind}")

        # Fit (MLP uses sample_weight instead of class_weight)
        if model_kind == "mlp":
            sw = compute_sample_weight(class_weight="balanced", y=y[tr_mask])
            model.fit(X_tr, y[tr_mask], sample_weight=sw)
        else:
            model.fit(X_tr, y[tr_mask])

        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]

        accs.append(accuracy_score(y[te_mask], pred))
        try:
            aucs.append(roc_auc_score(y[te_mask], proba))
        except ValueError:
            aucs.append(np.nan)
        try:
            f1s.append(f1_score(y[te_mask], pred, zero_division=0))
        except Exception:
            f1s.append(np.nan)
        try:
            baccs.append(balanced_accuracy_score(y[te_mask], pred))
        except Exception:
            baccs.append(np.nan)

        oof_probas.append(proba)
        oof_labels.append(y[te_mask])

    # Concatenate out-of-fold probabilities and labels
    oof_probas_all = np.concatenate(oof_probas)
    oof_labels_all = np.concatenate(oof_labels)

    # Calibration metrics on OOF predictions
    from .calibration import compute_ece
    ece, _ = compute_ece(oof_labels_all, oof_probas_all, n_bins=10)
    from sklearn.metrics import brier_score_loss
    brier = brier_score_loss(oof_labels_all, oof_probas_all)

    n = len(accs)
    print(f"{label}: n_folds={n}  acc={np.mean(accs):.4f}±{np.std(accs):.4f}  "
          f"auc={np.nanmean(aucs):.4f}  f1={np.nanmean(f1s):.4f}±{np.nanstd(f1s):.4f}  "
          f"bacc={np.mean(baccs):.4f}±{np.std(baccs):.4f}  "
          f"ece={ece:.4f}  brier={brier:.4f}")

    return accs, aucs, f1s, baccs, ece, brier