"""Probability calibration utilities.

Provides Expected Calibration Error (ECE) computation and post-hoc calibration
methods (Platt scaling via logistic regression on scores, Isotonic regression).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression as LR2
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from .utils import SEED
from .utils import safe_feature_names, LOG_COLS


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (Eq. 6).

    Partitions predicted probabilities into M equally-spaced bins and takes a
    weighted absolute difference between empirical accuracy and average
    confidence per bin.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if mask.sum() == 0:
            bin_stats.append((bins[i], bins[i + 1], 0, 0.0, 0.0))
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        weight = mask.sum() / len(y_true)
        ece += weight * abs(acc - conf)
        bin_stats.append((bins[i], bins[i + 1], int(mask.sum()), round(float(acc), 4), round(float(conf), 4)))
    return ece, bin_stats


def compute_reliability_data(y_true, y_prob, n_bins=10):
    """Return bin edges, counts, accuracies, confidences for reliability curve plotting."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    bin_edges, counts, accs, confs = [], [], [], []
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        bin_edges.append((bins[i] + bins[i + 1]) / 2)
        counts.append(int(mask.sum()))
        accs.append(float(y_true[mask].mean()) if mask.sum() > 0 else 0.0)
        confs.append(float(y_prob[mask].mean()) if mask.sum() > 0 else bins[i])
    return bin_edges, counts, accs, confs


def platt_scale(scores_train, y_train, scores_test):
    """Platt scaling: fit logistic regression on base model scores."""
    cal_scores = scores_train.reshape(-1, 1)
    platt_lr = LR2()
    platt_lr.fit(cal_scores, y_train)
    return platt_lr.predict_proba(scores_test.reshape(-1, 1))[:, 1]


def isotonic_calibrate(scores_train, y_train, scores_test):
    """Isotonic regression calibration."""
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(scores_train, y_train)
    return iso.predict(scores_test)


def evaluate_calibration(base_model, X_train, y_train, X_cal, y_cal, X_te, y_te):
    """Train base model, fit Platt + Isotonic on calibration split, report ECE on test.

    Returns (ece_base, ece_platt, ece_iso, p_base, p_platt, p_iso).
    """
    base_model.fit(X_train, y_train)
    p_base = base_model.predict_proba(X_te)[:, 1]
    ece_base, _ = compute_ece(y_te.values, p_base)

    # Platt scaling
    p_platt = platt_scale(base_model.predict_proba(X_cal)[:, 1], y_cal.values,
                          base_model.predict_proba(X_te)[:, 1])
    ece_platt, _ = compute_ece(y_te.values, p_platt)

    # Isotonic regression
    p_iso = isotonic_calibrate(base_model.predict_proba(X_cal)[:, 1], y_cal.values,
                               base_model.predict_proba(X_te)[:, 1])
    ece_iso, _ = compute_ece(y_te.values, p_iso)

    return ece_base, ece_platt, ece_iso, p_base, p_platt, p_iso


def brier(y_true, y_prob):
    """Brier score."""
    return brier_score_loss(np.asarray(y_true), np.asarray(y_prob))

def _create_base_model(model_kind, y_train, class_weight="balanced"):
    """Instantiate a base model per model_kind (LR/XGB/LGBM/MLP)."""
    if model_kind == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, random_state=SEED, class_weight=class_weight)
    elif model_kind == "xgb":
        import xgboost as xgb
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        spw = n_neg / max(n_pos, 1)
        return xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            scale_pos_weight=spw, random_state=SEED,
            n_jobs=-1, eval_metric="logloss",
        )
    elif model_kind == "lgb":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=100, num_leaves=31, learning_rate=0.1,
            class_weight="balanced", random_state=SEED,
            n_jobs=-1, verbosity=-1,
        )
    elif model_kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        return MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu",
            solver="adam", alpha=0.001, batch_size="auto",
            learning_rate="constant", max_iter=300, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=10,
            random_state=SEED,
        )
    else:
        raise ValueError(f"Unknown model kind: {model_kind}")


def evaluate_calibration_cv(X, y, label, model_kind="lr", class_weight="balanced", seed=42):
    """Train base model on train split, Platt/Isotonic on calibration split, report ECE on test.

    Mirrors the notebook's Section D evaluation: 80/20 train/test split
    (stratified on y), then 75/25 train/calibration split within train.
    Uses per-split scaling fit on the train split only (no leakage).

    Parameters
    ----------
    X : pd.DataFrame
        Feature dataframe.
    y : pd.Series
        Target labels (0/1).
    label : str
        Display label.
    model_kind : str
        One of 'lr', 'xgb', 'lgb', 'mlp'.
    class_weight : str or None
        Imbalance handling for LR/LGBM.
    seed : int
        Random seed for the splits.

    Returns
    -------
    (ece_base, ece_platt, ece_iso) — ECE for base, Platt-calibrated, Isotonic-calibrated.
    """
    from sklearn.model_selection import train_test_split
    from .utils import safe_feature_names, LOG_COLS
    from .scaling import fit_scaler, transform_scaler

    # 80/20 train/test split stratified on y
    X_tr_all, X_te, y_tr_all, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    # 75/25 train/calibration split within train
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_tr_all, y_tr_all, test_size=0.25, random_state=seed, stratify=y_tr_all
    )

    # Determine dataset for LOG_COLS
    ds_key = "lending_club" if "lending" in label.lower() else \
             "german" if "german" in label.lower() else "heloc"
    log_cols = LOG_COLS.get(ds_key, [])

    # Sanitize feature names before scaling (XGB/LGBM reject special chars)
    X_train.columns = safe_feature_names(X_train.columns)
    X_cal.columns = safe_feature_names(X_cal.columns)
    X_te.columns = safe_feature_names(X_te.columns)

    # Per-split scaling (fit on train split only)
    robust, minmax, scale_cols = fit_scaler(X_train, log_cols=log_cols)
    X_train_s = transform_scaler(X_train.copy(), scale_cols, robust, minmax, log_cols)
    X_cal_s = transform_scaler(X_cal.copy(), scale_cols, robust, minmax, log_cols)
    X_te_s = transform_scaler(X_te.copy(), scale_cols, robust, minmax, log_cols)

    base_model = _create_base_model(model_kind, y_train, class_weight)

    # Fit base model (MLP uses sample_weight for imbalance)
    if model_kind == "mlp":
        from sklearn.utils.class_weight import compute_sample_weight
        sw = compute_sample_weight(class_weight="balanced", y=y_train)
        base_model.fit(X_train_s, y_train, sample_weight=sw)
    else:
        base_model.fit(X_train_s, y_train)

    # Base model predictions on test
    p_base = base_model.predict_proba(X_te_s)[:, 1]
    ece_base, _ = compute_ece(y_te.values, p_base)

    # Calibration scores: base model on calibration and test
    cal_scores_train = base_model.predict_proba(X_cal_s)[:, 1]
    test_scores = base_model.predict_proba(X_te_s)[:, 1]

    # Platt scaling (parametric): fit LR on base model scores from train/calibration
    p_platt = platt_scale(cal_scores_train, y_cal.values, test_scores)
    ece_platt, _ = compute_ece(y_te.values, p_platt)

    # Isotonic regression (non-parametric)
    p_iso = isotonic_calibrate(cal_scores_train, y_cal.values, test_scores)
    ece_iso, _ = compute_ece(y_te.values, p_iso)

    print(f"{label} ({model_kind}): ECE_base={ece_base:.4f}  ECE_platt={ece_platt:.4f}  "
          f"ECE_iso={ece_iso:.4f}  improvement_platt={ece_base-ece_platt:+.4f}  "
          f"improvement_iso={ece_base-ece_iso:+.4f}")
    return ece_base, ece_platt, ece_iso
