"""Group fairness metrics for credit scoring.

Implements Independence (Demographic Parity), Separation (Equalized Odds),
and Sufficiency (Predictive Parity) audits across protected attributes.
"""

import numpy as np
import pandas as pd


def demographic_parity_difference(y_pred, a):
    """|P(y_hat=1 | A=0) - P(y_hat=1 | A=1)|."""
    y_pred = np.asarray(y_pred)
    a = np.asarray(a)
    p0 = y_pred[a == 0].mean() if (a == 0).any() else 0.0
    p1 = y_pred[a == 1].mean() if (a == 1).any() else 0.0
    return abs(p0 - p1)


def equalized_odds_difference(y_true, y_pred, a):
    """0.5 * (|TPR_0 - TPR_1| + |FPR_0 - FPR_1|)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    a = np.asarray(a)

    def tpr_fpr(mask_a):
        y_t = y_true[mask_a]
        y_p = y_pred[mask_a]
        tp = ((y_p == 1) & (y_t == 1)).sum()
        fn = ((y_p == 0) & (y_t == 1)).sum()
        fp = ((y_p == 1) & (y_t == 0)).sum()
        tn = ((y_p == 0) & (y_t == 0)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return tpr, fpr

    tpr0, fpr0 = tpr_fpr(a == 0)
    tpr1, fpr1 = tpr_fpr(a == 1)
    return 0.5 * (abs(tpr0 - tpr1) + abs(fpr0 - fpr1))


def predictive_parity_difference(y_true, y_pred, a):
    """|PPV_0 - PPV_1| (positive predictive value parity)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    a = np.asarray(a)

    def ppv(mask_a):
        y_t = y_true[mask_a]
        y_p = y_pred[mask_a]
        tp = ((y_p == 1) & (y_t == 1)).sum()
        fp = ((y_p == 1) & (y_t == 0)).sum()
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    return abs(ppv(a == 0) - ppv(a == 1))


def fairness_audit(y_true, y_pred, a, a_name="protected"):
    """Run all three fairness audits and return a dict of results."""
    return {
        "protected_attribute": a_name,
        "demographic_parity_difference": demographic_parity_difference(y_pred, a),
        "equalized_odds_difference": equalized_odds_difference(y_true, y_pred, a),
        "predictive_parity_difference": predictive_parity_difference(y_true, y_pred, a),
    }


def group_metrics(y_true, y_pred, a):
    """Per-group counts and rates for reporting."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    a = np.asarray(a)

    rows = []
    for g in np.unique(a):
        mask = a == g
        n = int(mask.sum())
        n_pos = int((y_pred[mask] == 1).sum())
        n_true_pos = int((y_true[mask] == 1).sum())
        rows.append({
            "group": int(g),
            "n": n,
            "n_predicted_positive": n_pos,
            "predicted_positive_rate": round(n_pos / n, 4) if n > 0 else 0.0,
            "n_actual_positive": n_true_pos,
            "actual_positive_rate": round(n_true_pos / n, 4) if n > 0 else 0.0,
        })
    return pd.DataFrame(rows)


# ── Mitigation methods (Section F3–F5) ─────────────────────────────────────
def compute_reweighing_weights(a, privileged=None):
    """Pre-processing mitigation (F3): instance reweighing for disparate impact.

    Returns per-sample weights that up-weight the unprivileged group so its
w
    contribution matches the privileged group. The majority group is treated as
    privileged when not specified.
    """
    a = np.asarray(a)
    if privileged is None:
        privileged = 1 if (a == 1).sum() >= (a == 0).sum() else 0
    privileged_group = (a == privileged)
    unpriv_group = ~privileged_group
    n_priv = privileged_group.sum()
    n_unpriv = unpriv_group.sum()
    if n_priv == 0 or n_unpriv == 0:
        return np.ones(len(a), dtype=float)
    p_priv = n_priv / len(a)
    p_unpriv = n_unpriv / len(a)
    w = np.ones(len(a), dtype=float)
    w[unpriv_group] = p_priv / p_unpriv
    return w


def reject_option_classification(y_prob, a, y_true=None, privileged=None, target_tpr_slack=0.10):
    """Post-processing mitigation (F5): group-specific thresholds to reduce DP.

    For each protected group, scans candidate thresholds and picks the one that
    minimizes the demographic-parity gap subject to keeping TPR within
    `target_tpr_slack` of the overall TPR at 0.5.

    Returns
    -------
    y_pred : np.ndarray
        Hard labels after group-specific thresholding.
    thresholds : dict
        Chosen threshold per group.
    """
    y_prob = np.asarray(y_prob)
    a = np.asarray(a)

    # Reference overall TPR at the base threshold
    base_pred = (y_prob >= 0.5).astype(int)
    if y_true is not None:
        y_true = np.asarray(y_true)
        pos = y_true == 1
        base_tpr = ((base_pred == 1) & pos).sum() / max(pos.sum(), 1)
    else:
        base_tpr = 0.5  # no ground truth available

    y_pred = np.zeros(len(y_prob), dtype=int)
    thresholds = {}
    base_rate = base_pred.mean()

    for g in np.unique(a):
        mask = a == g
        y_p = y_prob[mask]
        if len(y_p) == 0:
            thresholds[int(g)] = 0.5
            continue

        best_t, best_gap = 0.5, np.inf
        for t in sorted(np.unique(np.concatenate([y_p, np.array([0.5, 0.1, 0.9])])), reverse=True):
            pred_g = (y_p >= t).astype(int)
            rate_g = pred_g.mean()
            gap = abs(rate_g - base_rate)
            if y_true is not None:
                pos_g = y_true[mask] == 1
                tpr_g = ((pred_g == 1) & pos_g).sum() / max(pos_g.sum(), 1)
                if tpr_g < base_tpr - target_tpr_slack:
                    continue
            if gap < best_gap:
                best_gap, best_t = gap, t

        y_pred[mask] = (y_p >= best_t).astype(int)
        thresholds[int(g)] = round(float(best_t), 4)

    return y_pred, thresholds


def group_positive_rates_curve(y_prob, a, n_points=50):
    """Collect (group, threshold, positive-rate) curves for post-processing sweeps."""
    y_prob = np.asarray(y_prob)
    a = np.asarray(a)
    thresholds = np.linspace(0, 1, n_points)
    rows = []
    for g in np.unique(a):
        y_p = y_prob[a == g]
        for t in thresholds:
            rows.append({"group": int(g), "threshold": round(float(t), 3),
                         "positive_rate": float((y_p >= t).mean())})
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════
# Remaining fairness processors (Section 3.3.2 / Section F)
# ═════════════════════════════════════════════════════════════════════════


def disparate_impact_remover(X, A, threshold=0.15, random_state=42):
    """Pre-processing disparate impact remover.

    Removes features that are highly predictive of the protected attribute ``A``,
    so that any downstream model trained on the cleaned features inherits the
    independence (demographic-parity) property. This is the pre-processing
    counterpart to instance reweighing (F3).

    Association is measured with point-biserial correlation for numeric
    features and Cramér's V for categorical features. Features with association
    above ``threshold`` are dropped.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    A : array-like
        Protected attribute (binary).
    threshold : float
        Association threshold above which a feature is removed.
    random_state : int
        Unused, kept for signature symmetry with other processors.

    Returns
    -------
    X_clean : pd.DataFrame
        Features with high association to ``A`` removed.
    removed : list of str
        Names of removed features.
    scores : dict
        Feature -> association score with ``A``.
    """
    import pandas as pd  # local import to keep module import light
    from scipy.stats import chi2_contingency

    X = X.copy()
    a = np.asarray(A).ravel()
    scores = {}
    removed = []

    for col in X.columns:
        x = X[col].values
        if np.issubdtype(x.dtype, np.number):
            mask = ~np.isnan(x)
            x_c, a_c = x[mask], a[mask]
            if len(x_c) > 2 and x_c.std() > 0 and len(np.unique(a_c)) > 1:
                corr = np.corrcoef(x_c, a_c)[0, 1]
                score = abs(float(corr)) if not np.isnan(corr) else 0.0
            else:
                score = 0.0
        else:
            try:
                ct = pd.crosstab(pd.Series(x).fillna("Missing"),
                                 pd.Series(a).fillna("Missing"))
                if ct.shape[0] > 1 and ct.shape[1] > 1:
                    chi2, _p, _dof, expected = chi2_contingency(ct.values)
                    n = ct.values.sum()
                    phi2 = chi2 / n
                    r, k = ct.shape
                    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
                    rcorr = r - ((r - 1) ** 2) / (n - 1)
                    kcorr = k - ((k - 1) ** 2) / (n - 1)
                    denom = min((kcorr - 1), (rcorr - 1))
                    score = float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0
                else:
                    score = 0.0
            except Exception:
                score = 0.0
        scores[col] = score
        if score > threshold:
            removed.append(col)

    X_clean = X.drop(columns=removed, errors="ignore")
    return X_clean, removed, scores


def equalized_odds_post_processor(y_prob, a, y_true, n_thresholds=101):
    """Post-processing Equalized Odds processor (Hardt et al., 2016; Eq. 8–9).

    Finds group-specific thresholds that satisfy separation (equal TPR and FPR
    across groups) while optimizing predictive performance. This is the
    post-processing counterpart to reject-option classification (F5).

    Parameters
    ----------
    y_prob : array-like
        Predicted probabilities.
    a : array-like
        Protected attribute (binary).
    y_true : array-like
        Ground truth labels.
    n_thresholds : int
        Number of candidate thresholds swept per group.

    Returns
    -------
    y_pred : np.ndarray
        Hard labels after group-specific thresholding.
    thresholds : dict
        Chosen threshold per group.
    report : dict
        Per-group TPR/FPR at the base (0.5) and chosen thresholds.
    """
    y_prob = np.asarray(y_prob).ravel()
    a = np.asarray(a).ravel()
    y_true = np.asarray(y_true).ravel()

    y_pred = np.zeros(len(y_prob), dtype=int)
    thresholds = {}
    report = {"base": {}, "chosen": {}}

    groups = np.unique(a)

    def _tpr_fpr(y_t, y_p, mask):
        yt, yp = y_t[mask], y_p[mask]
        pred = (yp >= 0.5).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        tn = int(((pred == 0) & (yt == 0)).sum())
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return tpr, fpr

    # Base metrics at threshold 0.5
    for g in groups:
        mask = a == g
        tpr, fpr = _tpr_fpr(y_true, y_prob, mask)
        report["base"][int(g)] = {"tpr": round(tpr, 4), "fpr": round(fpr, 4),
                                  "n": int(mask.sum())}

    target_tpr = np.mean([report["base"][int(g)]["tpr"] for g in groups])
    target_fpr = np.mean([report["base"][int(g)]["fpr"] for g in groups])

    candidate_ts = np.linspace(0, 1, n_thresholds)
    for g in groups:
        mask = a == g
        y_t = y_true[mask]
        y_p = y_prob[mask]
        if len(y_p) == 0:
            thresholds[int(g)] = 0.5
            report["chosen"][int(g)] = {"tpr": 0.0, "fpr": 0.0, "n": 0,
                                        "threshold": 0.5}
            continue

        best_t, best_score = 0.5, np.inf
        best_tpr = best_fpr = 0.0
        for t in candidate_ts:
            pred_g = (y_p >= t).astype(int)
            tp = int(((pred_g == 1) & (y_t == 1)).sum())
            fn = int(((pred_g == 0) & (y_t == 1)).sum())
            fp = int(((pred_g == 1) & (y_t == 0)).sum())
            tn = int(((pred_g == 0) & (y_t == 0)).sum())
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            score = (tpr - target_tpr) ** 2 + (fpr - target_fpr) ** 2
            if score < best_score:
                best_score, best_t = score, t
                best_tpr, best_fpr = tpr, fpr

        y_pred[mask] = (y_p >= best_t).astype(int)
        thresholds[int(g)] = round(float(best_t), 4)
        report["chosen"][int(g)] = {
            "tpr": round(float(best_tpr), 4),
            "fpr": round(float(best_fpr), 4),
            "n": int(mask.sum()),
            "threshold": round(float(best_t), 4),
        }

    return y_pred, thresholds, report


def adversarial_debiasing_sample_weights(model_factory, X_tr, y_tr, A_tr,
                                         n_iter=3, lambda_adv=1.0,
                                         random_state=42):
    """Simplified in-processing adversarial debiasing via sample re-weighting.

    Paper §3.3.2 (in-processing): two networks with contrary objectives — the
    main model predicts ``y`` from ``X`` while an adversary tries to predict
    the protected attribute ``A`` from the main model's output. True gradient
    reversal requires a custom autograd loop; this implementation approximates
    the same pressure by iteratively down-weighting samples on which an
    adversary (LogisticRegression) can confidently predict ``A`` from the main
    model's predicted probabilities. Repeated re-training encourages the main
    model to encode less information about ``A``.

    Works with any scikit-learn-style model that accepts ``sample_weight`` in
    ``fit`` (LR, MLP). Returns sample weights for the final training fold.

    Parameters
    ----------
    model_factory : callable
        Zero-arg callable returning a fresh (unfitted) model instance.
    X_tr, y_tr : array-like
        Training features and labels.
    A_tr : array-like
        Protected attribute for training rows.
    n_iter : int
        Number of adversary → re-weight → retrain rounds.
    lambda_adv : float
        Strength of the adversarial down-weighting.
    random_state : int

    Returns
    -------
    sample_weight : np.ndarray
        Final per-sample weights for fitting the debiased model.
    adv_auc_history : list of float
        Adversary AUC in predicting A from model output per round (lower = more
        fair, i.e. less A information leaked).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    X_tr = np.asarray(X_tr)
    y_tr = np.asarray(y_tr).ravel()
    A_tr = np.asarray(A_tr).ravel()

    sample_weight = np.ones(len(y_tr), dtype=float)
    adv_auc_history = []

    for _ in range(n_iter):
        model = model_factory()
        sw = sample_weight if model_factory.__name__ != "lambda" else None
        try:
            model.fit(X_tr, y_tr, sample_weight=sw)
        except TypeError:
            model.fit(X_tr, y_tr)

        proba = model.predict_proba(X_tr)[:, 1] if hasattr(model, "predict_proba") \
            else model.decision_function(X_tr)

        # Adversary tries to predict protected attribute from model output
        adv = LogisticRegression(max_iter=1000, random_state=random_state)
        try:
            adv.fit(proba.reshape(-1, 1), A_tr)
            adv_proba = adv.predict_proba(proba.reshape(-1, 1))[:, 1]
            adv_auc = roc_auc_score(A_tr, adv_proba) if len(np.unique(A_tr)) > 1 else 0.5
        except Exception:
            adv_auc = 0.5
        adv_auc_history.append(float(adv_auc))

        # Down-weight samples the adversary is confident about (model leaks A)
        conf = np.abs(adv_proba - 0.5) * 2  # 0 = unsure, 1 = confident
        sample_weight = 1.0 / (1.0 + lambda_adv * conf)
        sample_weight = sample_weight / sample_weight.mean()  # normalize

    return sample_weight, adv_auc_history


def meta_fairness_sample_weights(y_prob_train, y_true_train, A_train,
                                 target_group=None, sigma=0.9):
    """Simplified in-processing meta-fairness via sample re-weighting.

    Paper §3.3.2 (in-processing): add a group-fairness constraint to the loss,
    requiring the fairness metric ``FM`` across sensitive groups to stay above a
    bound ``sigma`` (Eq. 7). This implementation approximates the constraint by
    computing per-group TPR/FPR gaps on training predictions and re-weighting
    samples so that groups with higher error rates receive more weight —
    driving the model toward equalized odds.

    Returns per-sample weights suitable for ``model.fit(..., sample_weight=w)``.

    Parameters
    ----------
    y_prob_train : array-like
        Training predicted probabilities (from a base model).
    y_true_train, A_train : array-like
        Ground truth and protected attribute.
    target_group : int or None
        Group to favour; if None the disadvantaged group is up-weighted.
    sigma : float
        Desired fairness bound (unused in this approximation; kept for API
        parity with Eq. 7).

    Returns
    -------
    sample_weight : np.ndarray
    report : dict
        Per-group TPR/FPR used to derive the weights.
    """
    y_prob_train = np.asarray(y_prob_train).ravel()
    y_true_train = np.asarray(y_true_train).ravel()
    A_train = np.asarray(A_train).ravel()

    y_pred = (y_prob_train >= 0.5).astype(int)
    groups = np.unique(A_train)
    report = {}
    weights = np.ones(len(y_true_train), dtype=float)

    for g in groups:
        mask = A_train == g
        yt, yp = y_true_train[mask], y_pred[mask]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        report[int(g)] = {"tpr": round(tpr, 4), "fpr": round(fpr, 4),
                          "n": int(mask.sum())}

    # Up-weight the group with the lower TPR (disadvantaged in separation)
    tprs = {g: report[int(g)]["tpr"] for g in groups}
    if len(tprs) > 1:
        disadvantaged = min(tprs, key=tprs.get)
        for g in groups:
            mask = A_train == g
            if g == disadvantaged:
                weights[mask] = 1.25
            else:
                weights[mask] = 0.85
        weights = weights / weights.mean()

    return weights, report