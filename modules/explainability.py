"""Explainability (SHAP) and stability evaluation for credit scoring.

Implements Section H of the paper:
  H1. SHAP global + local attributions (optional LIME noted).
  H2. Stability — Spearman r_s of top-|k| attributions across seeds;
      high ≥ 0.70 / moderate 0.40–0.70 / low < 0.40.

The explainer picks the fastest accurate method per model family:
  - Tree ensembles (XGBoost/LightGBM) → shap.TreeExplainer
  - Linear models (LogisticRegression) → shap.LinearExplainer
  - Neural nets / others (MLP)         → shap.KernelExplainer (model-agnostic)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr


# ═══════════════════════════════════════════════════════════════════════
# Explainer selection
# ═══════════════════════════════════════════════════════════════════════


def _is_tree_model(model) -> bool:
    name = type(model).__name__.lower()
    return any(m in name for m in ["xgb", "lgb", "lightgbm", "xgbclassifier", "lgbmclassifier"])


def _is_linear_model(model) -> bool:
    name = type(model).__name__.lower()
    return any(m in name for m in ["logistic", "linearregression", "ridg", "lasso", "sgdclassifier"])


def _build_explainer(model, X_background):
    """Return a SHAP explainer suited to ``model``."""
    if _is_tree_model(model):
        return shap.TreeExplainer(model)
    if _is_linear_model(model):
        return shap.LinearExplainer(model, X_background)
    # Fallback: model-agnostic kernel explainer (slower but works for MLP, etc.)
    bg = X_background
    if len(bg) > 200:
        bg = bg[np.random.default_rng(42).choice(len(bg), 200, replace=False)]
    return shap.KernelExplainer(model.predict_proba, bg)


def _shap_values_for_class(explainer, X_eval):
    """Compute SHAP values, returning the positive-class matrix."""
    sv = explainer.shap_values(X_eval)
    # Binary classifiers may return a list [class0, class1] or a single array.
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes) → positive class
        return sv[:, :, 1]
    return sv


def _expected_value(explainer):
    ev = np.asarray(explainer.expected_value, dtype=float).ravel()
    # one value per class → positive class; a single value is used as is
    return float(ev[1]) if ev.size > 1 else float(ev[0])


# ═══════════════════════════════════════════════════════════════════════
# H1 — SHAP global + local attributions
# ═══════════════════════════════════════════════════════════════════════


def shap_explain(model, X_background, X_eval, feature_names):
    """Compute SHAP global and local attributions.

    Parameters
    ----------
    model : fitted estimator
        Must expose predict_proba (KernelExplainer path) or be a tree/linear model.
    X_background : array-like, shape (n_bg, n_features)
        Background dataset for the explainer (scaled, same space as model input).
    X_eval : array-like, shape (n_eval, n_features)
        Instances to explain.
    feature_names : list of str
        Feature names in model-input order.

    Returns
    -------
    dict with keys:
      global_importance : pd.DataFrame(feature, mean_abs_shap, std_shap, rank)
      local_shap        : np.ndarray (n_eval, n_features)
      expected_value    : float
      top_features      : list of str (top 5 by mean |SHAP|)
    """
    X_background = np.asarray(X_background, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)

    explainer = _build_explainer(model, X_background)
    shap_values = _shap_values_for_class(explainer, X_eval)
    expected_value = _expected_value(explainer)

    mean_abs = np.abs(shap_values).mean(axis=0)
    std_shap = np.abs(shap_values).std(axis=0)

    global_importance = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_abs_shap": mean_abs,
            "std_shap": std_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    global_importance["rank"] = np.arange(1, len(global_importance) + 1)

    top_features = global_importance.head(5)["feature"].tolist()

    return {
        "global_importance": global_importance,
        "local_shap": shap_values,
        "expected_value": expected_value,
        "top_features": top_features,
        "explainer": explainer,
    }


def explain_instance(model, X_background, x_instance, feature_names):
    """SHAP local attribution for a single instance (H1 local).

    Returns dict with feature → SHAP value for that instance, plus the
    prediction and expected value.
    """
    result = shap_explain(model, X_background, x_instance.reshape(1, -1), feature_names)
    shap_row = result["local_shap"][0]
    contrib = pd.DataFrame(
        {"feature": list(feature_names), "shap_value": shap_row}
    ).sort_values("shap_value", key=np.abs, ascending=False).reset_index(drop=True)
    return {
        "contributions": contrib,
        "expected_value": result["expected_value"],
        "prediction": float(result["expected_value"] + shap_row.sum()),
        "top_features": result["top_features"],
    }


# ═══════════════════════════════════════════════════════════════════════
# H1 — LIME local + global attributions (optional)
# ═══════════════════════════════════════════════════════════════════════


def lime_explain_instance(model, X_train, x_instance, feature_names,
                          n_features=5, random_state=42):
    """LIME local explanation for a single instance (H1 local).

    Uses ``lime.lime_tabular.LimeTabularExplainer`` with raw (non-discretized)
    feature names so rankings are comparable across runs.

    Returns
    -------
    dict with keys:
      contributions : pd.DataFrame(feature, lime_weight)
      top_features  : list of str
      prediction    : float
      explanation   : lime Explanation object
    """
    from lime.lime_tabular import LimeTabularExplainer

    X_train = np.asarray(X_train, dtype=float)
    x_instance = np.asarray(x_instance, dtype=float)

    explainer = LimeTabularExplainer(
        X_train, feature_names=list(feature_names),
        class_names=["Good", "Bad"], mode="classification",
        discretize_continuous=False, random_state=random_state)

    exp = explainer.explain_instance(
        x_instance, model.predict_proba, num_features=n_features)

    as_map = exp.as_map()
    pos_class = 1 if 1 in as_map else 0
    contrib = [(feature_names[i], float(w)) for i, w in as_map[pos_class]]
    contrib.sort(key=lambda t: abs(t[1]), reverse=True)
    contrib_df = pd.DataFrame(contrib, columns=["feature", "lime_weight"])

    pred = float(model.predict_proba(x_instance.reshape(1, -1))[:, 1][0])

    return {
        "contributions": contrib_df,
        "top_features": [c[0] for c in contrib[:n_features]],
        "prediction": pred,
        "explanation": exp,
    }


def lime_global_importance(model, X_train, X_eval, feature_names,
                           n_features=None, random_state=42):
    """Aggregate LIME attributions into a global importance table.

    Averages |LIME weight| over ``X_eval`` instances. ``n_features`` caps how
    many features LIME returns per instance (None = all features).

    Returns pd.DataFrame(feature, mean_abs_lime, rank).
    """
    from lime.lime_tabular import LimeTabularExplainer

    X_train = np.asarray(X_train, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)

    explainer = LimeTabularExplainer(
        X_train, feature_names=list(feature_names),
        class_names=["Good", "Bad"], mode="classification",
        discretize_continuous=False, random_state=random_state)

    nf = n_features or len(feature_names)
    accum = np.zeros(len(feature_names), dtype=float)
    counts = 0
    for x in X_eval:
        exp = explainer.explain_instance(x, model.predict_proba, num_features=nf)
        as_map = exp.as_map()
        pos_class = 1 if 1 in as_map else 0
        for i, w in as_map[pos_class]:
            accum[i] += abs(w)
        counts += 1

    mean_abs = accum / max(counts, 1)
    df = pd.DataFrame(
        {"feature": list(feature_names), "mean_abs_lime": mean_abs}
    ).sort_values("mean_abs_lime", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def lime_stability(model, X_train, x_instance, feature_names,
                   n_seeds=5, k=5, seed_base=42):
    """LIME stability across seeds (H2 stability, paper §3.4.2 protocol).

    Runs ``lime_explain_instance`` ``n_seeds`` times with different
    ``random_state`` on the same instance and computes mean pairwise Spearman
    r_s of the top-k feature rankings. Matches the paper's stability protocol:
    repeated perturbed-neighborhood sampling for LIME across seeds.

    Returns dict with "stability" (output of stability_spearman) and "rankings".
    """
    rankings = []
    for s in range(seed_base, seed_base + n_seeds):
        res = lime_explain_instance(model, X_train, x_instance, feature_names,
                                    n_features=k, random_state=s)
        rankings.append(res["top_features"])
    return {"stability": stability_spearman(rankings, k=k), "rankings": rankings}


# ═══════════════════════════════════════════════════════════════════════
# H2 — Stability (Spearman r_s of top-k attributions across seeds)
# ═══════════════════════════════════════════════════════════════════════


def stability_spearman(rankings, k=5):
    """Mean pairwise Spearman r_s between top-k feature rankings.

    Parameters
    ----------
    rankings : list of list of str
        Each element is an ordered list of top features for one seed/run.
    k : int
        Number of top features considered (truncates each ranking).

    Returns
    -------
    dict with mean r_s, min, max, and stability label.
    """
    rankings = [list(r)[:k] for r in rankings]
    n = len(rankings)
    if n < 2:
        return {"mean_rs": np.nan, "min_rs": np.nan, "max_rs": np.nan,
                "label": "insufficient data", "n_seeds": n}

    # Common feature universe → position vectors
    universe = list(dict.fromkeys(f for r in rankings for f in r))
    pos_index = {f: i for i, f in enumerate(universe)}
    m = len(universe)
    pos_vecs = []
    for r in rankings:
        pos = [r.index(f) if f in r else k for f in universe]  # rank within this run; absent → k
        pos_vecs.append(pos)
    pos_vecs = np.array(pos_vecs, dtype=float)

    rs = []
    for i in range(n):
        for j in range(i + 1, n):
            r, _ = spearmanr(pos_vecs[i], pos_vecs[j])
            rs.append(float(r) if not np.isnan(r) else 0.0)

    mean_rs = float(np.mean(rs)) if rs else np.nan
    label = _stability_label(mean_rs)
    return {
        "mean_rs": round(mean_rs, 4),
        "min_rs": round(float(np.min(rs)), 4) if rs else np.nan,
        "max_rs": round(float(np.max(rs)), 4) if rs else np.nan,
        "label": label,
        "n_seeds": n,
        "pairwise_rs": [round(v, 4) for v in rs],
    }


def _stability_label(rs):
    if np.isnan(rs):
        return "insufficient data"
    if rs >= 0.70:
        return "high"
    if rs > 0.40:
        return "moderate"
    return "low"


def evaluate_stability(model_factory, X_background, X_eval, feature_names,
                       n_seeds=5, k=5, seed_base=42):
    """Train ``model_factory()`` with ``n_seeds`` different seeds and measure
    stability of the top-k SHAP features across runs.

    Parameters
    ----------
    model_factory : callable
        Zero-arg callable returning a fresh (unfitted) model instance.
    X_background, X_eval : array-like
        Scaled background / eval data.
    feature_names : list of str
    n_seeds : int
    k : int
        Top-k features for stability.
    seed_base : int

    Returns
    -------
    dict with per-seed rankings and aggregated stability metrics.
    """
    X_background = np.asarray(X_background, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)

    rankings = []
    per_seed = []
    for s in range(seed_base, seed_base + n_seeds):
        # model_factory must return an already-fitted model (trained with seed s).
        model = model_factory(s)
        expl = shap_explain(model, X_background, X_eval, feature_names)
        rankings.append(expl["top_features"])
        per_seed.append({
            "seed": s,
            "top_features": expl["top_features"],
            "top5_shap": expl["global_importance"].head(5).to_dict("records"),
        })

    stability = stability_spearman(rankings, k=k)
    return {
        "stability": stability,
        "per_seed": per_seed,
        "k": k,
    }


def stability_label_text(rs):
    """Human-readable stability label per paper §H2."""
    if rs >= 0.70:
        return "high (≥0.70): explanations are consistent"
    if rs > 0.40:
        return "moderate (0.40–0.70): explanations require caution"
    return "low (<0.40): explanations are unreliable"
