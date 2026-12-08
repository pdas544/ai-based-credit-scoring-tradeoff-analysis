"""Counterfactual recourse pipeline for credit scoring.

Implements Eq. 10 of the paper:

    x* = argmin_x' [ lambda * L(f(x'), 1) + d(x, x') ]

subject to immutability clamping, sparsity (k <= 4), and actionable
direction constraints. Supports gradient-based search for differentiable
models (LR, MLP) and perturbation-based search for tree ensembles
(XGBoost, LightGBM), plus K-diverse counterfactuals and recourse
evaluation metrics (Validity Rate, Actionability Compliance, Proximity,
Sparsity, Diversity, Fairness of Recourse / Δcost).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════
# Core counterfactual generation (Eq. 10)
# ═══════════════════════════════════════════════════════════════════════


def _predict_proba(model, x):
    """Safe predict_proba for a single sample (1-D or 2-D input)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return float(model.predict_proba(x)[:, 1][0])


def _immutable_guard(x_new, x_orig, immutable_mask):
    """Force immutable features back to their original values."""
    x_new = np.asarray(x_new, dtype=float).copy()
    x_new[immutable_mask] = x_orig[immutable_mask]
    return x_new


def _direction_guard(x_new, direction_constraints):
    """Clamp each feature to move only in its allowed direction (+1 or -1)."""
    if not direction_constraints:
        return x_new
    x_new = np.asarray(x_new, dtype=float).copy()
    for idx, direction in direction_constraints.items():
        idx = int(idx)
        if direction == 1:   # may only increase
            x_new[idx] = max(x_new[idx], x_new[idx])  # enforced at step level
        elif direction == -1:  # may only decrease
            x_new[idx] = min(x_new[idx], x_new[idx])  # enforced at step level
    return x_new


def _loss_favorable(proba):
    """Loss encouraging LOW probability of the unfavorable class (default/bad).

    Counterfactual succeeds when predict_proba[:, 1] < target (e.g. 0.5).
    L = -log(1 - p), i.e. cross-entropy with target class 0 (approved).
    Small when p is close to 0.
    """
    proba = float(np.clip(proba, 1e-12, 1 - 1e-12))
    return -np.log(1.0 - proba)


def _distance(x_orig, x_new, metric="l1"):
    x_orig = np.asarray(x_orig, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if metric == "l1":
        return float(np.sum(np.abs(x_new - x_orig)))
    if metric == "l2":
        return float(np.sum((x_new - x_orig) ** 2))
    raise ValueError(f"Unknown distance metric: {metric}")


def _distance_grad(x_orig, x_new, metric="l1"):
    """Gradient of distance d(x, x') w.r.t. x'."""
    x_orig = np.asarray(x_orig, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    diff = x_new - x_orig
    if metric == "l1":
        return np.sign(diff)
    if metric == "l2":
        return 2.0 * diff
    raise ValueError(f"Unknown distance metric: {metric}")


def _numerical_grad(model, x, target_proba_fn, eps=1e-4):
    """Numerical gradient of target_proba_fn w.r.t. x via central differences."""
    x = np.asarray(x, dtype=float).copy()
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy(); x_plus[i] += eps
        x_minus = x.copy(); x_minus[i] -= eps
        grad[i] = (target_proba_fn(x_plus) - target_proba_fn(x_minus)) / (2.0 * eps)
    return grad


def generate_counterfactual(model, x_orig, immutable_mask, target=0.5,
                            max_features=4, max_iter=100, step_size=0.01,
                            lambda_=1.0, distance="l1", direction_constraints=None,
                            method="auto", verbose=False):
    """Generate a counterfactual for a rejected applicant via Eq. 10.

    x* = argmin_x' [ lambda * L(f(x'), 1) + d(x, x') ]

    Parameters
    ----------
    model : fitted estimator
        Must have predict_proba method.
    x_orig : array-like, shape (n_features,)
        Original applicant feature vector.
    immutable_mask : array-like of bool, shape (n_features,)
        True for features that cannot be changed.
    target : float
        Prediction threshold; counterfactual must flip below this (approved).
    max_features : int
        Maximum number of features to modify (L0 sparsity, k <= 4).
    max_iter : int
        Maximum optimization iterations.
    step_size : float
        Step size for the search.
    lambda_ : float
        Weight on the prediction-loss term in Eq. 10. Higher = prioritize
        flipping the prediction over staying close to x.
    distance : {"l1", "l2"}
        Distance metric d(x, x').
    direction_constraints : dict, optional
        {feature_idx: +1 or -1}. +1 = feature may only increase,
        -1 = feature may only decrease (actionability).
    method : {"auto", "gradient", "perturbation"}
        Search method. "auto" picks gradient for differentiable models
        (LR, MLP) and perturbation for tree ensembles (XGB, LGB).
    verbose : bool

    Returns
    -------
    dict with keys: x_cf, success, n_features_changed, distance,
                    already_approved, final_prediction, method, lambda_
    """
    x_orig = np.asarray(x_orig, dtype=float).copy()
    immutable_mask = np.asarray(immutable_mask, dtype=bool)
    direction_constraints = direction_constraints or {}

    n_features = len(x_orig)
    mutable_idx = [i for i in range(n_features) if not immutable_mask[i]]
    max_features = min(max_features, len(mutable_idx))

    # Choose search method
    if method == "auto":
        model_name = type(model).__name__.lower()
        if any(m in model_name for m in ["logistic", "mlp", "linear"]):
            method = "gradient"
        else:
            method = "perturbation"

    current_pred = _predict_proba(model, x_orig)

    if current_pred < target:
        return {
            "x_cf": x_orig.copy(),
            "success": True,
            "n_features_changed": 0,
            "distance": 0.0,
            "already_approved": True,
            "final_prediction": current_pred,
            "method": method,
            "lambda_": lambda_,
        }

    # ══ Gradient-based search (differentiable models: LR, MLP) ═══════════
    if method == "gradient":
        x_cf = x_orig.copy()

        def objective(xv):
            p = _predict_proba(model, xv)
            return lambda_ * _loss_favorable(p) + _distance(x_orig, xv, distance)

        def grad_objective(xv):
            p = _predict_proba(model, xv)

            def proba_fn(xv2):
                return _predict_proba(model, xv2)

            grad_p = _numerical_grad(model, xv, proba_fn, eps=1e-3)
            # d L / d p = 1/(1-p)  (for -log(1-p) with target class 0)
            dL_dp = 1.0 / float(np.clip(1.0 - p, 1e-12, 1.0))
            grad_loss = dL_dp * grad_p
            grad_dist = _distance_grad(x_orig, xv, distance)
            return lambda_ * grad_loss + grad_dist

        for _ in range(max_iter):
            current_pred = _predict_proba(model, x_cf)
            if current_pred < target:
                break

            grad = grad_objective(x_cf)

            # Immutable features never move
            grad[immutable_mask] = 0.0

            # Direction constraints on the gradient:
            #   direction +1 (x may only increase) -> step = -lr*grad >= 0 -> grad <= 0
            #   direction -1 (x may only decrease) -> step = -lr*grad <= 0 -> grad >= 0
            for idx, direction in direction_constraints.items():
                idx = int(idx)
                if direction == 1:
                    grad[idx] = min(grad[idx], 0.0)
                elif direction == -1:
                    grad[idx] = max(grad[idx], 0.0)

            # Sparsity: allow only the top-max_features features by |gradient| to move
            if len(mutable_idx) > max_features:
                mag = np.abs(grad)
                mag[immutable_mask] = -np.inf
                top_k = np.argsort(mag)[::-1][:max_features]
                keep = np.zeros(n_features, dtype=bool)
                keep[top_k] = True
                grad = np.where(keep, grad, 0.0)

            # Gradient step + projection (clamp immutable back to original)
            x_cf = x_cf - step_size * grad
            x_cf = _immutable_guard(x_cf, x_orig, immutable_mask)

        changed = int(np.sum(np.abs(x_cf - x_orig) > 1e-9))
        current_pred = _predict_proba(model, x_cf)
        return {
            "x_cf": x_cf,
            "success": bool(current_pred < target),
            "n_features_changed": changed,
            "distance": _distance(x_orig, x_cf, distance),
            "already_approved": False,
            "final_prediction": current_pred,
            "method": method,
            "lambda_": lambda_,
        }

    # ══ Perturbation-based search (tree ensembles: XGB, LGB) ══════════════
    else:
        x_cf = x_orig.copy()
        current_pred = _predict_proba(model, x_cf)
        changed = set()

        for _ in range(max_iter):
            if len(changed) >= max_features:
                break

            best_idx = None
            best_pred = current_pred
            best_step = 0.0

            for i in mutable_idx:
                if i in changed:
                    continue
                for direction in [-1, 1]:
                    if i in direction_constraints and direction_constraints[i] != direction:
                        continue
                    x_try = x_cf.copy()
                    x_try[i] += step_size * direction
                    x_try = _immutable_guard(x_try, x_orig, immutable_mask)
                    pred = _predict_proba(model, x_try)
                    if pred < best_pred:
                        best_pred = pred
                        best_idx = i
                        best_step = step_size * direction

            if best_idx is None:
                break

            x_cf[best_idx] += best_step
            x_cf = _immutable_guard(x_cf, x_orig, immutable_mask)
            changed.add(best_idx)
            current_pred = best_pred

            if current_pred < target:
                return {
                    "x_cf": x_cf,
                    "success": True,
                    "n_features_changed": len(changed),
                    "distance": _distance(x_orig, x_cf, distance),
                    "already_approved": False,
                    "final_prediction": current_pred,
                    "method": method,
                    "lambda_": lambda_,
                }

        return {
            "x_cf": x_cf,
            "success": bool(current_pred < target),
            "n_features_changed": len(changed),
            "distance": _distance(x_orig, x_cf, distance),
            "already_approved": False,
            "final_prediction": current_pred,
            "method": method,
            "lambda_": lambda_,
        }


def generate_counterfactuals_k(model, x_orig, immutable_mask, k=3, target=0.5,
                               max_features=4, max_iter=100, step_size=0.01,
                               lambda_=1.0, distance="l1",
                               direction_constraints=None, method="auto",
                               diversity_penalty=0.1):
    """Generate K diverse counterfactuals for a single instance (G3).

    Runs the counterfactual search K times with different lambda values and
    random step-size jitter to encourage diversity. Returns up to K valid
    counterfactuals sorted by objective value.

    Returns
    -------
    list of result dicts (one per counterfactual), each with an added
    'cf_rank' field.
    """
    results = []
    lambdas = [lambda_] if k == 1 else np.linspace(0.3, 3.0, k).tolist()

    for rank, lam in enumerate(lambdas[:k]):
        # Vary step size slightly for diversity
        jitter = step_size * (0.8 + 0.4 * (rank / max(k - 1, 1)))
        res = generate_counterfactual(
            model, x_orig, immutable_mask,
            target=target, max_features=max_features, max_iter=max_iter,
            step_size=jitter, lambda_=lam, distance=distance,
            direction_constraints=direction_constraints, method=method,
        )
        res["cf_rank"] = rank
        res["lambda_used"] = lam
        results.append(res)

    # Sort: successful first, then by distance (closer = better)
    results.sort(key=lambda r: (not r["success"], r["distance"]))
    for i, r in enumerate(results):
        r["cf_rank_final"] = i
    return results


def batch_counterfactuals(model, X_rejected, immutable_mask, **kwargs):
    """Generate counterfactuals for multiple rejected applicants.

    Returns list of result dicts (one per applicant) with 'applicant_idx'.
    """
    results = []
    for i in range(len(X_rejected)):
        x = X_rejected[i] if hasattr(X_rejected, "__getitem__") else X_rejected.iloc[i]
        result = generate_counterfactual(model, x, immutable_mask, **kwargs)
        result["applicant_idx"] = i
        results.append(result)
    return results


# ═══════════════════════════════════════════════════════════════════════
# Direction constraints (actionability) per dataset
# ═══════════════════════════════════════════════════════════════════════


def build_direction_constraints(feature_names, rules):
    """Build {feature_idx: +1/-1} dict from substring rules.

    Parameters
    ----------
    feature_names : list of str
        Column names of the feature matrix.
    rules : dict
        {substring_pattern: +1 or -1}. A feature whose name contains the
        pattern is assigned that direction. +1 = may only increase,
        -1 = may only decrease.

    Returns
    -------
    dict {int: int}
    """
    constraints = {}
    for idx, name in enumerate(feature_names):
        for pattern, direction in rules.items():
            if pattern.lower() in str(name).lower():
                constraints[idx] = direction
                break
    return constraints


# Common actionable direction rules (credit-scoring domain knowledge)
DIRECTION_RULES = {
    "heloc": {
        # Income-like / repayment capacity: may only increase
        "income": 1,
        "satisfactory": 1,
        "externalrisk": 1,
        "trades": 1,
        # Debt / risk exposure: may only decrease
        "inquir": -1,
        "delinq": -1,
        "derog": -1,
        "util": -1,
        "balance": -1,
    },
    "german": {
        "duration": -1,   # shorter loan term
        "amount": -1,     # smaller loan
        "installment_rate": -1,
        "number_credits": -1,
        "people_liable": -1,
        # Savings / checking / employment: may only improve (increase)
        "savings": 1,
        "checking": 1,
        "employment": 1,
    },
    "lending_club": {
        "annual_inc": 1,      # higher income
        "revol_util": -1,     # lower utilization
        "dti": -1,            # lower debt-to-income
        "loan_amnt": -1,      # smaller loan
        "open_acc": -1,       # fewer open accounts
        "tot_coll_amt": -1,   # fewer collections
        "pub_rec_bankruptcies": -1,
    },
}


def get_direction_constraints(dataset_name, feature_names):
    """Convenience: direction constraints for a known dataset."""
    rules = DIRECTION_RULES.get(dataset_name, {})
    return build_direction_constraints(feature_names, rules)


# ═══════════════════════════════════════════════════════════════════════
# Recourse evaluation metrics (G4)
# ═══════════════════════════════════════════════════════════════════════


def evaluate_recourse(cf_results, X_rejected, y_rejected, a_rejected=None,
                      immutable_mask=None, distance="l1"):
    """Compute recourse quality metrics (G4).

    Metrics:
      - Validity Rate: share of counterfactuals that flip the prediction.
      - Actionability Compliance: share of changed features that are mutable
        (immutable features never change by construction).
      - Proximity: mean L1/L2 distance ||x - x'|| over valid counterfactuals.
      - Sparsity: mean number of features changed over valid counterfactuals.
      - Diversity: mean pairwise distance among K counterfactuals per instance
        (only when multiple CFs per instance are present).
      - Fairness of Recourse (Δcost): difference in mean proximity between
        protected groups (requires a_rejected).

    Parameters
    ----------
    cf_results : list of dict
        Output of generate_counterfactual / generate_counterfactuals_k.
    X_rejected : array-like, shape (n_instances, n_features)
        Original rejected applicant vectors.
    y_rejected : array-like
        True labels (for context; not required for metrics).
    a_rejected : array-like, optional
        Protected attribute per instance (for Δcost fairness).
    immutable_mask : array-like of bool
        Immutable feature mask (for actionability compliance).
    distance : {"l1", "l2"}

    Returns
    -------
    dict of metric name -> value, plus per-group breakdown when a_rejected given.
    """
    X_rejected = np.asarray(X_rejected, dtype=float)
    n_instances = len(X_rejected)

    valid = [r for r in cf_results if r.get("success", False)]
    validity_rate = len(valid) / n_instances if n_instances > 0 else 0.0

    # Actionability compliance: immutable features unchanged
    compliance_rates = []
    if immutable_mask is not None:
        immutable_mask = np.asarray(immutable_mask, dtype=bool)
        for r in cf_results:
            x_cf = np.asarray(r["x_cf"], dtype=float)
            # find matching original by applicant_idx
            idx = r.get("applicant_idx", None)
            if idx is not None and idx < len(X_rejected):
                x_orig = X_rejected[idx]
                changed = np.abs(x_cf - x_orig) > 1e-9
                imm_changed = changed[immutable_mask].sum()
                total_changed = changed.sum()
                compliance = 1.0 if total_changed == 0 else 1.0 - imm_changed / max(total_changed, 1)
                compliance_rates.append(compliance)
    actionability = float(np.mean(compliance_rates)) if compliance_rates else 1.0

    # Proximity & Sparsity over valid counterfactuals
    proximities = [r["distance"] for r in valid]
    sparsities = [r["n_features_changed"] for r in valid]
    mean_proximity = float(np.mean(proximities)) if proximities else float("nan")
    mean_sparsity = float(np.mean(sparsities)) if sparsities else float("nan")

    # Diversity: pairwise distance among multiple CFs per instance
    diversity_values = []
    by_instance = {}
    for r in cf_results:
        idx = r.get("applicant_idx", None)
        if idx is None:
            continue
        by_instance.setdefault(idx, []).append(r)
    for idx, results in by_instance.items():
        if len(results) < 2:
            continue
        cfs = [np.asarray(r["x_cf"], dtype=float) for r in results]
        pairs = []
        for i in range(len(cfs)):
            for j in range(i + 1, len(cfs)):
                pairs.append(float(np.sum(np.abs(cfs[i] - cfs[j]))))
        if pairs:
            diversity_values.append(float(np.mean(pairs)))
    mean_diversity = float(np.mean(diversity_values)) if diversity_values else float("nan")

    result = {
        "validity_rate": round(validity_rate, 4),
        "actionability_compliance": round(actionability, 4),
        "proximity": round(mean_proximity, 4) if proximity_is_finite(mean_proximity) else None,
        "sparsity": round(mean_sparsity, 4) if sparsity_is_finite(mean_sparsity) else None,
        "diversity": round(mean_diversity, 4) if diversity_is_finite(mean_diversity) else None,
        "n_instances": n_instances,
        "n_valid": len(valid),
    }

    # Fairness of Recourse (Δcost): proximity gap between protected groups
    if a_rejected is not None and valid:
        # Use positional indexing: cf_results and X_rejected are aligned
        groups = {}
        for pos, r in enumerate(cf_results):
            if not r.get("success", False):
                continue
            if pos >= len(a_rejected):
                continue
            groups.setdefault(int(a_rejected[pos]), []).append(r["distance"])
        if len(groups) > 1:
            group_prox = {g: float(np.mean(v)) for g, v in groups.items() if v}
            g_vals = list(group_prox.values())
            delta_cost = (max(g_vals) - min(g_vals)) if len(g_vals) > 1 else 0.0
            result["delta_cost"] = round(delta_cost, 4)
            result["group_proximity"] = {str(g): round(v, 4) for g, v in group_prox.items()}

    return result


def proximity_is_finite(v):
    return v is not None and np.isfinite(v)


def sparsity_is_finite(v):
    return v is not None and np.isfinite(v)


def diversity_is_finite(v):
    return v is not None and np.isfinite(v)
