"""Financial utility metrics for credit scoring.

Provides ROC-AUC, Gini index, and Expected Credit Loss (ECL) computation.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from .utils import LGD_EAD_ASSUMPTIONS


def compute_gini(auc):
    """Gini index from ROC-AUC: Gini = 2 * AUC - 1."""
    return 2 * auc - 1


def compute_ecl(probas, lgd, ead):
    """Expected Credit Loss: ECL = sum(PD * LGD * EAD)."""
    return float(np.sum(probas * lgd * ead))


def financial_metrics(y_true, y_prob, dataset_name):
    """Compute ROC-AUC, Gini, and ECL for a model's predictions on a dataset.

    Parameters
    ----------
    y_true : array-like
        True labels (0/1).
    y_prob : array-like
        Predicted default probabilities.
    dataset_name : str
        One of 'heloc', 'german', 'lending_club' (selects LGD/EAD assumptions).

    Returns
    -------
    dict with keys: roc_auc, gini, ecl, lgd, ead
    """
    cfg = LGD_EAD_ASSUMPTIONS[dataset_name]
    auc = roc_auc_score(y_true, y_prob)
    gini = compute_gini(auc)
    ecl = compute_ecl(y_prob, cfg["lgd"], cfg["ead"])
    return {
        "roc_auc": round(float(auc), 4),
        "gini": round(float(gini), 4),
        "ecl": round(ecl, 4),
        "lgd": cfg["lgd"],
        "ead": cfg["ead"],
    }