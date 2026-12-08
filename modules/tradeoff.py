"""Trade-off analysis and Pareto frontier (Section I, paper §3.5.5).

Implements:
  I1. Normalize metrics (min-max) across the four performance pillars.
  I2. Non-dominated sorting (Deb et al., 2002) → Pareto frontier across
      accuracy, calibration (ECE), fairness (ΔEOD), and recourse (proximity).
  I3. Identify fairness gains with minimal accuracy / recourse cost.

The four pillars are treated as objectives:
  maximize : accuracy   (predictive performance)
  minimize : ece        (calibration error)
  minimize : eod        (fairness gap — lower disparity is better)
  minimize : proximity  (recourse cost — closer to original is better)

A point p dominates q iff p is no worse than q on every objective and
strictly better on at least one (Deb et al., 2002, NSGA-II).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════
# I1 — Normalization
# ═══════════════════════════════════════════════════════════════════════


def minmax_normalize(df, cols):
    """Min-max normalize ``cols`` to [0, 1] on a copy of ``df``.

    Returns a new dataframe with ``{col}_norm`` columns added. Constant
    columns normalize to 0.
    """
    out = df.copy()
    for c in cols:
        c_min = float(df[c].min())
        c_max = float(df[c].max())
        if c_max > c_min:
            out[c + "_norm"] = (df[c] - c_min) / (c_max - c_min)
        else:
            out[c + "_norm"] = 0.0
    return out


# ═══════════════════════════════════════════════════════════════════════
# I2 — Non-dominated sorting (Deb et al., 2002)
# ═══════════════════════════════════════════════════════════════════════


def _dominates(p, q, maximize_cols, minimize_cols):
    """Return True if row p dominates row q.

    p dominates q when p is >= q on every maximize objective and <= q on
    every minimize objective, and strictly better on at least one.
    """
    better_any = False
    for c in maximize_cols:
        if p[c] < q[c] - 1e-12:
            return False
        if p[c] > q[c] + 1e-12:
            better_any = True
    for c in minimize_cols:
        if p[c] > q[c] + 1e-12:
            return False
        if p[c] < q[c] - 1e-12:
            better_any = True
    return better_any


def nondominated_sort(df, maximize_cols, minimize_cols):
    """Deb et al. (2002) fast non-dominated sorting.

    Parameters
    ----------
    df : pd.DataFrame
        One row per candidate solution (model × dataset × mode × mitigation).
    maximize_cols, minimize_cols : list of str
        Objective column names.

    Returns
    -------
    list of list of int
        Each inner list holds positional indices into ``df`` belonging to
        that front (front 0 = Pareto-optimal / non-dominated).
    """
    points = df.reset_index(drop=True)
    n = len(points)
    if n == 0:
        return []

    # Domination matrix: D[i, j] = i dominates j
    dom = np.zeros((n, n), dtype=bool)
    for i in range(n):
        pi = points.iloc[i]
        for j in range(n):
            if i != j:
                dom[i, j] = _dominates(pi, points.iloc[j], maximize_cols, minimize_cols)

    n_dominated = dom.sum(axis=0).astype(int)  # how many points dominate each i
    dominated_sets = [set(np.where(dom[i])[0]) for i in range(n)]

    fronts = []
    current_front = [i for i in range(n) if n_dominated[i] == 0]
    while current_front:
        fronts.append(current_front)
        next_front = []
        for i in current_front:
            for j in dominated_sets[i]:
                n_dominated[j] -= 1
                if n_dominated[j] == 0:
                    next_front.append(j)
        current_front = next_front

    return fronts


def pareto_frontier(df, maximize_cols, minimize_cols):
    """Return the first (non-dominated) Pareto frontier and all fronts.

    Returns
    -------
    frontier_df : pd.DataFrame
        Rows on the Pareto front (front 0).
    fronts : list of list of int
        All non-dominated fronts (positional indices into ``df``).
    """
    fronts = nondominated_sort(df, maximize_cols, minimize_cols)
    if not fronts:
        return df.iloc[[]].copy(), fronts
    return df.iloc[fronts[0]].copy(), fronts


# ═══════════════════════════════════════════════════════════════════════
# I3 — Fairness gains with minimal cost
# ═══════════════════════════════════════════════════════════════════════


def fairness_gain_summary(df, baseline_mitigation="baseline",
                          eod_col="eod", acc_col="accuracy",
                          prox_col="proximity", mode_col="mode",
                          model_col="model", ds_col="dataset",
                          mit_col="mitigation"):
    """For each (dataset, mode, model), compare mitigations to baseline.

    Computes the ΔEOD (fairness gain), Δaccuracy, and Δproximity of each
    mitigation relative to the baseline, plus a simple "efficiency" score
    = |ΔEOD| / (|Δaccuracy| + |Δproximity| + eps). Higher efficiency =
    more fairness gained per unit of accuracy/recourse cost.

    Returns a pd.DataFrame sorted by efficiency descending.
    """
    eps = 1e-9
    rows = []
    grouped = df.groupby([ds_col, mode_col, model_col])
    for (ds, mode, mk), g in grouped:
        base = g[g[mit_col] == baseline_mitigation]
        if base.empty:
            continue
        base_row = base.iloc[0]
        base_eod = float(base_row[eod_col])
        base_acc = float(base_row[acc_col])
        base_prox = float(base_row[prox_col]) if prox_col in base_row else 0.0

        for _, r in g.iterrows():
            if r[mit_col] == baseline_mitigation:
                continue
            d_eod = base_eod - float(r[eod_col])      # positive = fairness improved
            d_acc = float(r[acc_col]) - base_acc       # positive = accuracy improved
            d_prox = float(r[prox_col]) - base_prox    # positive = recourse cost worse
            cost = abs(d_acc) + abs(d_prox)
            efficiency = abs(d_eod) / (cost + eps)
            rows.append({
                "dataset": ds, "mode": mode, "model": mk,
                "mitigation": r[mit_col],
                "delta_eod": round(d_eod, 4),
                "delta_accuracy": round(d_acc, 4),
                "delta_proximity": round(d_prox, 4),
                "efficiency": round(efficiency, 4),
                "base_eod": round(base_eod, 4),
                "new_eod": round(float(r[eod_col]), 4),
                "base_accuracy": round(base_acc, 4),
                "new_accuracy": round(float(r[acc_col]), 4),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("efficiency", ascending=False).reset_index(drop=True)
    return out


def aggregate_tradeoff_df(fairness_df, recourse_df,
                          ds_col="dataset", mode_col="mode",
                          model_col="model", mit_col="mitigation"):
    """Join fairness and recourse results into one trade-off dataframe.

    Averages ΔEOD across protected attributes when more than one is present
    (worst-case / max could also be used; mean keeps it stable).
    """
    f = fairness_df.copy()
    # Average eod/ece/accuracy across protected attributes per config
    f_agg = (f.groupby([ds_col, mode_col, model_col, mit_col])
               .agg(eod=("eod", "mean"),
                    ece=("ece", "mean"),
                    accuracy=("accuracy", "mean"),
                    auc=("auc", "mean"))
               .reset_index())

    r = recourse_df.copy()
    r_agg = (r.groupby([ds_col, mode_col, model_col, mit_col])
               .agg(proximity=("proximity", "mean"),
                    validity_rate=("validity_rate", "mean"),
                    sparsity=("sparsity", "mean"))
               .reset_index())

    merged = f_agg.merge(r_agg, on=[ds_col, mode_col, model_col, mit_col],
                         how="inner")
    return merged
