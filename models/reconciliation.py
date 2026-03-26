"""
reconciliation.py  —  Hierarchical forecast reconciliation (FIX 6)

FMCG clients need forecasts at multiple levels simultaneously:
  total brand → variant → SKU → region

Bottom-up forecasts for each leaf won't sum to the top-level forecast.
This module reconciles them using:
  1. Bottom-Up (BU): aggregate leaf forecasts upward  — fastest
  2. Top-Down  (TD): allocate top forecast by historical share — good when
     top-level model is most accurate
  3. MinT (Minimum Trace): optimal linear reconciliation that minimises
     total forecast variance — best overall but requires variance estimates

Usage
-----
  from reconciliation import reconcile_hierarchy

  # forecasts: dict of {level_name: forecast_array}  e.g.
  #   {"Total": array(36,), "Chocolate": array(36,), "Caramel": array(36,)}
  # hierarchy: dict mapping each node to its parent
  #   {"Chocolate": "Total", "Caramel": "Total"}
  # series_history: dict of {level_name: historical_array}

  reconciled = reconcile_hierarchy(forecasts, hierarchy, series_history,
                                   method="mint")
  # Returns same structure as forecasts, values now consistent across levels.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def _build_S_matrix(hierarchy: dict, all_nodes: list) -> np.ndarray:
    """
    Build the summing matrix S where S @ bottom_forecasts = all_level_forecasts.
    Rows = all nodes, columns = leaf nodes only.

    hierarchy: {child: parent} mapping.  Roots have no entry.
    """
    leaves = [n for n in all_nodes if n not in hierarchy.values() or
              not any(p == n for p in hierarchy.values())]
    # Actually: leaves are nodes that have no children
    children_of = {}
    for child, parent in hierarchy.items():
        children_of.setdefault(parent, []).append(child)
    leaves = [n for n in all_nodes if n not in children_of]

    n_all   = len(all_nodes)
    n_leaf  = len(leaves)
    idx_all = {n: i for i, n in enumerate(all_nodes)}
    idx_leaf = {n: i for i, n in enumerate(leaves)}

    S = np.zeros((n_all, n_leaf), dtype=float)

    def _fill(node, leaf_col):
        """Recursively mark which leaves belong under each node."""
        if node in idx_leaf:
            S[idx_all[node], idx_leaf[node]] = 1.0
        if node in children_of:
            for child in children_of[node]:
                _fill(child, leaf_col)

    # Start from roots
    roots = [n for n in all_nodes if n not in hierarchy]
    for root in roots:
        _fill(root, None)

    return S, leaves, roots


def _bottom_up(forecasts: dict, hierarchy: dict) -> dict:
    """Aggregate leaf forecasts upward through the tree."""
    children_of = {}
    for child, parent in hierarchy.items():
        children_of.setdefault(parent, []).append(child)

    all_nodes = list(forecasts.keys())
    leaves    = [n for n in all_nodes if n not in children_of]
    reconciled = {n: forecasts[n].copy() for n in leaves}

    # Topological order — leaves to roots
    def _aggregate(node):
        if node in reconciled:
            return reconciled[node]
        if node not in children_of:
            reconciled[node] = forecasts[node].copy()
            return reconciled[node]
        child_sum = sum(_aggregate(c) for c in children_of[node])
        reconciled[node] = child_sum
        return child_sum

    for n in all_nodes:
        _aggregate(n)

    return reconciled


def _top_down(forecasts: dict, hierarchy: dict,
              series_history: dict) -> dict:
    """
    Top-down: scale child forecasts so they sum exactly to the parent.
    Proportions are derived from the average historical share over the
    last min(24, len) observations.
    """
    children_of = {}
    for child, parent in hierarchy.items():
        children_of.setdefault(parent, []).append(child)

    reconciled = {n: forecasts[n].copy() for n in forecasts}

    def _td_node(node):
        if node not in children_of:
            return
        children = children_of[node]
        parent_fc = reconciled[node]

        # Historical proportions
        hist_window = 24
        shares = {}
        for c in children:
            if c in series_history and node in series_history:
                h_c = np.asarray(series_history[c],  dtype=float)[-hist_window:]
                h_p = np.asarray(series_history[node], dtype=float)[-hist_window:]
                mask = np.abs(h_p) > 1e-9
                if mask.sum() > 0:
                    shares[c] = float(np.mean(h_c[mask] / h_p[mask]))
                else:
                    shares[c] = 1.0 / len(children)
            else:
                shares[c] = 1.0 / len(children)

        # Normalise shares to sum to 1
        total = sum(shares.values())
        if total < 1e-9:
            total = len(children)
            shares = {c: 1.0/len(children) for c in children}
        shares = {c: v/total for c, v in shares.items()}

        for c in children:
            reconciled[c] = parent_fc * shares[c]
            _td_node(c)

    roots = [n for n in forecasts if n not in hierarchy]
    for r in roots:
        _td_node(r)

    return reconciled


def _mint_shrink(forecasts: dict, hierarchy: dict,
                 series_history: dict) -> dict:
    """
    MinT (Minimum Trace) reconciliation with shrinkage covariance estimator.

    Minimises the sum of forecast variances across all levels subject to
    the constraint that forecasts are coherent (sum to parent).

    P = S (S'W^{-1}S)^{-1} S'W^{-1}
    reconciled_fc = S @ P @ base_fc   →  all levels consistent

    W = shrinkage estimator of in-sample residual covariance across levels.
    """
    all_nodes = list(forecasts.keys())
    horizon   = len(next(iter(forecasts.values())))

    S, leaves, roots = _build_S_matrix(hierarchy, all_nodes)
    n_all  = len(all_nodes)
    n_leaf = len(leaves)
    idx    = {n: i for i, n in enumerate(all_nodes)}

    # Base forecast vector (length n_all × horizon)
    y_hat = np.vstack([forecasts[n] for n in all_nodes])  # (n_all, horizon)

    # Residual covariance estimate from history
    min_hist = 12
    res_matrix = []
    for n in all_nodes:
        if n in series_history:
            h = np.asarray(series_history[n], dtype=float)
            if len(h) >= min_hist:
                # Simple in-sample residuals: difference from rolling 1-step-ahead
                resid = np.diff(h)[-min_hist:]
                res_matrix.append(resid)
            else:
                res_matrix.append(np.zeros(min_hist))
        else:
            res_matrix.append(np.zeros(min_hist))

    R = np.vstack(res_matrix)  # (n_all, min_hist)
    # Shrinkage diagonal covariance
    W_diag = np.var(R, axis=1, ddof=1) + 1e-6
    W      = np.diag(W_diag)
    W_inv  = np.diag(1.0 / W_diag)

    # MinT reconciliation: P = S (S'W^{-1}S)^{-1} S'W^{-1}
    try:
        StWiS = S.T @ W_inv @ S
        StWiS_inv = np.linalg.pinv(StWiS)
        P = S @ StWiS_inv @ S.T @ W_inv
        y_tilde = P @ y_hat  # (n_all, horizon)
    except Exception:
        # Fallback to bottom-up if matrix inversion fails
        return _bottom_up(forecasts, hierarchy)

    return {n: y_tilde[idx[n]] for n in all_nodes}


def reconcile_hierarchy(forecasts: Dict[str, np.ndarray],
                        hierarchy: Dict[str, str],
                        series_history: Optional[Dict[str, np.ndarray]] = None,
                        method: str = "mint") -> Dict[str, np.ndarray]:
    """
    Reconcile a set of hierarchical forecasts so they are coherent.

    Parameters
    ----------
    forecasts      : {level_name: np.array(horizon,)} — one per hierarchy node
    hierarchy      : {child: parent} — defines tree structure; roots omitted
    series_history : {level_name: np.array} — historical values for proportion/
                     covariance estimation.  Required for 'mint' and 'top_down'.
    method         : 'mint' | 'bottom_up' | 'top_down'

    Returns
    -------
    Dict[str, np.ndarray] — same structure as forecasts, values reconciled.
    """
    if not forecasts or not hierarchy:
        return forecasts

    # Ensure all arrays are np.ndarray
    forecasts = {k: np.asarray(v, dtype=float) for k, v in forecasts.items()}

    if method == "bottom_up":
        return _bottom_up(forecasts, hierarchy)
    elif method == "top_down":
        return _top_down(forecasts, hierarchy, series_history or {})
    else:
        return _mint_shrink(forecasts, hierarchy, series_history or {})