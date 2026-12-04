"""Clinical metrics, confidence intervals and the paired test. NumPy / SciPy / scikit-learn only."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def confusion(y_true, y_pred) -> dict[str, int]:
    y_true, y_pred = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return {
        "tn": int((~y_true & ~y_pred).sum()),
        "fp": int((~y_true & y_pred).sum()),
        "fn": int((y_true & ~y_pred).sum()),
        "tp": int((y_true & y_pred).sum()),
    }


def _ratio(a: int, b: int) -> float:
    return a / b if b else float("nan")


def clinical_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Metrics at one operating point. Pneumonia (1) is the positive class; predict 1 if prob >= threshold."""
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    c = confusion(y_true, prob >= threshold)
    tn, fp, fn, tp, n = c["tn"], c["fp"], c["fn"], c["tp"], len(y_true)
    return {
        "threshold": threshold,
        "n": n,
        **c,
        "accuracy": _ratio(tp + tn, n),
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "ppv": _ratio(tp, tp + fp),
        "npv": _ratio(tn, tn + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "auc": float(roc_auc_score(y_true, prob))
        if len(set(y_true.tolist())) == 2
        else float("nan"),
    }


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (same as statsmodels method='wilson')."""
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(center - half), float(center + half)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Paired test of two classifiers on the same images.

    b = only A right, c = only B right. Exact binomial test if b + c < 25, otherwise chi-square with
    continuity correction: the same rule and numbers as statsmodels' mcnemar in the notebook.
    It tests whether these two trained models differ on these images, not whether the two
    training recipes differ: that needs several seeds per recipe.
    """
    y_true = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    out = {
        "both_right": int((a_ok & b_ok).sum()),
        "a_only": b,
        "b_only": c,
        "both_wrong": int((~a_ok & ~b_ok).sum()),
    }
    if b + c == 0:
        return {**out, "method": "none", "statistic": 0.0, "p_value": 1.0}
    if b + c < 25:
        p = min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))
        return {**out, "method": "exact", "statistic": float(min(b, c)), "p_value": float(p)}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {
        **out,
        "method": "chi2_cc",
        "statistic": float(chi2),
        "p_value": float(stats.chi2.sf(chi2, 1)),
    }


def bootstrap_auc_ci(y_true, prob, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for AUC, resampling images with replacement."""
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() != y_true[idx].max():
            aucs.append(roc_auc_score(y_true[idx], prob[idx]))
    lo, hi = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def threshold_for_sensitivity(y_true, prob, target: float = 0.98) -> float:
    """Highest threshold whose sensitivity on (y_true, prob) is at least `target`.

    Fit it on the validation split and report it on test; picking it on test would be optimistic.
    """
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    pos = np.sort(prob[y_true == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("no positive cases")
    k = int(np.ceil(target * len(pos)))  # need at least k positives at or above the threshold
    return float(pos[max(k, 1) - 1])


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE of P(pneumonia) with equal-width bins."""
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(ece)


def contrast_check(images, y_true, prob, threshold: float = 0.5) -> dict:
    """How much of the signal is plain image contrast? Uses the pixel SD of each source image.

    Reports the AUC of "lower contrast = pneumonia" on its own, the rank correlation between
    contrast and P(pneumonia) among normal images, and the false-alarm rate per contrast quartile
    of the normal images (quartile 1 = flattest films).
    """
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    sd = np.asarray(images, dtype=float).reshape(len(y_true), -1).std(1)
    normal = y_true == 0
    edges = np.quantile(sd[normal], [0.25, 0.5, 0.75])
    quartile = np.digitize(sd[normal], edges)
    flagged = prob[normal] >= threshold
    return {
        "auc_contrast_only": float(roc_auc_score(y_true, -sd)),
        "spearman_contrast_vs_prob_normals": float(stats.spearmanr(sd[normal], prob[normal])[0]),
        "median_sd": {
            "normal": float(np.median(sd[normal])),
            "pneumonia": float(np.median(sd[~normal])),
        },
        "normal_sd_quartile_edges": [float(e) for e in edges],
        "false_alarm_rate_by_quartile": [float(flagged[quartile == q].mean()) for q in range(4)],
    }
