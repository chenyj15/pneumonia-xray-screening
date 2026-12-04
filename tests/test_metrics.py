"""The statistics must reproduce what the notebook printed with sklearn and statsmodels."""

import numpy as np
import pytest

from pxs import metrics as M


def labels_and_probs(tn, fp, fn, tp):
    y = np.r_[np.zeros(tn + fp), np.ones(fn + tp)].astype(int)
    p = np.r_[np.full(tn, 0.1), np.full(fp, 0.9), np.full(fn, 0.1), np.full(tp, 0.9)]
    return y, p


def test_clinical_metrics_match_final_notebook_run():
    # confusion matrix printed by the final notebook: TN 161, FP 73, FN 1, TP 389
    m = M.clinical_metrics(*labels_and_probs(161, 73, 1, 389))
    assert (m["tn"], m["fp"], m["fn"], m["tp"], m["n"]) == (161, 73, 1, 389, 624)
    assert round(m["accuracy"], 4) == 0.8814
    assert round(m["f1"], 4) == 0.9131
    assert round(m["sensitivity"], 4) == 0.9974
    assert round(m["specificity"], 4) == 0.6880


def test_threshold_is_inclusive():
    m = M.clinical_metrics([0, 1], [0.5, 0.5], threshold=0.5)
    assert (m["fp"], m["tp"]) == (1, 1)


@pytest.mark.parametrize(
    "k, lo, hi",
    [(550, 0.8537, 0.9045), (536, 0.8295, 0.8841), (562, 0.8747, 0.9217), (563, 0.8764, 0.9231)],
)
def test_wilson_matches_statsmodels_output_in_notebook(k, lo, hi):
    a, b = M.wilson_ci(k, 624)
    assert (round(a, 4), round(b, 4)) == (lo, hi)


def paired(b, c, both_right, both_wrong):
    """Truth all 1; A right on both_right + b, B right on both_right + c."""
    n = both_right + b + c + both_wrong
    y = np.ones(n, int)
    a = np.r_[np.ones(both_right + b), np.zeros(c + both_wrong)]
    bb = np.r_[np.ones(both_right), np.zeros(b), np.ones(c), np.zeros(both_wrong)]
    return y, a, bb


def test_mcnemar_chi2_matches_final_notebook():
    r = M.mcnemar(*paired(21, 7, 529, 67))
    assert (r["both_right"], r["a_only"], r["b_only"], r["both_wrong"]) == (529, 21, 7, 67)
    assert r["method"] == "chi2_cc"
    assert round(r["statistic"], 4) == 6.0357
    assert round(r["p_value"], 4) == 0.0140


def test_mcnemar_slide_run_is_exactly_null():
    # the slides' run: 31 disagreements split 15 / 16
    r = M.mcnemar(*paired(15, 16, 562 - 15, 624 - 562 - 16))
    assert r["statistic"] == 0.0 and r["p_value"] == 1.0


def test_mcnemar_exact_branch():
    r = M.mcnemar(*paired(8, 1, 10, 0))
    assert r["method"] == "exact"
    assert r["p_value"] == pytest.approx(2 * (1 + 9) / 2**9)


def test_threshold_for_sensitivity_reaches_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 500), 0, 1)
    for target in (0.9, 0.95, 0.98, 1.0):
        t = M.threshold_for_sensitivity(y, p, target)
        assert M.clinical_metrics(y, p, t)["sensitivity"] >= target
        # and it is the highest such threshold
        assert M.clinical_metrics(y, p, np.nextafter(t, 1))["sensitivity"] < target


def test_bootstrap_auc_ci_brackets_auc():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 300), 0, 1)
    auc = M.clinical_metrics(y, p)["auc"]
    lo, hi = M.bootstrap_auc_ci(y, p, n_boot=300)
    assert lo < auc < hi


def test_ece():
    rng = np.random.default_rng(2)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert M.expected_calibration_error(y, p) < 0.02
    assert M.expected_calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.2


def test_contrast_check():
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(40, int), np.ones(40, int)]
    spread = np.where(y == 1, 10, 40)[:, None, None]  # pneumonia images are flatter
    images = np.clip(128 + rng.normal(0, 1, (80, 8, 8)) * spread, 0, 255)
    sd = images.reshape(80, -1).std(1)
    p = np.where(y == 1, 0.9, np.where(sd < np.median(sd[y == 0]), 0.8, 0.1))
    c = M.contrast_check(images, y, p)
    assert c["auc_contrast_only"] > 0.99
    assert c["spearman_contrast_vs_prob_normals"] < -0.5
    assert (
        c["false_alarm_rate_by_quartile"][0] == 1.0 and c["false_alarm_rate_by_quartile"][3] == 0.0
    )
