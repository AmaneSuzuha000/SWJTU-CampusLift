"""Statistical helpers for paired cross-simulator validation.

The paired t-test used previously only tests whether the mean difference is
zero; failing to reject that null hypothesis is *not* evidence of equivalence.
This module implements a pre-specified two one-sided tests (TOST) procedure
with an explicit equivalence margin and a 90 % confidence interval.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sp_stats


def paired_tost(
    ps_values: list[float] | np.ndarray,
    py_values: list[float] | np.ndarray,
    margin_s: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two one-sided paired equivalence test (TOST) for mean difference.

    Parameters
    ----------
    ps_values, py_values:
        Paired observations from the two simulators on identical CRN seeds.
    margin_s:
        Pre-declared equivalence margin in seconds. Equivalent iff the 90 %
        confidence interval for the paired mean difference lies inside
        ``[-margin_s, +margin_s]``.
    alpha:
        One-sided significance level for each TOST bound (default 0.05).

    Returns
    -------
    dict with descriptive statistics, 90 % CI, TOST p-values, and the
    conventional paired t-test p-value (reported only as a descriptive test of
    zero mean difference, never as proof of equivalence).
    """
    x = np.asarray(ps_values, dtype=float)
    y = np.asarray(py_values, dtype=float)
    if x.shape != y.shape:
        raise ValueError("ps_values and py_values must have identical shapes")
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("paired_tost requires at least two paired observations")
    if not (margin_s > 0.0):
        raise ValueError("margin_s must be positive")

    diffs = x - y
    n = int(len(diffs))
    df = n - 1
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    se_diff = sd_diff / math.sqrt(n)
    t_crit_90 = float(sp_stats.t.ppf(1.0 - alpha, df))
    ci90_lower = mean_diff - t_crit_90 * se_diff
    ci90_upper = mean_diff + t_crit_90 * se_diff

    if se_diff < 1e-12:
        # Degenerate zero-variance paired differences.
        if abs(mean_diff) < float(margin_s):
            p_lower = 0.0
            p_upper = 0.0
            t_lower = math.inf if mean_diff > -float(margin_s) else -math.inf
            t_upper = math.inf if mean_diff < float(margin_s) else -math.inf
        else:
            p_lower = 0.0 if mean_diff > float(margin_s) else 1.0
            p_upper = 1.0 if mean_diff > float(margin_s) else 0.0
            t_lower = 0.0
            t_upper = 0.0
    else:
        # H0_lower: mu <= -margin  (reject for large positive t_lower)
        # H0_upper: mu >= +margin  (reject for large negative t_upper)
        t_lower = (mean_diff + float(margin_s)) / se_diff
        t_upper = (mean_diff - float(margin_s)) / se_diff
        p_lower = float(1.0 - sp_stats.t.cdf(t_lower, df))
        p_upper = float(sp_stats.t.cdf(t_upper, df))

    tost_p = max(p_lower, p_upper)
    try:
        if se_diff < 1e-12 and sd_diff == 0.0:
            t_stat, t_p = (0.0, 1.0) if abs(mean_diff) < 1e-12 else (float(np.sign(mean_diff) * np.inf), 0.0)
        else:
            t_res = sp_stats.ttest_rel(x, y)
            t_stat = float(t_res.statistic)
            t_p = float(t_res.pvalue)
    except Exception:  # noqa: BLE001 - defensive for degenerate inputs
        t_stat, t_p = 0.0, 1.0

    return {
        "n_pairs": n,
        "margin_s": round(float(margin_s), 6),
        "alpha": round(float(alpha), 6),
        "paired_mean_diff_s": round(mean_diff, 6),
        "paired_sd_diff_s": round(sd_diff, 6),
        "paired_se_diff_s": round(se_diff, 6),
        "ci90_lower_s": round(float(ci90_lower), 6),
        "ci90_upper_s": round(float(ci90_upper), 6),
        "tost_t_lower": round(float(t_lower), 6) if math.isfinite(t_lower) else t_lower,
        "tost_t_upper": round(float(t_upper), 6) if math.isfinite(t_upper) else t_upper,
        "tost_p_lower": round(float(p_lower), 8),
        "tost_p_upper": round(float(p_upper), 8),
        "tost_p_value": round(float(tost_p), 8),
        "equivalent": bool(tost_p < float(alpha)),
        "paired_ttest_t": round(float(t_stat), 4) if math.isfinite(t_stat) else t_stat,
        "paired_ttest_p": round(float(t_p), 6),
        "note": (
            "Equivalent iff TOST p < alpha (the 90% CI lies within +/- margin_s). "
            "The conventional paired t-test p-value is descriptive only."
        ),
    }
