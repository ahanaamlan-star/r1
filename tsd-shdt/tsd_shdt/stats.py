"""Pure-Python statistical analysis module for reproducible TSD-SHDT experiments.

Computes mean, standard deviation, median, 95% confidence intervals (t-interval and
bootstrap), paired t-test, Wilcoxon signed-rank test, Cohen's d / rank-biserial
effect size, and Holm-Bonferroni multiple-comparison adjustment without external libs.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: Sequence[float], ddof: int = 1) -> float:
    if len(xs) <= ddof:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _t_critical_95(df: int) -> float:
    """Two-tailed 95% t-critical value lookup / approximation."""
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 25: 2.060, 29: 2.045, 30: 2.042,
        40: 2.021, 60: 2.000, 120: 1.980,
    }
    if df <= 0:
        return 1.96
    if df in table:
        return table[df]
    keys = sorted(table.keys())
    for k in keys:
        if df < k:
            return table[k]
    return 1.96


def ci_95_t(xs: Sequence[float]) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    if len(xs) == 1:
        return xs[0], xs[0]
    m = mean(xs)
    se = std(xs, ddof=1) / math.sqrt(len(xs))
    t_crit = _t_critical_95(len(xs) - 1)
    return m - t_crit * se, m + t_crit * se


def ci_95_bootstrap(
    xs: Sequence[float], n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    if len(xs) == 1:
        return xs[0], xs[0]
    rng = random.Random(seed)
    n = len(xs)
    means: List[float] = []
    for _ in range(n_boot):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return means[lo_idx], means[hi_idx]


def summarize_series(xs: Sequence[float]) -> Dict[str, float]:
    if not xs:
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    lo, hi = ci_95_t(xs)
    return {
        "n": len(xs),
        "mean": round(mean(xs), 6),
        "std": round(std(xs, ddof=1), 6),
        "median": round(median(xs), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided t-test (a - b) with normal/t approximation and Cohen's d."""
    if len(a) != len(b) or len(a) < 2:
        return {"t_stat": 0.0, "p_value": 1.0, "cohens_d": 0.0}
    diffs = [x - y for x, y in zip(a, b)]
    m_d = mean(diffs)
    s_d = std(diffs, ddof=1)
    if s_d <= 1e-12:
        return {"t_stat": 0.0, "p_value": 1.0 if abs(m_d) <= 1e-12 else 0.0, "cohens_d": 0.0}
    t_stat = m_d / (s_d / math.sqrt(len(diffs)))
    # For n >= 10, t-dist is well approximated or slightly conservative via Cornish-Fisher
    df = len(diffs) - 1
    z_approx = abs(t_stat) * math.sqrt(1.0 - 1.0 / (4.0 * max(1, df)))
    p_val = max(0.0, min(1.0, 2.0 * (1.0 - _norm_cdf(z_approx))))
    cohens_d = m_d / s_d
    return {
        "t_stat": round(t_stat, 6),
        "p_value": round(p_val, 8),
        "cohens_d": round(cohens_d, 6),
    }


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test (two-sided, tie-corrected normal approx)."""
    if len(a) != len(b) or len(a) == 0:
        return {"w_stat": 0.0, "p_value": 1.0, "rank_biserial": 0.0}
    diffs = [(x - y) for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"w_stat": 0.0, "p_value": 1.0, "rank_biserial": 0.0}

    # Assign average ranks to |diff|
    abs_sorted = sorted((abs(d), i, d) for i, d in enumerate(diffs))
    ranks = [0.0] * n
    tie_correction = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_sorted[j][0] - abs_sorted[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        t_cnt = j - i
        if t_cnt > 1:
            tie_correction += (t_cnt ** 3 - t_cnt)
        i = j

    w_plus = sum(r for (_, _, d), r in zip(abs_sorted, ranks) if d > 0)
    w_minus = sum(r for (_, _, d), r in zip(abs_sorted, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)
    total_rank_sum = n * (n + 1) / 2.0
    rank_biserial = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0 else 0.0

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_correction) / 24.0
    if var_w <= 1e-12:
        p_val = 1.0
    else:
        z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        z = max(0.0, z)
        p_val = max(0.0, min(1.0, 2.0 * (1.0 - _norm_cdf(z))))
    return {
        "w_stat": round(w_stat, 4),
        "p_value": round(p_val, 8),
        "rank_biserial": round(rank_biserial, 6),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = (m - rank) * p
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(min(1.0, running_max), 8)
    return adjusted
