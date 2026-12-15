"""Query-level ranking and abstention metrics for a single labeled commit per fix.

Ranks are one-based. A zero means the label is outside the candidate pool.
All rates are fractions, with None for a zero denominator (JSON null).
"""

from numbers import Integral

import numpy as np


def _ratio(num, den):
    return float(num / den) if den else None


def _ranks(values):
    r = np.asarray(values)
    if r.ndim != 1 or (r.size and (r.dtype.kind not in "iu" or np.any(r < 0))):
        raise ValueError("ranks must be a vector of nonnegative integers")
    return r


def _hits(r):
    return (r > 0) & (r <= 5)


def summarize(ranks, window):
    """Report end-to-end metrics and Hit@5 conditional on label presence.

    The random baseline selects up to five distinct commits uniformly from
    exactly `window` candidates. Even a perfect ranker cannot retrieve an
    out-of-pool target, so those queries score zero for every ranking policy.
    """
    r = _ranks(ranks)
    if (isinstance(window, bool) or not isinstance(window, Integral)
            or window < 1 or np.any(r > window)):
        raise ValueError("window must be a positive integer covering every rank")
    n = len(r)
    present = r > 0
    in_pool = int(present.sum())
    hits = int(_hits(r).sum())
    return {
        "n": n,
        "in_pool": in_pool,
        "hits": hits,
        "pool_recall": _ratio(in_pool, n),
        "conditional_hit5": _ratio(hits, in_pool),
        "hit5": _ratio(hits, n),
        "hit1": _ratio(int((r == 1).sum()), n),
        "mrr": _ratio((1.0 / r[present]).sum(), n),
        "random_hit5": _ratio(in_pool * min(5, int(window)), n * int(window)),
    }


def paired_month_ci(a, b, months, seed=189, reps=4000):
    """95% percentile interval for the per-query mean of paired differences.

    Draw M calendar months with replacement from the M observed months.
    Each draw carries *all* paired observations in its month. Pool the
    resulting sums and counts before dividing to retain per-query weights.
    A single observed month yields a degenerate interval.
    """
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    labels = np.asarray(months)
    if (left.ndim != 1 or not left.size or right.shape != left.shape
            or labels.shape != left.shape):
        raise ValueError("expected three nonempty vectors of equal length")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("utilities must be finite")
    if isinstance(reps, bool) or not isinstance(reps, Integral) or reps < 1:
        raise ValueError("reps must be a positive integer")

    _, group, counts = np.unique(labels, return_inverse=True, return_counts=True)
    sums = np.bincount(group, weights=left - right)
    rng = np.random.default_rng(seed)
    m = len(counts)
    estimates = np.empty(reps)
    for start in range(0, reps, 1024):
        stop = min(start + 1024, reps)
        draw = rng.integers(m, size=(stop - start, m))
        estimates[start:stop] = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def gate_stats(ranks, take):
    """A shown list succeeds if any of its five entries is the labeled target.

    Precision and miss rate use shown queries as their denominator.
    Retained hits measures the fraction of the ungated system's hits kept.
    """
    r = _ranks(ranks)
    mask = np.asarray(take)
    if mask.shape != r.shape or (mask.size and mask.dtype.kind != "b"):
        raise ValueError("take must be a boolean vector aligned with ranks")
    mask = mask.astype(bool, copy=False)
    correct = _hits(r)
    shown = int(mask.sum())
    hits = int(correct[mask].sum())
    return {
        "n": len(r),
        "shown": shown,
        "hits": hits,
        "coverage": _ratio(shown, len(r)),
        "precision": _ratio(hits, shown),
        "miss_rate": _ratio(shown - hits, shown),
        "retained_hits": _ratio(hits, int(correct.sum())),
    }


def risk_curve(ranks, confidence):
    """Return each attainable operating point, accepting tied scores together."""
    r = _ranks(ranks)
    score = np.asarray(confidence, dtype=float)
    if score.shape != r.shape or not np.isfinite(score).all():
        raise ValueError("confidence must be a finite vector aligned with ranks")
    if not len(r):
        return []
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    cumulative = np.cumsum(_hits(r)[order])
    ends = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])
    points = []
    for i in ends.tolist():
        shown, hits = i + 1, int(cumulative[i])
        points.append({
            "shown": shown,
            "coverage": shown / len(r),
            "precision": hits / shown,
            "miss_rate": (shown - hits) / shown,
        })
    return points
