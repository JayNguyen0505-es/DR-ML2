"""Source-only selection, ordered calibration and deterministic greedy ensembling."""

import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix

CUTS = np.arange(4) + 0.5


def qwk(y, p):
    y, p = np.asarray(y), np.asarray(p)
    # Explicit five-grade expected-disagreement form, including absent classes.
    den = np.mean(y * y) + np.mean(p * p) - 2 * np.mean(y) * np.mean(p)
    return float(1 - np.mean((y - p) ** 2) / den) if den > 0 else 0.0


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def ranking(frame, scores):
    values = []
    areas = []
    for source in sorted(frame.source.unique()):
        take = np.asarray(frame.source == source)
        y = frame.grade.to_numpy()[take]
        values.append(qwk(y, np.searchsorted(CUTS, np.asarray(scores)[take], side="right")))
        a = auc(y >= 2, np.asarray(scores)[take])
        if a is not None:
            areas.append(a)
    return float(np.mean(values)), float(np.mean(areas)) if areas else -1.0


def fit_cutoffs(y, s):
    """Pooled-source QWK coordinate search, exact sorted split candidates, <=100 sweeps.

    Sufficient statistics evaluate all candidate boundaries in O(N) per coordinate.
    Candidate equality sends the score to the upper grade, as searchsorted right.
    """
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Nonfinite calibration scores")
    order = np.argsort(s, kind="stable")
    ss = s[order]
    yy = y[order]
    unique = np.unique(ss)
    mid = (unique[:-1] + unique[1:]) / 2
    candidates = np.r_[
        np.nextafter(unique[0], -np.inf), mid, np.nextafter(unique[-1], np.inf), CUTS
    ]
    candidates = np.unique(candidates)
    idx = np.searchsorted(ss, candidates, side="left")
    cumulative = np.r_[0.0, np.cumsum(yy)]
    t = CUTS.copy()

    def key(v):
        return (float(np.sum((v - CUTS) ** 2)), tuple(v))

    for sweep in range(100):
        old = t.copy()
        for j in range(4):
            pred = np.searchsorted(t, ss, side="right").astype(float)
            lo = -np.inf if j == 0 else t[j - 1]
            hi = np.inf if j == 3 else t[j + 1]
            valid = (candidates > lo) & (candidates < hi)
            c = candidates[valid]
            ci = idx[valid]
            cur = np.searchsorted(ss, t[j], side="left")
            delta_n = cur - ci
            delta_y = cumulative[cur] - cumulative[ci]
            sum_p = pred.sum() + delta_n
            sum_p2 = (pred * pred).sum() + (2 * j + 1) * delta_n
            sum_err = ((yy - pred) ** 2).sum() + (2 * j + 1) * delta_n - 2 * delta_y
            den = (yy * yy).sum() + sum_p2 - 2 * yy.mean() * sum_p
            scores = np.divide(sum_err, den, out=np.ones_like(den), where=den > 0)
            best = float(np.min(scores))
            tied = np.flatnonzero(np.isclose(scores, best, rtol=0, atol=1e-12))
            chosen = min(tied, key=lambda k: ((c[k] - CUTS[j]) ** 2, c[k]))
            t[j] = c[chosen]
        if np.array_equal(old, t):
            break
    assert (np.diff(t) > 0).all()
    return t


def greedy(frame, predictions):
    """Improvement-only greedy selection among the four amended candidates."""
    chosen = []
    trace = []
    current = None
    for step in range(min(4, len(predictions))):
        trials = []
        for name, s in predictions.items():
            if name in chosen:
                continue
            proposal = np.mean([predictions[k] for k in chosen] + [s], axis=0)
            trials.append((ranking(frame, proposal), name, proposal))
        trials.sort(key=lambda z: (-z[0][0], -z[0][1], z[1]))
        rank, name, proposal = trials[0]
        if len(chosen) >= 1 and rank[0] < current[0] + 0.002:
            break
        chosen.append(name)
        current = rank
        trace.append(dict(member=name, mean_qwk=rank[0], referable_auc=rank[1], forced=False))
    return chosen, trace


def describe(y, s, cuts=CUTS):
    y = np.asarray(y)
    s = np.asarray(s)
    p = np.searchsorted(cuts, s, side="right")
    return describe_predictions(y, s, p)


def describe_predictions(y, s, p):
    y = np.asarray(y)
    s = np.asarray(s)
    p = np.asarray(p)
    cm = confusion_matrix(y, p, labels=range(5))
    denom = cm.sum(1)
    return dict(
        n=len(y),
        qwk=qwk(y, p),
        accuracy=float(np.mean(y == p)),
        mae=float(np.mean(abs(y - p))),
        any_auc=auc(y >= 1, s),
        referable_auc=auc(y >= 2, s),
        referable_sensitivity=float(np.mean(p[y >= 2] >= 2)) if (y >= 2).any() else None,
        referable_specificity=float(np.mean(p[y < 2] < 2)) if (y < 2).any() else None,
        recall=[float(cm[k, k] / denom[k]) if denom[k] else None for k in range(5)],
        confusion=cm.tolist(),
    )
