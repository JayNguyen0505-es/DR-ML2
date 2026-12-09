"""Descriptive empirical ROC endpoints; never deployment cutoffs."""

import numpy as np
from .weighted import summarize

OPERATING = (
    "Sens. at ≥90% spec.",
    "Sens. at ≥95% spec.",
    "Spec. at ≥90% sens.",
    "Spec. at ≥95% sens.",
)


def operating_points(weights, truth, scores):
    """Empirical, attainable ROC endpoints and their score cutoffs, preserving ties."""
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    ordered = weights[:, order]
    tp = np.column_stack(
        [
            np.zeros(len(weights)),
            np.add.reduceat(ordered * truth[order], starts, axis=1).cumsum(axis=1),
        ]
    )
    fp = np.column_stack(
        [
            np.zeros(len(weights)),
            np.add.reduceat(ordered * ~truth[order], starts, axis=1).cumsum(axis=1),
        ]
    )
    assert (tp[:, -1] > 0).all() and (fp[:, -1] > 0).all()
    sens = tp / tp[:, -1:]
    spec = 1 - fp / fp[:, -1:]
    thresholds = np.r_[np.inf, scores[order][starts]]
    vals = {}
    for floor, name in zip((90, 95, 90, 95), OPERATING):
        if name.startswith("Sens"):
            idx = (100 * fp <= (100 - floor) * fp[:, -1:]).sum(axis=1) - 1
            value = sens[np.arange(len(weights)), idx]
            # Keep highest specificity among equally sensitive rules.
            idx = (sens >= value[:, None]).argmax(axis=1)
        else:
            idx = (100 * tp >= floor * tp[:, -1:]).argmax(axis=1)
            value = spec[np.arange(len(weights)), idx]
        cutoff = thresholds[idx[0]]
        vals[name] = dict(
            **summarize(value),
            cutoff=float(cutoff) if np.isfinite(cutoff) else None,
            sensitivity=float(sens[0, idx[0]]),
            specificity=float(spec[0, idx[0]]),
        )
    return vals
