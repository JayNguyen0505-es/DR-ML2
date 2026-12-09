"""Frozen U/FIX2 sufficient statistics; undefined metrics remain NaN."""

import numpy as np

LABELS = (
    "Accuracy",
    "QWK",
    "Mild recall",
    "Mild to 0",
    "Any-DR AUC",
    "Ref. AUC",
    "Ref. sens.",
    "Ref. spec.",
)


def ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator != 0,
    )


def auc(weights, labels, scores):
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ordered = weights[:, order]
    positive = np.add.reduceat(ordered * labels[order], starts, axis=1)
    negative = np.add.reduceat(ordered * ~labels[order], starts, axis=1)
    wins = np.sum(positive * (np.cumsum(negative, axis=1) - 0.5 * negative), axis=1)
    return ratio(wins, positive.sum(axis=1) * negative.sum(axis=1))


def qwk(weights, grades, predictions):
    n = weights.sum(axis=1)
    marginal_error = (weights @ (grades**2 + predictions**2)) * n - 2 * (weights @ grades) * (
        weights @ predictions
    )
    return 1 - ratio((weights @ ((grades - predictions) ** 2)) * n, marginal_error)


def evaluate(weights, grades, scores, predictions):
    mild = grades == 1
    referable = grades >= 2
    called = predictions >= 2
    return np.column_stack(
        [
            ratio(weights @ (grades == predictions), weights.sum(axis=1)),
            qwk(weights, grades, predictions),
            ratio(weights @ (mild & (predictions == 1)), weights @ mild),
            ratio(weights @ (mild & (predictions == 0)), weights @ mild),
            auc(weights, grades >= 1, scores),
            auc(weights, referable, scores),
            ratio(weights @ (referable & called), weights @ referable),
            ratio(weights @ (~referable & ~called), weights @ ~referable),
        ]
    )


def summarize(values):
    finite = values[1:][np.isfinite(values[1:])]
    limits = np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None]
    point = float(values[0]) if np.isfinite(values[0]) else None
    return dict(point=point, ci=limits, finite=len(finite))


def holm(records):
    ordered = sorted(records, key=lambda record: record["p"])
    adjusted = 0
    for i, record in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - i) * record["p"]))
        record["holm_p"] = adjusted
