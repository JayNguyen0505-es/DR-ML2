"""Calibration learners; every parameter is fit on supplied source calibration rows."""

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.isotonic import IsotonicRegression
from dr_ml2.evaluate.metrics import CUTS, qwk, fit_cutoffs
from dr_ml2.runtime import group_keys, fold, deadline

DECODERS = ("pooled_nm", "balanced_nm", "bootstrap_nm", "crossfit_nm", "expected_grade")
CORE = ("I768single", "A600single", "B7512single", "DINO518d4")


def mean_qwk(frame, pred):
    values = {
        s: qwk(frame.grade.to_numpy()[frame.source.eq(s)], np.asarray(pred)[frame.source.eq(s)])
        for s in sorted(frame.source.unique())
    }
    return float(np.mean(list(values.values()))), values


def pooled_nm(frame, scores, balanced=False):
    y = frame.grade.to_numpy(int)
    scores = np.asarray(scores)
    # Reuse exact sorted coordinate search as a stable start on this flat objective.
    starts = [CUTS.copy(), fit_cutoffs(y, scores)]
    masks = [frame.source.eq(s).to_numpy() for s in sorted(frame.source.unique())]

    def objective(cuts):
        cuts = np.sort(cuts)
        if np.any(np.diff(cuts) <= 1e-8):
            return 10.0 + float(np.sum(np.maximum(0, 1e-8 - np.diff(cuts))))
        pred = np.searchsorted(cuts, scores, side="right")
        return -float(np.mean([qwk(y[m], pred[m]) for m in masks])) if balanced else -qwk(y, pred)

    trials = []
    for start in starts:
        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-6, "fatol": 1e-9},
        )
        for c in (start, np.sort(result.x)):
            if np.all(np.diff(c) > 1e-8):
                trials.append((objective(c), float(np.sum((c - CUTS) ** 2)), tuple(c)))
    return np.array(min(trials)[2])


def fit_decoder(frame, scores, kind):
    deadline()
    scores = np.asarray(scores)
    if kind == "expected_grade":
        weight = frame.source.map(1 / frame.source.value_counts()).to_numpy()
        iso = IsotonicRegression(y_min=0, y_max=4, out_of_bounds="clip")
        iso.fit(scores, frame.grade, sample_weight=weight)
        return dict(
            kind=kind,
            x=iso.X_thresholds_.tolist(),
            y=iso.y_thresholds_.tolist(),
            cutoffs=CUTS.tolist(),
        )
    if kind == "pooled_nm":
        cuts = pooled_nm(frame, scores)
    elif kind == "balanced_nm":
        cuts = pooled_nm(frame, scores, True)
    elif kind == "bootstrap_nm":
        rng = np.random.default_rng(42)
        groups = group_keys(frame)
        parts = []
        for _ in range(16):
            take = []
            for source in sorted(frame.source.unique()):
                gs = np.unique(groups[frame.source.eq(source)])
                chosen = rng.choice(gs, len(gs), replace=True)
                take.extend(i for g in chosen for i in np.flatnonzero(groups == g))
            take = np.asarray(take)
            parts.append(pooled_nm(frame.iloc[take], scores[take]))
        cuts = np.mean(parts, axis=0)
    elif kind == "crossfit_nm":
        folds = fold(group_keys(frame))
        parts = []
        for k in range(3):
            take = folds != k
            if take.any():
                parts.append(pooled_nm(frame.loc[take], scores[take]))
        cuts = np.mean(parts, axis=0)
    else:
        raise ValueError(kind)
    assert np.all(np.diff(cuts) > 0)
    return dict(kind=kind, cutoffs=cuts.tolist())


def decode(scores, decoder):
    scores = np.asarray(scores, dtype=float)
    if decoder["kind"] == "expected_grade":
        scores = np.interp(scores, decoder["x"], decoder["y"])
    return scores, np.searchsorted(decoder["cutoffs"], scores, side="right")


def weights(frame, matrix, kind):
    if kind in matrix:
        return {kind: 1.0}
    if kind == "mean":
        return {k: 1 / len(CORE) for k in CORE}
    if kind == "nnls":
        x = np.column_stack([matrix[k] for k in CORE])
        w = frame.source.map(1 / frame.source.value_counts()).to_numpy()
        coef, _ = nnls(x * np.sqrt(w[:, None]), frame.grade.to_numpy() * np.sqrt(w))
        if coef.sum() < 1e-12:
            coef = np.ones(len(CORE))
        return dict(zip(CORE, (coef / coef.sum()).tolist()))
    if kind != "greedy":
        raise ValueError(kind)
    folds = fold(group_keys(frame))
    chosen = []
    current = -np.inf
    for _ in CORE:
        trials = []
        for member in CORE:
            if member in chosen:
                continue
            proposal = chosen + [member]
            scores = np.mean([matrix[m] for m in proposal], axis=0)
            pred = np.zeros(len(frame), dtype=int)
            for k in range(3):
                train = folds != k
                test = folds == k
                if not test.any():
                    continue
                cuts = pooled_nm(frame.loc[train], scores[train])
                pred[test] = np.searchsorted(cuts, scores[test], side="right")
            value = mean_qwk(frame, pred)[0]
            trials.append((-value, member))
        neg, member = min(trials)
        value = -neg
        if chosen and value < current + 0.002:
            break
        chosen.append(member)
        current = value
    return {k: 1 / len(chosen) for k in chosen}


def candidates(streams):
    return [
        f"{provider}::{decoder}"
        for provider in [*streams, "mean", "nnls", "greedy"]
        for decoder in DECODERS
    ]


def learn(frame, matrix, provider, decoder):
    w = weights(frame, matrix, provider)
    scores = sum(matrix[k] * v for k, v in w.items())
    return dict(provider=provider, weights=w, decoder=fit_decoder(frame, scores, decoder))


def predict(matrix, policy):
    scores = sum(np.asarray(matrix[k]) * v for k, v in policy["weights"].items())
    return decode(scores, policy["decoder"])


def fit_all(cal, cm, selection, sm, streams):
    """Fit weights once per provider and cache decoder results at this boundary."""
    results = {}
    for provider in [*streams, "mean", "nnls", "greedy"]:
        w = weights(cal, cm, provider)
        c = sum(cm[k] * v for k, v in w.items())
        s = sum(sm[k] * v for k, v in w.items())
        for decoder in DECODERS:
            d = fit_decoder(cal, c, decoder)
            results[f"{provider}::{decoder}"] = decode(s, d)[1]
    return results


def cost(policy_name, streams):
    provider = policy_name.split("::")[0]
    names = [provider] if provider in streams else list(CORE)
    return sum(
        streams[k]["size"] ** 2 * ({"single": 1, "flips": 3, "d4": 8}[streams[k]["policy"]])
        for k in names
    )


def rank(frame, preds, streams):
    scores = {name: mean_qwk(frame, p)[0] for name, p in preds.items()}
    best = max(scores.values())
    tied = [k for k, v in scores.items() if v >= best - 1e-8]
    winner = min(tied, key=lambda k: (cost(k, streams), k))
    return winner, sorted(
        [dict(candidate=k, mean_source_qwk=v, cost=cost(k, streams)) for k, v in scores.items()],
        key=lambda r: (-r["mean_source_qwk"], r["cost"], r["candidate"]),
    )
