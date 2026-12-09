"""Locked score evaluation with paired exam-cluster uncertainty."""

from itertools import combinations

import numpy as np
from scipy.stats import binomtest
from dr_ml2.evaluate.metrics import describe_predictions
from dr_ml2.stats import weighted
from dr_ml2.stats.cluster import bootstrap, bounds, permutation
from dr_ml2.stats.operating import operating_points


def evaluate_frame(frame, models, draws=2000, seed=42, screening=False):
    if draws < 1:
        raise ValueError("draws must be positive")
    if not len(frame) or not frame.id.is_unique:
        raise ValueError("Empty panel or duplicate IDs")
    f = frame.copy()
    if "exam" not in f:
        f["exam"] = f.id
    if f.exam.isna().any() or not f.grade.between(0, 4).all():
        raise ValueError("Invalid exam/grade")
    columns = {}
    for name in models:
        s = f[name + "_score"].to_numpy(float)
        p = f[name + "_pred"].to_numpy(int)
        if not np.isfinite(s).all() or not np.isin(p, range(5)).all():
            raise ValueError("Invalid predictions")
        columns[name] = (s, p)
    distribution = bootstrap(f, columns, draws=draws, seed=seed)
    metrics = {}
    for name, (s, p) in columns.items():
        value = describe_predictions(f.grade, s, p)
        value["intervals"] = {
            metric: bounds(distribution[name][:, j]) for j, metric in enumerate(weighted.LABELS)
        }
        value["finite_bootstraps"] = np.isfinite(distribution[name]).sum(0).tolist()
        if screening and (f.grade >= 2).nunique() == 2:
            # Bounded one-draw evaluation plus one bootstrap draw at a time.
            y = f.grade.to_numpy(int) >= 2
            point = operating_points(np.ones((1, len(f))), y, s)
            clusters = np.unique(f.exam, return_inverse=True)[1]
            n = clusters.max() + 1
            rng = np.random.default_rng(seed)
            endpoints = {k: [] for k in point}
            for _ in range(draws):
                w = rng.multinomial(n, np.full(n, 1 / n))[clusters][None, :]
                if not (w @ y).item() or not (w @ ~y).item():
                    continue
                for key, v in operating_points(w, y, s).items():
                    endpoints[key].append(v["point"])
            for key in point:
                point[key]["ci"] = bounds(endpoints[key])
            value["roc_points_descriptive"] = point
        metrics[name] = value
    pairs = []
    y = f.grade.to_numpy(int)
    for old, new in combinations(models, 2):
        a = columns[new][1]
        b = columns[old][1]
        gain = int(((a == y) & (b != y)).sum())
        loss = int(((a != y) & (b == y)).sum())
        delta, p = permutation(f, a, b, draws=draws, seed=seed)
        pairs.append(
            dict(
                candidate=new,
                baseline=old,
                delta_qwk=delta,
                delta_qwk_ci=bounds(distribution[new][:, 1] - distribution[old][:, 1]),
                p=p,
                gained=gain,
                lost=loss,
                mcnemar_descriptive_p=(
                    float(binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0
                ),
            )
        )
    weighted.holm(pairs)
    accuracy_family = [{"p": row["mcnemar_descriptive_p"]} for row in pairs]
    weighted.holm(accuracy_family)
    for row, adjustment in zip(pairs, accuracy_family):
        row["mcnemar_descriptive_holm_p"] = adjustment["holm_p"]
    return dict(
        n=len(f),
        n_clusters=f.exam.nunique(),
        metrics=metrics,
        paired=pairs,
        bootstrap_draws=draws,
        seed=seed,
        holm_family="all pairs in this invocation; published families are retained separately",
        mcnemar="descriptive exact accuracy test; image-level McNemar does not account for paired eyes",
        clustering="release exam if available, otherwise image ID; not complete patient linkage",
    )
