"""ITUNE paired release-exam bootstrap and whole-cluster swaps."""

import numpy as np
import pandas as pd
from . import weighted
from dr_ml2.evaluate.metrics import qwk


def deadline():
    pass


def bootstrap(f, columns, draws=2000, seed=42):
    ids = pd.factorize(f.exam.astype(str))[0]
    n = ids.max() + 1
    rng = np.random.default_rng(seed)
    y = f.grade.to_numpy(int)
    dist = {k: [] for k in columns}
    for start in range(0, draws, 100):
        deadline()
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(100, draws - start))[:, ids]
        for name, (s, p) in columns.items():
            dist[name].append(weighted.evaluate(w, y, s, p))
    return {k: np.concatenate(v) for k, v in dist.items()}


def bounds(v):
    finite = np.asarray(v)
    finite = finite[np.isfinite(finite)]
    return np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else [None, None]


def permutation(f, a, b, draws=2000, seed=42):
    ids = pd.factorize(f.exam.astype(str))[0]
    n = ids.max() + 1
    y = f.grade.to_numpy(int)
    observed = qwk(y, a) - qwk(y, b)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(draws):
        swap = rng.integers(0, 2, n)[ids].astype(bool)
        d = qwk(y, np.where(swap, b, a)) - qwk(y, np.where(swap, a, b))
        count += abs(d) >= abs(observed) - 1e-12
    return observed, (count + 1) / (draws + 1)
