"""Check aggregate numeric consistency without case-level labels."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from dr_ml2.evaluate.metrics import qwk


def check(root):
    checks = 0
    for filename in ("itune_locked.json", "b7_members_fullb.json"):
        data = json.loads((root / filename).read_text())
        for models in data["panels"].values():
            for metric in models.values():
                cm = np.asarray(metric["confusion"], dtype=int)
                assert cm.shape == (5, 5) and cm.sum() == metric["n"]
                assert np.isclose(np.trace(cm) / cm.sum(), metric["accuracy"], atol=1e-14)
                y = np.repeat(np.arange(5), cm.sum(1))
                p = np.concatenate([np.repeat(np.arange(5), r) for r in cm])
                assert np.isclose(qwk(y, p), metric["qwk"], atol=1e-14)
                checks += 3
    locked = json.loads((root / "itune_locked.json").read_text())
    assert len(locked["paired"]) == locked["holm_family_size"] == 36
    csv = pd.read_csv(root / "itune_metrics.csv")
    for row in csv.itertuples():
        original = locked["panels"][row.panel][row.model]
        assert row.n == original["n"] and np.isclose(row.qwk, original["qwk"], rtol=0, atol=1e-15)
        checks += 2
    return checks


if __name__ == "__main__":
    n = check(Path(__file__).resolve().parents[1] / "results")
    print(f"{n} aggregate result checks passed")
