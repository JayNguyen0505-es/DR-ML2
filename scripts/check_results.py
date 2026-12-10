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
    # Keep the archived full-family correction after filtering the result scope.
    assert locked["holm_family_size"] == 36 and len(locked["paired"]) == 18
    archived = {(r["panel"], r["baseline"]): r for r in locked["paired"]}
    paired = pd.read_csv(root / "itune_paired.csv", float_precision="round_trip")
    assert len(archived) == len(paired)
    assert set(zip(paired.panel, paired.baseline)) == set(archived)
    for row in paired.itertuples():
        original = archived[(row.panel, row.baseline)]
        assert row.panel in locked["panels"] and row.baseline in locked["panels"][row.panel]
        for field in ("permutation_p", "holm_p", "delta_qwk"):
            assert getattr(row, field) == original[field]
        assert [row.delta_qwk_lo, row.delta_qwk_hi] == original["delta_qwk_ci"]
        assert 0 <= row.permutation_p <= row.holm_p <= 1
        checks += 7
    csv = pd.read_csv(root / "itune_metrics.csv")
    for row in csv.itertuples():
        original = locked["panels"][row.panel][row.model]
        assert row.n == original["n"] and np.isclose(row.qwk, original["qwk"], rtol=0, atol=1e-15)
        checks += 2
    return checks


if __name__ == "__main__":
    n = check(Path(__file__).resolve().parents[1] / "results")
    print(f"{n} aggregate result checks passed")
