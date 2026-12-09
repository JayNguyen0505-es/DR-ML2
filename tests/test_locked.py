from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from dr_ml2.runtime import read, fold, group_keys
from dr_ml2.ensemble.locked import apply


def test_locked_ensemble_preserved_and_id_aligned():
    lock = read(Path(__file__).resolve().parents[1] / "configs/itune_locked.json")
    assert lock["candidate"] == "mean::bootstrap_nm"
    assert lock["policy"]["weights"] == {
        "I768single": 0.25,
        "A600single": 0.25,
        "B7512single": 0.25,
        "DINO518d4": 0.25,
    }
    frames = {
        k: pd.DataFrame(dict(id=["x", "y"], grade=[0, 2], score=[0.0, 2.0]))
        for k in lock["policy"]["weights"]
    }
    frames["DINO518d4"] = frames["DINO518d4"].iloc[::-1]
    result = apply(frames, lock)
    np.testing.assert_allclose(result.score, [0.0, 2.0])
    frames["DINO518d4"] = frames["DINO518d4"].assign(grade=4)
    with pytest.raises(ValueError):
        apply(frames, lock)


def test_folds_keep_same_source_patient_together():
    f = pd.DataFrame(
        dict(source=["EyePACS", "EyePACS", "APTOS"], patient=["p", "p", "q"], id=["l", "r", "q"])
    )
    x = fold(group_keys(f))
    assert x[0] == x[1]
