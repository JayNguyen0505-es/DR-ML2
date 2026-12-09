"""Apply one locked policy after strict ID/grade alignment, never fit externally."""

from pathlib import Path
import numpy as np
import pandas as pd
from dr_ml2.calibrate.itune import predict


def apply(frames, lock):
    policy = lock["policy"]
    names = list(policy["weights"])
    if set(frames) != set(names):
        raise ValueError("Supply exactly the locked members")
    reference = frames[names[0]].copy()
    if not reference.id.is_unique:
        raise ValueError("Duplicate IDs")
    matrix = {}
    for name in names:
        f = frames[name]
        if not f.id.is_unique or set(f.id) != set(reference.id):
            raise ValueError("Member ID mismatch")
        aligned = f.set_index("id").loc[reference.id]
        if "grade" in reference and (
            "grade" not in aligned or not np.array_equal(reference.grade, aligned.grade)
        ):
            raise ValueError("Member label mismatch")
        matrix[name] = aligned.score.to_numpy(float)
        if not np.isfinite(matrix[name]).all():
            raise ValueError("Nonfinite score")
    reference["score"], reference["pred"] = predict(matrix, policy)
    return reference


def load_members(directory, lock):
    return {
        name: pd.read_csv(Path(directory) / (name + ".csv"), dtype={"id": str, "exam": str})
        for name in lock["policy"]["weights"]
    }
