"""Release-exam maximum grade/score; incomplete pairs remain image-only."""

import numpy as np


def aggregate_exams(frame, cutoffs):
    if not {"id", "exam", "side", "grade", "score"} <= set(frame):
        raise ValueError("Exam metadata required")
    if not frame.id.is_unique or frame[["exam", "side"]].isna().any().any():
        raise ValueError("Invalid image or exam identity")
    if frame.duplicated(["exam", "side"]).any():
        raise ValueError("Duplicate eye in an exam")
    complete = frame.loc[frame.groupby("exam").exam.transform("size").eq(2)]
    if not complete.groupby("exam").side.apply(lambda x: set(x) == {"left", "right"}).all():
        raise ValueError("Expected left/right pairs")
    out = complete.groupby("exam")[["grade", "score"]].max().reset_index()
    out["id"] = out.exam.astype(str)
    out["pred"] = np.searchsorted(cutoffs, out.score, side="right")
    return out
