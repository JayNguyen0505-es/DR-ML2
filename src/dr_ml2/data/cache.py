"""Streaming CPU cache of the historical A/I preprocessing; no RAM image cache."""

from pathlib import Path
import cv2
import pandas as pd
from dr_ml2.preprocessing import apply_clahe


def build(manifest, size):
    # Original A/I cache used bounding crop and OpenCV INTER_LINEAR.
    from dr_ml2.data.compact import crop

    cv2.setNumThreads(1)
    frame = pd.read_csv(manifest)
    if "selected" in frame:
        frame = frame.loc[frame.selected.astype(bool)]
    for row in frame.itertuples():
        dest = Path(row.cache)
        if dest.exists():
            continue
        image = cv2.imread(row.path)
        if image is None:
            raise FileNotFoundError(row.path)
        image = crop(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        image = cv2.resize(apply_clahe(image), (size, size), interpolation=cv2.INTER_LINEAR)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.png")
        if not cv2.imwrite(
            str(tmp), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(tmp)
        tmp.replace(dest)
