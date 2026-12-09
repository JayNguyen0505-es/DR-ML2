"""Point A's selected rows to a new 768px cache without changing split/labels."""

import argparse
from pathlib import Path
import pandas as pd
from dr_ml2.runtime import csv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="artifacts/manifests/manifest.csv")
    p.add_argument("--output", default="artifacts/manifests/manifest_768.csv")
    p.add_argument("--cache", default="artifacts/cache/768")
    a = p.parse_args()
    f = pd.read_csv(a.input, dtype={"id": str})
    f["cache"] = [str(Path(a.cache) / s / (str(i) + ".png")) for s, i in zip(f.source, f.id)]
    csv(a.output, f)
