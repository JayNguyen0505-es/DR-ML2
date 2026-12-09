import argparse
import pandas as pd
from dr_ml2.evaluate.exams import aggregate_exams
from dr_ml2.runtime import read, csv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--lock", default="configs/itune_locked.json")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    f = pd.read_csv(a.scores, dtype={"id": str, "exam": str})
    lock = read(a.lock)
    csv(a.output, aggregate_exams(f, lock["policy"]["decoder"]["cutoffs"]))
