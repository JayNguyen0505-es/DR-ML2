import argparse
from pathlib import Path
from dr_ml2.calibrate.b7 import select_policy
from dr_ml2.calibrate.selection import load_frame
from dr_ml2.runtime import save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(a.input)
    names = ["select", "cal", "select_single", "select_d4", "cal_single", "cal_d4"]
    save(a.output, select_policy(*(load_frame(root / (k + ".csv")) for k in names)))
