import argparse
from dr_ml2.data.fullb_manifests import build
from dr_ml2.runtime import load_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/fullb_manifests.yaml")
    a = p.parse_args()
    build(load_config(a.config))
