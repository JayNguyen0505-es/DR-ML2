"""Small entry points for completed pipeline stages and portable re-evaluation."""

import argparse
from pathlib import Path
import pandas as pd
from dr_ml2.runtime import load_config, read, save, csv


def train(stage):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    from dr_ml2.train.run import run_stage

    run_stage(stage, load_config(a.config))


def infer():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    from dr_ml2.evaluate.infer import run

    run(load_config(a.config))


def ensemble():
    p = argparse.ArgumentParser()
    p.add_argument("--members", required=True)
    p.add_argument("--lock", default="configs/itune_locked.json")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    from dr_ml2.ensemble.locked import apply, load_members

    lock = read(a.lock)
    csv(a.output, apply(load_members(a.members, lock), lock))


def calibrate():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/itune.yaml")
    a = p.parse_args()
    c = load_config(a.config)
    for key, expected in {
        "seed": 42,
        "outer_folds": 3,
        "inner_folds": 3,
        "bootstrap_cutoffs": 16,
    }.items():
        if c.get(key, expected) != expected:
            raise ValueError("This replay preserves the completed ITUNE protocol")
    from dr_ml2.calibrate.selection import select
    from dr_ml2.calibrate.itune import CORE
    from dr_ml2.data.manifests import prepare_itune
    from dr_ml2.runtime import group_keys

    frames = {
        k: pd.read_csv(Path(c["input"]) / (k + ".csv"), dtype={"id": str, "patient": str})
        for k in ("select", "cal")
    }
    if any(set(f.source) != {"APTOS", "EyePACS", "FGADR"} for f in frames.values()):
        raise ValueError("Source-only calibration")
    if set(group_keys(frames["select"])) & set(group_keys(frames["cal"])):
        raise ValueError("Select/cal patient overlap")
    train = pd.read_csv(Path(c["input"]) / "train.csv", dtype={"id": str, "patient": str})
    if set(train.source) != {"APTOS", "EyePACS", "FGADR"}:
        raise ValueError("Source-only training inventory required")
    held_groups = set(group_keys(frames["select"])) | set(group_keys(frames["cal"]))
    if set(group_keys(train)) & held_groups:
        raise ValueError("Current train/select/cal patient overlap")
    prepare_itune(c["input"])
    streams = read(c["streams"])
    if set(streams) != set(CORE) | {"I896single"}:
        raise ValueError("Use exactly the historically admitted streams")
    select(c["input"], c["output"], streams)


def evaluate():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--screening", action="store_true")
    a = p.parse_args()
    from dr_ml2.evaluate.run import evaluate_frame

    f = pd.read_csv(a.scores, dtype={"id": str, "exam": str})
    save(a.output, evaluate_frame(f, a.models, a.draws, a.seed, a.screening))


def manifests():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build-a")
    b.add_argument("--config", required=True)
    i = sub.add_parser("import")
    i.add_argument("--input", required=True)
    i.add_argument("--output", required=True)
    i.add_argument("--root-map")
    i.add_argument("--sha256", action="store_true")
    a = p.parse_args()
    from dr_ml2.data.manifests import build_a, import_authorized_manifest

    if a.mode == "build-a":
        build_a(load_config(a.config))
    else:
        import_authorized_manifest(
            a.input, a.output, read(a.root_map) if a.root_map else None, a.sha256
        )


def cache():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--size", type=int, choices=[600, 768], required=True)
    a = p.parse_args()
    from dr_ml2.data.cache import build

    build(a.manifest, a.size)
