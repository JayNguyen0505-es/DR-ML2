"""Rebuild local manifests without redistributing restricted labels or images."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from dr_ml2.runtime import csv, sha, save


def aptos_folds(labels):
    df = pd.read_csv(labels)
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, val) in enumerate(sgkf.split(df, df.diagnosis, groups=df.id_code)):
        df.loc[val, "fold"] = k
    return df


def build_a(config):
    """Split and source-row selection from A_multisource/make_cache.py."""
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    aptos = aptos_folds(config["aptos_labels"])
    csv(out / "train_folds.csv", aptos)
    aptos = aptos.rename(columns={"id_code": "id", "diagnosis": "grade"})
    aptos["split"] = np.where(aptos.fold == 0, "val", "train")
    aptos["source"] = "APTOS"
    aptos["path"] = [str(Path(config["aptos_images"]) / (str(i) + ".png")) for i in aptos.id]
    eye = pd.read_csv(config["eyepacs_labels"]).rename(columns={"image": "id", "level": "grade"})
    patients = eye.id.str.rsplit("_", n=1).str[0]
    _, holdout = train_test_split(sorted(patients.unique()), test_size=0.1, random_state=42)
    eye["split"] = np.where(patients.isin(holdout), "val", "train")
    eye["source"] = "EyePACS"
    eye["path"] = [str(Path(config["eyepacs_images"]) / (str(i) + ".jpeg")) for i in eye.id]
    fg = pd.read_csv(config["fgadr_labels"], header=None, names=["filename", "grade"])
    fg["id"] = fg.filename.map(lambda s: Path(s).stem)
    fg["source"] = "FGADR"
    fg["path"] = [str(Path(config["fgadr_images"]) / f) for f in fg.filename]
    _, holdout = train_test_split(fg.index, test_size=0.15, random_state=42, stratify=fg.grade)
    fg["split"] = np.where(fg.index.isin(holdout), "val", "train")
    frame = pd.concat([aptos, eye, fg], ignore_index=True)[
        ["id", "path", "grade", "source", "split"]
    ]
    positive = (eye.split == "train") & (eye.grade > 0)
    negative = eye.loc[(eye.split == "train") & (eye.grade == 0)].sample(
        n=positive.sum(), random_state=42
    )
    frame["selected"] = (
        (frame.source != "EyePACS")
        | (frame.split == "val")
        | (frame.grade > 0)
        | frame.id.isin(negative.id)
    )
    frame["cache"] = [
        str(Path(config["cache"]) / s / (str(i) + ".png")) for s, i in zip(frame.source, frame.id)
    ]
    if frame.duplicated(["source", "id"]).any() or not frame.grade.between(0, 4).all():
        raise ValueError("Invalid manifest")
    csv(out / "manifest.csv", frame)
    counts = (
        frame.groupby(["source", "split", "grade"])
        .selected.agg(total="size", cached="sum")
        .reset_index()
    )
    csv(out / "class_counts.csv", counts)
    return frame


def import_authorized_manifest(input_path, output_path, root_map=None, hash_images=False):
    """Import a licensed local historical manifest, retaining its exact row order.

    ID lists are never published. Remapping is explicit, with no guessed paths.
    FULLB exclusions and union-find group IDs require the original audit artifacts.
    """
    f = pd.read_csv(input_path, dtype={"id": str, "patient": str, "exam": str})
    if not {"id", "source", "grade"} <= set(f):
        raise ValueError("id/source/grade required")
    if f.duplicated(["source", "id"]).any():
        raise ValueError("Duplicate identity")
    for column in ("path", "cache"):
        if column in f and root_map:

            def remap(value):
                for old, new in root_map.items():
                    if str(value).startswith(old):
                        return new + str(value)[len(old) :]
                return value

            f[column] = f[column].map(remap)
    if hash_images:
        f["sha256"] = f.path.map(sha)
    csv(output_path, f)
    save(
        str(output_path) + ".identity.json",
        dict(input_sha256=sha(input_path), output_sha256=sha(output_path), rows=len(f)),
    )
    return f


def prepare_itune(input_dir):
    """Exclude deterministic pilot groups exactly as ITUNE/source.py prepare()."""
    root = Path(input_dir)
    frames = {
        k: pd.read_csv(root / (k + ".csv"), dtype={"id": str, "patient": str})
        for k in ("select", "cal")
    }
    from dr_ml2.runtime import group_keys

    pilot_groups = set()
    for split, frame in frames.items():
        groups = group_keys(frame)
        take = []
        for source in sorted(frame.source.unique()):
            gs = np.unique(groups[frame.source.eq(source)])
            gs = sorted(gs, key=lambda g: hashlib.sha256(f"42/{g}".encode()).hexdigest())
            chosen = []
            for g in gs:
                if len(chosen) >= 32:
                    break
                chosen.extend(np.flatnonzero(groups == g).tolist())
                pilot_groups.add(g)
            take.extend(chosen)
        csv(root / f"pilot_{split}.csv", frame.iloc[sorted(take)])
    select = frames["select"]
    csv(
        root / "evaluation_select.csv", select.loc[~np.isin(group_keys(select), list(pilot_groups))]
    )
