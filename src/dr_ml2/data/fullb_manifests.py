"""FULLB source exclusions and grouped select/cal rebuild from licensed audit inputs.

Adapted from FULLB/engine/manifests.py and FULLB/phaseb/prepare.py.
No target outcomes are used to rank models or fit cutoffs here.
"""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from dr_ml2.runtime import csv, save, sha

SOURCES = {"APTOS", "EyePACS", "FGADR"}


def build(config):
    root_map = config.get("root_map", {})

    def remap(path):
        for old, new in root_map.items():
            if str(path).startswith(old):
                return new + str(path)[len(old) :]
        return str(path)

    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(config["a_manifest"], dtype={"id": str})[
        ["id", "path", "grade", "source", "split"]
    ]
    if set(frame.source) != SOURCES:
        raise ValueError("Only the three locked sources are allowed")
    frame.path = frame.path.map(remap)
    frame["patient"] = frame.id
    eye = frame.source.eq("EyePACS")
    frame.loc[eye, "patient"] = frame.loc[eye, "id"].str.rsplit("_", n=1).str[0]
    inventory = pd.read_csv(config["source_inventory"], dtype=str)
    inventory.path = inventory.path.map(remap)
    if not set(frame.path) <= set(inventory.path):
        raise ValueError("Source missing from original audit inventory")
    paths = set()
    for kind in ("confirmed", "ambiguous"):
        pairs = pd.read_csv(config[kind + "_pairs"], dtype=str)
        pairs = pairs.loc[pairs.source_source.isin(SOURCES)]
        paths.update(pairs.source_path.map(remap))
    patients = set(frame.loc[eye & frame.path.isin(paths), "patient"])
    bad = frame.path.isin(paths) | (eye & frame.patient.isin(patients))
    csv(out / "excluded.csv", frame.loc[bad])
    frame = frame.loc[~bad].copy()
    frame = frame.sort_values(["source", "split", "id"]).reset_index(drop=True)
    frame["cache_index"] = frame.index
    counts = frame.loc[frame.split.eq("train")].groupby(["source", "grade"]).size()
    for i, row in frame.iterrows():
        frame.loc[i, "sampler_weight"] = (
            1 / (len(SOURCES) * sum(counts.loc[row.source] > 0) * counts.loc[row.source, row.grade])
            if row.split == "train"
            else 0.0
        )
    if frame.duplicated(["source", "id"]).any() or frame.path.duplicated().any():
        raise ValueError("Duplicate source identity")
    csv(out / "pool.csv", frame)
    parent = list(range(len(frame)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    seen = {}
    for i, row in frame.iterrows():
        key = (row.source, str(row.patient))
        if key in seen:
            union(i, seen[key])
        seen[key] = i
    hashes = np.load(config["hashes"], allow_pickle=False)
    hash_paths, hash_valid, hash_values = hashes["paths"], hashes["valid"], hashes["hashes"]
    lookup = {remap(str(Path(p).resolve())): j for j, p in enumerate(hash_paths) if hash_valid[j]}
    signatures = {}
    for i, row in frame.iterrows():
        j = lookup.get(str(Path(row.path).resolve()))
        if j is None:
            raise ValueError(f"Missing original perceptual signature for {row.id}")
        signature = hash_values[j].tobytes()
        if signature in signatures:
            union(i, signatures[signature])
        signatures[signature] = i
    frame["group"] = [str(find(i)) for i in frame.index]
    valgroups = set(frame.loc[frame.split.eq("val"), "group"])
    bad = frame.split.eq("train") & frame.group.isin(valgroups)
    csv(out / "source_cross_split_excluded.csv", frame.loc[bad])
    frame = frame.loc[~bad].copy()
    train = frame.loc[frame.split.eq("train")].copy()
    val = frame.loc[frame.split.eq("val")].copy()
    val["partition"] = [
        "select" if int(hashlib.sha256(f"42/{g}".encode()).hexdigest()[:8], 16) % 10 < 7 else "cal"
        for g in val.group
    ]
    if set(train.group) & set(val.group):
        raise ValueError("Train/validation group overlap")
    csv(out / "train.csv", train)
    for part in ("select", "cal"):
        csv(out / (part + ".csv"), val.loc[val.partition.eq(part)])
    save(
        out / "LOCK.json",
        dict(
            inputs={
                k: sha(config[k])
                for k in (
                    "a_manifest",
                    "source_inventory",
                    "confirmed_pairs",
                    "ambiguous_pairs",
                    "hashes",
                )
            },
            files={p.name: sha(p) for p in out.glob("*.csv")},
            train=len(train),
            select=int(val.partition.eq("select").sum()),
            cal=int(val.partition.eq("cal").sum()),
        ),
    )
