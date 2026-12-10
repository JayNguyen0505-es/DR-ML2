#!/usr/bin/env python3
"""Photographic preprocessing example, exclusively from admitted source training rows.

Rebuild using licensed --manifest FULLB_train.csv --paper-manifest A_original.csv.
Only an aggregate metadata record and the composite PDF are public outputs.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "artifacts/report/mpl"))
import cv2  # noqa: E402 (configure local cache/backend before import)
import numpy as np  # noqa: E402 (configure local cache/backend before import)
import matplotlib  # noqa: E402 (configure local cache/backend before import)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (configure local cache/backend before import)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path)
    p.add_argument("--paper-manifest", type=Path)
    a = p.parse_args()
    if a.manifest and a.paper_manifest:
        with a.paper_manifest.open() as f:
            old = list(csv.DictReader(f))
        allowed = {x["id"] for x in old if x["source"] == "APTOS" and x["split"] == "train"}
        with a.manifest.open() as f:
            full = list(csv.DictReader(f))
        eligible = sorted(
            [
                x
                for x in full
                if x["source"] == "APTOS" and x["split"] == "train" and x["id"] in allowed
            ],
            key=lambda x: x["id"],
        )
        if not eligible:
            raise ValueError("No shared APTOS training row")
        path = Path(eligible[0]["path"])
        private = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source": "APTOS",
            "split": "train",
            "in_original_paper_train": True,
            "in_fullb_train": True,
        }
        dest = REPO / "artifacts/report/example_private.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(private, indent=2) + "\n")
    else:
        private_path = REPO / "artifacts/report/example_private.json"
        if not private_path.exists():
            raise ValueError(
                "Supply both licensed source training manifests; no external image is permitted"
            )
        private = json.loads(private_path.read_text())
        path = Path(private["path"])
    assert private["source"] == "APTOS" and private["split"] == "train"
    assert private["in_original_paper_train"] and private["in_fullb_train"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == private["sha256"]
    c = json.loads((REPO / "results/report_implementation.json").read_text())[
        "implementation_constants"
    ]
    cv2.setNumThreads(1)
    raw = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY) > c["crop_gray_threshold"]
    ys = np.flatnonzero(mask.any(1))
    xs = np.flatnonzero(mask.any(0))
    crop = raw[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if len(xs) and len(ys) else raw.copy()
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(c["clahe_clip"], tuple(c["clahe_tiles"])).apply(lab[:, :, 0])
    clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    size = json.loads((REPO / "results/report_implementation.json").read_text())["training"]["A"][
        "recorded_config"
    ]["resolution"]
    resized = cv2.resize(clahe, (size, size), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255 - np.array(c["imagenet_mean"])) / np.array(
        c["imagenet_std"]
    )
    meta = {
        "source": "APTOS",
        "split": "train",
        "membership_checks": ["original Paper/A training fold", "screened FULLB train"],
        "input_shape": list(raw.shape),
        "crop_shape": list(crop.shape),
        "resized_shape": list(resized.shape),
        "display": "Normalized channel planes use a signed color map; no reconstruction or clipping is fed to the model.",
        "mean": c["imagenet_mean"],
        "std": c["imagenet_std"],
        "crop_threshold": c["crop_gray_threshold"],
        "clahe_clip": c["clahe_clip"],
        "clahe_tiles": c["clahe_tiles"],
        "interpolation": "OpenCV INTER_LINEAR",
        "external_images_used": 0,
    }
    (REPO / "results/report_example_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12, 3.9))
    gs = fig.add_gridspec(3, 5, wspace=0.18, hspace=0.05)
    panels = [
        ("1. RGB input", raw),
        ("2. Gray > 7 bounding crop", crop),
        ("3. LAB-L CLAHE", clahe),
        ("4. Resize to 600 × 600", resized),
    ]
    for col, (title, img) in enumerate(panels):
        ax = fig.add_subplot(gs[:, col])
        ax.imshow(img)
        ax.set_title(title, fontsize=9, pad=10)
        ax.axis("off")
    for k, label in enumerate(["R", "G", "B"]):
        ax = fig.add_subplot(gs[k, 4])
        ax.imshow(norm[:, :, k], cmap="coolwarm", vmin=-2.7, vmax=2.7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, labelpad=7)
        if k == 0:
            ax.set_title("5. Normalize each channel", fontsize=9, pad=10)
    fig.text(
        0.51,
        0.05,
        "Historical A600 path shown. B7-512 uses AREA resize. DINOv2 uses RGB without CLAHE, AREA resize to 518, then normalization.",
        ha="center",
        fontsize=8,
        color="#405269",
    )
    fig.savefig(
        HERE / "figures/preprocessing_example.pdf",
        bbox_inches="tight",
        dpi=140,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    print("Train-only preprocessing composite saved; external images used: 0.")


if __name__ == "__main__":
    main()
