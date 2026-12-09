"""A tiny synthetic CPU integration check, without medical data or downloads."""

import argparse
import numpy as np
import pandas as pd
import torch
from dr_ml2.preprocessing import crop_image_from_gray, apply_clahe
from dr_ml2.data.augmentation import get_valid_transforms
from dr_ml2.calibrate.itune import predict
from dr_ml2.evaluate.exams import aggregate_exams
from dr_ml2.evaluate.run import evaluate_frame
from dr_ml2.runtime import read, save, seed_all


def run(output, lock_path):
    seed_all(42)
    image = np.zeros((24, 24, 3), np.uint8)
    image[3:21, 3:21] = 100
    tensor = get_valid_transforms(16)(image=apply_clahe(crop_image_from_gray(image)))["image"]
    tiny = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 1),
    )
    optimizer = torch.optim.AdamW(tiny.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.smooth_l1_loss(tiny(tensor[None]).flatten(), torch.tensor([2.0]))
        loss.backward()
        optimizer.step()
    lock = read(lock_path)
    matrix = {k: np.array([0.1, 0.8, 1.8, 3.7]) for k in lock["policy"]["weights"]}
    scores, pred = predict(matrix, lock["policy"])
    f = pd.DataFrame(
        dict(
            id=["aL", "aR", "bL", "bR"],
            exam=["a", "a", "b", "b"],
            side=["left", "right"] * 2,
            grade=[0, 1, 2, 4],
            score=scores,
            pred=pred,
        )
    )
    exams = aggregate_exams(f, lock["policy"]["decoder"]["cutoffs"])
    f["ITUNE_score"] = f.score
    f["ITUNE_pred"] = f.pred
    result = evaluate_frame(f, ["ITUNE"], draws=20)
    result.update(
        device="cpu",
        tensor_shape=list(tensor.shape),
        loss=float(loss.detach()),
        complete_exams=len(exams),
        synthetic=True,
    )
    save(output, result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="artifacts/smoke.json")
    p.add_argument("--lock", default="configs/itune_locked.json")
    a = p.parse_args()
    run(a.output, a.lock)
    print("CPU synthetic smoke passed")


if __name__ == "__main__":
    main()
