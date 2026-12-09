from dr_ml2.train.state import initialize, restore, commit
from types import SimpleNamespace
from dr_ml2.runtime import configure_device, seed_all

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from dr_ml2.models.paper import APTOSModel, calculate_qwk
from dr_ml2.data.augmentation import get_train_transforms, get_valid_transforms
from dr_ml2.preprocessing import crop_image_from_gray, apply_clahe
from dr_ml2.calibrate.paper_rounder import OptimizedRounder

EFF_SIZES = {"B0": 224, "B1": 240, "B2": 260, "B3": 300, "B4": 380, "B5": 456, "B6": 528, "B7": 600}


# ==========================================
# EYEPACS 2015
# ==========================================
class EyePacsDataset(Dataset):
    def __init__(self, df, img_dir, transforms=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]["image"]
        img_path = os.path.join(self.img_dir, f"{img_name}.jpeg")
        label = float(self.df.iloc[idx]["level"])

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(img_path)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = crop_image_from_gray(image)
            image = apply_clahe(image)

        if self.transforms:
            image = self.transforms(image=image)["image"]

        return image, torch.tensor(label, dtype=torch.float32)


# ==========================================
# MAIN EXECUTION
# ==========================================
def run(config):
    args = SimpleNamespace(**config)
    seed_all(config.get("seed", 42))
    global DEVICE
    DEVICE = configure_device(config)

    args.model = args.model.upper()
    img_size = EFF_SIZES[args.model]
    device = DEVICE

    CSV_PATH = config["labels"]
    IMG_DIR = config["images"]
    SAVE_DIR = config["output"]
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("PRE-TRAINING ON EYEPACS 2015 (REGRESSION)")
    print("=" * 60)

    df = pd.read_csv(CSV_PATH)
    df_train, df_valid = train_test_split(df, test_size=0.1, stratify=df["level"], random_state=42)
    print(f"[*] Total Imgs: Train ({len(df_train)}) | Valid ({len(df_valid)})")

    train_dataset = EyePacsDataset(df_train, IMG_DIR, transforms=get_train_transforms(img_size))
    valid_dataset = EyePacsDataset(df_valid, IMG_DIR, transforms=get_valid_transforms(img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=config.get("workers", 4),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.get("workers", 4),
    )

    model_name_timm = f"tf_efficientnet_{args.model.lower()}_ns"
    model = APTOSModel(model_name=model_name_timm, num_classes=1, use_cbam=args.use_cbam).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

    out = initialize(SAVE_DIR, config)
    start_epoch, best_qwk = restore(out, model, optimizer)
    optR = OptimizedRounder()

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEPOCH {epoch+1}/{args.epochs}")

        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc="[Train]", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- VALIDATION ---
        model.eval()
        val_loss = 0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for images, labels in tqdm(valid_loader, desc="[Valid]", leave=False):
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds).flatten()
        all_targets = np.array(all_targets).flatten()

        print("   [*] Optimized Rounder...")
        optR.fit(all_preds, all_targets)

        rounded_preds = optR.predict(all_preds, optR.coef_["x"])
        val_qwk = calculate_qwk(all_targets, rounded_preds)

        train_loss /= len(train_loader)
        val_loss /= len(valid_loader)

        print(
            f"   Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val QWK: {val_qwk:.4f}"
        )

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "stage1_best.pth"))

            np.save(os.path.join(SAVE_DIR, "best_thresholds.npy"), optR.coef_["x"])
            print(f"   Saved Model Stage 1 (QWK: {best_qwk:.4f})")
        commit(out, epoch + 1, best_qwk, model, optimizer)

    (out / "DONE").touch()
