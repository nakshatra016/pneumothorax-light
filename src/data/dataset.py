import json
from pathlib import Path
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.data.rle import rle_decode


def get_transforms(img_size: int, is_train: bool):
    if is_train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.92, 1.08), translate_percent=(-0.05, 0.05), rotate=(-10, 10), p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class PneumothoraxDataset(Dataset):
    def __init__(self, splits_path: str, csv_path: str, split: str, img_size: int = 512):
        with open(splits_path, encoding="utf-8") as f:
            data = json.load(f)
        self.ids = data[split]
        self.buckets = data["buckets"]
        self.img_dir = Path(data["meta"]["img_dir"])
        self.transform = get_transforms(img_size, is_train=(split == "train"))

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        id_col = "ImageId" if "ImageId" in df.columns else df.columns[0]
        rle_col = "EncodedPixels" if "EncodedPixels" in df.columns else df.columns[1]
        self.rle_map = (
            df.groupby(id_col)[rle_col]
            .apply(lambda s: [x for x in s.dropna().astype(str) if x.strip() not in ("", "-1")])
            .to_dict()
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int):
        img_id = self.ids[idx]
        img_path = self.img_dir / f"{img_id}.png"
        if not img_path.exists():
            img_path = self.img_dir / f"{img_id}.jpg"
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        for rle in self.rle_map.get(img_id, []):
            mask = np.maximum(mask, rle_decode(rle, img.shape[0], img.shape[1]))

        aug = self.transform(image=img, mask=mask)
        x = torch.from_numpy(aug["image"]).permute(2, 0, 1).float()
        y = torch.from_numpy(aug["mask"]).unsqueeze(0).float()
        label = 1.0 if y.sum() > 0 else 0.0
        return x, y, torch.tensor(label, dtype=torch.float32), self.buckets.get(img_id, "empty")
