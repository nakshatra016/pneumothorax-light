import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from src.data.rle import rle_decode


def assign_bucket(area: int, q33: float, q66: float) -> str:
    if area <= 0:
        return "empty"
    if area <= q33:
        return "small"
    if area <= q66:
        return "medium"
    return "large"


def build_splits(csv_path: str, img_dir: str, out_json: str = "data/splits.json", seed: int = 42):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    id_col = "ImageId" if "ImageId" in df.columns else df.columns[0]
    rle_col = "EncodedPixels" if "EncodedPixels" in df.columns else df.columns[1]

    grouped = (
        df.groupby(id_col)[rle_col]
        .apply(lambda s: [x for x in s.dropna().astype(str) if x.strip() not in ("", "-1")])
        .reset_index()
    )

    areas = []
    for rles in grouped[rle_col]:
        if not rles:
            areas.append(0)
        else:
            mask = np.zeros((1024, 1024), dtype=np.uint8)
            for r in rles:
                mask = np.maximum(mask, rle_decode(r, 1024, 1024))
            areas.append(int(mask.sum()))

    grouped["area"] = areas
    pos_areas = [a for a in areas if a > 0]
    q33, q66 = np.percentile(pos_areas, [33.3, 66.7]) if pos_areas else (0.0, 0.0)
    grouped["bucket"] = [assign_bucket(a, q33, q66) for a in areas]
    grouped["group"] = grouped[id_col].apply(lambda x: str(x).split("_")[0])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.zeros(len(grouped), dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(grouped, grouped["bucket"], grouped["group"])):
        folds[val_idx] = fold

    splits = {
        "meta": {"q33": float(q33), "q66": float(q66), "seed": seed, "img_dir": img_dir},
        "train": grouped.loc[folds >= 2, id_col].tolist(),
        "val": grouped.loc[folds == 1, id_col].tolist(),
        "test": grouped.loc[folds == 0, id_col].tolist(),
        "buckets": dict(zip(grouped[id_col], grouped["bucket"])),
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print("Bucket counts:", grouped["bucket"].value_counts().to_dict())
    print({k: len(splits[k]) for k in ("train", "val", "test")})


if __name__ == "__main__":
    build_splits("data/raw/train-rle.csv", "data/raw/images")
