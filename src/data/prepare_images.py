from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom


def convert_dicoms_to_png(
    raw_dir: str | Path = "data/raw",
    csv_name: str = "train-rle.csv",
    out_dir: str | Path = "data/raw/images",
    manifest_path: str | Path = "data/processed/dicom_conversion_manifest.json",
    force: bool = False,
) -> dict:
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = raw_path / csv_name
    train_ids: set[str] = set()
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        id_col = "ImageId" if "ImageId" in df.columns else df.columns[0]
        train_ids = set(df[id_col].astype(str).str.strip().unique())

    candidates = [
        p
        for p in raw_path.rglob("*")
        if p.is_file()
        and out_path not in p.parents
        and "images" not in p.parts
        and p.suffix.lower() in ("", ".dcm")
    ]
    matched = [p for p in candidates if (not train_ids or p.stem in train_ids)]

    converted = 0
    skipped_existing = 0
    errors = 0

    for idx, src in enumerate(matched, start=1):
        dst = out_path / f"{src.stem}.png"
        if dst.exists() and not force:
            skipped_existing += 1
            continue
        try:
            ds = pydicom.dcmread(str(src), force=True)
            arr = ds.pixel_array.astype(np.float32)
            arr -= arr.min()
            if arr.max() > 0:
                arr = (arr / arr.max()) * 255.0
            cv2.imwrite(str(dst), arr.astype(np.uint8))
            converted += 1
        except Exception:
            errors += 1

        if idx % 1000 == 0:
            print(
                f"Progress: {idx}/{len(matched)} "
                f"(converted={converted}, skipped={skipped_existing}, errors={errors})"
            )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_path),
        "out_dir": str(out_path),
        "train_ids_count": len(train_ids),
        "matched_files": len(matched),
        "converted": converted,
        "skipped_existing": skipped_existing,
        "errors": errors,
        "total_pngs_in_out_dir": len(list(out_path.glob("*.png"))),
    }

    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = convert_dicoms_to_png()
    print(json.dumps(summary, indent=2))