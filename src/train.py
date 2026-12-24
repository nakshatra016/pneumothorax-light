import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from src.data.dataset import PneumothoraxDataset
from src.losses.losses import compute_loss
from src.models.seg_det import LightweightSegDetModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_score(logits, targets, thresh=0.5):
    preds = (torch.sigmoid(logits) > thresh).float().flatten(1)
    t = targets.flatten(1)
    denom = preds.sum(dim=1) + t.sum(dim=1)
    valid = denom > 0
    if valid.sum() == 0:
        return 1.0
    return ((2.0 * (preds[valid] * t[valid]).sum(dim=1)) / denom[valid]).mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = PneumothoraxDataset("data/splits.json", "data/raw/train-rle.csv", "train", cfg["image_size"])
    val_ds = PneumothoraxDataset("data/splits.json", "data/raw/train-rle.csv", "val", cfg["image_size"])

    pos_factor = float(cfg.get("pos_oversample_factor", 1.0))
    weights = [
        pos_factor if train_ds.buckets.get(img_id, "empty") != "empty" else 1.0
        for img_id in train_ds.ids
    ]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], sampler=sampler,
        num_workers=args.num_workers, pin_memory=use_amp
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=args.num_workers, pin_memory=use_amp
    )

    model = LightweightSegDetModel(cfg["encoder"], cfg["decoder"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path("outputs/runs") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_dice"])
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            optimizer.zero_grad()
            tr_loss = 0.0
            for step, (x, y, lbl, _) in enumerate(train_loader):
                x, y, lbl = x.to(device), y.to(device), lbl.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    mask_logits, det_logit = model(x)
                    loss = compute_loss(mask_logits, det_logit, y, lbl, cfg["loss_type"]) / cfg["grad_accum_steps"]
                scaler.scale(loss).backward()
                if (step + 1) % cfg["grad_accum_steps"] == 0 or (step + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                tr_loss += loss.item() * cfg["grad_accum_steps"]

            model.eval()
            val_dices = []
            with torch.no_grad():
                for x, y, _, _ in val_loader:
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        mask_logits, _ = model(x)
                    val_dices.append(dice_score(mask_logits, y))
            mean_val = float(np.mean(val_dices))
            tr_avg = tr_loss / max(1, len(train_loader))
            writer.writerow([epoch, round(tr_avg, 5), round(mean_val, 5)])
            f.flush()
            print(f"Epoch {epoch:02d} | train_loss={tr_avg:.4f} | val_dice={mean_val:.4f}")
            if mean_val > best_dice:
                best_dice = mean_val
                torch.save(model.state_dict(), out_dir / "best.pt")


if __name__ == "__main__":
    main()
