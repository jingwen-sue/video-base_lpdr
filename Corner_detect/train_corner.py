import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from corner_dataset import CornerDataset
from corner_model import CornerNet


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Train plate-corner regression model")
    parser.add_argument("--image-root", type=Path, default=PROJECT_ROOT / "CCPD2019")
    parser.add_argument("--train-labels", type=Path, default=PROJECT_ROOT / "Corner_dataset/train.txt")
    parser.add_argument("--val-labels", type=Path, default=PROJECT_ROOT / "Corner_dataset/val.txt")
    parser.add_argument("--save-dir", type=Path, default=HERE / "weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-width", type=int, default=160)
    parser.add_argument("--input-height", type=int, default=64)
    parser.add_argument("--crop-padding", type=float, default=0.12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--pretrained-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use ImageNet MobileNetV3 weights (may require a download)",
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_text):
    if device_text.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(device_text)


def polygon_iou(prediction, target):
    values = []
    for pred_points, true_points in zip(prediction, target):
        pred_hull = cv2.convexHull(pred_points.astype(np.float32))
        true_hull = cv2.convexHull(true_points.astype(np.float32))
        pred_area = abs(cv2.contourArea(pred_hull))
        true_area = abs(cv2.contourArea(true_hull))
        intersection, _ = cv2.intersectConvexConvex(pred_hull, true_hull)
        union = pred_area + true_area - intersection
        values.append(intersection / union if union > 0 else 0.0)
    return np.asarray(values, dtype=np.float32)


@torch.no_grad()
def validate(model, loader, criterion, device, input_size):
    model.eval()
    total_loss = 0.0
    total_images = 0
    error_sum = 0.0
    iou_sum = 0.0
    pck3_count = 0
    width, height = input_size
    scale = np.asarray([width - 1, height - 1], dtype=np.float32)

    progress = tqdm(loader, desc="Validation", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        predictions = model(images)
        batch_size = images.size(0)
        total_loss += criterion(predictions, targets).item() * batch_size

        pred_points = predictions.detach().cpu().numpy().reshape(-1, 4, 2)
        true_points = targets.detach().cpu().numpy().reshape(-1, 4, 2)
        corner_errors = np.linalg.norm((pred_points - true_points) * scale, axis=2)
        mean_error = corner_errors.mean(axis=1)
        error_sum += float(mean_error.sum())
        pck3_count += int((corner_errors <= 3.0).all(axis=1).sum())
        iou_sum += float(polygon_iou(pred_points, true_points).sum())
        total_images += batch_size

    return {
        "loss": total_loss / total_images,
        "mean_corner_error_px": error_sum / total_images,
        "quad_iou": iou_sum / total_images,
        "all_corners_3px": pck3_count / total_images,
    }


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_error, args, metrics):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_error": best_error,
            "metrics": metrics,
            "input_size": [args.input_width, args.input_height],
            "crop_padding": args.crop_padding,
        },
        path,
    )


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    input_size = (args.input_width, args.input_height)

    train_set = CornerDataset(
        args.image_root,
        args.train_labels,
        input_size=input_size,
        augment=True,
        crop_padding=args.crop_padding,
    )
    val_set = CornerDataset(
        args.image_root,
        args.val_labels,
        input_size=input_size,
        augment=False,
        crop_padding=args.crop_padding,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_options)

    model = CornerNet(pretrained_backbone=args.pretrained_backbone).to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=device.type == "cuda")
    start_epoch = 1
    best_error = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint.get("model", checkpoint))
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_error = float(checkpoint.get("best_error", best_error))
        print(f"Resumed from {args.resume}, next epoch: {start_epoch}")

    print(f"Device       : {device}")
    print(f"Train images : {len(train_set)}")
    print(f"Val images   : {len(val_set)}")
    print(f"Input size   : {input_size}")
    print(f"Save dir     : {args.save_dir}")

    history_path = args.save_dir / "training_history.csv"
    if start_epoch == 1:
        with history_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                ["epoch", "lr", "train_loss", "val_loss", "corner_error_px", "quad_iou", "all_corners_3px"]
            )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        image_count = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                predictions = model(images)
                loss = criterion(predictions, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = images.size(0)
            loss_sum += loss.item() * batch_size
            image_count += batch_size
            progress.set_postfix(loss=f"{loss_sum / image_count:.5f}")

        train_loss = loss_sum / image_count
        metrics = validate(model, val_loader, criterion, device, input_size)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        improved = metrics["mean_corner_error_px"] < best_error
        if improved:
            best_error = metrics["mean_corner_error_px"]

        save_checkpoint(
            args.save_dir / "cornernet_last.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best_error,
            args,
            metrics,
        )
        if improved:
            save_checkpoint(
                args.save_dir / "cornernet_best.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best_error,
                args,
                metrics,
            )

        with history_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    epoch,
                    f"{current_lr:.8g}",
                    f"{train_loss:.8f}",
                    f"{metrics['loss']:.8f}",
                    f"{metrics['mean_corner_error_px']:.6f}",
                    f"{metrics['quad_iou']:.6f}",
                    f"{metrics['all_corners_3px']:.6f}",
                ]
            )
        marker = " [best]" if improved else ""
        print(
            f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss={metrics['loss']:.6f}, "
            f"corner_error={metrics['mean_corner_error_px']:.3f}px, "
            f"quad_iou={metrics['quad_iou']:.4f}, "
            f"all_corners@3px={metrics['all_corners_3px']:.4f}{marker}"
        )


if __name__ == "__main__":
    main()
