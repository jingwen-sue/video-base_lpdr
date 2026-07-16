import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from corner_dataset import CornerDataset, image_to_tensor
from corner_model import CornerNet
from rectify import draw_corners, expand_bbox, normalized_to_image_points, rectify_plate


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
CATEGORIES = ("ccpd_blur", "ccpd_challenge", "ccpd_db", "ccpd_fn", "ccpd_rotate", "ccpd_tilt")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate or visualize CornerNet")
    parser.add_argument("--image-root", type=Path, default=PROJECT_ROOT / "CCPD2019")
    parser.add_argument("--test-labels", type=Path, default=PROJECT_ROOT / "Corner_dataset/test.txt")
    parser.add_argument("--weights", type=Path, default=HERE / "weights/cornernet_best.pth")
    parser.add_argument("--output-dir", type=Path, default=HERE / "test_results")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visualize-count", type=int, default=10)
    parser.add_argument("--image", type=Path, default=None, help="Optional single original image")
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--crop-padding", type=float, default=None)
    return parser.parse_args()


def resolve_device(text):
    if text.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(text)


def load_model(weights, device):
    checkpoint = torch.load(weights, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    model = CornerNet(pretrained_backbone=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    input_size = tuple(checkpoint.get("input_size", [160, 64])) if isinstance(checkpoint, dict) else (160, 64)
    padding = float(checkpoint.get("crop_padding", 0.12)) if isinstance(checkpoint, dict) else 0.12
    return model, input_size, padding


def category_from_path(relative_path):
    parts = Path(relative_path).parts
    return parts[0].lower() if parts else "unknown"


class MetricAccumulator:
    def __init__(self):
        self.images = 0
        self.error_sum = 0.0
        self.iou_sum = 0.0
        self.all_3px = 0
        self.all_5px = 0

    def update(self, pred_points, true_points, input_size):
        scale = np.asarray([input_size[0] - 1, input_size[1] - 1], dtype=np.float32)
        errors = np.linalg.norm((pred_points - true_points) * scale, axis=2)
        for pred, true, corner_error in zip(pred_points, true_points, errors):
            pred_hull = cv2.convexHull(pred.astype(np.float32))
            true_hull = cv2.convexHull(true.astype(np.float32))
            intersection, _ = cv2.intersectConvexConvex(pred_hull, true_hull)
            union = abs(cv2.contourArea(pred_hull)) + abs(cv2.contourArea(true_hull)) - intersection
            self.images += 1
            self.error_sum += float(corner_error.mean())
            self.iou_sum += float(intersection / union if union > 0 else 0.0)
            self.all_3px += int((corner_error <= 3.0).all())
            self.all_5px += int((corner_error <= 5.0).all())

    def result(self):
        count = max(self.images, 1)
        return {
            "images": self.images,
            "corner_error": self.error_sum / count,
            "quad_iou": self.iou_sum / count,
            "all_3px": self.all_3px / count,
            "all_5px": self.all_5px / count,
        }


def save_visualization(dataset, index, prediction, output_dir):
    relative_path, full_points = dataset.items[index]
    image_path = dataset.image_root / relative_path
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    image_height, image_width = image.shape[:2]
    true_image_points = full_points.copy()
    true_image_points[:, 0] *= image_width - 1
    true_image_points[:, 1] *= image_height - 1

    min_xy = true_image_points.min(axis=0)
    max_xy = true_image_points.max(axis=0)
    width, height = max_xy - min_xy
    bbox = [min_xy[0], min_xy[1], max_xy[0], max_xy[1]]
    crop_bbox = expand_bbox(bbox, image.shape, dataset.crop_padding)
    pred_image_points = normalized_to_image_points(prediction, crop_bbox)

    preview = draw_corners(image, true_image_points, (0, 255, 0), 2)
    preview = draw_corners(preview, pred_image_points, (0, 0, 255), 2)
    rectified = rectify_plate(image, pred_image_points)
    stem = f"{index:06d}_{Path(relative_path).stem}"
    cv2.imwrite(str(output_dir / f"{stem}_corners.jpg"), preview)
    cv2.imwrite(str(output_dir / f"{stem}_rectified.jpg"), rectified)


@torch.no_grad()
def evaluate(args, model, input_size, padding, device):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = CornerDataset(
        args.image_root,
        args.test_labels,
        input_size=input_size,
        augment=False,
        crop_padding=args.crop_padding if args.crop_padding is not None else padding,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    metrics = defaultdict(MetricAccumulator)
    sample_index = 0
    saved = 0
    for images, targets in tqdm(loader, desc="Testing CornerNet"):
        predictions = model(images.to(device, non_blocking=True)).cpu().numpy().reshape(-1, 4, 2)
        true_points = targets.numpy().reshape(-1, 4, 2)
        metrics["overall_test"].update(predictions, true_points, input_size)
        for local_index, prediction in enumerate(predictions):
            index = sample_index + local_index
            category = category_from_path(dataset.items[index][0])
            metrics[category].update(prediction[None], true_points[local_index:local_index + 1], input_size)
            if saved < args.visualize_count:
                save_visualization(dataset, index, prediction, args.output_dir)
                saved += 1
        sample_index += len(predictions)

    rows = []
    for name in ("overall_test",) + CATEGORIES:
        result = metrics[name].result()
        rows.append((name, result))
    lines = [
        "CornerNet CCPD2019 Test Results",
        "=" * 86,
        f"Labels file : {args.test_labels}",
        f"Model       : {args.weights}",
        f"Input size  : {input_size}",
        "-" * 86,
        f"{'Dataset':22s} {'Images':>9s} {'Error(px)':>11s} {'QuadIoU':>10s} {'All@3px':>10s} {'All@5px':>10s}",
        "-" * 86,
    ]
    for name, result in rows:
        lines.append(
            f"{name:22s} {result['images']:9d} {result['corner_error']:11.4f} "
            f"{result['quad_iou']:10.4f} {result['all_3px']:10.4f} {result['all_5px']:10.4f}"
        )
    lines.append("=" * 86)
    report = "\n".join(lines)
    print(report)
    (args.output_dir / "corner_test_results.txt").write_text(report + "\n", encoding="utf-8")


@torch.no_grad()
def predict_single(args, model, input_size, padding, device):
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to read image: {args.image}")
    bbox = args.bbox if args.bbox is not None else [0, 0, image.shape[1] - 1, image.shape[0] - 1]
    crop_bbox = expand_bbox(bbox, image.shape, args.crop_padding if args.crop_padding is not None else padding)
    x1, y1, x2, y2 = crop_bbox
    crop = image[y1:y2 + 1, x1:x2 + 1]
    tensor = image_to_tensor(crop, input_size).unsqueeze(0).to(device)
    prediction = model(tensor)[0].cpu().numpy().reshape(4, 2)
    image_points = normalized_to_image_points(prediction, crop_bbox)
    rectified = rectify_plate(image, image_points)
    preview = draw_corners(image, image_points, (0, 0, 255), 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / "single_corners.jpg"), preview)
    cv2.imwrite(str(args.output_dir / "single_rectified.jpg"), rectified)
    print("Predicted LT, RT, RB, LB points:")
    print(image_points)
    print(f"Saved to: {args.output_dir}")


def main():
    args = parse_args()
    device = resolve_device(args.device)
    model, input_size, padding = load_model(args.weights, device)
    if args.image is not None:
        predict_single(args, model, input_size, padding, device)
    else:
        evaluate(args, model, input_size, padding, device)


if __name__ == "__main__":
    main()
