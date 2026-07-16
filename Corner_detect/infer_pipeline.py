import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from corner_dataset import image_to_tensor
from corner_model import CornerNet
from rectify import expand_bbox, normalized_to_image_points, rectify_plate


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
LPR_ROOT = PROJECT_ROOT / "LPRNet_Pytorch"
if str(LPR_ROOT) not in sys.path:
    sys.path.insert(0, str(LPR_ROOT))

from ctc_decoder import ctc_beam_decode_batch  # noqa: E402
from data.load_data import CHARS  # noqa: E402
from model.LPRNet import build_lprnet  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 -> CornerNet -> perspective rectification -> LPRNet"
    )
    parser.add_argument("--source", required=True, help="Image, directory, glob or video")
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=PROJECT_ROOT / "YOLO/runs/detect_results/ccpd_yolov8m/weights/best.pt",
    )
    parser.add_argument("--corner-weights", type=Path, default=HERE / "weights/cornernet_best.pth")
    parser.add_argument(
        "--lpr-weights",
        type=Path,
        default=LPR_ROOT / "weights/lprnet_perspective_aug_beam/Final_LPRNet_model.pth",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "pipeline_results")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--crop-padding", type=float, default=None)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--beam-char-topk", type=int, default=12)
    parser.add_argument("--plate-lengths", type=int, nargs="+", default=[7])
    parser.add_argument("--font", type=Path, default=LPR_ROOT / "data/NotoSansCJK-Regular.ttc")
    return parser.parse_args()


def resolve_device(text):
    if text.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(text)


def load_corner_model(weights, device):
    checkpoint = torch.load(weights, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    model = CornerNet(pretrained_backbone=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    input_size = tuple(checkpoint.get("input_size", [160, 64])) if isinstance(checkpoint, dict) else (160, 64)
    padding = float(checkpoint.get("crop_padding", 0.12)) if isinstance(checkpoint, dict) else 0.12
    return model, input_size, padding


def load_lpr_model(weights, device):
    model = build_lprnet(
        lpr_max_len=8,
        phase="test",
        class_num=len(CHARS),
        dropout_rate=0.0,
    ).to(device)
    state_dict = torch.load(weights, map_location=device)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    model.eval()
    return model


def lpr_tensor(plate):
    plate = cv2.resize(plate, (94, 24), interpolation=cv2.INTER_LINEAR)
    plate = (plate.astype(np.float32) - 127.5) * 0.0078125
    plate = np.transpose(plate, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(plate))


@torch.no_grad()
def predict_corners(model, image, bbox, input_size, padding, device):
    crop_bbox = expand_bbox(bbox, image.shape, padding)
    x1, y1, x2, y2 = crop_bbox
    crop = image[y1:y2 + 1, x1:x2 + 1]
    tensor = image_to_tensor(crop, input_size).unsqueeze(0).to(device)
    normalized = model(tensor)[0].cpu().numpy().reshape(4, 2)
    return normalized_to_image_points(normalized, crop_bbox)


@torch.no_grad()
def recognize(model, plates, args, device):
    if not plates:
        return []
    batch = torch.stack([lpr_tensor(plate) for plate in plates]).to(device)
    log_probs = F.log_softmax(model(batch), dim=1).cpu().numpy()
    labels = ctc_beam_decode_batch(
        log_probs,
        CHARS,
        beam_width=args.beam_width,
        char_topk=args.beam_char_topk,
        valid_lengths=tuple(args.plate_lengths),
    )
    return ["".join(CHARS[index] for index in label) for label in labels]


def draw_results(image, detections, font_path):
    canvas = image.copy()
    for detection in detections:
        bbox = np.rint(detection["bbox"]).astype(np.int32)
        corners = np.rint(detection["corners"]).astype(np.int32)
        cv2.rectangle(canvas, tuple(bbox[:2]), tuple(bbox[2:]), (255, 0, 0), 2)
        cv2.polylines(canvas, [corners], True, (0, 0, 255), 2, cv2.LINE_AA)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.truetype(str(font_path), 24) if font_path.is_file() else ImageFont.load_default()
    for detection in detections:
        x1, y1 = np.rint(detection["bbox"][:2]).astype(int)
        label = f"{detection['text']}  det:{detection['confidence']:.2f}"
        text_y = max(0, y1 - 30)
        draw.text((x1, text_y), label, font=font, fill=(255, 255, 0), stroke_width=1, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def output_stem(result, index):
    source_path = Path(getattr(result, "path", "frame"))
    if source_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        return f"{source_path.stem}_{index:06d}"
    return source_path.stem


def main():
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plate_dir = args.output_dir / "rectified_plates"
    plate_dir.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError("ultralytics is required for the YOLO stage") from error

    yolo = YOLO(str(args.yolo_weights))
    corner_model, corner_input_size, checkpoint_padding = load_corner_model(args.corner_weights, device)
    lpr_model = load_lpr_model(args.lpr_weights, device)
    padding = args.crop_padding if args.crop_padding is not None else checkpoint_padding

    print(f"YOLO weights   : {args.yolo_weights}")
    print(f"Corner weights : {args.corner_weights}")
    print(f"LPR weights    : {args.lpr_weights}")
    print(f"Corner input   : {corner_input_size}, padding={padding}")

    results = yolo.predict(
        source=args.source,
        imgsz=args.yolo_imgsz,
        conf=args.conf,
        iou=args.iou,
        device=str(device),
        stream=True,
        verbose=False,
    )
    frame_count = 0
    detection_count = 0
    for frame_index, result in enumerate(results):
        image = result.orig_img.copy()
        boxes = result.boxes
        xyxy = boxes.xyxy.detach().cpu().numpy() if boxes is not None else np.empty((0, 4))
        confidences = boxes.conf.detach().cpu().numpy() if boxes is not None else np.empty((0,))
        corner_sets = []
        plates = []
        valid_boxes = []
        valid_confidences = []
        for bbox, confidence in zip(xyxy, confidences):
            try:
                corners = predict_corners(
                    corner_model,
                    image,
                    bbox,
                    corner_input_size,
                    padding,
                    device,
                )
                plate = rectify_plate(image, corners, output_size=(94, 24))
            except (ValueError, cv2.error) as error:
                print(f"Skipped invalid detection: {error}")
                continue
            valid_boxes.append(bbox)
            valid_confidences.append(float(confidence))
            corner_sets.append(corners)
            plates.append(plate)

        texts = recognize(lpr_model, plates, args, device)
        stem = output_stem(result, frame_index)
        detections = []
        for plate_index, (bbox, confidence, corners, plate, text) in enumerate(
            zip(valid_boxes, valid_confidences, corner_sets, plates, texts)
        ):
            cv2.imwrite(str(plate_dir / f"{stem}_{plate_index:02d}_{text}.jpg"), plate)
            detections.append(
                {"bbox": bbox, "confidence": confidence, "corners": corners, "text": text}
            )
        preview = draw_results(image, detections, args.font)
        cv2.imwrite(str(args.output_dir / f"{stem}_result.jpg"), preview)
        frame_count += 1
        detection_count += len(detections)
        print(f"[{frame_count}] {getattr(result, 'path', '')}: {len(detections)} plate(s)")

    print(f"Finished: {frame_count} frame(s), {detection_count} plate(s)")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
