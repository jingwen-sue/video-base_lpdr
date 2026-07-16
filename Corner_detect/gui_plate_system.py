import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk
from tkinter import filedialog, messagebox, ttk

from infer_pipeline import (
    HERE,
    LPR_ROOT,
    PROJECT_ROOT,
    load_corner_model,
    load_lpr_model,
    predict_corners,
    recognize,
)
from rectify import draw_corners, expand_bbox, rectify_plate


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}


def parse_args():
    parser = argparse.ArgumentParser(description="GUI license-plate recognition system")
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
        return torch.device("cpu")
    return torch.device(text)


def clipped_crop(image, bbox):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = np.rint(bbox).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2 + 1, x1:x2 + 1].copy()


def draw_main_result(image, detections, font_path):
    """Draw blue YOLO boxes, confidence and recognized plate text."""
    canvas = image.copy()
    thickness = max(2, round(min(image.shape[:2]) / 350))
    for detection in detections:
        box = np.rint(detection["bbox"]).astype(int)
        cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (255, 0, 0), thickness, cv2.LINE_AA)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    font_size = max(18, round(min(image.shape[:2]) / 25))
    font = ImageFont.truetype(str(font_path), font_size) if font_path.is_file() else ImageFont.load_default()
    for detection in detections:
        x1, y1, _, y2 = np.rint(detection["bbox"]).astype(int)
        text = f"{detection['text']}  YOLO:{detection['confidence']:.2f}"
        text_box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
        text_height = text_box[3] - text_box[1]
        text_y = y1 - text_height - 8 if y1 > text_height + 10 else min(y2 + 4, image.shape[0] - text_height)
        draw.text(
            (max(0, x1), max(0, text_y)),
            text,
            font=font,
            fill=(0, 90, 255),
            stroke_width=2,
            stroke_fill=(255, 255, 255),
        )
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


class PlateRecognitionEngine:
    def __init__(self, args):
        from ultralytics import YOLO

        missing = [path for path in (args.yolo_weights, args.corner_weights, args.lpr_weights) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Model weight not found:\n" + "\n".join(str(path) for path in missing))

        self.args = args
        self.device = resolve_device(args.device)
        self.yolo = YOLO(str(args.yolo_weights))
        self.corner_model, self.corner_input_size, checkpoint_padding = load_corner_model(
            args.corner_weights, self.device
        )
        self.lpr_model = load_lpr_model(args.lpr_weights, self.device)
        self.padding = args.crop_padding if args.crop_padding is not None else checkpoint_padding
        self.decoder_args = SimpleNamespace(
            beam_width=args.beam_width,
            beam_char_topk=args.beam_char_topk,
            plate_lengths=args.plate_lengths,
        )

    @torch.no_grad()
    def process_frame(self, image):
        result = self.yolo.predict(
            source=image,
            imgsz=self.args.yolo_imgsz,
            conf=self.args.conf,
            iou=self.args.iou,
            device=str(self.device),
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return {"annotated": image.copy(), "detections": [], "primary": None}

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        intermediate = []
        for bbox, confidence in zip(xyxy, confidences):
            yolo_crop = clipped_crop(image, bbox)
            if yolo_crop is None:
                continue
            try:
                corners = predict_corners(
                    self.corner_model,
                    image,
                    bbox,
                    self.corner_input_size,
                    self.padding,
                    self.device,
                )
                rectified = rectify_plate(image, corners, output_size=(94, 24))
                padded_bbox = expand_bbox(bbox, image.shape, self.padding)
            except (ValueError, cv2.error):
                continue

            px1, py1, px2, py2 = padded_bbox
            corner_crop = image[py1:py2 + 1, px1:px2 + 1].copy()
            local_corners = corners - np.asarray([px1, py1], dtype=np.float32)
            corner_preview = draw_corners(
                corner_crop,
                local_corners,
                color=(0, 0, 255),
                thickness=2,
                show_indices=False,
            )
            intermediate.append(
                {
                    "bbox": bbox,
                    "confidence": float(confidence),
                    "corners": corners,
                    "yolo_crop": yolo_crop,
                    "corner_preview": corner_preview,
                    "rectified": rectified,
                }
            )

        texts = recognize(
            self.lpr_model,
            [item["rectified"] for item in intermediate],
            self.decoder_args,
            self.device,
        )
        for item, text in zip(intermediate, texts):
            item["text"] = text
        intermediate.sort(key=lambda item: item["confidence"], reverse=True)
        annotated = draw_main_result(image, intermediate, self.args.font)
        return {
            "annotated": annotated,
            "detections": intermediate,
            "primary": intermediate[0] if intermediate else None,
        }


class ImagePanel(ttk.LabelFrame):
    def __init__(self, master, title, placeholder="等待识别结果"):
        super().__init__(master, text=title, padding=5)
        self.placeholder = placeholder
        self.image_label = tk.Label(self, text=placeholder, bg="#121820", fg="#aeb8c4", anchor="center")
        self.image_label.pack(fill="both", expand=True)
        self._bgr = None
        self._photo = None
        self.image_label.bind("<Configure>", self._resize)

    def set_image(self, image):
        self._bgr = None if image is None else image.copy()
        self._render()

    def clear(self, text=None):
        self._bgr = None
        self._photo = None
        self.image_label.configure(image="", text=text or self.placeholder)

    def _resize(self, _event):
        if self._bgr is not None:
            self._render()

    def _render(self):
        if self._bgr is None:
            return
        rgb = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width = max(self.image_label.winfo_width() - 8, 100)
        height = max(self.image_label.winfo_height() - 8, 80)
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self._photo, text="")


class PlateRecognitionGUI:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.engine = None
        self.engine_lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.events = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self.worker = None
        self.job_id = 0
        self.current_path = None

        self.root.title("基于 YOLOv8m + CornerNet + LPRNet 的车牌识别系统")
        self.root.geometry("1500x900")
        self.root.minsize(1100, 700)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_style()
        self._build_layout()
        self.root.after(40, self._poll_events)

    def _build_style(self):
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Noto Sans CJK SC", 18, "bold"))
        style.configure("Result.TLabel", font=("Noto Sans CJK SC", 26, "bold"), foreground="#0066ff")
        style.configure("Status.TLabel", padding=(8, 5))

    def _build_layout(self):
        top = ttk.Frame(self.root, padding=(12, 10))
        top.pack(fill="x")
        ttk.Label(top, text="车牌检测、角点校正与字符识别", style="Title.TLabel").pack(side="left")
        ttk.Button(top, text="选择图片", command=self.select_image).pack(side="left", padx=(30, 6))
        ttk.Button(top, text="选择视频", command=self.select_video).pack(side="left", padx=6)
        ttk.Button(top, text="停止", command=self.stop).pack(side="left", padx=6)
        self.file_label = ttk.Label(top, text="未选择文件")
        self.file_label.pack(side="left", padx=14, fill="x", expand=True)

        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        left = ttk.Frame(body)
        right = ttk.Frame(body, width=450)
        body.add(left, weight=3)
        body.add(right, weight=2)

        self.main_panel = ImagePanel(left, "原始画面 / 识别结果", "请选择图片或视频")
        self.main_panel.pack(fill="both", expand=True)

        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        right.rowconfigure(2, weight=1)
        self.yolo_panel = ImagePanel(right, "1. YOLOv8m 检测框裁剪")
        self.corner_panel = ImagePanel(right, "2. CornerNet 四角点检测")
        self.rectified_panel = ImagePanel(right, "3. 四点透视变换结果")
        self.yolo_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        self.corner_panel.grid(row=1, column=0, sticky="nsew", pady=4)
        self.rectified_panel.grid(row=2, column=0, sticky="nsew", pady=4)

        result_frame = ttk.LabelFrame(right, text="4. LPRNet 字符识别", padding=12)
        result_frame.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.result_text = tk.StringVar(value="等待识别")
        self.result_detail = tk.StringVar(value="")
        ttk.Label(result_frame, textvariable=self.result_text, style="Result.TLabel", anchor="center").pack(fill="x")
        ttk.Label(result_frame, textvariable=self.result_detail, anchor="center").pack(fill="x", pady=(4, 0))

        self.status = tk.StringVar(value="就绪：选择图片或视频后将自动加载模型")
        ttk.Label(self.root, textvariable=self.status, style="Status.TLabel", relief="sunken", anchor="w").pack(fill="x")

    def select_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("所有文件", "*.*")],
        )
        if path:
            self._start(Path(path), is_video=False)

    def select_video(self):
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v"), ("所有文件", "*.*")],
        )
        if path:
            self._start(Path(path), is_video=True)

    def _start(self, path, is_video):
        suffix = path.suffix.lower()
        allowed = VIDEO_EXTENSIONS if is_video else IMAGE_EXTENSIONS
        if suffix not in allowed:
            messagebox.showerror("文件类型错误", f"不支持的文件类型：{suffix}")
            return
        self.stop()
        self.job_id += 1
        job_id = self.job_id
        self.stop_event = threading.Event()
        self.current_path = path
        self.file_label.configure(text=str(path))
        self.status.set("正在加载模型……" if self.engine is None else "正在识别……")
        self.worker = threading.Thread(
            target=self._video_worker if is_video else self._image_worker,
            args=(job_id, path, self.stop_event),
            daemon=True,
        )
        self.worker.start()

    def _get_engine(self):
        with self.engine_lock:
            if self.engine is None:
                self.engine = PlateRecognitionEngine(self.args)
        return self.engine

    def _image_worker(self, job_id, path, stop_event):
        try:
            engine = self._get_engine()
            if stop_event.is_set():
                return
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"无法读取图片：{path}")
            started = time.perf_counter()
            with self.inference_lock:
                output = engine.process_frame(image)
            output["elapsed"] = time.perf_counter() - started
            self._put_event(("frame", job_id, output, None))
            self._put_event(("done", job_id, "图片识别完成"))
        except Exception as error:
            self._put_event(("error", job_id, str(error)))

    def _video_worker(self, job_id, path, stop_event):
        capture = None
        try:
            engine = self._get_engine()
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"无法打开视频：{path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if np.isfinite(fps) and fps > 0 else 25.0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_index = 0
            while not stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                started = time.perf_counter()
                with self.inference_lock:
                    output = engine.process_frame(frame)
                elapsed = time.perf_counter() - started
                output["elapsed"] = elapsed
                progress = f"第 {frame_index + 1}/{total} 帧" if total > 0 else f"第 {frame_index + 1} 帧"
                self._put_event(("frame", job_id, output, progress))
                frame_index += 1
                stop_event.wait(max(0.0, 1.0 / fps - elapsed))
            message = "视频识别已停止" if stop_event.is_set() else "视频识别完成"
            self._put_event(("done", job_id, message))
        except Exception as error:
            self._put_event(("error", job_id, str(error)))
        finally:
            if capture is not None:
                capture.release()

    def _put_event(self, event):
        while True:
            try:
                self.events.put(event, timeout=0.1)
                return
            except queue.Full:
                if self.stop_event.is_set():
                    return

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                event_type, job_id = event[:2]
                if job_id != self.job_id:
                    continue
                if event_type == "frame":
                    self._show_output(event[2], event[3])
                elif event_type == "done":
                    self.status.set(event[2])
                elif event_type == "error":
                    self.status.set("识别失败")
                    messagebox.showerror("运行错误", event[2])
        except queue.Empty:
            pass
        self.root.after(40, self._poll_events)

    def _show_output(self, output, progress):
        self.main_panel.set_image(output["annotated"])
        primary = output["primary"]
        if primary is None:
            self.yolo_panel.clear("当前画面未检测到车牌")
            self.corner_panel.clear("无角点结果")
            self.rectified_panel.clear("无透视变换结果")
            self.result_text.set("未检测到车牌")
            self.result_detail.set("")
        else:
            self.yolo_panel.set_image(primary["yolo_crop"])
            self.corner_panel.set_image(primary["corner_preview"])
            self.rectified_panel.set_image(primary["rectified"])
            self.result_text.set(primary["text"])
            self.result_detail.set(
                f"YOLO置信度：{primary['confidence']:.4f}    当前画面车牌数：{len(output['detections'])}"
            )
        prefix = f"{progress}；" if progress else ""
        self.status.set(
            f"{prefix}识别耗时 {output['elapsed'] * 1000:.1f} ms；检测到 {len(output['detections'])} 张车牌"
        )

    def stop(self):
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.status.set("正在停止当前任务……")

    def close(self):
        self.stop_event.set()
        self.root.destroy()


def main():
    args = parse_args()
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise SystemExit(
            "\n无法启动桌面GUI：当前终端没有图形显示环境（DISPLAY为空）。\n"
            "你现在很可能通过SSH/VS Code Remote连接服务器。请选择一种方式：\n"
            "  1. 在服务器的Ubuntu图形桌面中打开终端后运行本程序；\n"
            "  2. 从本地重新连接：ssh -Y lxq@服务器地址，然后确认 echo $DISPLAY 非空；\n"
            "  3. 如果本地是Windows，先启动MobaXterm/VcXsrv等X Server，再启用X11转发。\n"
        )
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(
            f"\n无法连接图形显示服务器：{error}\n"
            "请在图形桌面终端运行，或使用带X11转发的SSH连接（ssh -Y）。\n"
        ) from error
    PlateRecognitionGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
