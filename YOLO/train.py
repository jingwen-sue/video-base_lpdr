from ultralytics import YOLO
import os

# ======================
# 参数配置
# ======================

DATA_YAML = "data.yaml"
MODEL = "yolov8m.pt"
DEVICE = 0
EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
PROJECT = "runs/detect_results"
NAME = "ccpd_yolov8m"

# ======================
# 训练
# ======================
def train():
    print("===================")
    print("Start Training")
    print("===================")

    model = YOLO(MODEL)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
         # HSV颜色增强
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        # 几何增强
        degrees=5,        # 旋转角度
        translate=0.1,    # 平移
        scale=0.5,        # 缩放
        shear=2,          # 剪切
        # 翻转
        fliplr=0.5,       # 水平翻转概率
        flipud=0.0,       # 上下翻转关闭
        # Mosaic
        mosaic=1.0,
        # MixUp
        mixup=0.1,
        # Copy Paste
        workers=8, #数据加载线程数
        project=PROJECT,
        name=NAME,
        save=True,
        pretrained=True,
        patience=20,
        verbose=True  #打印详细训练日志
    )

    print("\nTraining Finished!")
    return model

# ======================
# 验证
# ======================
def validate():
    best_model = (
        "runs/detect_results/"
        "ccpd_yolov8m/"
        "weights/best.pt"
    )

    model = YOLO(best_model)

    metrics = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        exist_ok=True,
        verbose=True,
        project=os.path.join(PROJECT,NAME),
        name='val'
    )

    precision = metrics.box.mp
    recall = metrics.box.mr
    f1 = (2 *precision *recall /(precision + recall))

    print("\n============")
    print("Validation Results")
    print("============")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")

if __name__ == "__main__":
    train()
    validate()