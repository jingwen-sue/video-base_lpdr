from ultralytics import YOLO
import cv2
import os
import random
import shutil


# =====================
# 参数
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "runs",
    "detect_results",
    "ccpd_yolov8m",
    "weights",
    "best.pt",
)
DATA_YAML = os.path.join(BASE_DIR, "data.yaml")
TEST_DIR = os.path.join(
    BASE_DIR,
    "CCPD2019_YOLOformat",
    "images",
    "test",
)

DEVICE = 0
IMG_SIZE = 640
BATCH = 16

# 该置信度只用于保存可视化图片，不参与标准评价指标计算。
VIS_CONF = 0.5
SAVE_VIS_COUNT = 15

RUNS_DIR = os.path.join(BASE_DIR, "runs")
SAVE_VIS_DIR = os.path.join(RUNS_DIR, "test_visualizations")
EVAL_PROJECT = os.path.join(RUNS_DIR, "test_evaluations")
CONFIG_DIR = os.path.join(RUNS_DIR, "test_eval_configs")
RESULT_PATH = os.path.join(RUNS_DIR, "test_results.txt")

SPLIT_DIR = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "..",
        "lpdr",
        "CCPD2019",
        "splits",
    )
)

SUBSETS = [
    "ccpd_blur",
    "ccpd_challenge",
    "ccpd_db",
    "ccpd_fn",
    "ccpd_rotate",
    "ccpd_tilt",
]


def reset_output_dirs():
    """删除上一次测试的中间文件和可视化结果，保证本次结果完整覆盖旧结果。"""
    for path in (SAVE_VIS_DIR, EVAL_PROJECT, CONFIG_DIR):
        if os.path.isdir(path):
            shutil.rmtree(path)

    os.makedirs(SAVE_VIS_DIR, exist_ok=True)
    os.makedirs(EVAL_PROJECT, exist_ok=True)
    os.makedirs(CONFIG_DIR, exist_ok=True)


def load_subset_images():
    """读取六个专项测试集的图片文件名。"""
    subset_images = {}

    for subset_name in SUBSETS:
        split_path = os.path.join(SPLIT_DIR, f"{subset_name}.txt")
        with open(split_path, "r", encoding="utf-8") as file:
            subset_images[subset_name] = [
                os.path.basename(line.strip())
                for line in file
                if line.strip()
            ]

    return subset_images


def create_subset_data_yaml(subset_name, image_names):
    """为专项子集创建临时图片列表和 data.yaml，供 model.val() 使用。"""
    image_list_path = os.path.join(CONFIG_DIR, f"{subset_name}.txt")
    data_yaml_path = os.path.join(CONFIG_DIR, f"{subset_name}.yaml")

    with open(image_list_path, "w", encoding="utf-8") as file:
        for image_name in image_names:
            file.write(os.path.join(TEST_DIR, image_name) + "\n")

    with open(data_yaml_path, "w", encoding="utf-8") as file:
        file.write(f"path: {BASE_DIR}\n")
        file.write(f"test: {image_list_path}\n")
        file.write("names:\n")
        file.write("  0: license_plate\n")

    return data_yaml_path


def evaluate(model, data_yaml, save_name):
    """使用与 train.py 验证阶段相同的 Ultralytics 标准指标。"""
    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        plots=False,
        project=EVAL_PROJECT,
        name=save_name,
        exist_ok=True,
        verbose=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    speed = metrics.speed
    inference_ms = float(speed.get("inference", 0.0))
    total_ms = sum(
        float(speed.get(stage, 0.0))
        for stage in ("preprocess", "inference", "postprocess")
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "inference_ms": inference_ms,
        "fps_inference": 1000.0 / inference_ms if inference_ms > 0 else 0.0,
        "fps_end_to_end": 1000.0 / total_ms if total_ms > 0 else 0.0,
    }


def format_results(dataset_name, image_count, result):
    """生成屏幕和结果文件使用的统一文本。"""
    return (
        "========================\n"
        f"Dataset          : {dataset_name}\n"
        f"Images           : {image_count}\n"
        f"Precision        : {result['precision']:.4f}\n"
        f"Recall           : {result['recall']:.4f}\n"
        f"F1-score         : {result['f1']:.4f}\n"
        f"mAP50            : {result['map50']:.4f}\n"
        f"mAP50-95         : {result['map50_95']:.4f}\n"
        f"Inference ms/img : {result['inference_ms']:.4f}\n"
        f"FPS (inference)  : {result['fps_inference']:.2f}\n"
        f"FPS (end-to-end) : {result['fps_end_to_end']:.2f}\n"
    )


def save_visualizations(model, subset_images):
    """每个专项子集固定抽取15张图片，只绘制模型预测框。"""
    selected_images = {}

    for index, subset_name in enumerate(SUBSETS):
        rng = random.Random(42 + index)
        image_names = subset_images[subset_name]
        selected = rng.sample(
            image_names,
            min(SAVE_VIS_COUNT, len(image_names)),
        )

        os.makedirs(
            os.path.join(SAVE_VIS_DIR, subset_name),
            exist_ok=True,
        )

        for image_name in selected:
            selected_images.setdefault(image_name, []).append(subset_name)

    for image_name, subset_names in selected_images.items():
        image_path = os.path.join(TEST_DIR, image_name)
        result = model.predict(
            source=image_path,
            conf=VIS_CONF,
            device=DEVICE,
            verbose=False,
        )[0]
        annotated_image = result.plot()

        for subset_name in subset_names:
            save_path = os.path.join(
                SAVE_VIS_DIR,
                subset_name,
                image_name,
            )
            if not cv2.imwrite(save_path, annotated_image):
                raise OSError(f"Failed to save visualization: {save_path}")


def test():
    reset_output_dirs()

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    model = YOLO(MODEL_PATH)
    subset_images = load_subset_images()
    test_images = [
        name
        for name in os.listdir(TEST_DIR)
        if os.path.isfile(os.path.join(TEST_DIR, name))
        and name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    result_sections = []

    # 整个 test 集的标准指标，每张图片只计算一次。
    overall_result = evaluate(model, DATA_YAML, "overall")
    overall_text = format_results(
        "overall_test",
        len(test_images),
        overall_result,
    )
    print(overall_text)
    result_sections.append(overall_text)

    # 六个专项子集分别使用同一套标准指标。
    for subset_name in SUBSETS:
        image_names = subset_images[subset_name]
        subset_yaml = create_subset_data_yaml(subset_name, image_names)
        subset_result = evaluate(model, subset_yaml, subset_name)
        subset_text = format_results(
            subset_name,
            len(image_names),
            subset_result,
        )
        print(subset_text)
        result_sections.append(subset_text)

    save_visualizations(model, subset_images)

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(result_sections))

    print(f"Results saved to: {RESULT_PATH}")
    print(f"Visualizations saved to: {SAVE_VIS_DIR}")
    print(f"Evaluation outputs saved to: {EVAL_PROJECT}")


if __name__ == "__main__":
    test()
