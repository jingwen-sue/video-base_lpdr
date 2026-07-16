from __future__ import annotations
import random
import shutil
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm


# ============================================================
# 1. 路径和参数配置
# ============================================================
# CCPD2019根目录
CCPD_ROOT = Path("/home/lxq/space_wt/jingwensu/video-base_lpdr/CCPD2019")
# 官方划分文件所在目录
SPLIT_ROOT = CCPD_ROOT / "splits"
# 输出数据集目录（与原透视变换数据分开保存）
OUTPUT_ROOT = Path("/home/lxq/space_wt/jingwensu/video-base_lpdr/LPRNet_Pytorch/LP_dataset_bbox")
# LPRNet输入尺寸：(宽, 高)
PLATE_SIZE = (94, 24)
# 所有样本均使用CCPD文件名中的bbox裁剪；每个split保留的可视化数量
VISUALIZE_NUM = 10
# 随机种子，保证每次运行抽取相同的可视化样本
RANDOM_SEED = 42
# 是否删除旧输出
CLEAR_OLD_OUTPUT = True
# 支持的图片格式
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

# ============================================================
# 2. CCPD字符字典
# ============================================================
provinces = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O",
]
alphabets = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "J", "K", "L", "M", "N", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z", "O",
]
ads = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "J", "K", "L", "M", "N", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "O",
]

def decode_plate(label_indices: list[int]) -> str:
    """
    根据CCPD文件名中的位置编码解码车牌。

    CCPD文件名中的七个数字不是同一张全局字符表的索引：
        第1位：provinces
        第2位：alphabets
        第3位及以后：ads

    例如：
        12_0_24_25_26_27_28
        -> 京A01234
    """
    if len(label_indices) not in {7, 8}:
        raise ValueError(
            f"车牌标签长度应为7或8，实际为{len(label_indices)}："
            f"{label_indices}"
        )

    province_idx = label_indices[0]
    alphabet_idx = label_indices[1]
    ads_indices = label_indices[2:]

    if not 0 <= province_idx < len(provinces):
        raise IndexError(f"省份索引越界：{province_idx}")

    if not 0 <= alphabet_idx < len(alphabets):
        raise IndexError(f"字母索引越界：{alphabet_idx}")

    for idx in ads_indices:
        if not 0 <= idx < len(ads):
            raise IndexError(f"后续字符索引越界：{idx}")

    return (
        provinces[province_idx]
        + alphabets[alphabet_idx]
        + "".join(ads[idx] for idx in ads_indices)
    )


# ============================================================
# 3. CCPD文件名解析
# ============================================================
def parse_point(point_text: str) -> tuple[int, int]:
    """把'123&456'转换为(123, 456)。"""
    x_text, y_text = point_text.split("&")
    return int(x_text), int(y_text)

def parse_ccpd_filename(
    image_path: Path,
) -> tuple[np.ndarray, str]:
    """
    解析CCPD文件名。
    返回：
        bbox:
            左上角和右下角，[x1, y1, x2, y2]
        plate_text:
            解码后的车牌字符
    """
    parts = image_path.stem.split("-")

    if len(parts) < 5:
        raise ValueError(f"文件名格式不合法：{image_path.name}")

    # 第3段：bbox，顺序为左上角、右下角。
    bbox_texts = parts[2].split("_")
    if len(bbox_texts) != 2:
        raise ValueError(f"bbox字段格式错误：{parts[2]}")

    left_top = parse_point(bbox_texts[0])
    right_bottom = parse_point(bbox_texts[1])
    bbox = np.asarray(
        [left_top[0], left_top[1], right_bottom[0], right_bottom[1]],
        dtype=np.int32,
    )

    # 第5段：字符索引
    label_indices = [int(value) for value in parts[4].split("_")]
    plate_text = decode_plate(label_indices)

    return bbox, plate_text

# ============================================================
# 4. bbox裁剪与尺寸归一化
# ============================================================
def bbox_crop(
    image: np.ndarray,
    bbox: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """使用bbox从原图直接裁剪，再缩放为94×24。"""
    bbox = np.asarray(bbox, dtype=np.int32)
    if bbox.shape != (4,):
        raise ValueError(f"bbox shape必须为(4,)，实际为{bbox.shape}")

    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = bbox.tolist()

    # 兼容坐标顺序异常，并将bbox限制在图像范围内。
    left = max(0, min(x1, x2))
    top = max(0, min(y1, y2))
    right = min(image_width - 1, max(x1, x2))
    bottom = min(image_height - 1, max(y1, y2))

    if right < left or bottom < top:
        raise ValueError(
            f"bbox无效：{bbox.tolist()}，图像尺寸："
            f"{image_width}x{image_height}"
        )

    # CCPD的右下角是边界像素，OpenCV切片终点不包含，因此+1。
    crop = image[top:bottom + 1, left:right + 1]
    if crop.size == 0:
        raise ValueError(f"bbox裁剪结果为空：{bbox.tolist()}")

    interpolation = (
        cv2.INTER_AREA
        if crop.shape[1] > PLATE_SIZE[0] or crop.shape[0] > PLATE_SIZE[1]
        else cv2.INTER_LINEAR
    )
    plate = cv2.resize(crop, PLATE_SIZE, interpolation=interpolation)
    clipped_bbox = np.asarray(
        [left, top, right, bottom],
        dtype=np.int32,
    )

    return plate, clipped_bbox


# ============================================================
# 5. 图像读取和中文可视化
# ============================================================

def read_image(image_path: Path) -> np.ndarray | None:
    """
    支持路径中包含中文。
    cv2.imread在部分Windows中文路径下可能失败，
    因此使用fromfile + imdecode。
    """
    try:
        image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        return cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None

def write_image(image_path: Path, image: np.ndarray) -> bool:
    """支持中文路径的图像保存。"""
    suffix = image_path.suffix or ".jpg"
    success, encoded = cv2.imencode(suffix, image)

    if not success:
        return False

    try:
        encoded.tofile(str(image_path))
        return True
    except OSError:
        return False


def make_visualization(
    original_image: np.ndarray,
    crop: np.ndarray,
    bbox: np.ndarray,
) -> np.ndarray:
    """
    生成检查图：
        左侧：原图 + 用于裁剪的bbox
        右侧：bbox裁剪并缩放后的94×24车牌

    标签文本不直接绘制在图片中，避免OpenCV默认字体不支持中文。
    车牌文本保存在同目录的visualization_labels.txt中。
    """
    preview = original_image.copy()

    left, top, right, bottom = np.asarray(bbox, dtype=np.int32).tolist()
    cv2.rectangle(
        preview,
        (left, top),
        (right, bottom),
        color=(0, 0, 255),
        thickness=2,
    )

    # 防止原图过大
    max_preview_width = 800

    if preview.shape[1] > max_preview_width:
        ratio = max_preview_width / preview.shape[1]
        preview = cv2.resize(
            preview,
            (
                max_preview_width,
                round(preview.shape[0] * ratio),
            ),
        )

    # 将94×24裁剪结果放大，便于检查
    crop_preview = cv2.resize(
        crop,
        (
            PLATE_SIZE[0] * 4,
            PLATE_SIZE[1] * 4,
        ),
        interpolation=cv2.INTER_NEAREST,
    )

    canvas_height = max(preview.shape[0], crop_preview.shape[0] + 50)
    canvas_width = preview.shape[1] + crop_preview.shape[1] + 30

    canvas = np.full(
        (canvas_height, canvas_width, 3),
        255,
        dtype=np.uint8,
    )

    canvas[:preview.shape[0], :preview.shape[1]] = preview

    crop_x = preview.shape[1] + 20
    crop_y = 40

    canvas[
        crop_y:crop_y + crop_preview.shape[0],
        crop_x:crop_x + crop_preview.shape[1],
    ] = crop_preview

    cv2.putText(
        canvas,
        "bbox",
        (crop_x, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return canvas

# ============================================================
# 6. 读取官方split文件
# ============================================================

def resolve_image_path(relative_path_text: str) -> Path:
    """
    将split中的路径解析为真实图片路径。

    支持以下形式：
        ccpd_base/xxx.jpg
        ./ccpd_base/xxx.jpg
        CCPD2019/ccpd_base/xxx.jpg
        仅文件名xxx.jpg
    """
    normalized = relative_path_text.strip().replace("\\", "/")

    if not normalized:
        raise ValueError("split中存在空路径")

    candidate = Path(normalized)

    possible_paths = [
        CCPD_ROOT / candidate,
        candidate,
    ]

    # split中可能已经包含CCPD2019前缀
    if candidate.parts and candidate.parts[0] == CCPD_ROOT.name:
        possible_paths.append(CCPD_ROOT.parent / candidate)

    for possible_path in possible_paths:
        if possible_path.is_file():
            return possible_path

    raise FileNotFoundError(
        f"split记录对应的图片不存在：{relative_path_text}"
    )


def read_split_file(split_name: str) -> list[Path]:
    """读取train.txt、val.txt或test.txt。"""
    split_path = SPLIT_ROOT / f"{split_name}.txt"

    if not split_path.is_file():
        raise FileNotFoundError(f"找不到划分文件：{split_path}")

    image_paths: list[Path] = []

    with split_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            text = line.strip()

            if not text:
                continue

            try:
                image_paths.append(resolve_image_path(text))
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"{split_path}第{line_number}行路径无效：{text}"
                ) from error

    return image_paths

# ============================================================
# 7. 转换单个split
# ============================================================

def convert_split(split_name: str) -> dict[str, int]:
    """
    转换一个数据划分。所有图片均从CCPD文件名读取bbox，
    直接裁剪后统一缩放为94×24车牌图片。
    """
    image_paths = read_split_file(split_name)

    split_output = OUTPUT_ROOT / split_name
    image_output = split_output / "images"
    visualization_output = split_output / "visualize"

    image_output.mkdir(parents=True, exist_ok=True)
    visualization_output.mkdir(parents=True, exist_ok=True)

    label_path = split_output / "labels.txt"
    visualization_label_path = (
        visualization_output / "visualization_labels.txt"
    )

    # 每个split使用独立、固定随机源，随机抽取10张可视化样本。
    split_seed_offset = {
        "train": 0,
        "val": 1000,
        "test": 2000,
    }.get(split_name, 3000)

    rng = random.Random(RANDOM_SEED + split_seed_offset)
    visualization_indices = set(
        rng.sample(
            range(len(image_paths)),
            min(VISUALIZE_NUM, len(image_paths)),
        )
    )

    counters = {
        "total": 0,
        "skipped": 0,
        "visualized": 0,
    }

    with (
        label_path.open("w", encoding="utf-8") as label_file,
        visualization_label_path.open(
            "w",
            encoding="utf-8",
        ) as visualization_label_file,
    ):
        for index, image_path in enumerate(
            tqdm(image_paths, desc=f"Converting {split_name}")
        ):
            try:
                image = read_image(image_path)

                if image is None:
                    raise ValueError("图片读取失败")

                bbox, plate_text = (
                    parse_ccpd_filename(image_path)
                )

                crop, clipped_bbox = bbox_crop(image, bbox)

                # 文件名中明确标记全部样本均使用bbox裁剪。
                save_name = (
                    f"{split_name}_{index:07d}_bbox.jpg"
                )
                save_path = image_output / save_name

                if not write_image(save_path, crop):
                    raise ValueError("裁剪图片保存失败")

                # 标签中的路径以当前labels.txt为基准
                label_file.write(
                    f"images/{save_name}\t{plate_text}\n"
                )

                counters["total"] += 1

                if index in visualization_indices:
                    visualization = make_visualization(
                        original_image=image,
                        crop=crop,
                        bbox=clipped_bbox,
                    )

                    visualization_index = counters["visualized"]

                    visualization_name = (
                        f"{visualization_index:02d}_"
                        f"{save_name}"
                    )

                    visualization_path = (
                        visualization_output
                        / visualization_name
                    )

                    if write_image(
                        visualization_path,
                        visualization,
                    ):
                        visualization_label_file.write(
                            f"{visualization_name}\t"
                            f"{plate_text}\t"
                            f"{image_path.as_posix()}\n"
                        )
                        counters["visualized"] += 1

            except (
                ValueError,
                IndexError,
                OSError,
                cv2.error,
            ) as error:
                counters["skipped"] += 1
                print(
                    f"\n[跳过] {image_path}: {error}"
                )

    return counters


# ============================================================
# 8. 主程序
# ============================================================

def main() -> None:
    if CLEAR_OLD_OUTPUT and OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_statistics: dict[str, dict[str, int]] = {}

    for split_name in ("train", "val", "test"):
        statistics = convert_split(split_name)
        all_statistics[split_name] = statistics

    print("\n" + "=" * 60)
    print("LPRNet数据集生成完成")
    print("=" * 60)

    for split_name, statistics in all_statistics.items():
        total = statistics["total"]

        print(f"\n[{split_name}]")
        print(f"有效样本：{total}")
        print(f"bbox裁剪：{total} (100.00%)")
        print(f"跳过样本：{statistics['skipped']}")
        print(f"可视化：{statistics['visualized']}")


if __name__ == "__main__":
    main()
