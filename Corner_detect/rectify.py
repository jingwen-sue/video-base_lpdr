import cv2
import numpy as np


def expand_bbox(bbox, image_shape, padding=0.12):
    """Expand xyxy bbox and clip it to the image."""
    image_height, image_width = image_shape[:2]
    x1, y1, x2, y2 = map(float, bbox)
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    x1 = max(0, int(np.floor(x1 - width * padding)))
    y1 = max(0, int(np.floor(y1 - height * padding)))
    x2 = min(image_width - 1, int(np.ceil(x2 + width * padding)))
    y2 = min(image_height - 1, int(np.ceil(y2 + height * padding)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid bbox after expansion: {(x1, y1, x2, y2)}")
    return np.asarray([x1, y1, x2, y2], dtype=np.int32)


def normalized_to_image_points(normalized_points, crop_bbox):
    """Map normalized crop points back to original-image pixel coordinates."""
    points = np.asarray(normalized_points, dtype=np.float32).reshape(4, 2)
    x1, y1, x2, y2 = np.asarray(crop_bbox, dtype=np.float32)
    # CornerDataset uses (right - left)/(bottom - top) as its normalization
    # denominator, so inference must use the same convention.
    crop_width = max(x2 - x1, 1.0)
    crop_height = max(y2 - y1, 1.0)
    points[:, 0] = points[:, 0] * crop_width + x1
    points[:, 1] = points[:, 1] * crop_height + y1
    return points


def rectify_plate(image, points, output_size=(94, 24)):
    """Perspective-rectify LT, RT, RB, LB points to a plate image."""
    source = np.asarray(points, dtype=np.float32).reshape(4, 2)
    width, height = output_size
    destination = np.asarray(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def draw_corners(
    image,
    points,
    color=(0, 255, 0),
    thickness=2,
    show_indices=True,
):
    preview = image.copy()
    polygon = np.rint(points).astype(np.int32).reshape(4, 2)
    cv2.polylines(preview, [polygon], True, color, thickness, cv2.LINE_AA)
    for index, point in enumerate(polygon):
        cv2.circle(preview, tuple(point), 4, color, -1, cv2.LINE_AA)
        if show_indices:
            cv2.putText(
                preview,
                str(index),
                tuple(point + np.asarray([4, -4])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return preview
