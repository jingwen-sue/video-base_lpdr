import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def image_to_tensor(image, input_size=(160, 64)):
    """BGR image to normalized RGB tensor; input_size is (width, height)."""
    image = cv2.resize(image, input_size, interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(image))


class CornerDataset(Dataset):
    """Read CCPD originals and train CornerNet on padded plate bbox crops."""

    def __init__(
        self,
        image_root,
        label_file,
        input_size=(160, 64),
        augment=False,
        crop_padding=0.12,
    ):
        self.image_root = Path(image_root).expanduser()
        self.label_file = Path(label_file).expanduser()
        self.input_size = tuple(input_size)
        self.augment = augment
        self.crop_padding = float(crop_padding)
        self.items = []

        if not self.label_file.is_file():
            raise FileNotFoundError(f"label file not found: {self.label_file}")

        with self.label_file.open("r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                text = line.strip()
                if not text:
                    continue
                fields = text.split()
                if len(fields) != 9:
                    raise ValueError(
                        f"{self.label_file}:{line_number} requires path + 8 values, "
                        f"got {len(fields)} fields"
                    )
                relative_path = fields[0]
                points = np.asarray(fields[1:], dtype=np.float32).reshape(4, 2)
                if np.any((points < 0.0) | (points > 1.0)):
                    raise ValueError(
                        f"{self.label_file}:{line_number} contains points outside [0, 1]"
                    )
                self.items.append((relative_path, points))

        if not self.items:
            raise RuntimeError(f"no samples found in {self.label_file}")

    def __len__(self):
        return len(self.items)

    def _crop_plate_region(self, image, normalized_points):
        image_height, image_width = image.shape[:2]
        points = normalized_points.copy()
        points[:, 0] *= image_width - 1
        points[:, 1] *= image_height - 1

        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)
        plate_width = max(max_x - min_x, 2.0)
        plate_height = max(max_y - min_y, 2.0)

        padding = self.crop_padding
        if self.augment:
            padding += random.uniform(-0.03, 0.06)

        left = min_x - plate_width * padding
        right = max_x + plate_width * padding
        top = min_y - plate_height * padding
        bottom = max_y + plate_height * padding

        if self.augment:
            left += random.uniform(-0.04, 0.04) * plate_width
            right += random.uniform(-0.04, 0.04) * plate_width
            top += random.uniform(-0.06, 0.06) * plate_height
            bottom += random.uniform(-0.06, 0.06) * plate_height

        left = max(0, int(np.floor(left)))
        top = max(0, int(np.floor(top)))
        right = min(image_width - 1, int(np.ceil(right)))
        bottom = min(image_height - 1, int(np.ceil(bottom)))
        if right <= left or bottom <= top:
            raise ValueError("invalid plate crop")

        crop = image[top:bottom + 1, left:right + 1].copy()
        crop_points = points - np.asarray([left, top], dtype=np.float32)
        crop_points[:, 0] /= max(right - left, 1)
        crop_points[:, 1] /= max(bottom - top, 1)
        return crop, crop_points

    def _geometric_augment(self, image, normalized_points):
        if random.random() >= 0.55:
            return image, normalized_points

        height, width = image.shape[:2]
        pixel_points = normalized_points.copy()
        pixel_points[:, 0] *= width - 1
        pixel_points[:, 1] *= height - 1

        matrix = cv2.getRotationMatrix2D(
            (width / 2.0, height / 2.0),
            random.uniform(-10.0, 10.0),
            random.uniform(0.94, 1.04),
        )
        matrix[0, 2] += random.uniform(-0.03, 0.03) * width
        matrix[1, 2] += random.uniform(-0.05, 0.05) * height
        transformed_points = cv2.transform(pixel_points[None, :, :], matrix)[0]

        if (
            transformed_points[:, 0].min() < 0
            or transformed_points[:, 0].max() > width - 1
            or transformed_points[:, 1].min() < 0
            or transformed_points[:, 1].max() > height - 1
        ):
            return image, normalized_points

        image = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        transformed_points[:, 0] /= width - 1
        transformed_points[:, 1] /= height - 1
        return image, transformed_points

    @staticmethod
    def _photometric_augment(image):
        if random.random() < 0.50:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-25.0, 25.0)
            image = np.clip(
                image.astype(np.float32) * alpha + beta,
                0,
                255,
            ).astype(np.uint8)
        if random.random() < 0.20:
            image = cv2.GaussianBlur(image, (3, 3), 0)
        if random.random() < 0.15:
            kernel_size = random.choice((3, 5, 7))
            kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
            kernel[kernel_size // 2, :] = 1.0 / kernel_size
            image = cv2.filter2D(image, -1, kernel)
        return image

    def __getitem__(self, index):
        relative_path, full_image_points = self.items[index]
        image_path = self.image_root / relative_path
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"failed to read image: {image_path}")

        crop, crop_points = self._crop_plate_region(image, full_image_points)
        if self.augment:
            crop, crop_points = self._geometric_augment(crop, crop_points)
            crop = self._photometric_augment(crop)

        tensor = image_to_tensor(crop, self.input_size)
        target = torch.from_numpy(
            np.ascontiguousarray(crop_points.reshape(-1).astype(np.float32))
        )
        return tensor, target
