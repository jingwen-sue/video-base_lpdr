from torch.utils.data import *
from imutils import paths
import numpy as np
import random
import cv2
import os

CHARS = ['京', '沪', '津', '渝', '冀', '晋', '蒙', '辽', '吉', '黑',
         '苏', '浙', '皖', '闽', '赣', '鲁', '豫', '鄂', '湘', '粤',
         '桂', '琼', '川', '贵', '云', '藏', '陕', '甘', '青', '宁',
         '新',
         '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
         'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
         'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
         'W', 'X', 'Y', 'Z', 'I', 'O', '-'
         ]

CHARS_DICT = {char:i for i, char in enumerate(CHARS)}

class LPRDataLoader(Dataset):
    # def __init__(self, img_dir, imgSize, lpr_max_len, PreprocFun=None):
    #     self.img_dir = img_dir
    #     self.img_paths = []
    #     for i in range(len(img_dir)):
    #         self.img_paths += [el for el in paths.list_images(img_dir[i])]
    #     random.shuffle(self.img_paths)
    #     self.img_size = imgSize
    #     self.lpr_max_len = lpr_max_len
    #     if PreprocFun is not None:
    #         self.PreprocFun = PreprocFun
    #     else:
    #         self.PreprocFun = self.transform

    def __init__(self, img_dir, imgSize, lpr_max_len, PreprocFun=None, augment=False):
        # 兼容单个labels.txt路径和路径列表
        if isinstance(img_dir, str):
            img_dir = [img_dir]

        self.img_dir = img_dir
        self.img_paths = []
        self.img_labels = {}

        # 此时img_dir中存放的是labels.txt路径
        for label_file in img_dir:
            label_file = os.path.expanduser(label_file)
            split_root = os.path.dirname(label_file)

            with open(label_file, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.rstrip("\r\n")

                    if not line:
                        continue

                    relative_path, plate_text = line.split("\t", 1)

                    if os.path.isabs(relative_path):
                        image_path = relative_path
                    else:
                        image_path = os.path.join(
                            split_root,
                            relative_path,
                        )

                    image_path = os.path.normpath(image_path)

                    self.img_paths.append(image_path)
                    self.img_labels[image_path] = plate_text.strip()

        # random.shuffle(self.img_paths)

        self.img_size = imgSize
        self.lpr_max_len = lpr_max_len
        self.augment = augment

        if PreprocFun is not None:
            self.PreprocFun = PreprocFun
        else:
            self.PreprocFun = self.transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        filename = self.img_paths[index]
        Image = cv2.imread(filename)
        if Image is None:
            raise RuntimeError(f"图片读取失败：{filename}")
        height, width, _ = Image.shape
        if height != self.img_size[1] or width != self.img_size[0]:
            Image = cv2.resize(Image, self.img_size)

        if self.augment:
            Image = self.light_augment(Image)

        Image = self.PreprocFun(Image)

        # basename = os.path.basename(filename)
        # imgname, suffix = os.path.splitext(basename)
        # imgname = imgname.split("-")[0].split("_")[0]
        # label = list()
        # for c in imgname:
        #     # one_hot_base = np.zeros(len(CHARS))
        #     # one_hot_base[CHARS_DICT[c]] = 1
        #     label.append(CHARS_DICT[c])

        # 直接从labels.txt读取车牌，不再从图片文件名解析
        imgname = self.img_labels[filename]
        label = []
        for c in imgname:
            label.append(CHARS_DICT[c])

        if len(label) == 8:
            if self.check(label) == False:
                print(imgname)
                assert 0, "Error label ^~^!!!"

        return Image, label, len(label)

    def light_augment(self, img):
        """车牌识别轻量增强：不使用水平翻转，避免改变字符方向。"""
        img = img.copy()
        height, width = img.shape[:2]

        # 小角度旋转、尺度和平移扰动。
        if random.random() < 0.35:
            center = (width / 2.0, height / 2.0)
            matrix = cv2.getRotationMatrix2D(
                center,
                random.uniform(-3.0, 3.0),
                random.uniform(0.97, 1.03),
            )
            matrix[0, 2] += random.uniform(-2.0, 2.0)
            matrix[1, 2] += random.uniform(-1.0, 1.0)
            img = cv2.warpAffine(
                img,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 轻微透视扰动，模拟检测框和拍摄角度的小偏差。
        if random.random() < 0.20:
            source = np.float32([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ])
            jitter = np.float32([
                [random.uniform(-2.0, 2.0), random.uniform(-1.0, 1.0)]
                for _ in range(4)
            ])
            target = source + jitter
            matrix = cv2.getPerspectiveTransform(source, target)
            img = cv2.warpPerspective(
                img,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 亮度和对比度变化。
        if random.random() < 0.50:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-15.0, 15.0)
            img = np.clip(
                img.astype(np.float32) * alpha + beta,
                0,
                255,
            ).astype(np.uint8)

        # 少量模糊。
        if random.random() < 0.15:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        # 少量高斯噪声。
        if random.random() < 0.20:
            noise = np.random.normal(
                0.0,
                random.uniform(2.0, 8.0),
                img.shape,
            ).astype(np.float32)
            img = np.clip(
                img.astype(np.float32) + noise,
                0,
                255,
            ).astype(np.uint8)

        return img

    def transform(self, img):
        img = img.astype('float32')
        img -= 127.5
        img *= 0.0078125
        img = np.transpose(img, (2, 0, 1))

        return img

    def check(self, label):
        if label[2] != CHARS_DICT['D'] and label[2] != CHARS_DICT['F'] \
                and label[-1] != CHARS_DICT['D'] and label[-1] != CHARS_DICT['F']:
            print("Error label, Please check!")
            return False
        else:
            return True
