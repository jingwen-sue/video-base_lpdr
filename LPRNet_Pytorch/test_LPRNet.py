# -*- coding: utf-8 -*-
# /usr/bin/env/python3

'''
test pretrained model.
Author: aiboy.wei@outlook.com .
'''

from data.load_data import CHARS, CHARS_DICT, LPRDataLoader
from ctc_decoder import ctc_beam_decode_batch
from PIL import Image, ImageDraw, ImageFont
from model.LPRNet import build_lprnet
from tqdm import tqdm
from pathlib import Path
# import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import *
from torch import optim
import torch.nn as nn
import numpy as np
import argparse
import torch
import time
import cv2
import os


PROJECT_ROOT = Path(__file__).resolve().parent
CATEGORY_NAMES = (
    "ccpd_blur",
    "ccpd_challenge",
    "ccpd_db",
    "ccpd_fn",
    "ccpd_rotate",
    "ccpd_tilt",
)

def get_parser():
    parser = argparse.ArgumentParser(description='parameters to train net')
    parser.add_argument('--img_size', default=[94, 24], nargs=2, type=int, help='the image size')
    parser.add_argument('--test_img_dirs', default="./LP_dataset_bbox/test/labels.txt", help='test labels.txt path')
    parser.add_argument('--dropout_rate', default=0.0, type=float, help='dropout rate.')
    parser.add_argument('--lpr_max_len', default=8, type=int, help='license plate number max length.')
    parser.add_argument('--test_batch_size', default=100, type=int, help='testing batch size.')
    parser.add_argument('--num_workers', default=8, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--cuda', default=True, action=argparse.BooleanOptionalAction, help='Use cuda to test model')
    parser.add_argument('--show', default=False, action=argparse.BooleanOptionalAction, help='show test image and its predict result or not.')
    parser.add_argument('--beam_width', default=10, type=int, help='CTC beam width')
    parser.add_argument('--beam_char_topk', default=12, type=int, help='candidate classes per CTC time step')
    parser.add_argument('--plate_lengths', default=[7], nargs='+', type=int, help='valid plate lengths')
    parser.add_argument('--pretrained_model', default='./weights/lprnet_perspective_aug_beam/Final_LPRNet_model.pth', help='trained model')
    parser.add_argument('--category_split_file', default=str(PROJECT_ROOT.parent / 'CCPD2019/splits/test.txt'), help='official CCPD test split used for category lookup')
    parser.add_argument('--result_file', default=str(PROJECT_ROOT / 'detect_result.txt'), help='text file used to save overall and category results')

    args = parser.parse_args()

    return args

def collate_fn(batch):
    imgs = []
    labels = []
    lengths = []
    for _, sample in enumerate(batch):
        img, label, length = sample
        imgs.append(torch.from_numpy(img))
        labels.extend(label)
        lengths.append(length)
    labels = np.asarray(labels).flatten().astype(np.int64)

    return (torch.stack(imgs, 0), torch.from_numpy(labels), lengths)

def test():
    args = get_parser()

    lprnet = build_lprnet(lpr_max_len=args.lpr_max_len, phase="test", class_num=len(CHARS), dropout_rate=args.dropout_rate)
    device = torch.device("cuda:0" if args.cuda else "cpu")
    lprnet.to(device)
    print("Successful to build network!")

    # load pretrained model
    if args.pretrained_model:
        lprnet.load_state_dict(torch.load(args.pretrained_model, map_location=device))
        print("load pretrained model successful!")
    else:
        print("[Error] Can't found pretrained mode, please check!")
        return False

    test_img_dirs = os.path.expanduser(args.test_img_dirs)
    test_dataset = LPRDataLoader(
        test_img_dirs.split(','),
        args.img_size,
        args.lpr_max_len,
        augment=False,
    )
    print(f"Test labels       : {test_img_dirs}")
    print(f"Test images       : {len(test_dataset)}")
    print(f"Beam width        : {args.beam_width}")
    print(f"Beam char top-k   : {args.beam_char_topk}")
    print(f"Valid plate length: {args.plate_lengths}")
    print(f"Result file       : {args.result_file}")
    print("Beam Search runs on CPU and may take several minutes.")

    try:
        Beam_Decode_Eval(lprnet, test_dataset, args)
    finally:
        cv2.destroyAllWindows()

@torch.no_grad()
def Beam_Decode_Eval(Net, datasets, args):
    Net.eval()
    sample_categories = build_sample_categories(
        datasets,
        args.category_split_file,
    )
    data_loader = DataLoader(
        datasets,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    statistics = {
        "overall_test": new_statistics(),
        **{
            category_name: new_statistics()
            for category_name in CATEGORY_NAMES
        },
    }
    t1 = time.time()
    progress_bar = tqdm(
        data_loader,
        total=len(data_loader),
        desc="Testing + Beam Search",
        unit="batch",
        dynamic_ncols=True,
    )

    for images, labels, lengths in progress_bar:
        batch_start = statistics["overall_test"]["total"]
        if sample_categories is None:
            batch_categories = [None] * len(lengths)
        else:
            batch_categories = sample_categories[
                batch_start:batch_start + len(lengths)
            ]

        # load train data
        start = 0
        targets = []
        for length in lengths:
            label = labels[start:start+length]
            targets.append(label)
            start += length
        targets = np.array([el.numpy() for el in targets])
        imgs = images.numpy().copy()

        if args.cuda:
            images = Variable(images.cuda())
        else:
            images = Variable(images)

        # forward + constrained CTC prefix beam search
        log_probs = F.log_softmax(Net(images), dim=1)
        preb_labels = ctc_beam_decode_batch(
            log_probs.cpu().numpy(),
            CHARS,
            beam_width=args.beam_width,
            char_topk=args.beam_char_topk,
            valid_lengths=tuple(args.plate_lengths),
        )
        for i, label in enumerate(preb_labels):
            # show image and its predict label
            if args.show:
                show(imgs[i], label, targets[i])

            if len(label) != len(targets[i]):
                outcome = "length_error"
            elif (np.asarray(targets[i]) == np.asarray(label)).all():
                outcome = "correct"
            else:
                outcome = "character_error"

            update_statistics(statistics["overall_test"], outcome)

            category_name = batch_categories[i]
            if category_name in statistics:
                update_statistics(statistics[category_name], outcome)

        overall = statistics["overall_test"]
        processed = overall["total"]
        progress_bar.set_postfix(
            images=processed,
            accuracy=(
                f"{overall['correct'] / processed:.4f}"
                if processed
                else "0.0000"
            ),
        )

    t2 = time.time()
    elapsed_seconds = t2 - t1
    total = statistics["overall_test"]["total"]
    seconds_per_image = elapsed_seconds / total if total else 0.0

    print_statistics(statistics)
    save_statistics(
        statistics,
        args,
        elapsed_seconds,
        seconds_per_image,
    )

    return (
        statistics["overall_test"]["correct"] / total
        if total
        else 0.0
    )


def new_statistics():
    return {
        "total": 0,
        "correct": 0,
        "length_error": 0,
        "character_error": 0,
    }


def update_statistics(statistics, outcome):
    statistics["total"] += 1
    statistics[outcome] += 1


def build_sample_categories(datasets, category_split_file):
    """根据裁剪图文件名中的test索引，回查官方test.txt的六类来源。"""
    split_path = Path(category_split_file).expanduser()
    if not split_path.is_file():
        print(
            f"[Warning] Category split file not found: {split_path}. "
            "Only overall statistics will be generated."
        )
        return None

    with split_path.open("r", encoding="utf-8-sig") as file:
        source_categories = [
            line.strip().replace("\\", "/").split("/", 1)[0]
            for line in file
            if line.strip()
        ]

    sample_categories = []
    try:
        for image_path in datasets.img_paths:
            stem_parts = Path(image_path).stem.split("_")
            if len(stem_parts) < 3 or stem_parts[0] != "test":
                raise ValueError(
                    f"not a generated test image name: {Path(image_path).name}"
                )

            source_index = int(stem_parts[1])
            category_name = source_categories[source_index]
            if category_name not in CATEGORY_NAMES:
                raise ValueError(
                    f"unknown CCPD category: {category_name}"
                )
            sample_categories.append(category_name)
    except (ValueError, IndexError) as error:
        print(
            f"[Warning] Unable to build category mapping: {error}. "
            "Only overall statistics will be generated."
        )
        return None

    category_counts = {
        category_name: sample_categories.count(category_name)
        for category_name in CATEGORY_NAMES
    }
    print(f"Category counts   : {category_counts}")
    return sample_categories


def print_statistics(statistics):
    print("\n" + "=" * 78)
    print(
        f"{'Dataset':<20} {'Images':>9} {'Accuracy':>10} "
        f"{'Correct':>9} {'LenErr':>9} {'CharErr':>9}"
    )
    print("-" * 78)

    for dataset_name, values in statistics.items():
        if values["total"] == 0:
            continue
        accuracy = values["correct"] / values["total"]
        print(
            f"{dataset_name:<20} {values['total']:>9d} "
            f"{accuracy:>10.6f} {values['correct']:>9d} "
            f"{values['length_error']:>9d} "
            f"{values['character_error']:>9d}"
        )

    print("=" * 78)


def save_statistics(
    statistics,
    args,
    elapsed_seconds,
    seconds_per_image,
):
    result_path = Path(args.result_file).expanduser()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / seconds_per_image if seconds_per_image else 0.0

    with result_path.open("w", encoding="utf-8") as file:
        file.write("LPRNet CCPD2019 Test Results\n")
        file.write("=" * 72 + "\n")
        file.write(f"Labels file      : {args.test_img_dirs}\n")
        file.write(f"Model            : {args.pretrained_model}\n")
        file.write(f"Beam width       : {args.beam_width}\n")
        file.write(f"Beam char top-k  : {args.beam_char_topk}\n")
        file.write(f"Valid lengths    : {args.plate_lengths}\n")
        file.write(f"Elapsed seconds  : {elapsed_seconds:.4f}\n")
        file.write(f"Seconds/image    : {seconds_per_image:.8f}\n")
        file.write(f"FPS              : {fps:.2f}\n")
        file.write("=" * 72 + "\n")
        file.write(
            f"{'Dataset':<20} {'Images':>9} {'Accuracy':>10} "
            f"{'Correct':>9} {'LenErr':>9} {'CharErr':>9}\n"
        )
        file.write("-" * 72 + "\n")

        for dataset_name, values in statistics.items():
            if values["total"] == 0:
                continue
            accuracy = values["correct"] / values["total"]
            file.write(
                f"{dataset_name:<20} {values['total']:>9d} "
                f"{accuracy:>10.6f} {values['correct']:>9d} "
                f"{values['length_error']:>9d} "
                f"{values['character_error']:>9d}\n"
            )

    print(f"Results saved to: {result_path}")

def show(img, label, target):
    img = np.transpose(img, (1, 2, 0))
    img *= 128.
    img += 127.5
    img = img.astype(np.uint8)

    lb = ""
    for i in label:
        lb += CHARS[i]
    tg = ""
    for j in target.tolist():
        tg += CHARS[int(j)]

    flag = "F"
    if lb == tg:
        flag = "T"
    # img = cv2.putText(img, lb, (0,16), cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, (0, 0, 255), 1)
    img = cv2ImgAddText(img, lb, (0, 0))
    cv2.imshow("test", img)
    print("target: ", tg, " ### {} ### ".format(flag), "predict: ", lb)
    cv2.waitKey()
    cv2.destroyAllWindows()

def cv2ImgAddText(img, text, pos, textColor=(255, 0, 0), textSize=12):
    if (isinstance(img, np.ndarray)):  # detect opencv format or not
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    fontText = ImageFont.truetype("data/NotoSansCJK-Regular.ttc", textSize, encoding="utf-8")
    draw.text(pos, text, textColor, font=fontText)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    test()
