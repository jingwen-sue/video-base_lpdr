import os
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path

ROOT=Path("/home/lxq/space_wt/jingwensu/video-base_lpdr")
CCPD_DIR=os.path.abspath(os.path.join(ROOT,"CCPD2019"))
SPLIT_DIR=os.path.join(CCPD_DIR,"splits")
SAVE_DIR=os.path.join(ROOT,"Corner_dataset")
SPLITS=("train","val","test")

def parse_points(name):
    raw=[list(map(int,p.split("&"))) for p in os.path.splitext(name)[0].split("-")[3].split("_")]
    if len(raw)!=4: raise ValueError("角点数量不是4")
    # CCPD原始顺序：右下、左下、左上、右上；输出：左上、右上、右下、左下
    return np.asarray([raw[2],raw[3],raw[0],raw[1]],dtype=np.float32)

def generate_split(split):
    with open(os.path.join(SPLIT_DIR,f"{split}.txt"),encoding="utf-8-sig") as f:
        files=[line.strip().replace("\\","/") for line in f if line.strip()]

    os.makedirs(SAVE_DIR,exist_ok=True)
    valid=skipped=0

    with open(os.path.join(SAVE_DIR,f"{split}.txt"),"w",encoding="utf-8") as label_file:
        for relative_path in tqdm(files,desc=f"Generating {split}"):
            image_path=os.path.join(CCPD_DIR,relative_path)
            try:
                img=cv2.imread(image_path)
                if img is None: raise ValueError("图片读取失败")
                h,w=img.shape[:2]
                pts=parse_points(os.path.basename(image_path))
                # 与训练/测试统一：归一化像素坐标0对应首像素，1对应末像素。
                pts[:,0]/=max(w-1,1)
                pts[:,1]/=max(h-1,1)
                if np.any((pts<0)|(pts>1)): raise ValueError("归一化角点超出[0,1]")

                label=" ".join(f"{value:.6f}" for value in pts.flatten())
                label_file.write(f"{relative_path}\t{label}\n")
                valid+=1
            except (OSError,ValueError,IndexError,cv2.error) as error:
                skipped+=1
                print(f"\n[跳过] {relative_path}: {error}")

    print(f"[{split}] 有效样本: {valid}, 跳过样本: {skipped}")

def main():
    for split in SPLITS: generate_split(split)
    print(f"corner dataset finished: {SAVE_DIR}")

if __name__=="__main__":
    main()
