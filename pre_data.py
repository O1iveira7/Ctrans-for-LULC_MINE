import os
import shutil
import numpy as np
import cv2
from tqdm import tqdm
from glob import glob

# 原始数据路径
SRC_IMG_DIR = 'AerialImageDataset/train/images'
SRC_GT_DIR = 'AerialImageDataset/train/gt'

# 目标结构路径
DEST_DIR = 'data_1'
SAT_DIR = os.path.join(DEST_DIR, 'train/Sat')
LABEL_DIR = os.path.join(DEST_DIR, 'train/Label')
CROSSVALI_DIR = os.path.join(DEST_DIR, 'crossvali')
OFFICIAL_CROSSVALI_DIR = os.path.join(DEST_DIR, 'offical_crossvali')

# 创建目录
os.makedirs(SAT_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(CROSSVALI_DIR, exist_ok=True)
os.makedirs(OFFICIAL_CROSSVALI_DIR, exist_ok=True)

# 遍历所有训练图像
img_paths = sorted(glob(os.path.join(SRC_IMG_DIR, '*.tif')))

print(f"Found {len(img_paths)} image files. Converting...")

for img_path in tqdm(img_paths):
    name = os.path.basename(img_path).replace('.tif', '')

    # 1. 拷贝影像
    dest_img_path = os.path.join(SAT_DIR, f'{name}_sat.tif')
    shutil.copyfile(img_path, dest_img_path)

    # 2. 处理label
    gt_path = os.path.join(SRC_GT_DIR, f'{name}.tif')
    if not os.path.exists(gt_path):
        print(f"[Warning] Ground truth not found: {gt_path}")
        continue

    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    # 将非0值都转为1（二值化）
    _, mask = cv2.threshold(gt, 127, 1, cv2.THRESH_BINARY)

    # 保存为 PNG，像素值为0或1
    mask_path = os.path.join(LABEL_DIR, f'{name}_mask.png')
    cv2.imwrite(mask_path, mask * 255)  # PNG保存值为0/255

print("✅ Done. Dataset successfully converted to `data_1/` structure.")
