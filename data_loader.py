# data_loader.py

import os
import cv2
import numpy as np
from glob import glob

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image not found or unable to read: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def resize_to_divisible(img, scale):
    h, w = img.shape[:2]
    h = (h // scale) * scale
    w = (w // scale) * scale
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)

def downscale_image(img, scale, use_filter=True):
    if use_filter:
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=1.0)
    h, w = img.shape[:2]
    return cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)

def load_hr_lr_pairs(hr_folder, scale=3, use_filter=True):
    hr_images = []
    lr_images = []
    hr_paths = sorted(glob(os.path.join(hr_folder, "*.png")) + glob(os.path.join(hr_folder, "*.jpg")))

    for hr_path in hr_paths:
        try:
            hr = load_image(hr_path)
            hr = resize_to_divisible(hr, scale)
            lr = downscale_image(hr, scale, use_filter=use_filter)

            hr = hr.astype(np.float32) / 255.0
            lr = lr.astype(np.float32) / 255.0

            hr_images.append(hr)
            lr_images.append(lr)
        except Exception as e:
            print(f"Error processing {hr_path}: {e}")

    return lr_images, hr_images
