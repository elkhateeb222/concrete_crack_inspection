"""
Download and prepare the CrackForest Dataset (118 road/concrete images, 480 x 320, with
pixel-level ground truth) and convert the ground-truth .mat files to binary PNG masks
(0 = background, 255 = crack).

Source: https://github.com/cuilimeng/CrackForest-dataset (research use).
If the download is incomplete the script stops with an error: it never creates or
substitutes synthetic images, so every reported number comes from the real dataset.
"""

import concurrent.futures
import glob
import os
import sys
import urllib.request

import cv2
import numpy as np
import scipy.io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw")
IMAGES_DIR = os.path.join(RAW_DIR, "images")
MASKS_DIR = os.path.join(RAW_DIR, "masks")
NUM_IMAGES = 118
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/cuilimeng/CrackForest-dataset/master"


def ensure_dirs():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(MASKS_DIR, exist_ok=True)


def download_file(url: str, dest_path: str, timeout: int = 15) -> bool:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dip-course-project"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
        with open(dest_path, "wb") as out_file:
            out_file.write(data)
        return True
    except OSError as exc:
        print(f"  could not download {url}: {exc}")
        return False


def convert_mat_to_png(mat_path: str, png_path: str) -> bool:
    """CrackForest groundTruth .mat -> uint8 PNG mask (class 2 = crack -> 255)."""
    try:
        gt = scipy.io.loadmat(mat_path)["groundTruth"][0, 0]
        binary_mask = (gt["Segmentation"] == 2).astype(np.uint8) * 255
        return bool(cv2.imwrite(png_path, binary_mask))
    except (OSError, KeyError, ValueError) as exc:
        print(f"  error converting {mat_path}: {exc}")
        return False


def fetch_one(idx: int) -> bool:
    name = f"{idx:03d}"
    img_path = os.path.join(IMAGES_DIR, f"{name}.jpg")
    png_path = os.path.join(MASKS_DIR, f"{name}.png")
    if os.path.exists(img_path) and os.path.exists(png_path):
        return True
    mat_path = os.path.join(RAW_DIR, f"{name}.mat")
    ok = (download_file(f"{GITHUB_RAW_BASE}/image/{name}.jpg", img_path)
          and download_file(f"{GITHUB_RAW_BASE}/groundTruth/{name}.mat", mat_path)
          and convert_mat_to_png(mat_path, png_path))
    if os.path.exists(mat_path):
        os.remove(mat_path)
    return ok


def download_dataset():
    ensure_dirs()
    n_img = len(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
    n_mask = len(glob.glob(os.path.join(MASKS_DIR, "*.png")))
    if n_img >= NUM_IMAGES and n_mask >= NUM_IMAGES:
        print(f"Dataset already prepared: {n_img} images, {n_mask} masks.")
        return
    print("Downloading the CrackForest Dataset ...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fetch_one, range(1, NUM_IMAGES + 1)))
    done = sum(results)
    print(f"Prepared {done}/{NUM_IMAGES} image/mask pairs in {RAW_DIR}")
    if done < NUM_IMAGES:
        sys.exit("Download incomplete. Check the network connection and run the script "
                 "again (already downloaded files are kept).")


if __name__ == "__main__":
    download_dataset()
