from PIL import Image, ImageOps, ImageEnhance
import os
import numpy as np
import random
from skimage.feature import hog
from skimage.transform import resize

BINS = 64

def resizeImage(img, h, l):
    return img.resize((l, h), Image.Resampling.LANCZOS)

def computeHisto(img, mode="RGB", bins=BINS):
    img = img.convert(mode)
    img_arr = np.array(img)
    histograms = []
    num_channels = img_arr.shape[2] if img_arr.ndim == 3 else 1
    for ch in range(num_channels):
        if num_channels == 1:
            channel_data = img_arr
        else:
            channel_data = img_arr[:, :, ch]
        h, _ = np.histogram(channel_data, bins=bins, range=(0, 256))
        histograms.append(h.astype(np.float64))
    histogram = np.concatenate(histograms)
    histogram /= (histogram.sum() + 1e-12)
    return histogram

def computeGridHisto(img, rows=3, cols=3, mode="RGB", bins=BINS):
    img = img.convert(mode)
    width, height = img.size
    cell_w = width // cols
    cell_h = height // rows
    histograms = []
    for r in range(rows):
        for c in range(cols):
            left = c * cell_w
            upper = r * cell_h
            right = left + cell_w if c < cols - 1 else width
            lower = upper + cell_h if r < rows - 1 else height
            cell = img.crop((left, upper, right, lower))
            h_cell = computeHisto(cell, mode=mode, bins=bins)
            histograms.append(h_cell)
    return np.concatenate(histograms)

def computeHOG(img, hog_height=64, hog_width=128):
    img_gray = np.array(img.convert("L"), dtype=np.float64)
    img_resized = resize(img_gray, (hog_height, hog_width), anti_aliasing=True)
    features = hog(
        img_resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )
    return features

def augment_image(img):
    w, h = img.size
    augmented = ImageOps.mirror(img)
    brightness_factor = random.uniform(0.8, 1.2)
    enhancer = ImageEnhance.Brightness(augmented)
    augmented = enhancer.enhance(brightness_factor)
    augmented = augmented.rotate(5, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0))
    crop_w = int(w * 0.8)
    crop_h = int(h * 0.8)
    max_x = w - crop_w
    max_y = h - crop_h
    x = random.randint(0, max_x) if max_x > 0 else 0
    y = random.randint(0, max_y) if max_y > 0 else 0
    augmented = augmented.crop((x, y, x + crop_w, y + crop_h))
    augmented = augmented.resize((w, h), Image.Resampling.LANCZOS)
    return augmented

def extract_features(img):
    gridHist = computeGridHisto(img, rows=3, cols=3, mode="RGB")
    hogFeatures = computeHOG(img, 64, 128)
    return np.concatenate([gridHist, hogFeatures])

def buildTrainData(root_path):
    X_list = []
    y_list = []
    random.seed(42)
    for folder_name, label in [("Mer", +1), ("Ailleurs", -1)]:
        folder = os.path.join(root_path, folder_name)
        for f in sorted(os.listdir(folder)):
            fpath = os.path.join(folder, f)
            if not os.path.isfile(fpath):
                continue
            try:
                with Image.open(fpath) as img:
                    img = img.convert("RGB")
                    img = resizeImage(img, h=128, l=256)
                    feat = extract_features(img)
                    X_list.append(feat)
                    y_list.append(label)
                    aug = augment_image(img)
                    feat_aug = extract_features(aug)
                    X_list.append(feat_aug)
                    y_list.append(label)
            except Exception as e:
                print(f"Erreur {fpath}: {e}")
    return np.array(X_list), np.array(y_list)

def processTestImages(test_folder):
    filenames = []
    X_list = []
    for f in sorted(os.listdir(test_folder)):
        fpath = os.path.join(test_folder, f)
        if not os.path.isfile(fpath):
            continue
        try:
            with Image.open(fpath) as img:
                img = img.convert("RGB")
                img = resizeImage(img, h=128, l=256)
                feat = extract_features(img)
                X_list.append(feat)
                filenames.append(f)
        except Exception as e:
            print(f"Erreur {fpath}: {e}")
    return filenames, np.array(X_list)
