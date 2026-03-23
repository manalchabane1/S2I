from PIL import Image, ImageOps, ImageEnhance
import os
import numpy as np
import random
from skimage.feature import hog
from skimage.transform import resize

BINS = 128


def resizeImage(img, h, l):
    return img.resize((l, h), Image.Resampling.LANCZOS)


def computeHisto(img):
    img = img.convert("RGB")
    histogram = np.array(img.histogram(), dtype=np.float64)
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
            cell_arr = np.array(cell)
            num_channels = cell_arr.shape[2] if cell_arr.ndim == 3 else 1
            for ch in range(num_channels):
                if num_channels == 1:
                    channel_data = cell_arr
                else:
                    channel_data = cell_arr[:, :, ch]
                h_vals, _ = np.histogram(channel_data, bins=bins, range=(0, 256))
                histograms.append(h_vals.astype(np.float64))
    histogram = np.concatenate(histograms)
    histogram /= (histogram.sum() + 1e-12)
    return histogram


def computeHOG(img, hog_height=64, hog_width=128):
    img_gray = np.array(img.convert("L"), dtype=np.float64)
    img_resized = resize(img_gray, (hog_height, hog_width), anti_aliasing=True)
    features = hog(
        img_resized,
        orientations=9,
        pixels_per_cell=(4, 4),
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
    hsvGridHist = computeGridHisto(img, rows=3, cols=3, mode="HSV")
    hogFeatures = computeHOG(img, 128, 256)
    return np.concatenate([gridHist, hsvGridHist, hogFeatures])


def buildSampleFromPath(path1, path2):
    S = []
    random.seed(42)
    for folder_path, label in [(path1, +1), (path2, -1)]:
        for f in sorted(os.listdir(folder_path)):
            fpath = os.path.join(folder_path, f)
            if not os.path.isfile(fpath):
                continue
            try:
                with Image.open(fpath) as img:
                    img = img.convert("RGB")
                    img = resizeImage(img, h=128, l=256)
                    histo = computeHisto(img)
                    advanced = extract_features(img)
                    S.append({
                        "name_path": fpath,
                        "resized_image": img.copy(),
                        "X_histo": histo,
                        "X_grid3x3_rgb_hsv_hog": advanced,
                        "y_true_class": label,
                        "y_predicted_class": None
                    })
                    aug = augment_image(img)
                    histo_aug = computeHisto(aug)
                    advanced_aug = extract_features(aug)
                    S.append({
                        "name_path": fpath + "_aug",
                        "resized_image": aug.copy(),
                        "X_histo": histo_aug,
                        "X_grid3x3_rgb_hsv_hog": advanced_aug,
                        "y_true_class": label,
                        "y_predicted_class": None
                    })
            except Exception as e:
                print(f"Erreur {fpath}: {e}")
    return S


def getXY(S, feature_key="X_histo"):
    X = np.array([img[feature_key] for img in S])
    y = np.array([img["y_true_class"] for img in S])
    return X, y


def processTestImages(test_folder):
    S = []
    for f in sorted(os.listdir(test_folder)):
        fpath = os.path.join(test_folder, f)
        if not os.path.isfile(fpath):
            continue
        try:
            with Image.open(fpath) as img:
                img = img.convert("RGB")
                img = resizeImage(img, h=128, l=256)
                histo = computeHisto(img)
                advanced = extract_features(img)
                S.append({
                    "name_path": fpath,
                    "resized_image": img.copy(),
                    "X_histo": histo,
                    "X_grid3x3_rgb_hsv_hog": advanced,
                    "y_true_class": None,
                    "y_predicted_class": None
                })
        except Exception as e:
            print(f"Erreur {fpath}: {e}")
    return S
