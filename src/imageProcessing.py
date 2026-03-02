from PIL import Image
import os
import numpy as np

#---Path Helper ----

def data_root ():
    return os.path.join(os.path.dirname(__file__), "data")


#---Image Processing ----

def resizeImage(img, h, l):
    return img.resize((l,h), Image.Resampling.LANCZOS)

def preprocessData(root_path, h=256, l=512):
    splits = ["train", "test"]
    classes = ["Mer", "Ailleurs"]

    for split in splits:
        for c in classes:
            folder = os.path.join(root_path, split, c)
            files = sorted([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))])

            tmp_names = []
            for i, file in enumerate(files, start=1):
                old_path = os.path.join(folder, file)
                tmp_name = f"tmp_{i}.jpeg"
                tmp_path = os.path.join(folder, tmp_name)

                try:
                    with Image.open(old_path) as img:
                        img = img.convert("RGB")
                        img = resizeImage(img, h, l)
                        img.save(tmp_path, format="JPEG")
                    tmp_names.append((old_path, tmp_path))
                except Exception as e:
                    print(f"Error processing {old_path}: {e}")

            for old_path, _ in tmp_names:
                try:
                    os.remove(old_path)
                except Exception as e:
                    print(f"Error deleting {old_path}: {e}")

            for i, (_old_path, tmp_path) in enumerate(tmp_names, start=1):
                final_path = os.path.join(folder, f"{i}.jpeg")
                try:
                    os.rename(tmp_path, final_path)
                except Exception as e:
                    print(f"Error renaming {tmp_path}: {e}")

    
def computeHisto(img):
    img = img.convert("RGB")
    histogram = np.array(img.histogram(), dtype=np.float64)
    histogram /= (histogram.sum() + 1e-12)
    return histogram

def computeSpatialHisto(img):
    img = img.convert("RGB")
    width, height = img.size
    
    h1 = height // 3
    h2 = 2 * (height // 3)
    
    top = img.crop((0, 0, width, h1))
    middle = img.crop((0, h1, width, h2))
    bottom = img.crop((0, h2, width, height))
    
    h_top = computeHisto(top)
    h_middle = computeHisto(middle)
    h_bottom = computeHisto(bottom)
    
    return np.concatenate([h_top, h_middle, h_bottom])
    

def buildSampleFromPath(root_path, split):
    S = []
    classes = [("Mer", +1), ("Ailleurs", -1)]

    for folder_name, label in classes:
        folder_path = os.path.join(root_path, split, folder_name)
        
        for file in sorted(os.listdir(folder_path)):
            full_path = os.path.join(folder_path, file)
            if not os.path.isfile(full_path):
                continue
            
            try:
                with Image.open(full_path) as img:
                    hist = computeHisto(img)
                    spatialHist = computeSpatialHisto(img)
                    
                image_dict = {
                    "name_path": full_path,
                    "X_histo": hist,
                    "X_Spatial_histo": spatialHist,
                    "y_true_class": label,
                    "y_predicted_class": None
                }

                S.append(image_dict)
            except Exception as e:
                print(f"Erreur lors du chargement du fichier {full_path}: {e}")

    return S

def getXY (S, feature_key="X_histo"):
    x = np.array ([img[feature_key] for img in S])
    y = np.array([img["y_true_class"] for img in S])
    return x, y






















