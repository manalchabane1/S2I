import os
import joblib
from imageprocessing7 import processTestImages, getXY

def main():
    base = os.path.dirname(__file__)
    test_folder = os.path.join(base, "TestCC2")

    model = joblib.load(os.path.join(base, "model_voting7.joblib"))
    scaler = joblib.load(os.path.join(base, "scaler_voting7.joblib"))

    print("Traitement des images de test...")
    S_test = processTestImages(test_folder)
    X_test, _ = getXY(S_test, "X_grid3x3_rgb_hsv_hog")
    X_test_scaled = scaler.transform(X_test)

    predictions = model.predict(X_test_scaled)

    for img_dict, pred in zip(S_test, predictions):
        img_dict["y_predicted_class"] = pred

    output_path = os.path.join(base, "equipev7.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# BALDE Salimatou CHABANE Manal LEROY Arnaud \n")
        f.write("# Voting ALL 7 (hard) - SVC RF LR ET MLP KNN GNB (V7 hyper-parametree)\n")
        f.write("# Grid 3x3 RGB+HSV histogrammes (128 bins) + HOG (128x256, ppc=4x4)\n")
        for img_dict, pred in zip(S_test, predictions):
            fname = os.path.basename(img_dict["name_path"])
            f.write(f"{fname} {'+1' if pred == 1 else '-1'}\n")
        f.write("$EE=0.00$\n")
        f.write("$ER=0.00$\n")

    print(f"Fichier genere: {output_path}")
    print(f"Nombre d'images predites: {len(S_test)}")

if __name__ == "__main__":
    main()
