import os
import joblib
from imageprocessing2 import processTestImages

def main():
    base = os.path.dirname(__file__)
    test_folder = os.path.join(base, "TestCC2")

    model = joblib.load(os.path.join(base, "model_voting.joblib"))
    scaler = joblib.load(os.path.join(base, "scaler_voting.joblib"))

    filenames, X_test = processTestImages(test_folder)
    X_test_scaled = scaler.transform(X_test)

    predictions = model.predict(X_test_scaled)

    output_path = os.path.join(base, "equipe.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# BALDE Salimatou CHABANE Manal LEROY Arnaud\n")
        f.write("# Voting SVC RF ET GNB\n")
        f.write("# SVC(C=1,rbf), RF(2000,d20), ET(1000,d20), GNB(1e-6)\n")
        f.write("# Grid 3x3 RGB histogrammes (64 bins) + HOG\n")
        for fname, pred in zip(filenames, predictions):
            f.write(f"{fname} {'+1' if pred == 1 else '-1'}\n")
        f.write("# EE=0.00 \n")
        f.write("# ER=0.00 \n")

    print(f"Fichier genere: {output_path}")
    print(f"Nombre d'images predites: {len(filenames)}")

if __name__ == "__main__":
    main()
