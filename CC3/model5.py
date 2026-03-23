import os
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib
from imageprocessing5 import buildSampleFromPath, getXY


def fitFromHisto(S, algo, feature_key):
    X, y = getXY(S, feature_key)
    model = algo['name'](**algo['hyper_param'])
    model.fit(X, y)
    return model


def predictFromHisto(S, model, feature_key):
    y_pred = []
    for img in S:
        histo = img[feature_key].reshape(1, -1)
        pred = model.predict(histo)[0]
        img["y_predicted_class"] = pred
        y_pred.append(pred)
    return np.array(y_pred)


def empiricalError(S, model, feature_key):
    X, y = getXY(S, feature_key)
    y_pred = model.predict(X)
    return np.mean(y_pred != y)


def CV(S, algo, feature_key):
    X, y = getXY(S, feature_key)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = algo["name"](**algo["hyper_param"])
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return scores.mean()


def main():
    root = os.path.join(os.path.dirname(__file__), "data")
    path_mer = os.path.join(root, "Mer")
    path_ailleurs = os.path.join(root, "Ailleurs")

    print("Chargement des donnees...")
    S = buildSampleFromPath(path_mer, path_ailleurs)
    X, y = getXY(S, "X_grid3x3_rgb_hsv_hog")
    print(f"Donnees chargees: {X.shape[0]} images, {X.shape[1]} features")

    feature_key = "X_grid3x3_rgb_hsv_hog"

    estimators = [
        ('svc', SVC(C=0.001, kernel='linear', random_state=0)),
        ('rf', RandomForestClassifier(n_estimators=2000, max_depth=20, min_samples_leaf=1, random_state=0, n_jobs=-1)),
        ('lr', LogisticRegression(C=10, max_iter=1000, random_state=0)),
        ('et', ExtraTreesClassifier(n_estimators=1000, max_depth=20, min_samples_leaf=1, random_state=0, n_jobs=-1)),
        ('mlp', MLPClassifier(hidden_layer_sizes=(200, 100), alpha=0.001, max_iter=500, random_state=0)),
        ('knn', KNeighborsClassifier(n_neighbors=9, weights='distance', metric='manhattan')),
        ('gnb', GaussianNB(var_smoothing=1e-6)),
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    voting = VotingClassifier(estimators=estimators, voting='hard', n_jobs=-1)
    print("Entrainement du modele Voting_ALL_7 (hard)...")
    voting.fit(X_scaled, y)

    y_pred = voting.predict(X_scaled)
    ee = np.mean(y_pred != y)
    print(f"Erreur empirique (EE): {ee:.4f}")

    algo_gnb = {"name": GaussianNB, "hyper_param": {"var_smoothing": 1e-6}}
    cv_score = CV(S, algo_gnb, feature_key)
    print(f"Cross-validation accuracy (GNB sur {feature_key}): {cv_score:.4f}")
    print(f"Estimation erreur reelle (1 - CV): {1 - cv_score:.4f}")

    model_path = os.path.join(os.path.dirname(__file__), "model_voting5.joblib")
    scaler_path = os.path.join(os.path.dirname(__file__), "scaler_voting5.joblib")
    joblib.dump(voting, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Modele sauvegarde: {model_path}")
    print(f"Scaler sauvegarde: {scaler_path}")


if __name__ == "__main__":
    main()
