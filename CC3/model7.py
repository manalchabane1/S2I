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
from imageprocessing7 import buildSampleFromPath, getXY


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
    root = os.path.join(os.path.dirname(__file__), "datav2")
    path_mer = os.path.join(root, "Mer")
    path_ailleurs = os.path.join(root, "Ailleurs")

    print("Chargement des donnees...")
    S = buildSampleFromPath(path_mer, path_ailleurs)
    X, y = getXY(S, "X_grid3x3_rgb_hsv_hog")
    print(f"Donnees chargees: {X.shape[0]} images, {X.shape[1]} features")

    feature_key = "X_grid3x3_rgb_hsv_hog"

    estimators = [
        ('svc', SVC(C=0.001, kernel='linear', random_state=0, probability=True)),
        ('rf', RandomForestClassifier(max_depth=None, min_samples_leaf=1, n_estimators=2000, random_state=0, n_jobs=-1)),
        ('lr', LogisticRegression(C=1, max_iter=1000, random_state=0)),
        ('et', ExtraTreesClassifier(max_depth=None, min_samples_leaf=1, n_estimators=500, random_state=0, n_jobs=-1)),
        ('mlp', MLPClassifier(alpha=0.0001, hidden_layer_sizes=(128, 64), max_iter=500, random_state=0)),
        ('knn', KNeighborsClassifier(metric='euclidean', n_neighbors=5, weights='distance')),
        ('gnb', GaussianNB(var_smoothing=1e-09)),
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)


    voting = VotingClassifier(estimators=estimators, voting='hard', n_jobs=-1)
    print("Entrainement du modele Voting_ALL_7 (hard) - V7...")
    voting.fit(X_scaled, y)

    y_pred = voting.predict(X_scaled)
    ee = np.mean(y_pred != y)
    print(f"Erreur empirique (EE): {ee:.4f}")

    algo_rf = {"name": RandomForestClassifier, "hyper_param": {"max_depth": None, "min_samples_leaf": 1, "n_estimators": 2000, "random_state": 0}}
    cv_score = CV(S, algo_rf, feature_key)
    print(f"Cross-validation accuracy (RF sur {feature_key}): {cv_score:.4f}")
    print(f"Estimation erreur reelle RF (1 - CV): {1 - cv_score:.4f}")

    model_path = os.path.join(os.path.dirname(__file__), "model_voting7.joblib")
    scaler_path = os.path.join(os.path.dirname(__file__), "scaler_voting7.joblib")
    joblib.dump(voting, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Modele sauvegarde: {model_path}")
    print(f"Scaler sauvegarde: {scaler_path}")


if __name__ == "__main__":
    main()
