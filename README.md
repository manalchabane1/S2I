# 🌊 SEA Image Identification (S2I)

Projet d’apprentissage automatique dédié à la classification binaire d’images : déterminer si une image représente la **mer** (`+1`) ou **ailleurs** (`-1`).

Réalisé dans le cadre de l’UE *Introduction à l’Apprentissage Automatique* à Aix-Marseille Université.

---

# 📌 Présentation du projet

L’objectif du projet est de classifier automatiquement des images de drone en deux catégories :

- **Mer** (`+1`)
- **Ailleurs** (`-1`)

Le projet couvre l’ensemble d’un pipeline de machine learning :

- Prétraitement des images
- Extraction de descripteurs
- Augmentation des données
- Entraînement des modèles
- Recherche d’hyperparamètres
- Évaluation des performances

---

# 🛠️ Technologies utilisées

- Python
- NumPy
- PIL (Pillow)
- scikit-learn
- scikit-image
- joblib

---

# 🧠 Représentation des données

Toutes les images sont redimensionnées en **128×256** avant extraction des features.

## Features utilisées

### 🎨 Histogrammes RGB sur grille 3×3
- Découpage spatial de l’image
- 128 bins par canal RGB
- Capture la distribution spatiale des couleurs

### 🌈 Histogrammes HSV sur grille 3×3
- Même principe en espace HSV
- Plus robuste aux variations de luminosité

### 📐 HOG (Histogram of Oriented Gradients)
- Extraction des textures et contours
- 9 orientations
- Cellules 4×4
- Plus de 34 000 valeurs extraites

Le vecteur final utilisé est :

```python
X_grid3x3_rgb_hsv_hog
```

Les données sont ensuite normalisées avec un `StandardScaler`.

---

# 🔄 Augmentation des données

Afin d’améliorer la robustesse du modèle sans utiliser d’images externes, plusieurs transformations sont appliquées :

- Symétrie horizontale
- Variation aléatoire de luminosité
- Rotation légère
- Recadrage aléatoire

Cette étape permet de doubler la taille du dataset d’entraînement.

---

# 🤖 Modèles testés

Plusieurs algorithmes ont été évalués :

- SVC (Support Vector Machine)
- Random Forest
- Extra Trees
- Régression Logistique
- MLP Classifier
- KNN
- Gaussian Naive Bayes
- Voting Classifier

Au total, **168 combinaisons** de modèles et représentations ont été testées.

---

# 🏆 Modèle retenu

Le meilleur modèle obtenu est :

## `Voting_ALL_7`

Un ensemble en *hard voting* combinant :

- SVC linéaire
- Random Forest
- Régression Logistique
- Extra Trees
- MLP Classifier
- KNN
- GaussianNB

Entraîné sur :

```python
X_grid3x3_rgb_hsv_hog
```

---

# 📊 Résultats

## Meilleure performance obtenue

```python
EE_test = 0.161 ± 0.021
```

Les résultats restent stables sur plusieurs splits de test.

---

# 📂 Structure du projet

```bash
.
├── imageprocessing5.py   # Extraction des features et augmentation
├── model5.py             # Entraînement et évaluation
├── predictImages5.py     # Prédiction sur images de test
├── model_voting.joblib   # Modèle sauvegardé
├── scaler.joblib         # Scaler sauvegardé
└── equipe.txt            # Résultats des prédictions
```

---

# ⚙️ Pipeline

## Phase 1 — Prétraitement & Extraction
- Redimensionnement
- Augmentation des données
- Extraction RGB + HSV + HOG

## Phase 2 — Apprentissage & Évaluation
- Normalisation
- Entraînement des modèles
- Validation croisée
- Sauvegarde du modèle

## Phase 3 — Inférence
- Chargement du modèle
- Prétraitement des nouvelles images
- Prédiction des labels

---

# 🚀 Améliorations possibles

Plusieurs pistes d’amélioration ont été identifiées :

- Transfer learning avec CNN pré-entraînés
- Validation croisée plus complète
- Analyse des erreurs de classification
- Réduction du sur-apprentissage
- Features issues du deep learning

---

# 👥 Auteurs

- Manal CHABANE
- Salimatou BALDE
- Arnaud LEROY

L3 Informatique — Aix-Marseille Université