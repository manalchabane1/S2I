import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB
from imageProcessing import buildSampleFromPath 
from imageProcessing import getXY
from imageProcessing import preprocessData
import os
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier



def fitFromHisto(S, algo, feature_key):
    X, y = getXY(S, feature_key)
    model=algo['name'](**algo['hyper_param'])
    model.fit(X,y)
    
    # print(f"Fit avec algo {algo['name']} terminé")
    return model

  
    
def fitFromHistoDefault (S):
    X = np.array([img['X_histo'] for img in S])
    Y = np.array([img['y_true_class'] for img in S])

    model = GaussianNB()
    model.fit(X, Y)
    return model


def predictSingle(img_dict, model, feature_key):
    histo = img_dict[feature_key].reshape(1, -1)
    return model.predict(histo)[0]

def predictFromHisto(S, model, feature_key):
    y_pred = []
    for img in S:
        pred = predictSingle(img, model, feature_key)
        img["y_predicted_class"] = pred
        y_pred.append(pred)
    return np.array(y_pred)


def empiricalError(S, model, feature_key):
    X, y = getXY(S, feature_key)
    y_pred = model.predict(X)
    error = np.mean(y_pred != y)
    return error


def CV(S,algo, feature_key):
    X, y = getXY(S, feature_key)
    cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
    model = algo["name"](**algo["hyper_param"])
    scores=cross_val_score(model,X,y, cv=cv ,scoring="accuracy")
    return scores.mean()
    
def is_preprocessed(data_root):
    check_paths = [
        os.path.join(data_root, "train", "Mer", "1.jpeg"),
        os.path.join(data_root, "train", "Ailleurs", "1.jpeg"),
        os.path.join(data_root, "test", "Mer", "1.jpeg"),
        os.path.join(data_root, "test", "Ailleurs", "1.jpeg"),
    ]
    return all(os.path.exists(p) for p in check_paths)

def main():
    root = os.path.join(os.path.dirname(__file__), "data")

    if not is_preprocessed(root):
        print("Preprocessing not found -> running preprocessData once...")
        preprocessData(root, h=256, l=512)
        print("Preprocessing done.")
    else:
        print("Preprocessing already done. Skipping.")

    S_train = buildSampleFromPath(root, "train")
    S_test = buildSampleFromPath(root, "test")

    algolist = [
        {"name": sklearn.naive_bayes.GaussianNB, "hyper_param": {}},
        {"name": tree.DecisionTreeClassifier, "hyper_param": {"random_state": 42}},
        {"name": RandomForestClassifier, "hyper_param": {"n_estimators": 200, "random_state": 42}},
    ]

    features = ["X_histo", "X_Spatial_histo"]
    
    for feature_key in features:
        print("\n====================================")
        print(f"Representation: {feature_key}")
        print("====================================")

        for algo in algolist:
            model = fitFromHisto(S_train, algo, feature_key)

            EE = empiricalError(S_train, model, feature_key)
            cv = 1 - CV(S_train, algo, feature_key)
            EE_TEST = empiricalError(S_test, model, feature_key)

            name = algo["name"].__name__
            print(f"{name:<25} EE={EE:.3f}  CV={cv:.3f}  EE_TEST={EE_TEST:.3f}")

if __name__ == "__main__":
    main()

# S=buildSampleFromPath(os.getcwd(), "data")
# print(S)
# #algo= {"name":sklearn.naive_bayes.GaussianNB,"hyper_param":{}}
# print("Debutfit")
# algolist=[
#     {"name":sklearn.naive_bayes.GaussianNB,"hyper_param":{}},
#     {"name":tree.DecisionTreeClassifier,"hyper_param":{}},
#     {"name":RandomForestClassifier,"hyper_param":{"max_depth":2, "random_state":0}},
#     #{"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":2, "algorithm":'ball_tree',"metric":'manhattan'}},
#     #{"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":4, "algorithm":'kd_tree',"metric":'euclidean'}},
#     #{"name":sklearn.svm.SVC,"hyper_param":{"C": 10, "kernel": "rbf","gamma": "scale","class_weight": "balanced","random_state": 42}}
#     ]
# for algo in algolist :
#     model=fitFromHisto(S, algo)
#     print("Debutpredict")
#     predictFromHisto(S, model)
#     CV_value=CV(S,algo)
#     print(CV_value)

#on peut jouer sur taille de conversion des images pour ameliorer prediction ou modifier la conversin en historique des couleurs
