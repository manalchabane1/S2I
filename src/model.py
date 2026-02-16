import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB
from imageProcessing import buildSampleFromPath 
import os
from sklearn.model_selection import cross_val_score
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier



def fitFromHisto(S, algo):
    X= np.array([img['X_histo'] for img in S])
    y= np.array([img['y_true_class'] for img in S])
    model=algo['name'](**algo['hyper_param'])
    model.fit(X,y)
    
    print(f"Fit avec algo {algo['name']} terminé")
    return model


  
    
def fitFromHistoDefault (S):
    X = np.array([img['X_histo'] for img in S])
    Y = np.array([img['y_true_class'] for img in S])

    model = GaussianNB()
    model.fit(X, Y)
    return model


def predictSingle(img_dict, model):
    histo = img_dict["X_histo"].reshape(1, -1)
    return model.predict(histo)[0]

def predictFromHisto(S, model):
    y_pred = []
    for img in S:
        pred = predictSingle(img, model)
        img["y_predicted_class"] = pred
        y_pred.append(pred)
    return np.array(y_pred)


def empiricalError(S, model):
    y_pred = predictFromHisto(S, model)
    y_true = np.array([img["y_true_class"] for img in S])
    error = np.mean(y_pred != y_true)
    return error

def getXY (S):
    x = np.array ([img["X_histo"] for img in S])
    y = np.array([img["y_true_class"] for img in S])
    return x, y

def CV(S,algo):
    X,y=getXY(S)
    scores=cross_val_score(algo["name"](**algo['hyper_param']),X,y,scoring="accuracy")
    return scores.mean()
    
S=buildSampleFromPath(os.getcwd(), "data")
#algo= {"name":sklearn.naive_bayes.GaussianNB,"hyper_param":{}}
algolist=[
    {"name":sklearn.naive_bayes.GaussianNB,"hyper_param":{}},
    {"name":tree.DecisionTreeClassifier,"hyper_param":{"max_depth":5}},
    {"name":RandomForestClassifier,"hyper_param":{"max_depth":2, "random_state":0}},
    #{"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":2, "algorithm":'ball_tree',"metric":'manhattan'}},
    #{"name":sklearn.neighbors.NearestNeighbors,"hyper_param":{"n_neighbors":4, "algorithm":'kd_tree',"metric":'euclidean'}},
    #{"name":sklearn.svm.SVC,"hyper_param":{"C": 10, "kernel": "rbf","gamma": "scale","class_weight": "balanced","random_state": 42}}
    ]
for algo in algolist :
    model=fitFromHisto(S, algo)
    print(algo["name"])
    predictFromHisto(S, model)
    empirical_error_value=empiricalError(S, model)
    print(f"erreur empirique : {empirical_error_value}")
    empirical_success_value=1-empirical_error_value
    print(f"succes empirique : {empirical_success_value}")
    CV_value=CV(S,algo)
    print(f"CV value = {CV_value} " )

#on peut jouer sur taille de conversion des images pour ameliorer prediction ou modifier la conversin en historique des couleurs
