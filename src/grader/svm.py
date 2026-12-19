import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

KEEP = [0, 1, 6, 7, 8, 9, 10, 11]          # I, II, V1-V6
IVB = 1

def feats(X):
    return X[:, KEEP, :].reshape(len(X), -1)

def train_grader(X, y, seed=0):
    pipe = make_pipeline(StandardScaler(), PCA(30, random_state=seed),
                         SVC(kernel="rbf", class_weight="balanced"))
    grid = {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.001]}
    s = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy", n_jobs=-1)
    s.fit(feats(X), y == IVB)
    return s