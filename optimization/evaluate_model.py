# optimization/evaluate_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import numpy as np

def evaluate_params(params):
    n_estimators, max_depth = params
    n_estimators = int(round(n_estimators))
    n_estimators = max(10, min(1000, n_estimators))
    max_depth = int(round(max_depth))
    max_depth = None if max_depth <= 0 else max(1, min(100, max_depth))

    df = pd.read_csv("data/processed_train.csv")
    X = df.drop("label", axis=1)
    y = df["label"]

    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=1)
    scores = cross_val_score(model, X, y, cv=3, scoring="accuracy", n_jobs=1)
    return float(np.mean(scores))
