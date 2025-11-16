# parallel/parallel_trainer.py
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import numpy as np
import os
import json

TRAIN_CSV = "data/processed_train.csv"
OUT_JSON = "parallel/best_grid.json"

def eval_grid(params):
    n_estimators, max_depth = params
    df = pd.read_csv(TRAIN_CSV)
    X, y = df.drop("label", axis=1), df["label"]
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=1)
    scores = cross_val_score(model, X, y, cv=3, n_jobs=1)
    return float(np.mean(scores)), {"n_estimators": n_estimators, "max_depth": max_depth}

def run_parallel(n_jobs=3):
    os.makedirs("parallel", exist_ok=True)
    grid = [(50,5),(50,10),(50,20),(100,5),(100,10),(100,20)]
    results = Parallel(n_jobs=n_jobs)(delayed(eval_grid)(g) for g in grid)
    best = max(results, key=lambda x: x[0])
    best_score, best_params = best
    with open(OUT_JSON, "w") as f:
        json.dump({"score": best_score, "params": best_params}, f, indent=2)
    print("Parallel grid search complete. Best:", best_score, best_params)

if __name__ == "__main__":
    run_parallel()
