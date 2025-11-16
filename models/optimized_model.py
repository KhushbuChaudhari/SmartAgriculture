# models/optimized_model.py
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os
import json

BEST_JSON = "optimization/best_params.json"
OUT_MODEL = "models/optimized_rf.joblib"

def train_optimized():
    if not os.path.exists(BEST_JSON):
        raise FileNotFoundError("Best params not found. Run PSO first.")

    with open(BEST_JSON, "r") as f:
        best = json.load(f)
    n_estimators = int(best["n_estimators"])
    max_depth = best["max_depth"]

    train = pd.read_csv("data/processed_train.csv")
    test = pd.read_csv("data/processed_test.csv")

    X_train, y_train = train.drop("label", axis=1), train["label"]
    X_test, y_test = test.drop("label", axis=1), test["label"]

    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Optimized Model Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, OUT_MODEL)
    print("Optimized model saved to", OUT_MODEL)

if __name__ == "__main__":
    train_optimized()
