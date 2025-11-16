# models/baseline_model.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_baseline():
    # Load dataset
    data_path = os.path.join("data", "crop_recommendation.csv")
    df = pd.read_csv(data_path)

    # Drop missing values (to fix NaN error)
    df = df.dropna()

    # Split features and labels
    X = df.drop("label", axis=1)
    y = df["label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Baseline Model Accuracy: {acc * 100:.2f}%")

    # Save trained model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, os.path.join("models", "baseline_model.pkl"))
    print("💾 Model saved as models/baseline_model.pkl")

if __name__ == "__main__":
    train_baseline()
