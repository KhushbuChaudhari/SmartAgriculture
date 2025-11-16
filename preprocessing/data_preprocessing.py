# preprocessing/data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import joblib

def preprocess_data(csv_path="data/crop_recommendation.csv"):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values
    # Option 1: Drop rows with NaNs
    df = df.dropna()

    # Option 2 (optional): Fill NaNs with column mean
    # df = df.fillna(df.mean())

    # Check if 'label' column exists
    if 'label' not in df.columns:
        raise ValueError("Dataset must contain 'label' column as target.")

    # Separate features and target
    X = df.drop("label", axis=1)
    y = df["label"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save processed CSVs
    os.makedirs("data", exist_ok=True)
    train_df = pd.DataFrame(X_train, columns=X.columns)
    train_df["label"] = y_train.values
    train_df.to_csv("data/processed_train.csv", index=False)

    test_df = pd.DataFrame(X_test, columns=X.columns)
    test_df["label"] = y_test.values
    test_df.to_csv("data/processed_test.csv", index=False)

    # Save scaler for UI prediction
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")

    print("✅ Data preprocessing complete. Train/Test saved and scaler saved.")
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    preprocess_data()
