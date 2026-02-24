import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Path to CSV
CSV_PATH = os.path.join("data", "gestures.csv")

def train_model():
    # Load dataset
    print("📂 Loading dataset...")
    data = pd.read_csv(CSV_PATH)

    # Split features (X) and labels (y)
    X = data.drop("label", axis=1)
    y = data["label"].astype(str)  # <-- force labels to string

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train RandomForest Classifier
    print("🤖 Training model...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Model trained with accuracy: {acc*100:.2f}%")

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, os.path.join("models", "gesture_model.pkl"))
    print("💾 Model saved to models/gesture_model.pkl")

if __name__ == "__main__":
    train_model()
