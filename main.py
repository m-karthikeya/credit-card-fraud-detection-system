#main
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.model import get_models
from src.train import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_confusion_matrix

import joblib

def main():
    print("Step 1: Loading data...")
    df = load_data("data/creditcard.csv")

    print("Step 2: Sampling data (to avoid slow training)...")
    df = df.sample(n=50000, random_state=42)

    print("Step 3: Feature engineering...")
    df = feature_engineering(df)

    print("Step 4: Preprocessing...")
    X, y, scaler = preprocess_data(df)

    print("Step 5: Loading models...")
    lr, rf = get_models()

    print("Step 6: Training model...")
    model, X_test, y_test = train_model(rf, X, y)

    print("Step 7: Evaluating model...")
    report, cm = evaluate_model(model, X_test, y_test)

    print("\nClassification Report:\n", report)

    print("Step 8: Saving confusion matrix...")
    plot_confusion_matrix(cm)

    print("Step 9: Saving model...")
    joblib.dump(model, "models/fraud_model.pkl")

    print("DONE.")

if __name__ == "__main__":
    main()