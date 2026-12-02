
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

from .train import load_data
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATHS = {
    "Logistic Regression": MODEL_DIR / "logistic_regression.joblib",
    "XGBoost": MODEL_DIR / "xgboost.joblib"
}


def evaluate():
    df = load_data()

    X = df["message"]
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    for name, path in MODEL_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        model = joblib.load(path)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        print(f"\n{'=' * 45}")
        print(name)
        print(f"{'=' * 45}")

        print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
        print(f"Precision: {precision_score(y_test, predictions):.4f}")
        print(f"Recall:    {recall_score(y_test, predictions):.4f}")
        print(f"F1 Score:  {f1_score(y_test, predictions):.4f}")
        print(
            f"PR-AUC:    "
            f"{average_precision_score(y_test, probabilities):.4f}"
        )

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            target_names=["Ham", "Spam"]
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))


if __name__ == "__main__":
    evaluate()
