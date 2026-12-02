
import joblib

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATHS = {
    "logistic_regression": MODEL_DIR / "logistic_regression.joblib",
    "xgboost": MODEL_DIR / "xgboost.joblib"
}


def load_model(model_name="logistic_regression"):
    if model_name not in MODEL_PATHS:
        raise ValueError(
            "Invalid model. Choose 'logistic_regression' or 'xgboost'."
        )

    model_path = MODEL_PATHS[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train the models first."
        )

    return joblib.load(model_path)


def predict_message(message: str, model_name="logistic_regression"):
    model = load_model(model_name)

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    label = "SPAM" if prediction == 1 else "HAM"
    confidence = probabilities[prediction]

    return {
        "model": model_name,
        "prediction": label,
        "confidence": round(float(confidence) * 100, 2)
    }
