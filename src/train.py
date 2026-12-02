
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import preprocess_batch
from .models import build_logistic_regression, build_xgboost


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "spam.csv"
MODEL_DIR = ROOT_DIR / "models"


def load_data():
    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1"
    )

    df = df.dropna().drop_duplicates().copy()
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    return df


def build_pipeline(classifier):
    return Pipeline([
        ("preprocessing", FunctionTransformer(
            preprocess_batch,
            validate=False
        )),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])


def train():
    df = load_data()

    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "logistic_regression": build_logistic_regression(),
        "xgboost": build_xgboost()
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = build_pipeline(classifier)
        pipeline.fit(X_train, y_train)

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

        print(f"Saved: {model_path}")

    print("\nTraining completed!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")


if __name__ == "__main__":
    train()
