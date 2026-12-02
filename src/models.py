
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def build_logistic_regression():
    return LogisticRegression(
        C=10,
        class_weight="balanced",
        max_iter=1000
    )


def build_xgboost():
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        colsample_bytree=0.8,
        learning_rate=0.1,
        max_depth=5,
        n_estimators=300,
        subsample=1.0
    )


# These are the best hyperparameters we get after experimenting in the notebooks/