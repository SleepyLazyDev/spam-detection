
import argparse

from src.train import train
from src.evaluate import evaluate
from src.predict import predict_message


def main():
    parser = argparse.ArgumentParser(
        description="SMS Spam Detection System"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    subparsers.add_parser("train")
    subparsers.add_parser("evaluate")

    predict_parser = subparsers.add_parser("predict")

    predict_parser.add_argument(
        "message",
        type=str,
        help="SMS message to classify"
    )

    predict_parser.add_argument(
        "--model",
        choices=["logistic_regression", "xgboost"],
        default="logistic_regression",
        help="Model to use for prediction"
    )

    args = parser.parse_args()

    if args.command == "train":
        train()

    elif args.command == "evaluate":
        evaluate()

    elif args.command == "predict":
        result = predict_message(args.message, args.model)

        print("\nPrediction Result")
        print("-----------------")
        print(f"Model:      {result['model']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']}%")


if __name__ == "__main__":
    main()
