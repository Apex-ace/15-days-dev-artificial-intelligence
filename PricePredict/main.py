"""Run PricePredict from a terminal."""
import math
import argparse

from src.load_data import load_data, select_data
from src.predict import predict
from src.train import evaluate_details, make_model, split_data

PROMPTS = [
    "Area (source units)",
    "Bedrooms",
    "Bathrooms",
    "Stories",
    "Parking spaces",
]


def read_values():
    """Collect finite numeric values in feature order."""
    values = []
    for prompt in PROMPTS:
        value = float(input(prompt + ": "))
        if not math.isfinite(value):
            raise ValueError("Please use finite numbers.")
        values.append(value)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between zero and one")
    print("PricePredict | House price prediction")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))
    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target, test_size=args.test_size, random_state=args.seed)
    model = make_model(alpha=args.alpha)
    model.fit(X_train, y_train)
    report = evaluate_details(model, X_test, y_test)
    print(f"Mean absolute error: {report['mae']:,.2f}")
    print(f"Root mean squared error: {report['rmse']:,.2f}")
    print(f"R-squared: {report['r2']:.3f}")
    print("A model estimate in source units, not a property valuation.")
    answer = predict(model, read_values())
    print(f"Estimated price (source units): {answer:,.2f}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
