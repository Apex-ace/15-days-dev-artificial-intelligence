"""Run CropSuggest from a terminal."""
import math
import argparse

from src.load_data import load_data, select_data
from src.predict import predict_with_confidence
from src.train import evaluate, make_model, split_data

PROMPTS = [
    "N ratio",
    "P ratio",
    "K ratio",
    "Temperature (C)",
    "Relative humidity (%)",
    "Soil pH",
    "Rainfall (mm)",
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
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between zero and one")
    print("CropSuggest | Crop recommendation")
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False, max_colwidth=45))
    features, target = select_data(frame)
    X_train, X_test, y_train, y_test = split_data(features, target, test_size=args.test_size, random_state=args.seed)
    model = make_model(max_depth=args.max_depth, min_samples_leaf=args.min_samples_leaf, random_state=args.seed)
    model.fit(X_train, y_train)
    score = evaluate(model, X_test, y_test)
    print(f"Accuracy: {score:.2%}")
    print("Educational prediction only. Consult a local agricultural expert before farming decisions.")
    answer, confidence = predict_with_confidence(model, read_values())
    print(f"Predicted crop: {answer}")
    print(f"Estimated model confidence (not calibrated): {confidence:.1%}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
