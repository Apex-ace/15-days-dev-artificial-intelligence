"""Train, evaluate and predict from the command line."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pandas as pd
from src.config import Config, DATA_PATH, OUTPUT_DIR, ARTIFACT_PATH, TARGET
from src.data_loader import load
from src.preprocessing import split
from src.anomaly_detector import fit
from src.prediction import score
from src.evaluation import evaluate
from src.artifacts import save, load_model, sha256
from src.reporting import generate

def train(data=DATA_PATH, output=OUTPUT_DIR, artifact=ARTIFACT_PATH, config=Config()):
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = load(data)
    train_df, validation, test = split(df, config)
    model = fit(train_df, validation, config)
    results = score(model, test)
    validation_results = score(model, validation)
    metadata = {
        "dataset_sha256": sha256(data), "config": asdict(config),
        "classifier": model.classifier_name, "failure_threshold": model.failure_threshold,
        "anomaly_threshold": model.anomaly_threshold,
        "validation_candidates": model.validation_candidates,
        "partitions": {k: {"rows": len(p), "failures": int(p[TARGET].sum()),
                            "udi_first": int(p.UDI.iloc[0]), "udi_last": int(p.UDI.iloc[-1])}
                       for k,p in zip(("train","validation","test"), (train_df,validation,test))},
        "validation": evaluate(validation_results, config.beta),
        "test": evaluate(results, config.beta),
    }
    save(model, metadata, artifact)
    results.to_csv(output / "test_predictions.csv", index=False)
    validation_results.to_csv(output / "validation_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    generate(df, results, metadata, output)
    print(json.dumps(metadata["test"], indent=2))
    return model, metadata

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    a = sub.add_parser("train")
    a.add_argument("--data", type=Path, default=DATA_PATH)
    a.add_argument("--output", type=Path, default=OUTPUT_DIR)
    a.add_argument("--artifact", type=Path, default=ARTIFACT_PATH)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--anomaly-rate", type=float, default=.04)
    a.add_argument("--beta", type=float, default=2)
    b = sub.add_parser("predict")
    b.add_argument("--input", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--artifact", type=Path, default=ARTIFACT_PATH)
    args = parser.parse_args()
    if args.command == "predict":
        model, _ = load_model(args.artifact)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        score(model, pd.read_csv(args.input)).to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output}")
    elif args.command == "train":
        train(args.data, args.output, args.artifact, Config(seed=args.seed, anomaly_normal_alert_rate=args.anomaly_rate, beta=args.beta))
    else:
        train()

if __name__ == "__main__":
    main()
