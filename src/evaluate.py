import argparse
from pathlib import Path
import tensorflow as tf
from .data import make_datasets
from .components import MacroF1, TopKAccuracy


def run(args):
    model = tf.saved_model.load(args.model)
    predict = model.signatures["serving_default"]
    shape = predict.structured_input_signature[1]["images"].shape
    ds = make_datasets(args.data, seed=args.seed, transfer=args.transfer or shape[-1] == 3)["test"]
    metrics = [TopKAccuracy(1), TopKAccuracy(5), MacroF1()]
    for x, y in ds:
        probabilities = predict(images=x)["probabilities"]
        for metric in metrics:
            metric.update_state(y, probabilities)
    for metric in metrics:
        print(metric.name, float(metric.result()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())
