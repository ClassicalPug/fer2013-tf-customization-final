import argparse
from pathlib import Path
import pandas as pd
from .data import set_seed, make_datasets
from .models import build_custom
from .components import LabelSmoothingCrossEntropy, FocalLossMulticlass
from .train import compile_model, train_model


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    groups = {
        "activation": [("ReLU", "relu", True, None), ("Swish", "swish", True, None),
                       ("HardSwish", "hard_swish", True, None)],
        "loss": [("CE", "swish", True, None), ("LabelSmoothing", "swish", True, LabelSmoothingCrossEntropy()),
                 ("Focal", "swish", True, FocalLossMulticlass())],
        "layer": [("Without", "swish", False, LabelSmoothingCrossEntropy()),
                  ("With", "swish", True, LabelSmoothingCrossEntropy())]
    }
    for group, configurations in groups.items():
        if args.study not in ("all", group):
            continue
        rows = {}
        for name, activation, custom, loss in configurations:
            # Start each comparison from the same seed and data order.
            set_seed(args.seed)
            ds = make_datasets(args.data, args.seed, args.batch_size)
            model = build_custom(activation=activation, use_custom=custom)
            compile_model(model, loss)
            train_model(model, ds, args.epochs, out, f"{group}_{name}")
            row = model.evaluate(ds["val"], return_dict=True, verbose=0)
            row["parameters"] = model.count_params()
            rows[name] = row
            pd.DataFrame(rows).T.to_csv(out / f"{group}_results.csv")
        print(group, pd.DataFrame(rows).T.round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="results/corrected")
    p.add_argument("--study", choices=["all", "activation", "loss", "layer"], default="all")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())
