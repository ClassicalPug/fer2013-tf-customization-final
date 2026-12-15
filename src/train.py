import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from .data import make_datasets, set_seed
from .models import build_baseline, build_custom, build_transfer
from .components import MacroF1, TopKAccuracy, LabelSmoothingCrossEntropy, FocalLossMulticlass


def compile_model(model, loss=None, lr=0.001):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=loss or tf.keras.losses.CategoricalCrossentropy(from_logits=True),
                  metrics=[TopKAccuracy(1), TopKAccuracy(5), MacroF1()])


def train_model(model, ds, epochs, out, name):
    history = model.fit(ds["train"], validation_data=ds["val"], epochs=epochs, verbose=2,
                        callbacks=[tf.keras.callbacks.CSVLogger(str(out / f"{name}_history.csv")),
                                   tf.keras.callbacks.ModelCheckpoint(str(out / f"{name}.weights.h5"), save_weights_only=True)])
    return history


def save_export(model, path):
    # Export an inference-only signature that works without custom Python classes.
    shape = tuple(model.input_shape[1:])
    @tf.function(input_signature=[tf.TensorSpec((None,) + shape, tf.float32, name="images")])
    def serve(images):
        return {"probabilities": tf.nn.softmax(model(images, training=False))}
    tf.saved_model.save(model, str(path), signatures={"serving_default": serve})


def measure(model, ds, out, name):
    row = model.evaluate(ds["test"], return_dict=True, verbose=0)
    validation = model.evaluate(ds["val"], return_dict=True, verbose=0)
    row["val_top1_accuracy"] = validation["top1_accuracy"]
    row["val_macro_f1"] = validation["macro_f1"]
    sample = next(iter(ds["test"]))[0][:1]
    for _ in range(5):
        model(sample, training=False).numpy()
    start = time.perf_counter()
    for _ in range(100):
        model(sample, training=False).numpy()
    row["inference_ms"] = (time.perf_counter() - start) * 10
    row["parameters"] = model.count_params()
    row["weight_mib"] = sum(w.numpy().nbytes for w in model.weights) / 2**20
    path = out / f"{name}_export"
    save_export(model, path)
    row["export_mib"] = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 2**20
    # Keep the confusion matrix for the report.
    actual, predicted = [], []
    for x, y in ds["test"]:
        actual.extend(tf.argmax(y, axis=-1).numpy())
        predicted.extend(tf.argmax(model(x, training=False), axis=-1).numpy())
    matrix = tf.math.confusion_matrix(actual, predicted, num_classes=7).numpy()
    from .data import CLASSES
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / f"{name}_confusion.csv")
    return row


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / "model_results.csv"
    rows = pd.read_csv(table_path, index_col=0).to_dict("index") if table_path.exists() else {}
    choices = ["baseline", "augmented", "transfer", "custom"] if args.model == "all" else [args.model]
    for name in choices:
        set_seed(args.seed)
        ds = make_datasets(args.data, args.seed, args.batch_size, augment=name != "baseline",
                           transfer=name == "transfer", print_counts=True)
        if name == "transfer":
            model, backbone = build_transfer()
        elif name == "custom":
            model = build_custom(head_activation="hard_swish")
        else:
            model = build_baseline()
        compile_model(model, LabelSmoothingCrossEntropy() if name == "custom" else None)
        stage = "transfer_frozen" if name == "transfer" else name
        train_model(model, ds, args.epochs, out, stage)
        rows[stage] = measure(model, ds, out, stage)
        pd.DataFrame(rows).T.to_csv(table_path)
        if name == "transfer":
            backbone.trainable = True
            for layer in backbone.layers:
                layer.trainable = layer in backbone.layers[-30:] and not isinstance(layer, tf.keras.layers.BatchNormalization)
            compile_model(model, lr=0.0001)
            train_model(model, ds, args.epochs, out, "transfer_finetuned")
            rows["transfer_finetuned"] = measure(model, ds, out, "transfer_finetuned")
            pd.DataFrame(rows).T.to_csv(table_path)
    table = pd.DataFrame(rows).T
    print(table.round(4))
    best = table["val_top1_accuracy"].idxmax()
    print("Selected by validation accuracy:", best, "Export:", out / f"{best}_export")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="results/corrected")
    p.add_argument("--model", choices=["all", "baseline", "augmented", "transfer", "custom"], default="all")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
