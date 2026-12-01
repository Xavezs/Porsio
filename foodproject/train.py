import argparse
import gc
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .common import ROOT, TRAINING_OUTPUT, load_manifest, read_json, sha256_file, write_json
from .ml import class_names, compile_model, configure, build_model, dataset, enable_finetuning


class ValidationMacroF1(tf.keras.callbacks.Callback):
    def __init__(self, validation, y, labels):
        super().__init__()
        self.validation, self.y, self.labels = validation, y, labels

    def on_epoch_end(self, epoch, logs=None):
        probabilities = self.model.predict(self.validation, verbose=0)
        score = f1_score(self.y, probabilities.argmax(1), labels=self.labels,
                         average="macro", zero_division=0)
        logs["val_macro_f1"] = float(score)
        print(f" - val_macro_f1: {score:.4f}", flush=True)


def train_one(experiment, args):
    tf.keras.backend.clear_session()
    gc.collect()
    configure(args.seed)
    train, _, _, fingerprint = dataset("train", args.manifest, args.batch_size, args.seed)
    val, y_val, _, _ = dataset("validation", args.manifest, args.batch_size, args.seed)
    names = class_names()
    labels = list(range(len(names)))
    output = args.output / experiment
    if output.exists():
        raise FileExistsError(f"Folder eksperimen sudah ada: {output}. Gunakan --output baru.")
    if experiment == "finetune":
        frozen = args.output / "frozen"
        meta = read_json(frozen / "summary.json")
        if meta["manifest_sha256"] != fingerprint or meta["class_names"] != names:
            raise ValueError("Eksperimen frozen menggunakan data atau label berbeda.")
        model = tf.keras.models.load_model(frozen / "best.keras", compile=False)
        if sha256_file(frozen / "best.keras") != meta["model_sha256"]:
            raise ValueError("Checkpoint frozen berubah setelah summary dibuat.")
        enable_finetuning(model, args.unfreeze)
        lr = 1e-5
    else:
        model = build_model(experiment, len(names))
        lr = 1e-3
    output.mkdir(parents=True)
    compile_model(model, lr)
    config = {"experiment": experiment, "seed": args.seed, "batch_size": args.batch_size,
              "epochs_max": args.epochs, "learning_rate": lr, "unfreeze_last_layers": args.unfreeze,
              "class_names": names, "manifest_sha256": fingerprint,
              "tensorflow_version": tf.__version__, "python_version": platform.python_version(),
              "devices": [str(d) for d in tf.config.list_physical_devices()],
              "input": "RGB 224x224 float32 [0,255]; rescaling dan augmentasi di dalam model"}
    write_json(output / "config.json", config)
    with (output / "model_summary.txt").open("w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line, **kwargs: f.write(line + "\n"))
    callbacks = [ValidationMacroF1(val, y_val, labels),
                 tf.keras.callbacks.ModelCheckpoint(str(output / "best.keras"),
                    monitor="val_macro_f1", mode="max", save_best_only=True),
                 tf.keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                    patience=5, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                    patience=2, min_lr=1e-7),
                 tf.keras.callbacks.CSVLogger(str(output / "epochs.csv"))]
    start = time.perf_counter()
    history = model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)
    elapsed = time.perf_counter() - start
    best = tf.keras.models.load_model(output / "best.keras", compile=False)
    predictions = best.predict(val, verbose=0).argmax(1)
    summary = {**config, "training_seconds": elapsed,
               "model_sha256": sha256_file(output / "best.keras"),
               "best_epoch": int(np.argmax(history.history["val_macro_f1"])) + 1,
               "epochs_ran": len(history.history["loss"]),
               "validation": {
                   "accuracy": float(accuracy_score(y_val, predictions)),
                   "macro_precision": float(precision_score(y_val, predictions, labels=labels, average="macro", zero_division=0)),
                   "macro_recall": float(recall_score(y_val, predictions, labels=labels, average="macro", zero_division=0)),
                   "macro_f1": float(f1_score(y_val, predictions, labels=labels, average="macro", zero_division=0))}}
    write_json(output / "history.json", {k: [float(v) for v in values] for k, values in history.history.items()})
    write_json(output / "summary.json", summary)
    plot_history(history.history, output)
    print(f"Selesai {experiment}: validation macro-F1={summary['validation']['macro_f1']:.4f}")


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, ["loss", "accuracy", "macro_f1"]):
        if name in history:
            ax.plot(history[name], label="train")
        ax.plot(history["val_" + name], label="validation")
        ax.set_title(name)
        ax.set_xlabel("Epoch (indeks mulai 0)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["all", "baseline", "frozen", "finetune"], default="all")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.csv")
    parser.add_argument("--output", type=Path, default=TRAINING_OUTPUT / "experiments")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze", type=int, default=30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.unfreeze) <= 0:
        parser.error("epochs, batch-size, dan unfreeze harus positif")
    rows, _, _ = load_manifest(args.manifest)
    group_splits = {}
    for row in rows:
        previous = group_splits.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Kebocoran kelompok antarsplit terdeteksi.")
    for experiment in (["baseline", "frozen", "finetune"] if args.experiment == "all" else [args.experiment]):
        train_one(experiment, args)


if __name__ == "__main__":
    main()
