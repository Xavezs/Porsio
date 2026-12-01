import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .common import ROOT, TRAINING_OUTPUT, read_json, sha256_file, write_csv, write_json
from .ml import configure, dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=TRAINING_OUTPUT / "selection.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.csv")
    parser.add_argument("--output", type=Path, default=TRAINING_OUTPUT / "final_test")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Hasil evaluasi sudah ada. Test tidak dipakai untuk tuning berulang.")
    configure()
    selection = read_json(args.selection)
    test, y, rows, fingerprint = dataset("test", args.manifest)
    if fingerprint != selection["manifest_sha256"]:
        raise ValueError("Manifest berbeda dengan training.")
    path = args.selection.parent / selection["model_path"]
    if sha256_file(path) != selection["model_sha256"]:
        raise ValueError("Model berbeda dengan hasil pemilihan.")
    model = tf.keras.models.load_model(path, compile=False)
    model(next(iter(test))[0][:1], training=False)  # warmup
    start = time.perf_counter()
    probabilities = model.predict(test, verbose=0)
    seconds = time.perf_counter() - start
    predictions = probabilities.argmax(1)
    names = selection["class_names"]
    labels = list(range(len(names)))
    report = classification_report(y, predictions, labels=labels, target_names=names,
                                   zero_division=0, output_dict=True)
    write_json(args.output / "metrics.json", {
        "experiment": selection["experiment"], "selection": selection,
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=labels, average="macro", zero_division=0)),
        "classification_report": report, "n_images": len(y),
        "batch_prediction_seconds_including_loading": seconds,
        "amortized_ms_per_image": seconds * 1000 / len(y),
        "timing_note": "Throughput batch termasuk pembacaan/preprocessing; bukan latency satu unggahan aplikasi."})
    matrix = confusion_matrix(y, predictions, labels=labels)
    write_json(args.output / "confusion_matrix.json", {"class_names": names, "matrix": matrix.tolist()})
    prediction_rows = [{"path": row["path"], "actual": names[int(actual)],
                        "predicted": names[int(pred)], "softmax": float(probs[pred]),
                        "correct": int(actual == pred)}
                       for row, actual, pred, probs in zip(rows, y, predictions, probabilities)]
    write_csv(args.output / "predictions.csv", prediction_rows,
              ["path", "actual", "predicted", "softmax", "correct"])
    make_plots(matrix, names, prediction_rows, args.manifest.parent, args.output)
    print(f"Test accuracy={report['accuracy']:.4f}; macro-F1={report['macro avg']['f1-score']:.4f}")


def make_plots(matrix, names, rows, data_root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    errors = sorted((r for r in rows if not r["correct"]), key=lambda r: r["softmax"], reverse=True)[:12]
    if errors:
        fig, axes = plt.subplots(3, 4, figsize=(14, 11))
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, errors):
            with Image.open(data_root / row["path"]) as image:
                ax.imshow(image)
            ax.set_title(f"Asli: {row['actual']}\nPrediksi: {row['predicted']} ({row['softmax']:.2f})", fontsize=9)
        fig.tight_layout()
        fig.savefig(output / "prediction_errors.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
