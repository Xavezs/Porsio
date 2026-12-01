"""Gambar perbandingan dari artefak training yang sudah ada; tanpa training ulang."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ROOT, read_json, sha256_file, write_json

MODELS = ("baseline", "frozen", "finetune")
LABELS = ("CNN baseline", "MobileNetV2 frozen", "MobileNetV2 fine-tuning")
TICKS = ("CNN\nbaseline", "MobileNetV2\nfrozen", "MobileNetV2\nfine-tuning")
COLORS = ("#42677A", "#798F69", "#B96E4A")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
TITLES = ("Accuracy", "Macro-precision", "Macro-recall", "Macro-F1")


def load_experiments(directory):
    summaries, histories, sizes = [], [], []
    for name in MODELS:
        folder = directory / name
        summary = read_json(folder / "summary.json")
        history = read_json(folder / "history.json")
        if summary["experiment"] != name:
            raise ValueError(f"Identitas eksperimen tidak cocok: {name}")
        for key in METRICS:
            value = float(summary["validation"][key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Metrik tidak valid: {name}/{key}")
        epoch = int(summary["best_epoch"]) - 1
        for key in ("accuracy", "val_accuracy", "loss", "val_loss", "val_macro_f1"):
            values = history[key]
            if not 0 <= epoch < len(values) or not all(math.isfinite(float(v)) for v in values):
                raise ValueError(f"Riwayat training tidak valid: {name}/{key}")
        if not math.isclose(history["val_macro_f1"][epoch], summary["validation"]["macro_f1"], abs_tol=1e-6):
            raise ValueError(f"Checkpoint macro-F1 tidak cocok: {name}")
        if not math.isclose(history["val_accuracy"][epoch], summary["validation"]["accuracy"], abs_tol=1e-6):
            raise ValueError(f"Checkpoint accuracy tidak cocok: {name}")
        if not math.isfinite(summary["training_seconds"]) or summary["training_seconds"] <= 0:
            raise ValueError(f"Durasi tidak valid: {name}")
        if sha256_file(folder / "best.keras") != summary["model_sha256"]:
            raise ValueError(f"Checkpoint berubah sejak training: {name}")
        summaries.append(summary)
        histories.append(history)
        sizes.append((folder / "best.keras").stat().st_size / 1024 ** 2)
    if len({s["manifest_sha256"] for s in summaries}) != 1:
        raise ValueError("Tidak dapat membandingkan eksperimen dengan pembagian data berbeda.")
    if any(s["class_names"] != summaries[0]["class_names"] for s in summaries):
        raise ValueError("Urutan kelas berbeda.")
    return summaries, histories, sizes


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.labelcolor": "#344038", "text.color": "#27342C",
        "axes.edgecolor": "#D7DDD5", "xtick.color": "#536057",
        "ytick.color": "#536057", "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def finish(fig, output, name, title, subtitle, note):
    fig.suptitle(title, x=0.07, y=0.975, ha="left", fontsize=19, fontweight="semibold")
    fig.text(0.07, 0.925, subtitle, fontsize=10, color="#68746B")
    fig.text(0.07, 0.035, note, fontsize=9, color="#68746B", va="bottom", linespacing=1.6)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.18, wspace=0.27, hspace=0.58)
    fig.savefig(output / name, dpi=240)
    plt.close(fig)


def bars(ax, values, title, ylabel, fmt="{:.2f}", ymax=None):
    containers = ax.bar(np.arange(3), values, color=COLORS, width=0.56, zorder=3)
    ax.set_title(title, loc="left", pad=14)
    ax.set_xticks(np.arange(3), TICKS, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E9ECE6", zorder=0)
    ax.set_ylim(0, ymax or max(values) * 1.25 or 1)
    ax.bar_label(containers, labels=[fmt.format(v) for v in values], padding=5, fontsize=10)


def compare(directory, output):
    summaries, histories, sizes = load_experiments(directory)
    output.mkdir(parents=True, exist_ok=True)
    style()
    scores = np.array([[s["validation"][key] * 100 for key in METRICS] for s in summaries])
    fig, ax = plt.subplots(figsize=(13.2, 6.8))
    x, width = np.arange(4), 0.23
    for i in range(3):
        group = ax.bar(x + (i - 1) * width, scores[i], width, color=COLORS[i], label=LABELS[i], zorder=3)
        ax.bar_label(group, labels=[f"{v:.2f}" for v in scores[i]], padding=4, fontsize=9)
    ax.set_xticks(x, TITLES)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Nilai pada validation set (%)")
    ax.grid(axis="y", color="#E9ECE6", zorder=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.075, 0.90), ncols=3, fontsize=9)
    finish(fig, output, "01_perbandingan_metrik.png",
           "Perbandingan kinerja tiga model",
           "Validation set yang sama · Checkpoint terbaik setiap model dipilih berdasarkan macro-F1 validation",
           "Lebih tinggi lebih baik. Precision, recall, dan F1 dirata-ratakan secara macro pada 13 kelas.\n"
           "Sumber: artifacts/experiments/{baseline,frozen,finetune}/summary.json. Bukan perbandingan test set.")

    minutes = [s["training_seconds"] / 60 for s in summaries]
    cumulative = [minutes[0], minutes[1], minutes[1] + minutes[2]]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.5))
    bars(axes[0, 0], minutes, "Durasi masing-masing tahap", "Menit")
    bars(axes[0, 1], cumulative, "Total durasi menuju model", "Menit")
    positions, width = np.arange(3), 0.32
    trained = [s["epochs_ran"] for s in summaries]
    checkpoints = [s["best_epoch"] for s in summaries]
    for offset, values, label, color in [
        (-width / 2, trained, "Epoch dijalankan", "#798F69"),
        (width / 2, checkpoints, "Epoch checkpoint terpilih", "#B8C5D0")]:
        group = axes[1, 0].bar(positions + offset, values, width, label=label, color=color, zorder=3)
        axes[1, 0].bar_label(group, padding=4)
    axes[1, 0].set_xticks(positions, TICKS, fontsize=9)
    axes[1, 0].set_ylim(0, max(trained) * 1.3)
    axes[1, 0].set_title("Epoch per tahap eksperimen", loc="left", pad=14)
    axes[1, 0].set_ylabel("Epoch (dimulai dari 1)")
    axes[1, 0].legend(fontsize=8, loc="upper right")
    axes[1, 0].grid(axis="y", color="#E9ECE6", zorder=0)
    bars(axes[1, 1], sizes, "Ukuran file checkpoint best.keras", "MiB (1 MiB = 1.048.576 byte)")
    finish(fig, output, "02_biaya_training_dan_ukuran.png",
           "Biaya training dan ukuran checkpoint",
           "Durasi aktual dari eksperimen tersimpan · Epoch fine-tuning dihitung lokal sejak checkpoint frozen",
           "Fine-tuning melanjutkan frozen: total durasi = frozen + fine-tuning. Durasi tidak dinormalisasi per epoch.\n"
           "Ukuran file termasuk state optimizer yang tersimpan; bukan jumlah parameter atau kebutuhan memori inferensi.\n"
           "Sumber: summary.json dan ukuran aktual best.keras. Durasi tidak menunjukkan latency aplikasi.")

    idx = [s["best_epoch"] - 1 for s in summaries]
    train_acc = [h["accuracy"][i] * 100 for h, i in zip(histories, idx)]
    val_acc = [h["val_accuracy"][i] * 100 for h, i in zip(histories, idx)]
    train_loss = [h["loss"][i] for h, i in zip(histories, idx)]
    val_loss = [h["val_loss"][i] for h, i in zip(histories, idx)]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.8))
    for ax, a, b, title, ylabel in [
        (axes[0], train_acc, val_acc, "Accuracy pada checkpoint terpilih", "Accuracy (%)"),
        (axes[1], train_loss, val_loss, "Loss pada checkpoint terpilih", "Cross-entropy loss")]:
        for offset, values, label, color in [
            (-width / 2, a, "Training", "#42677A"), (width / 2, b, "Validation", "#B96E4A")]:
            group = ax.bar(positions + offset, values, width, label=label, color=color, zorder=3)
            ax.bar_label(group, labels=[f"{v:.2f}" for v in values], padding=4, fontsize=9)
        ax.set_xticks(positions, TICKS, fontsize=9)
        ax.set_title(title, loc="left", pad=14)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 107 if a is train_acc else max(a + b) * 1.25)
        ax.grid(axis="y", color="#E9ECE6", zorder=0)
        ax.legend(loc="upper left", fontsize=9)
    finish(fig, output, "03_training_vs_validation.png",
           "Perbandingan training dan validation",
           "Nilai diambil pada epoch checkpoint terbaik, bukan otomatis pada epoch terakhir",
           "Training memakai augmentasi dan dropout; validation memakai mode inferensi. Selisih bukan bukti tunggal overfitting.\n"
           "Loss lebih rendah lebih baik. Baca bersama kurva learning dan analisis kesalahan. Sumber: history.json.")

    result = {
        "split": "validation", "selection": "best validation macro-F1 per experiment",
        "manifest_sha256": summaries[0]["manifest_sha256"],
        "models": [{"experiment": s["experiment"], "label": LABELS[i],
                    "validation": s["validation"], "stage_minutes": minutes[i],
                    "cumulative_minutes": cumulative[i], "epochs_ran": s["epochs_ran"],
                    "best_epoch": s["best_epoch"], "checkpoint_mib": sizes[i],
                    "train_accuracy_at_best": train_acc[i] / 100,
                    "train_loss_at_best": train_loss[i], "val_loss_at_best": val_loss[i],
                    "model_sha256": s["model_sha256"]}
                   for i, s in enumerate(summaries)],
        "note": "Tidak menjalankan training, inferensi baru, atau evaluasi test; semua grafik berasal dari artefak tersimpan."
    }
    write_json(output / "comparison_data.json", result)
    print(f"Tiga gambar perbandingan tersimpan di {output}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, default=ROOT / "artifacts/experiments")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/comparison")
    args = parser.parse_args()
    compare(args.experiments, args.output)


if __name__ == "__main__":
    main()
