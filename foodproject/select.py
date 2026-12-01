"""Pilih hanya dengan validation; tidak membaca test."""
import argparse
from pathlib import Path
from .common import TRAINING_OUTPUT, read_json, write_json, sha256_file


def select(experiments, output):
    summaries = [read_json(experiments / name / "summary.json") for name in ["baseline", "frozen", "finetune"]]
    if len({s["manifest_sha256"] for s in summaries}) != 1:
        raise ValueError("Pembagian data eksperimen tidak sama.")
    if any(s["class_names"] != summaries[0]["class_names"] for s in summaries):
        raise ValueError("Urutan label eksperimen tidak sama.")
    best = max(summaries, key=lambda s: s["validation"]["macro_f1"])
    model_path = experiments / best["experiment"] / "best.keras"
    if sha256_file(model_path) != best["model_sha256"]:
        raise ValueError("Berkas model berubah setelah training.")
    relative = Path(__import__('os').path.relpath(model_path, output.parent)).as_posix()
    write_json(output, {"experiment": best["experiment"], "model_path": relative,
                        "model_sha256": best["model_sha256"], "class_names": best["class_names"],
                        "manifest_sha256": best["manifest_sha256"],
                        "selection_metric": "validation macro-F1",
                        "validation_macro_f1": best["validation"]["macro_f1"],
                        "comparison": [{"experiment": s["experiment"], **s["validation"]} for s in summaries]})
    print(f"Terpilih: {best['experiment']} berdasarkan validation macro-F1.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, default=TRAINING_OUTPUT / "experiments")
    parser.add_argument("--output", type=Path, default=TRAINING_OUTPUT / "selection.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    select(args.experiments, args.output)


if __name__ == "__main__":
    main()
