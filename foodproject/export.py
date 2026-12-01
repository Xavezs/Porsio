"""Kemas model terpilih beserta urutan label dan referensi aplikasi."""
import argparse
import shutil
from pathlib import Path

from .common import ROOT, TRAINING_OUTPUT, read_json, sha256_file, write_json
from .nutrition import load_references


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=TRAINING_OUTPUT / "selection.json")
    parser.add_argument("--output", type=Path, default=TRAINING_OUTPUT / "app_bundle")
    args = parser.parse_args()
    selection = read_json(args.selection)
    model = args.selection.parent / selection["model_path"]
    if sha256_file(model) != selection["model_sha256"]:
        raise ValueError("Model berubah setelah pemilihan.")
    refs = load_references()
    if args.output.exists():
        raise FileExistsError("Bundle sudah ada. Gunakan --output baru untuk versi baru.")
    args.output.mkdir(parents=True)
    shutil.copy2(model, args.output / "model.keras")
    for name in ["nutrition.csv", "portions.csv"]:
        shutil.copy2(ROOT / "references" / name, args.output / name)
    write_json(args.output / "metadata.json", {
        **selection, "model_path": "model.keras", "input_size": [224, 224],
        "preprocessing": "RGB float32 [0,255], resize bilinear; normalisasi tersimpan dalam model",
        "reference_hashes": {name: sha256_file(args.output / name) for name in ["nutrition.csv", "portions.csv"]},
        "nutrition_classes_available": sorted({r["class_label"] for r in refs if r["status"] == "verified_source"}),
        "notice": "Softmax bukan probabilitas kebenaran terkalibrasi atau detektor makanan di luar kelas."})
    print(f"Bundle tersimpan: {args.output}")


if __name__ == "__main__":
    main()
