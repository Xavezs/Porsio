"""Uji alur lengkap pada fixture, tanpa unduh ImageNet atau klaim akurasi."""
import argparse
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from foodproject.common import read_json, write_csv
from foodproject.ml import build_model, class_names
from foodproject import train, evaluate, export
from foodproject.select import select


class PipelineTests(unittest.TestCase):
    def test_three_experiments_selection_evaluation_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            rows = []
            rng = np.random.default_rng(42)
            for split in ["train", "validation", "test"]:
                for class_id, label in enumerate(class_names()):
                    name = f"{split}_{class_id}.jpg"
                    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(data / name)
                    rows.append({"path": name, "label": label, "class_id": class_id, "split": split,
                                 "group_id": name})
            manifest = data / "manifest.csv"
            write_csv(manifest, rows, ["path", "label", "class_id", "split", "group_id"])
            args = argparse.Namespace(manifest=manifest, output=root / "experiments", epochs=1,
                                      batch_size=13, seed=42, unfreeze=10)
            with patch.object(train, "build_model", side_effect=lambda name, n: build_model(name, n, imagenet=False)):
                for experiment in ["baseline", "frozen", "finetune"]:
                    train.train_one(experiment, args)
            selection_path = root / "selection.json"
            select(args.output, selection_path)
            selection = read_json(selection_path)
            self.assertEqual(len(selection["comparison"]), 3)
            final = root / "final_test"
            with patch.object(sys, "argv", ["evaluate", "--selection", str(selection_path),
                                             "--manifest", str(manifest), "--output", str(final)]):
                evaluate.main()
            self.assertEqual(read_json(final / "metrics.json")["n_images"], 13)
            self.assertTrue((final / "confusion_matrix.png").exists())
            bundle = root / "app_bundle"
            with patch.object(sys, "argv", ["export", "--selection", str(selection_path), "--output", str(bundle)]):
                export.main()
            self.assertTrue((bundle / "model.keras").exists())
            self.assertEqual(len(read_json(bundle / "metadata.json")["class_names"]), 13)


if __name__ == "__main__":
    unittest.main()
