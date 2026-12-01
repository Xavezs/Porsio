import io
import math
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from PIL import Image

from foodproject.common import ROOT, read_csv, read_json, write_json, sha256_file
from foodproject.nutrition import estimate, load_references, portions_for, portion_weight
from foodproject.prepare import BKTree, UnionFind, assign_groups, prepare
from foodproject.select import select


class NutritionTests(unittest.TestCase):
    def test_reference_values_and_scaling(self):
        rows = load_references()
        rendang = next(r for r in rows if r["reference_id"] == "FP062")
        self.assertEqual(estimate(rendang, 100), {"energy_kcal": 193.0, "protein_g": 22.6,
                                               "carbohydrate_g": 7.8, "fat_g": 7.9})
        self.assertAlmostEqual(estimate(rendang, 150)["energy_kcal"], 289.5)
        self.assertEqual(portion_weight(portions_for("FP062")[0], 2), 200)

    def test_unverified_and_bad_weights_are_rejected(self):
        rows = load_references()
        valid = next(r for r in rows if r["status"] == "verified_source")
        pending = {**valid, "status": "needs_reference"}
        with self.assertRaises(ValueError):
            estimate(pending, 100)
        for value in [0, -1, float("nan"), float("inf"), 10001]:
            with self.assertRaises(ValueError):
                estimate(valid, value)


class DataTests(unittest.TestCase):
    def test_hamming_search_matches_brute_force(self):
        rng = random.Random(42)
        values = [rng.getrandbits(64) for _ in range(100)] + [0, 1, 3, 7, 15]
        tree = BKTree()
        for i, value in enumerate(values):
            tree.add(value, i)
        for query in values[:10] + [0]:
            self.assertEqual(set(tree.search(query, 4)),
                             {(i, (query ^ v).bit_count()) for i, v in enumerate(values)
                              if (query ^ v).bit_count() <= 4})

    def test_group_split_does_not_fragment_group(self):
        groups = [[1, 2, 3], [4, 5], [6], [7], [8], [9], [10]]
        assignments = dict(assign_groups(groups, 42))
        self.assertEqual(len(set(assignments.values())), 3)
        for group in groups:
            self.assertEqual(len({assignments[i] for i in group}), 1)
        self.assertEqual(assignments, dict(assign_groups(groups, 42)))

    def test_prepare_removes_duplicates_and_quarantines_label_conflict(self):
        rng = random.Random(123)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "fixture.zip"
            labels = [r["label"] for r in read_json(ROOT / "config/classes.json")["classes"]]
            def picture():
                image = Image.frombytes("RGB", (30, 30), rng.randbytes(2700))
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                return buffer.getvalue()
            duplicate, conflict = picture(), picture()
            with zipfile.ZipFile(archive_path, "w") as z:
                for label in labels:
                    for i in range(5):
                        z.writestr(f"dataset/train/{label}/{i}.png", picture())
                z.writestr(f"dataset/train/{labels[0]}/duplicate.png", duplicate)
                z.writestr(f"dataset/test/{labels[0]}/duplicate.png", duplicate)
                z.writestr(f"dataset/train/{labels[0]}/conflict.png", conflict)
                z.writestr(f"dataset/train/{labels[1]}/conflict.png", conflict)
            summary = prepare(archive_path, root / "output", radius=0)
            self.assertEqual(summary["pixel_duplicates_removed"], 2)
            self.assertEqual(summary["quarantined_images"], 1)
            rows = read_csv(root / "output/manifest.csv")
            self.assertEqual(len(rows), 66)
            self.assertEqual(len({r["path"] for r in rows}), 66)
            group_splits = {}
            for row in rows:
                self.assertEqual(group_splits.setdefault(row["group_id"], row["split"]), row["split"])


class SelectionTests(unittest.TestCase):
    def test_selects_validation_macro_f1_not_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, f1, accuracy in [("baseline", 0.4, 0.9), ("frozen", 0.7, 0.8), ("finetune", 0.6, 0.85)]:
                path = root / name
                path.mkdir()
                (path / "best.keras").write_bytes(b"fixture model for selection test")
                write_json(path / "summary.json", {"experiment": name, "manifest_sha256": "same-data",
                    "class_names": ["A", "B"], "model_sha256": sha256_file(path / "best.keras"),
                    "validation": {"macro_f1": f1, "accuracy": accuracy}})
            select(root, root / "selection.json")
            self.assertEqual(read_json(root / "selection.json")["experiment"], "frozen")
            data = read_json(root / "finetune/summary.json")
            data["manifest_sha256"] = "other-data"
            write_json(root / "finetune/summary.json", data)
            with self.assertRaises(ValueError):
                select(root, root / "bad.json")


if __name__ == "__main__":
    unittest.main()
