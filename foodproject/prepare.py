"""Baca ZIP tanpa ekstraksi path asli; audit, deduplikasi, dan group split."""
import argparse
import hashlib
import io
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

from .common import ROOT, read_json, write_csv, write_json, sha256_file


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, n):
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


class BKTree:
    def __init__(self):
        self.root = None

    def add(self, value, index):
        node = [value, index, {}]
        if self.root is None:
            self.root = node
            return
        current = self.root
        while True:
            distance = (value ^ current[0]).bit_count()
            if distance not in current[2]:
                current[2][distance] = node
                return
            current = current[2][distance]

    def search(self, value, radius):
        pending = [self.root] if self.root else []
        while pending:
            current = pending.pop()
            distance = (value ^ current[0]).bit_count()
            if distance <= radius:
                yield current[1], distance
            pending.extend(child for edge, child in current[2].items()
                           if distance - radius <= edge <= distance + radius)


def dhash(image):
    values = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | int(values[y * 9 + x] > values[y * 9 + x + 1])
    return result


def assign_groups(groups, seed, ratios=(0.7, 0.15, 0.15)):
    """Stratifikasi per kelas, tanpa memecah komponen gambar serupa."""
    if len(groups) < 3:
        raise ValueError("Setiap kelas perlu minimal tiga kelompok independen.")
    rng = random.Random(seed)
    groups = list(groups)
    rng.shuffle(groups)
    groups.sort(key=lambda g: len(g), reverse=True)
    total = sum(map(len, groups))
    targets = [total * r for r in ratios]
    counts = [0, 0, 0]
    assignments = []
    # Kelompok besar ke train terlebih dahulu, lalu jamin semua split terisi.
    for index, group in enumerate(groups):
        if index < 3:
            split = index
        else:
            split = max(range(3), key=lambda s: (targets[s] - counts[s]) / targets[s])
        counts[split] += len(group)
        assignments.extend((item, ("train", "validation", "test")[split]) for item in group)
    return assignments


def prepare(zip_path, output, seed=42, radius=4):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.csv").exists() and (output / "audit/summary.json").exists():
        raise FileExistsError("Manifest sudah ada. Gunakan folder output baru untuk revisi dataset.")
    classes = read_json(ROOT / "config/classes.json")["classes"]
    valid_labels = {c["label"] for c in classes}
    labels = {c["label"]: c["id"] for c in classes}
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)
    records, errors = [], []
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted((f for f in archive.infolist() if not f.is_dir()), key=lambda x: x.filename)
        for idx, info in enumerate(members):
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if len(parts) < 3 or parts[-2] not in valid_labels:
                errors.append({"source": name, "reason": "folder kelas tidak dikenal"})
                continue
            try:
                raw = archive.read(info)
                with Image.open(io.BytesIO(raw)) as original:
                    original.seek(0)  # GIF: hanya frame pertama, dicatat di audit.
                    fmt = original.format
                    rgb = ImageOps.exif_transpose(original).convert("RGB")
                    rgb.load()
                byte_sha = hashlib.sha256(raw).hexdigest()
                pixel_sha = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                target = images_dir / f"{pixel_sha}.jpg"
                if not target.exists():
                    rgb.save(target, "JPEG", quality=95, subsampling=0)
                records.append({"source": name, "label": parts[-2], "original_split": parts[-3],
                                "byte_sha": byte_sha, "pixel_sha": pixel_sha,
                                "dhash": dhash(rgb), "format": fmt,
                                "width": rgb.width, "height": rgb.height,
                                "path": f"images/{pixel_sha}.jpg"})
            except Exception as exc:
                errors.append({"source": name, "reason": str(exc)})
            if (idx + 1) % 500 == 0:
                print(f"Diperiksa {idx + 1}/{len(members)} gambar", flush=True)

    by_pixel, by_byte = defaultdict(list), defaultdict(list)
    for r in records:
        by_pixel[r["pixel_sha"]].append(r)
        by_byte[r["byte_sha"]].append(r)
    unique = [dict(values[0]) for _, values in sorted(by_pixel.items())]
    union = UnionFind(len(unique))
    tree, near_pairs = BKTree(), []
    for i, rec in enumerate(unique):
        for j, distance in tree.search(rec["dhash"], radius):
            union.union(i, j)
            near_pairs.append({"path_a": unique[j]["path"], "label_a": unique[j]["label"],
                               "path_b": rec["path"], "label_b": rec["label"],
                               "distance": distance, "action": "grouped_conservatively"})
        tree.add(rec["dhash"], i)
    components = defaultdict(list)
    for i in range(len(unique)):
        components[union.find(i)].append(i)
    by_class, quarantine = defaultdict(list), []
    for component in components.values():
        all_labels = {r["label"] for i in component for r in by_pixel[unique[i]["pixel_sha"]]}
        if len(all_labels) > 1:
            for i in component:
                quarantine.append({"path": unique[i]["path"], "labels": ";".join(sorted(all_labels)),
                                   "reason": "konflik label dalam kelompok identik/serupa"})
            continue
        group_id = min(unique[i]["pixel_sha"] for i in component)[:20]
        for i in component:
            unique[i]["group_id"] = group_id
        by_class[next(iter(all_labels))].append(component)
    manifest = []
    for label in sorted(valid_labels):
        if label not in by_class:
            raise ValueError(f"Tidak ada data yang lolos untuk kelas {label}")
        for index, split in assign_groups(by_class[label], seed):
            rec = unique[index]
            manifest.append({"path": rec["path"], "label": label, "class_id": labels[label],
                             "split": split, "group_id": rec["group_id"],
                             "pixel_sha256": rec["pixel_sha"], "source": rec["source"]})
    manifest.sort(key=lambda r: (r["class_id"], r["split"], r["path"]))
    write_csv(output / "manifest.csv", manifest,
              ["path", "label", "class_id", "split", "group_id", "pixel_sha256", "source"])
    write_csv(output / "audit/source_images.csv", records,
              ["source", "label", "original_split", "byte_sha", "pixel_sha", "dhash", "format", "width", "height", "path"])
    duplicate_rows = [{"pixel_sha": key, "source": r["source"], "label": r["label"],
                       "original_split": r["original_split"]}
                      for key, values in by_pixel.items() if len(values) > 1 for r in values]
    write_csv(output / "audit/duplicates.csv", duplicate_rows,
              ["pixel_sha", "source", "label", "original_split"])
    write_csv(output / "audit/near_pairs.csv", near_pairs,
              ["path_a", "label_a", "path_b", "label_b", "distance", "action"])
    write_csv(output / "audit/quarantine.csv", quarantine, ["path", "labels", "reason"])
    write_csv(output / "audit/errors.csv", errors, ["source", "reason"])
    summary = {"source_zip": Path(zip_path).name, "source_zip_sha256": sha256_file(zip_path),
               "seed": seed, "dhash_radius": radius,
               "input_images_decoded": len(records), "invalid_or_unknown": len(errors),
               "byte_unique": len(by_byte), "pixel_unique": len(unique),
               "pixel_duplicates_removed": len(records) - len(unique),
               "near_pairs": len(near_pairs), "quarantined_images": len(quarantine),
               "images_used": len(manifest), "groups_used": len({r['group_id'] for r in manifest}),
               "counts": {label: dict(Counter(r["split"] for r in manifest if r["label"] == label))
                          for label in sorted(valid_labels)},
               "manifest_sha256": sha256_file(output / "manifest.csv"),
               "note": "dHash adalah heuristik; tinjau near_pairs dan label secara manual. Rasio split mendekati 70/15/15 karena kelompok tidak dipecah."}
    write_json(output / "audit/summary.json", summary)
    from .gallery import create_gallery
    create_gallery(output)
    print(f"Selesai: {len(manifest)} gambar; audit di {output / 'audit'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-distance", type=int, default=4, choices=range(0, 9))
    args = parser.parse_args()
    prepare(args.zip, args.output, args.seed, args.near_distance)


if __name__ == "__main__":
    main()
