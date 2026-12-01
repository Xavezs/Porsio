"""Pemeriksaan data dan referensi sebelum training."""
from collections import Counter, defaultdict
from .common import ROOT, load_manifest, read_json, sha256_file
from .nutrition import PADANG_COMPONENT_IDS, load_references, padang_components, portions_for, estimate


def main():
    rows, path, fingerprint = load_manifest()
    names = {c["label"]: c["id"] for c in read_json(ROOT / "config/classes.json")["classes"]}
    groups, pixels = defaultdict(set), defaultdict(set)
    seen_paths = set()
    for r in rows:
        assert r["label"] in names and int(r["class_id"]) == names[r["label"]], "Label tidak sesuai"
        assert r["split"] in {"train", "validation", "test"}, "Split tidak dikenal"
        assert (path.parent / r["path"]).is_file(), f"Gambar hilang: {r['path']}"
        assert r["path"] not in seen_paths, "Path gambar duplikat dalam manifest"
        seen_paths.add(r["path"])
        groups[r["group_id"]].add(r["split"])
        pixels[r["pixel_sha256"]].add(r["split"])
    assert all(len(v) == 1 for v in groups.values()), "Kelompok bocor antarsplit"
    assert all(len(v) == 1 for v in pixels.values()), "Gambar identik bocor antarsplit"
    counts = Counter((r["label"], r["split"]) for r in rows)
    assert all(counts[(name, split)] > 0 for name in names for split in ["train", "validation", "test"])
    summary = read_json(path.parent / "audit/summary.json")
    assert summary["manifest_sha256"] == fingerprint, "Manifest berubah setelah audit"
    refs = load_references()
    available = sorted({r["class_label"] for r in refs if r["status"] == "verified_source"})
    for r in refs:
        if r["status"] == "verified_source":
            assert r["class_label"] in names
            assert estimate(r, 100)["energy_kcal"] == float(r["energy_kcal"])
            if r["class_label"] != "Nasi Padang":
                assert portions_for(r["reference_id"]), "Porsi acuan belum tersedia"
    assert set(padang_components(refs)) == set(PADANG_COMPONENT_IDS), "Komponen Nasi Padang belum lengkap"
    print(f"LULUS: {len(rows)} gambar, {len(groups)} kelompok; tidak ada overlap kelompok/identik antarsplit.")
    print(f"Referensi gizi aktif: {len(available)}/{len(names)} kelas: {', '.join(available)}")
    print("Belum aktif: " + ", ".join(sorted(set(names) - set(available))))
    print("Tinjauan visual label, kecocokan olahan, dan izin dataset tetap perlu diselesaikan tim.")


if __name__ == "__main__":
    main()
