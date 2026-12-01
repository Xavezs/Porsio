"""Perhitungan deterministik, tanpa ketergantungan TensorFlow."""
import math

from .common import ROOT, read_csv

NUTRIENTS = ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g")
PADANG_COMPONENT_IDS = ("AP001", "FP062", "FP024", "FP051", "DP008")


def load_references(path=None):
    rows = read_csv(path or ROOT / "references/nutrition.csv")
    ids = [r["reference_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("reference_id harus unik.")
    for row in rows:
        if row["status"] == "verified_source":
            if not row["source"] or not row["source_locator"]:
                raise ValueError("Referensi terverifikasi memerlukan sumber dan lokasi.")
            for key in NUTRIENTS:
                value = float(row[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Nilai gizi tidak valid: {row['reference_id']} / {key}")
    return rows


def estimate(reference, edible_grams):
    if reference["status"] != "verified_source":
        raise ValueError("Data gizi belum terverifikasi; estimasi tidak tersedia.")
    grams = float(edible_grams)
    if not math.isfinite(grams) or not 0 < grams <= 10000:
        raise ValueError("Berat harus lebih dari 0 dan maksimal 10.000 gram.")
    return {key: float(reference[key]) * grams / 100 for key in NUTRIENTS}


def padang_components(references):
    by_id = {r["reference_id"]: r for r in references if r["status"] == "verified_source"}
    return {key: by_id[key] for key in PADANG_COMPONENT_IDS if key in by_id}


def estimate_padang(components, weights):
    if "AP001" not in weights or len(weights) < 2:
        raise ValueError("Pilih nasi dan minimal satu lauk atau sayur.")
    if not weights.keys() <= components.keys():
        raise ValueError("Ada komponen yang belum didukung.")
    details = {key: estimate(components[key], grams) for key, grams in weights.items()}
    return details, {key: math.fsum(row[key] for row in details.values()) for key in NUTRIENTS}


def portions_for(reference_id, path=None):
    rows = read_csv(path or ROOT / "references/portions.csv")
    return [r for r in rows if r["reference_id"] == reference_id and r["status"] in
            {"explicit_reference", "verified_source", "measured_team"}]


def portion_weight(portion, count):
    value = float(count)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Jumlah porsi harus lebih dari nol.")
    if portion["status"] not in {"explicit_reference", "verified_source", "measured_team"}:
        raise ValueError("Berat satuan belum diverifikasi.")
    grams = float(portion["grams_per_unit"]) * value
    if not math.isfinite(grams) or not 0 < grams <= 10000:
        raise ValueError("Berat hasil konversi tidak valid.")
    return grams
