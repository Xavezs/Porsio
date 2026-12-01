from pathlib import Path

from .common import read_json, sha256_file


def bundle_metadata(path: Path):
    metadata = read_json(path / "metadata.json")
    for name, expected in metadata["reference_hashes"].items():
        if sha256_file(path / name) != expected:
            raise ValueError("Referensi bundle tidak cocok.")
    return metadata


def load_bundle_model(path: Path, metadata):
    import tensorflow as tf

    model_path = path / "model.keras"
    if sha256_file(model_path) != metadata["model_sha256"]:
        raise ValueError("Model bundle tidak cocok.")
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(metadata["class_names"]):
        raise ValueError("Jumlah keluaran model dan label tidak sama.")
    return model
