"""Preprocessing yang sama untuk training, evaluasi, dan aplikasi."""
import io
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from .common import ROOT, load_manifest, read_json

SIZE = 224


def configure(seed=42):
    tf.keras.utils.set_random_seed(seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)


def image_tensor(image):
    # Data tersimpan juga telah dikoreksi EXIF saat prepare.
    array = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32)
    return tf.image.resize(array, (SIZE, SIZE), method="bilinear")


def uploaded_tensor(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("Resolusi gambar terlalu besar. Maksimal 40 megapiksel.")
        return image_tensor(image)[None, ...]


def dataset(split, manifest=None, batch_size=32, seed=42, limit=None):
    rows, manifest_path, fingerprint = load_manifest(manifest)
    rows = [r for r in rows if r["split"] == split]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"Split {split} kosong")
    paths = [str(manifest_path.parent / r["path"]) for r in rows]
    y = np.array([int(r["class_id"]) for r in rows], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if split == "train":
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.image.resize(tf.cast(img, tf.float32), (SIZE, SIZE), method="bilinear"), label

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), y, rows, fingerprint


def build_model(experiment, n_classes, imagenet=True):
    layers = tf.keras.layers
    inputs = layers.Input(shape=(SIZE, SIZE, 3), name="image_rgb_0_255")
    x = layers.RandomFlip("horizontal", name="augment_flip")(inputs)
    x = layers.RandomRotation(0.03, fill_mode="reflect", name="augment_rotation")(x)
    x = layers.RandomContrast(0.1, name="augment_contrast")(x)
    if experiment == "baseline":
        x = layers.Rescaling(1 / 255.0, name="preprocessing")(x)
        for filters in [32, 64, 128]:
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
    else:
        # MobileNetV2: [0,255] -> [-1,1]. Disimpan di model untuk konsistensi.
        x = layers.Rescaling(1 / 127.5, offset=-1, name="preprocessing")(x)
        base = tf.keras.applications.MobileNetV2(
            input_shape=(SIZE, SIZE, 3), include_top=False,
            weights="imagenet" if imagenet else None)
        base.trainable = False
        x = base(x, training=False)  # Statistik BatchNorm tidak diperbarui saat fine-tuning.
        x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="food_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name=f"food_{experiment}")


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def enable_finetuning(model, last_layers=30):
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-last_layers:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True


def class_names():
    return [c["label"] for c in read_json(ROOT / "config/classes.json")["classes"]]
