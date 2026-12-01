"""Uji mekanisme dengan data sintetis; hasil ini BUKAN evaluasi proyek."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import tensorflow as tf

from foodproject.ml import build_model, compile_model, configure, enable_finetuning


class MLSmokeTests(unittest.TestCase):
    def test_training_saving_and_finetuning(self):
        configure()
        rng = np.random.default_rng(42)
        x = rng.uniform(0, 255, (2, 224, 224, 3)).astype("float32")
        y = np.array([0, 1], dtype="int32")
        for name in ["baseline", "frozen"]:
            tf.keras.backend.clear_session()
            model = build_model(name, 13, imagenet=False)
            compile_model(model, 1e-3)
            loss = model.train_on_batch(x, y)[0]
            self.assertTrue(np.isfinite(loss))
            expected = model(x, training=False).numpy()
            self.assertEqual(expected.shape, (2, 13))
            np.testing.assert_allclose(expected.sum(1), 1, atol=1e-5)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "test.keras"
                model.save(path)
                loaded = tf.keras.models.load_model(path, compile=False)
                np.testing.assert_allclose(expected, loaded(x, training=False).numpy(), rtol=1e-4, atol=1e-6)
                if name == "frozen":
                    enable_finetuning(loaded)
                    base = next(layer for layer in loaded.layers if isinstance(layer, tf.keras.Model))
                    self.assertTrue(any(layer.trainable for layer in base.layers))
                    self.assertTrue(all(not layer.trainable for layer in base.layers
                                        if isinstance(layer, tf.keras.layers.BatchNormalization)))
                    compile_model(loaded, 1e-5)
                    self.assertTrue(np.isfinite(loaded.train_on_batch(x, y)[0]))


if __name__ == "__main__":
    unittest.main()
