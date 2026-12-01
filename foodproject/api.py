import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .bundle import bundle_metadata, load_bundle_model
from .common import ROOT, TRAINING_OUTPUT, read_json
from .nutrition import estimate, estimate_padang, load_references, padang_components, portion_weight, portions_for

LOGGER = logging.getLogger(__name__)
MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_PHOTO_PIXELS = 40_000_000


class Catalog:
    def __init__(self):
        default_bundle = TRAINING_OUTPUT / "app_bundle"
        legacy_bundle = ROOT / "artifacts/app_bundle"
        if not (default_bundle / "metadata.json").is_file() and (legacy_bundle / "metadata.json").is_file():
            default_bundle = legacy_bundle
        self.bundle = Path(os.environ.get("FOOD_APP_BUNDLE", default_bundle))
        self.metadata = bundle_metadata(self.bundle) if (self.bundle / "metadata.json").is_file() else None
        folder = self.bundle if self.metadata else ROOT / "references"
        rows = load_references(folder / "nutrition.csv")
        self.references = {row["reference_id"]: row for row in rows if row["status"] == "verified_source"}
        labels = self.metadata["class_names"] if self.metadata else [
            row["label"] for row in read_json(ROOT / "config/classes.json")["classes"]
        ]
        self.portions = {
            key: {row["portion_id"]: row for row in portions_for(key, folder / "portions.csv")}
            for key in self.references
        }
        self.padang = padang_components(rows)
        self.data = {
            "photo_available": self.metadata is not None and (self.bundle / "model.keras").is_file(),
            "categories": [
                {"label": label, "references": [
                    {
                        **source_fields(row),
                        "mapping_note": row["mapping_note"],
                        "portions": list(self.portions[row["reference_id"]].values()),
                    }
                    for row in self.references.values() if row["class_label"] == label
                ]}
                for label in labels
            ],
            "padang_components": [source_fields(row) for row in self.padang.values()],
        }
        self.model = None
        self.model_lock = Lock()

    def predict(self, tensor):
        with self.model_lock:
            if self.model is None:
                self.model = load_bundle_model(self.bundle, self.metadata)
            model = self.model
        scores = model(tensor, training=False).numpy()[0]
        best = scores.argsort()[-3:][::-1]
        return [{"label": self.metadata["class_names"][i], "score": float(scores[i])} for i in best]


def source_fields(row):
    return {key: row[key] for key in ("reference_id", "food_name", "source", "source_locator")}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.catalog = Catalog()
    yield


app = FastAPI(title="Porsio API", lifespan=lifespan)


@app.get("/api/catalog")
def get_catalog():
    return app.state.catalog.data


@app.post("/api/predict")
def predict(photo: UploadFile):
    catalog = app.state.catalog
    if not catalog.data["photo_available"]:
        raise HTTPException(503, "Model foto belum tersedia. Pilih makanan secara manual.")
    raw = photo.file.read(MAX_PHOTO_BYTES + 1)
    if len(raw) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "Ukuran foto maksimal 10 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Unggah foto dengan format JPG atau PNG.")
            if image.width * image.height > MAX_PHOTO_PIXELS:
                raise ValueError("Resolusi foto maksimal 40 megapiksel.")
            image.load()
            from .ml import image_tensor

            tensor = image_tensor(image)[None, ...]
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Foto tidak dapat dibaca. Coba unggah JPG atau PNG lain.") from error
    try:
        return {"predictions": catalog.predict(tensor)}
    except Exception as error:
        LOGGER.exception("Prediksi foto gagal")
        raise HTTPException(503, "Prediksi belum berhasil. Kamu masih bisa memilih makanan secara manual.") from error


Grams = Annotated[float, Field(ge=1, le=10000)]


class ByWeight(BaseModel):
    mode: Literal["weight"]
    reference_id: str
    grams: Grams


class ByPortion(BaseModel):
    mode: Literal["portion"]
    reference_id: str
    portion_id: str
    count: Annotated[float, Field(ge=0.1, le=100)]


class ByComponent(BaseModel):
    mode: Literal["padang"]
    weights: dict[str, Grams]


@app.post("/api/nutrition")
def calculate_nutrition(request: Annotated[ByWeight | ByPortion | ByComponent, Body(discriminator="mode")]):
    catalog = app.state.catalog
    try:
        if request.mode == "padang":
            details, totals = estimate_padang(catalog.padang, request.weights)
            return {
                "food_name": "Nasi Padang",
                "grams": sum(request.weights.values()),
                "nutrients": totals,
                "sources": [source_fields(catalog.padang[key]) for key in details],
                "components": [
                    {"food_name": catalog.padang[key]["food_name"], "grams": request.weights[key], **nutrients}
                    for key, nutrients in details.items()
                ],
            }
        reference = catalog.references.get(request.reference_id)
        if reference is None:
            raise HTTPException(404, "Referensi gizi tidak ditemukan.")
        if request.mode == "portion":
            portion = catalog.portions[request.reference_id].get(request.portion_id)
            if portion is None:
                raise HTTPException(404, "Satuan porsi ini tidak tersedia untuk makanan yang dipilih.")
            grams = portion_weight(portion, request.count)
        else:
            grams = request.grams
        return {
            "food_name": reference["food_name"],
            "grams": grams,
            "nutrients": estimate(reference, grams),
            "sources": [source_fields(reference)],
        }
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


DIST = ROOT / "frontend/dist"


@app.get("/", include_in_schema=False)
def frontend():
    index = DIST / "index.html"
    if not index.is_file():
        raise HTTPException(503, "Jalankan npm run build di folder frontend, atau buka server Vite.")
    return FileResponse(index)


if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="frontend-assets")
