import os
import tempfile
import zipfile
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import AsyncIterator, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = 128
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CLASS_NAMES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "brain_cancer_cnn.keras"))
)


class PredictionResponse(BaseModel):
    predicted_class: str
    class_id: int
    confidence: float
    probabilities: Dict[str, float]
    disclaimer: str


def _load_keras_model(path: Path):
    from tensorflow.keras.models import load_model

    if path.is_file():
        return load_model(str(path), compile=False)

    if path.is_dir():
        required = ["config.json", "metadata.json", "model.weights.h5"]
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            raise RuntimeError(
                f"Model folder {path} is missing files: {', '.join(missing)}"
            )

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for item in path.iterdir():
                    if item.is_file():
                        zf.write(item, arcname=item.name)

            return load_model(str(tmp_path), compile=False)
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink()

    raise RuntimeError(
        f"Model file or folder not found: {path}. Place brain_cancer_cnn.keras "
        "next to main.py or set the MODEL_PATH environment variable."
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = _load_keras_model(MODEL_PATH)
    yield


app = FastAPI(
    title="Brain MRI CNN API",
    description="Image classification endpoint for the trained CNN.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
async def serve_css() -> FileResponse:
    return FileResponse(BASE_DIR / "style.css")


@app.get("/script.js")
async def serve_js() -> FileResponse:
    return FileResponse(BASE_DIR / "script.js")


@app.get("/health")
async def health(request: Request) -> Dict[str, bool]:
    return {"model_loaded": hasattr(request.app.state, "model")}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="A JPG or PNG MRI image"),
) -> PredictionResponse:
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPG and PNG images are supported.",
                )
            image_array = np.asarray(
                image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)),
                dtype=np.float32,
            ) / 255.0
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the upload as a supported JPG or PNG image.",
        ) from None

    model = request.app.state.model
    predictions = np.asarray(model.predict(np.expand_dims(image_array, axis=0), verbose=0))
    if predictions.shape != (1, len(CLASS_NAMES)):
        raise HTTPException(
            status_code=500,
            detail="The loaded model output does not match the expected four classes.",
        )

    scores = predictions[0]
    class_id = int(np.argmax(scores))
    probabilities = {
        name: float(score)
        for name, score in zip(CLASS_NAMES, scores)
    }

    return PredictionResponse(
        predicted_class=CLASS_NAMES[class_id],
        class_id=class_id,
        confidence=probabilities[CLASS_NAMES[class_id]],
        probabilities=probabilities,
        disclaimer=(
            "This model output is experimental and is not a medical diagnosis. "
            "Consult a qualified medical professional."
        ),
    )