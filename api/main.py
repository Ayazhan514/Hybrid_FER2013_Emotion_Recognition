
from contextlib import asynccontextmanager
from pathlib import Path
import logging
import io

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

from src.decision import HybridEmotionSystem


ROOT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "hybrid_api.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

system = None


# --------------------------------------------------
# Pydantic response models
# --------------------------------------------------

class PredictionResponse(BaseModel):
    success: bool
    status: str
    message: str
    predicted_class: str | None = None
    confidence: float | None = None
    margin: float | None = None
    review_required: bool = True
    probabilities: dict[str, float] | None = None
    disclaimer: str | None = None


class ExplainResponse(BaseModel):
    success: bool
    predicted_class: str | None = None
    confidence: float | None = None
    review_required: bool = True
    explanation: list[dict]
    disclaimer: str | None = None


# --------------------------------------------------
# Application lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global system

    logger.info("Starting Hybrid FER2013 API")

    try:
        system = HybridEmotionSystem()
        logger.info("CNN model loaded successfully")
    except Exception:
        logger.exception("Failed to load CNN model")
        raise

    yield

    system = None
    logger.info("Hybrid FER2013 API stopped")


app = FastAPI(
    title="Hybrid FER2013 Emotion Recognition API",
    description=(
        "Hybrid system combining expert rules and CNN "
        "for facial-expression classification."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# Helper function
# --------------------------------------------------

async def process_image(file: UploadFile, consent_confirmed: bool):

    if system is None:
        raise HTTPException(
            status_code=503,
            detail="CNN model is not loaded."
        )

    filename = file.filename or ""

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        image = Image.open(io.BytesIO(content))
        image.load()

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image."
        )

    except OSError:
        raise HTTPException(
            status_code=400,
            detail="Image file could not be read."
        )

    finally:
        await file.close()

    result = system.predict(
        image=image,
        filename=filename,
        consent_confirmed=consent_confirmed
    )

    logger.info(
        "Prediction request | status=%s | class=%s | review=%s",
        result.get("status"),
        result.get("predicted_class"),
        result.get("review_required", True)
    )

    return result


# --------------------------------------------------
# GET /health
# --------------------------------------------------

@app.get("/health")
async def health_check():

    return {
        "status": "healthy" if system is not None else "not_ready",
        "model_loaded": system is not None,
        "service": "Hybrid FER2013 API",
        "version": "1.0.0"
    }


# --------------------------------------------------
# POST /predict
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict_emotion(
    file: UploadFile = File(...),
    consent_confirmed: bool = Form(...)
):

    result = await process_image(
        file=file,
        consent_confirmed=consent_confirmed
    )

    return result


# --------------------------------------------------
# POST /explain
# --------------------------------------------------

@app.post(
    "/explain",
    response_model=ExplainResponse
)
async def explain_prediction(
    file: UploadFile = File(...),
    consent_confirmed: bool = Form(...)
):

    result = await process_image(
        file=file,
        consent_confirmed=consent_confirmed
    )

    return {
        "success": result["success"],
        "predicted_class": result.get("predicted_class"),
        "confidence": result.get("confidence"),
        "review_required": result.get("review_required", True),
        "explanation": result.get("fired_rules", []),
        "disclaimer": result.get("disclaimer")
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
