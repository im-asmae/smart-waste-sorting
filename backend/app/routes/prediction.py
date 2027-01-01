
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import logging

from backend.app.services.model_service import classifier

router = APIRouter()
logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_FORMATS = {"JPEG", "PNG"}


@router.post("/predict")
async def predict_waste(file: UploadFile = File(...)):

    # 1. Read file with a size limit
    image_bytes = await file.read(MAX_FILE_SIZE + 1)

    # 2. Check empty file
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty. Please select a valid image."
        )

    # 3. Check file size
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image too large. Maximum allowed size is 5 MB."
        )

    # 4. Validate actual image format and integrity
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format. Please upload a JPG or PNG image."
                )

            img.verify()

        # Reopen after verify() and fully decode the image
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            image = img.convert("RGB")

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image. Please upload a valid JPG or PNG image."
        )

    # 5. Run prediction
    try:
        result = classifier.predict(image)

    except Exception:
        logger.exception("Model prediction failed")

        raise HTTPException(
            status_code=503,
            detail="The classification service is temporarily unavailable. Please try again later."
        )

    return {
        "filename": file.filename,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "instruction": result["instruction"]
    }
