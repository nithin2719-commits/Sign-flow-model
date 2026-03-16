import time

import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_model_manager
from app.core.model_manager import ModelManager
from app.schemas.predict import (
    LandmarksRequest,
    PredictionResponse,
    Prediction,
)

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict_landmarks(
    body: LandmarksRequest,
    manager: ModelManager = Depends(get_model_manager),
):
    """Predict sign from pre-extracted landmarks.

    Landmarks must be extracted on the client side (via MediaPipe).
    Each frame: 92 landmarks x 3 coordinates [x, y, z].
    """
    frames_list = [np.array(frame, dtype=np.float32) for frame in body.landmarks]

    for i, f in enumerate(frames_list):
        if f.shape != (92, 3):
            raise HTTPException(
                status_code=422,
                detail=f"Frame {i} has shape {list(f.shape)}, expected [92, 3]",
            )

    t0 = time.perf_counter()
    result = manager.predict_from_landmarks(frames_list, top_k=body.top_k)
    elapsed = (time.perf_counter() - t0) * 1000

    if result is None:
        raise HTTPException(status_code=422, detail="Not enough frames (minimum 5 non-empty)")

    return PredictionResponse(
        sign=result["sign"],
        confidence=result["confidence"],
        top_k=[Prediction(**p) for p in result["top_k"]],
        num_frames=len(frames_list),
        processing_time_ms=round(elapsed, 2),
    )
