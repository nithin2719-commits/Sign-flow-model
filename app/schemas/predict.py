from pydantic import BaseModel, Field


class Prediction(BaseModel):
    sign: str
    confidence: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    sign: str
    confidence: float
    top_k: list[Prediction]
    num_frames: int
    processing_time_ms: float


class LandmarksRequest(BaseModel):
    """Pre-extracted landmarks: list of frames, each 92 landmarks x 3 coords."""
    landmarks: list[list[list[float]]] = Field(
        ..., description="List of frames, each frame is 92 landmarks x 3 coordinates [x, y, z]"
    )
    top_k: int = Field(default=5, ge=1, le=20)


