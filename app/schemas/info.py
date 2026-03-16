from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


class ModelInfoResponse(BaseModel):
    num_classes: int
    class_names: dict[int, str]
    val_accuracy: float
    architecture: dict = Field(alias="architecture")
    max_frames: int
    num_landmarks: int
    num_coords: int
