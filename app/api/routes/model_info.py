from fastapi import APIRouter, Depends

from app.api.dependencies import get_model_manager
from app.core.model_manager import ModelManager
from app.model.constants import MAX_FRAMES, NUM_LANDMARKS, NUM_COORDS
from app.schemas.info import ModelInfoResponse

router = APIRouter()


@router.get("/info", response_model=ModelInfoResponse)
def model_info(manager: ModelManager = Depends(get_model_manager)):
    acc = manager.val_accuracy * 100 if manager.val_accuracy < 1 else manager.val_accuracy
    return ModelInfoResponse(
        num_classes=manager.num_classes,
        class_names=manager.class_map,
        val_accuracy=round(acc, 2),
        architecture=manager.model_config,
        max_frames=MAX_FRAMES,
        num_landmarks=NUM_LANDMARKS,
        num_coords=NUM_COORDS,
    )
