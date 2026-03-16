from fastapi import APIRouter, Depends

from app.api.dependencies import get_model_manager
from app.core.model_manager import ModelManager
from app.schemas.info import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(manager: ModelManager = Depends(get_model_manager)):
    return HealthResponse(
        status="healthy" if manager.model is not None else "unhealthy",
        model_loaded=manager.model is not None,
        device=str(manager.device),
    )
