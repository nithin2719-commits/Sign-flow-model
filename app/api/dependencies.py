from app.config import Settings
from app.core.model_manager import ModelManager

_manager: ModelManager | None = None


def initialize_model_manager(settings: Settings) -> ModelManager:
    global _manager
    _manager = ModelManager(settings)
    _manager.load()
    return _manager


def get_model_manager() -> ModelManager:
    if _manager is None:
        raise RuntimeError("Model not loaded")
    return _manager


def shutdown_model_manager() -> None:
    global _manager
    if _manager:
        _manager.shutdown()
        _manager = None
