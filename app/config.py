from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Model paths
    model_path: str = "models/best_model.pth"
    class_map_path: str = "models/class_map.json"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS
    cors_origins: list[str] = ["*"]

    # Inference
    device: str = "cpu"
    min_frames: int = 5
    default_top_k: int = 5

    # Logging
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_prefix": "SIGNFLOW_"}
