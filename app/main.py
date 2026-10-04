import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.dependencies import initialize_model_manager, shutdown_model_manager
from app.api.routes import health, model_info, predict
from app.config import Settings

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    logger = logging.getLogger("signflow")
    logger.info("Loading model...")
    initialize_model_manager(settings)
    logger.info("Server ready")
    yield
    logger.info("Shutting down...")
    shutdown_model_manager()


def create_app() -> FastAPI:
    settings = Settings()
    app = FastAPI(
        title="SignFlow API",
        description="ASL sign language recognition from video / landmarks",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, tags=["health"])
    app.include_router(model_info.router, prefix="/model", tags=["model"])
    app.include_router(predict.router, tags=["predict"])

    # Web client: webcam + in-browser MediaPipe, talks to the routes above
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
