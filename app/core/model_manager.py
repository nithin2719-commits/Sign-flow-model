import json
import logging
from pathlib import Path

import numpy as np
import torch

from app.config import Settings
from app.model.architecture import LandmarkTransformer
from app.model.constants import MAX_FRAMES
from app.model.inference import run_inference
from app.model.postprocessing import disambiguate_water_drink

logger = logging.getLogger(__name__)


class ModelManager:
    """Loads and holds the sign language Transformer model + class map.

    No MediaPipe here — landmark extraction happens on the client.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = torch.device(settings.device)
        self.model: LandmarkTransformer | None = None
        self.class_map: dict[int, str] = {}
        self.num_classes: int = 0
        self.val_accuracy: float = 0.0
        self.model_config: dict = {}

    def load(self) -> None:
        logger.info("Loading checkpoint from %s", self.settings.model_path)
        ckpt = torch.load(self.settings.model_path, map_location=self.device, weights_only=False)
        self.model_config = ckpt.get("config", {})
        self.num_classes = ckpt.get("num_classes", 256)
        self.val_accuracy = ckpt.get("best_val_acc", 0.0)

        class_map_path = Path(self.settings.class_map_path)
        if class_map_path.exists():
            with open(class_map_path) as f:
                self.class_map = {int(k): v for k, v in json.load(f).items()}
        else:
            self.class_map = {i: n for i, n in enumerate(ckpt.get("class_names", []))}

        self.model = LandmarkTransformer(
            num_classes=self.num_classes,
            max_frames=self.model_config.get("max_frames", MAX_FRAMES),
            units=self.model_config.get("units", 512),
            num_blocks=self.model_config.get("num_blocks", 8),
            num_heads=self.model_config.get("num_heads", 8),
            dropout=self.model_config.get("dropout", 0.35),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        acc = self.val_accuracy * 100 if self.val_accuracy < 1 else self.val_accuracy
        logger.info("Model ready: %d classes, %.1f%% val accuracy", self.num_classes, acc)

    def predict_from_landmarks(
        self, frames_list: list[np.ndarray], top_k: int = 5
    ) -> dict | None:
        probs = run_inference(self.model, frames_list, self.device, self.settings.min_frames)
        if probs is None:
            return None
        return self._format_predictions(probs, frames_list, top_k)

    def _format_predictions(
        self, probs: np.ndarray, landmarks_list: list[np.ndarray], top_k: int
    ) -> dict:
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_sign = self.class_map.get(int(top_indices[0]), "unknown")
        top_conf = float(probs[top_indices[0]])

        if top_sign == "drink":
            resolved = disambiguate_water_drink(landmarks_list)
            if resolved == "water":
                top_sign = "water"

        predictions = [
            {"sign": self.class_map.get(int(idx), "unknown"), "confidence": round(float(probs[idx]), 4)}
            for idx in top_indices
        ]
        return {
            "sign": top_sign,
            "confidence": round(top_conf, 4),
            "top_k": predictions,
        }

    def shutdown(self) -> None:
        self.model = None
        logger.info("Model manager shut down")
