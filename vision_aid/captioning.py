"""Paso 1 del pipeline: imagen -> texto en inglés (descripción de la escena)."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from vision_aid import config

log = logging.getLogger(__name__)


class Captioner:
    def __init__(self) -> None:
        self.model_id = config.CAPTION_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = BlipProcessor.from_pretrained(self.model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | {self.dtype}"

    @torch.inference_mode()
    def caption(self, image: Image.Image) -> str:
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        out = self.model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS)
        return self.processor.decode(out[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_captioner() -> Captioner:
    """Carga el modelo una sola vez (es caro) y lo reutiliza."""
    return Captioner()
