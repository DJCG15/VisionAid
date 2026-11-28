"""Paso 4 del pipeline: imagen -> texto que aparece en ella (OCR).

Solo se usa cuando la detección de texto encuentra algo y el usuario pulsa "Leer texto".
"""

from __future__ import annotations

import logging
from functools import lru_cache

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Florence2ForConditionalGeneration

from vision_aid import config

log = logging.getLogger(__name__)


class GlmOcrReader:
    """GLM-OCR (zai-org): modelo visión-lenguaje de 0.9B. Se le pasa la imagen y la
    instrucción "Text Recognition:" y devuelve el texto (con saltos de línea)."""

    def __init__(self) -> None:
        self.model_id = config.OCR_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # GPU: bf16 (~2 GB VRAM). CPU: fp32, bf16 en CPU suele ser más lento.
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | {self.dtype}"

    @torch.inference_mode()
    def read(self, image: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": config.OCR_PROMPT or "Text Recognition:"},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=config.OCR_MAX_NEW_TOKENS)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]  # quitar el prompt
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


class FlorenceOcrReader:
    """Florence-2 (Microsoft, versión nativa de transformers en florence-community): modelo
    visión-lenguaje pequeño (230M) y multitarea. La tarea se elige con un prompt especial:
    "<OCR>" devuelve el texto de la imagen (en una sola línea, sin saltos)."""

    def __init__(self) -> None:
        self.model_id = config.OCR_MODEL
        self.task = config.OCR_PROMPT or "<OCR>"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            Florence2ForConditionalGeneration.from_pretrained(self.model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | {self.dtype} | {self.task}"

    @torch.inference_mode()
    def read(self, image: Image.Image) -> str:
        image = image.convert("RGB")
        inputs = self.processor(text=self.task, images=image, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        out = self.model.generate(
            **inputs, max_new_tokens=config.OCR_MAX_NEW_TOKENS, num_beams=3  # como en su documentación
        )
        generated = self.processor.batch_decode(out, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated, task=self.task, image_size=image.size
        )
        return str(parsed[self.task]).strip()


@lru_cache(maxsize=1)
def get_ocr() -> GlmOcrReader | FlorenceOcrReader:
    """Elige la implementación según el modelo y lo carga una sola vez (es caro)."""
    if "florence" in config.OCR_MODEL.lower():
        return FlorenceOcrReader()
    return GlmOcrReader()
