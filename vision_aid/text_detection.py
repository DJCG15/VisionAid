"""Detección de texto: ¿la imagen contiene texto? (para decidir si ofrecer el OCR).

Usa un detector de objetos de vocabulario abierto: se le pide que busque "text", "a sign"...
y devuelve cajas con una puntuación. Si alguna supera el umbral, la imagen tiene texto.

Modelos soportados (TEXT_DETECTOR_MODEL):
- google/owlv2-base-patch16-ensemble (por defecto): separa mucho mejor imágenes con y sin texto.
- IDEA-Research/grounding-dino-tiny: más lento en CPU y con poco margen entre ambos casos.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from vision_aid import config

log = logging.getLogger(__name__)


@dataclass
class TextDetection:
    has_text: bool
    best_score: float  # puntuación de la mejor caja (0 si no hay ninguna)
    boxes: list[dict] = field(default_factory=list)  # [{"label", "score", "box": [x0, y0, x1, y1]}]


class TextDetector:
    def __init__(self) -> None:
        self.model_id = config.TEXT_DETECTOR_MODEL
        self.labels = config.TEXT_DETECTOR_LABELS
        self.is_grounding_dino = "grounding-dino" in self.model_id.lower()
        self.threshold = config.TEXT_DETECTOR_THRESHOLD or (0.35 if self.is_grounding_dino else 0.1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device).eval()
        )
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | {self.labels} >= {self.threshold}"

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> TextDetection:
        image = image.convert("RGB")
        if self.is_grounding_dino:
            # Grounding DINO: un solo texto, conceptos en minúsculas terminados en punto.
            query = " ".join(f"{label}." for label in self.labels)
            inputs = self.processor(images=image, text=query, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=self.threshold,
                text_threshold=self.threshold,
                target_sizes=[image.size[::-1]],  # (alto, ancho)
            )[0]
        else:
            # OWLv2: una lista de consultas. Rellena la imagen hasta hacerla cuadrada,
            # por eso las cajas se calculan sobre el lado mayor.
            inputs = self.processor(text=[self.labels], images=image, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            side = max(image.size)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                threshold=self.threshold,
                target_sizes=[(side, side)],
                text_labels=[self.labels],
            )[0]

        boxes = [
            {"label": label, "score": round(score.item(), 3), "box": [round(v) for v in box.tolist()]}
            for label, score, box in zip(result["text_labels"], result["scores"], result["boxes"])
        ]
        boxes.sort(key=lambda b: b["score"], reverse=True)
        best = boxes[0]["score"] if boxes else 0.0
        return TextDetection(has_text=bool(boxes), best_score=best, boxes=boxes)


@lru_cache(maxsize=1)
def get_text_detector() -> TextDetector:
    """Carga el modelo una sola vez (es caro) y lo reutiliza."""
    return TextDetector()
