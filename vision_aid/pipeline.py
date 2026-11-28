"""Flujo completo de la app, independiente de la interfaz (web, Gradio, móvil...).

describe(imagen):  descripción (EN) -> traducción (ES) -> ¿hay texto? -> voz (ES)
                   Si hay texto, la voz termina preguntando si se quiere leer.
read_text(imagen): OCR -> traducción (solo si no está en español) -> voz (ES)
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from vision_aid import config
from vision_aid.captioning import get_captioner
from vision_aid.ocr import get_ocr
from vision_aid.text_detection import get_text_detector
from vision_aid.translation import get_translator, is_spanish
from vision_aid.tts import get_speaker

log = logging.getLogger(__name__)

TEXT_QUESTION = "La imagen contiene texto. ¿Quieres que lo lea para ti?"
NO_TEXT_READ = "No he podido leer ningún texto en la imagen."

# Todo el trabajo de los modelos se hace en UN solo hilo dedicado: una petición cada vez
# (comparten CPU/GPU) y PyTorch reutiliza siempre el mismo grupo de hilos de CPU. Si cada
# petición usara un hilo distinto del servidor, PyTorch crearía un grupo nuevo cada vez y
# competirían entre ellos (la voz tardaba 3 veces más dentro del servidor).
_model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="models")


@dataclass
class Description:
    caption: str  # descripción original en inglés
    description: str  # descripción en español
    has_text: bool
    spoken: str  # lo que se dice en voz alta
    audio: tuple[int, np.ndarray]  # (frecuencia de muestreo, audio)


@dataclass
class TextReading:
    text: str  # texto tal como lo ha leído el OCR
    spanish: str  # texto en español (traducido o no)
    translated: bool
    spoken: str
    audio: tuple[int, np.ndarray]


def load_models() -> None:
    """Carga todos los modelos al arrancar (tarda ~30 s en CPU) para que la primera
    petición no espere."""
    _model_thread.submit(_load_models).result()


def _load_models() -> None:
    get_captioner()
    get_translator()
    get_text_detector()
    get_speaker()
    get_ocr()


def prepare_image(image: Image.Image) -> Image.Image:
    """Gira la foto según su EXIF (las fotos del móvil suelen venir giradas), la pasa a RGB
    y la reduce a IMAGE_MAX_SIDE píxeles como mucho."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((config.IMAGE_MAX_SIDE, config.IMAGE_MAX_SIDE))
    return image


def _sentence(text: str) -> str:
    """Primera letra en mayúscula y punto final, para que la voz haga la pausa."""
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def _clean_for_speech(text: str) -> str:
    """Quita marcas que el OCR devuelve (viñetas, almohadillas de Markdown, tablas)
    y que no tienen sentido leídas en voz alta."""
    text = re.sub(r"^[\s#>*•·\-–|]+", "", text, flags=re.MULTILINE)
    text = text.replace("|", " ").replace("**", "")
    return re.sub(r"[ \t]+", " ", text).strip()


class _Timer:
    """Mide cuánto tarda cada paso, para el log."""

    def __init__(self) -> None:
        self.start = self.last = time.perf_counter()
        self.steps: list[str] = []

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.steps.append(f"{name} {now - self.last:.1f}s")
        self.last = now

    def __str__(self) -> str:
        return f"{', '.join(self.steps)} (total {time.perf_counter() - self.start:.1f}s)"


def describe(image: Image.Image) -> Description:
    return _model_thread.submit(_describe, image).result()


def read_text(image: Image.Image) -> TextReading:
    return _model_thread.submit(_read_text, image).result()


def _describe(image: Image.Image) -> Description:
    t = _Timer()
    caption = get_captioner().caption(image)
    t.lap("descripción")
    description = _sentence(get_translator().translate(caption))
    t.lap("traducción")
    has_text = get_text_detector().detect(image).has_text
    t.lap("detección de texto")
    spoken = f"{description} {TEXT_QUESTION}" if has_text else description
    audio = get_speaker().speak(spoken)
    t.lap("voz")
    log.info("Descripción: %r | texto: %s | %s", description, has_text, t)
    return Description(caption, description, has_text, spoken, audio)


def _read_text(image: Image.Image) -> TextReading:
    t = _Timer()
    text = get_ocr().read(image)
    t.lap("OCR")
    clean = _clean_for_speech(text)
    if not clean:
        return TextReading(text, "", False, NO_TEXT_READ, get_speaker().speak(NO_TEXT_READ))
    translated = not is_spanish(clean)
    spanish = get_translator().translate(clean) if translated else clean
    t.lap("traducción")
    spoken = f"El texto dice: {spanish}"
    audio = get_speaker().speak(spoken)
    t.lap("voz")
    log.info("OCR: %d caracteres | traducido: %s | %s", len(text), translated, t)
    return TextReading(text, spanish, translated, spoken, audio)
