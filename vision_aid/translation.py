"""Paso 2 del pipeline: texto en inglés -> texto en español."""

from __future__ import annotations

import logging
import re
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from vision_aid import config

log = logging.getLogger(__name__)

# Palabras muy frecuentes de cada idioma, para decidir si un texto (del OCR) ya está en
# español y no hace falta traducirlo. Es una regla simple, no un modelo.
_ES_WORDS = set(
    "de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya "
    "o este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo "
    "nos durante todos uno les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos "
    "yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas "
    "algunas algo nosotros salida entrada calle prohibido abierto cerrado".split()
)
_EN_WORDS = set(
    "the of and to in is you that it he was for on are as with his they at be this have from or "
    "one had by but not what all were we when your can said there use an each which she do how "
    "their if will up other about out many then them these so some her would make like him into "
    "time has look two more write go see no way could people my than first been who its now find "
    "exit entrance street open closed please".split()
)


def is_spanish(text: str) -> bool:
    """True si el texto parece estar en español (más palabras típicas del español que del
    inglés). En caso de duda (p. ej. "PLAYA 200 m") se considera español: no se traduce."""
    words = re.findall(r"[a-záéíóúüñ]+", text.lower())
    es = sum(w in _ES_WORDS for w in words) + sum(c in "ñáéíóú¿¡" for c in text.lower())
    en = sum(w in _EN_WORDS for w in words)
    return es >= en


def split_into_chunks(text: str, max_chars: int, merge: bool = True) -> list[str]:
    """Parte un texto largo por frases (y saltos de línea) en trozos de como mucho
    `max_chars` caracteres. Los modelos de traducción y voz funcionan mejor con frases cortas.
    merge=True junta frases cortas en un mismo trozo; merge=False deja una frase por trozo."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;:])\s+|\n+", text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        # Una frase demasiado larga se parte por comas y, si hace falta, por palabras.
        pieces = [sentence]
        if len(sentence) > max_chars:
            pieces = [p.strip() for p in re.split(r"(?<=,)\s+", sentence) if p.strip()]
        for piece in pieces:
            while len(piece) > max_chars:
                cut = piece.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                chunks.append(piece[:cut].strip())
                piece = piece[cut:].strip()
            if current and (not merge or len(current) + 1 + len(piece) > max_chars):
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


class Translator:
    def __init__(self) -> None:
        self.model_id = config.TRANSLATION_MODEL
        # Modelo pequeño: se queda en CPU para dejar la GPU al modelo de visión.
        self.device = "cpu"
        log.info("Cargando %s en %s...", self.model_id, self.device)

        # Modelos multilingües (NLLB): idioma de origen en el tokenizer y de destino
        # forzado como primer token generado.
        self.lang_codes = config.TRANSLATION_LANG_CODES.get(self.model_id)
        src_lang = self.lang_codes[0] if self.lang_codes else None

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, src_lang=src_lang)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id).to(self.device).eval()

        self.generate_kwargs = {}
        if self.lang_codes:
            self.generate_kwargs["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids(
                self.lang_codes[1]
            )
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        langs = f" | {self.lang_codes[0]} -> {self.lang_codes[1]}" if self.lang_codes else ""
        return f"{self.model_id} | {self.device}{langs}"

    @torch.inference_mode()
    def _translate_chunk(self, text: str) -> str:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        # El español suele ocupar algo más que el inglés: margen proporcional a la entrada.
        max_new = max(config.TRANSLATION_MAX_NEW_TOKENS, int(inputs["input_ids"].shape[1] * 2))
        out = self.model.generate(**inputs, max_new_tokens=max_new, **self.generate_kwargs)
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def translate(self, text: str) -> str:
        """Traduce al español. Los textos largos (p. ej. del OCR) se traducen por frases."""
        if not text.strip():
            return ""
        chunks = split_into_chunks(text, config.TRANSLATION_CHUNK_CHARS)
        return " ".join(self._translate_chunk(chunk) for chunk in chunks)


@lru_cache(maxsize=1)
def get_translator() -> Translator:
    """Carga el modelo una sola vez (es caro) y lo reutiliza."""
    return Translator()
