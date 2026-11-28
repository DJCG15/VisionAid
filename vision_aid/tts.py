"""Paso 3 del pipeline: texto en español -> audio (text-to-speech)."""

from __future__ import annotations

import io
import logging
import zipfile
from functools import lru_cache

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import (
    AutoProcessor,
    BarkModel,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    SpeechT5Processor,
)

from vision_aid import config
from vision_aid.translation import split_into_chunks

log = logging.getLogger(__name__)

# El tokenizador de SpeechT5 (pensado para inglés) no tiene á, í, ó, ú, ñ, ü, ¿, ¡:
# se convertirían en <unk> y se perderían. Se sustituyen por letras que sí conoce,
# igual que en la receta de fine-tuning del curso de Hugging Face.
_REPLACEMENTS = str.maketrans(
    {
        "á": "a", "í": "i", "ó": "o", "ú": "u", "ü": "u",
        "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U", "Ü": "U",
        "ñ": "ni", "Ñ": "Ni",  # "niño" -> "ninio", suena parecido
        "¿": "", "¡": "",
    }
)


def normalize_text(text: str) -> str:
    return text.translate(_REPLACEMENTS)


def _load_speaker_embedding() -> torch.Tensor:
    """Vector de 512 valores que define la voz. Se lee del zip de x-vectors CMU ARCTIC
    (18 MB, se descarga una vez) sin necesitar la librería `datasets`."""
    path = hf_hub_download(config.TTS_SPEAKER_REPO, "spkrec-xvect.zip", repo_type="dataset")
    with zipfile.ZipFile(path) as z:
        data = z.read(f"spkrec-xvect/{config.TTS_SPEAKER}.npy")
    return torch.from_numpy(np.load(io.BytesIO(data))).float().unsqueeze(0)


class _ChunkedSpeaker:
    """Base común: genera el audio frase a frase y lo une con una pausa corta.
    Los modelos de voz se degradan con textos largos: SpeechT5 con varias frases seguidas
    no detecta el final y sigue generando ruido (142 caracteres -> 27 s de audio en vez de 11 s)."""

    sampling_rate: int

    def _speak_chunk(self, text: str) -> np.ndarray:  # implementado por cada modelo
        raise NotImplementedError

    @torch.inference_mode()
    def speak(self, text: str) -> tuple[int, np.ndarray]:
        """Devuelve (frecuencia de muestreo, audio float32 mono)."""
        chunks = split_into_chunks(text.strip(), config.TTS_CHUNK_CHARS, merge=False)
        if not chunks:
            return self.sampling_rate, np.zeros(0, dtype=np.float32)
        pause = np.zeros(int(self.sampling_rate * 0.3), dtype=np.float32)
        parts: list[np.ndarray] = []
        for i, chunk in enumerate(chunks):
            if i:
                parts.append(pause)
            parts.append(self._speak_chunk(chunk).astype(np.float32))
        return self.sampling_rate, np.concatenate(parts)


class SpeechT5Speaker(_ChunkedSpeaker):
    def __init__(self) -> None:
        self.model_id = config.TTS_MODEL
        # Modelo pequeño: CPU, para dejar la GPU al modelo de visión.
        self.device = "cpu"
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = SpeechT5Processor.from_pretrained(self.model_id)
        self.model = SpeechT5ForTextToSpeech.from_pretrained(self.model_id).to(self.device).eval()
        self.vocoder = SpeechT5HifiGan.from_pretrained(config.TTS_VOCODER).to(self.device).eval()
        self.speaker_embedding = _load_speaker_embedding().to(self.device)
        self.sampling_rate = 16000  # SpeechT5 genera audio a 16 kHz
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | voz {config.TTS_SPEAKER}"

    def _speak_chunk(self, text: str) -> np.ndarray:
        inputs = self.processor(text=normalize_text(text), return_tensors="pt").to(self.device)
        speech = self.model.generate_speech(
            inputs["input_ids"], self.speaker_embedding, vocoder=self.vocoder
        )
        return speech.cpu().numpy()


class BarkSpeaker(_ChunkedSpeaker):
    """Bark (suno): genera la voz con 3 modelos tipo GPT en cadena. Multilingüe, entiende
    los acentos españoles sin normalizar. Muy lento en CPU (~1 min por frase)."""

    def __init__(self) -> None:
        self.model_id = config.TTS_MODEL
        self.voice = config.TTS_BARK_VOICE
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Cargando %s en %s...", self.model_id, self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = BarkModel.from_pretrained(self.model_id).to(self.device).eval()
        self.sampling_rate = self.model.generation_config.sample_rate  # 24 kHz
        log.info("Modelo listo: %s", self.describe())

    def describe(self) -> str:
        return f"{self.model_id} | {self.device} | voz {self.voice}"

    def _speak_chunk(self, text: str) -> np.ndarray:
        inputs = self.processor(text, voice_preset=self.voice).to(self.device)
        audio = self.model.generate(**inputs)
        return audio[0].cpu().float().numpy()


@lru_cache(maxsize=1)
def get_speaker() -> SpeechT5Speaker | BarkSpeaker:
    """Elige la implementación según el modelo y lo carga una sola vez (es caro)."""
    if "bark" in config.TTS_MODEL.lower():
        return BarkSpeaker()
    return SpeechT5Speaker()
