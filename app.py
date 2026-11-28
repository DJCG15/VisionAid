"""Servidor web de Vision Aid: API (FastAPI) + interfaz móvil (web/).

Ejecutar:  uv run --extra cpu python app.py   (o --extra cuda)
Abrir:     http://<ip-del-ordenador>:3000 desde el móvil (misma red Wi-Fi).
"""

from __future__ import annotations

import io
import logging
import socket
import uuid
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from vision_aid import config, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

WEB_DIR = Path(__file__).parent / "web"
MAX_STORED = 20  # imágenes y audios recientes que se guardan en memoria


class _RecentStore(OrderedDict):
    """Diccionario que solo guarda los últimos MAX_STORED elementos."""

    def add(self, value) -> str:
        key = uuid.uuid4().hex
        self[key] = value
        while len(self) > MAX_STORED:
            self.popitem(last=False)
        return key


images = _RecentStore()  # id -> imagen (para poder leer el texto después)
audios = _RecentStore()  # id -> bytes WAV


def _wav_bytes(audio: tuple[int, np.ndarray]) -> bytes:
    sampling_rate, samples = audio
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sampling_rate)
        w.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _audio_url(audio: tuple[int, np.ndarray]) -> str:
    return f"/api/audio/{audios.add(_wav_bytes(audio))}.wav"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline.load_models()
    yield


app = FastAPI(title="Vision Aid", lifespan=lifespan)


class DescribeResponse(BaseModel):
    image_id: str
    caption: str
    description: str
    has_text: bool
    spoken: str
    audio_url: str


class ReadTextRequest(BaseModel):
    image_id: str


class ReadTextResponse(BaseModel):
    text: str
    spanish: str
    translated: bool
    spoken: str
    audio_url: str


@app.post("/api/describe", response_model=DescribeResponse)
def describe(image: UploadFile = File(...)) -> DescribeResponse:
    # Funciones síncronas: FastAPI las ejecuta en un hilo aparte y el servidor sigue respondiendo.
    try:
        img = pipeline.prepare_image(Image.open(image.file))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "El archivo no es una imagen válida.") from exc
    result = pipeline.describe(img)
    return DescribeResponse(
        image_id=images.add(img),
        caption=result.caption,
        description=result.description,
        has_text=result.has_text,
        spoken=result.spoken,
        audio_url=_audio_url(result.audio),
    )


@app.post("/api/read-text", response_model=ReadTextResponse)
def read_text(request: ReadTextRequest) -> ReadTextResponse:
    img = images.get(request.image_id)
    if img is None:
        raise HTTPException(404, "La imagen ya no está disponible. Haz otra foto.")
    result = pipeline.read_text(img)
    return ReadTextResponse(
        text=result.text,
        spanish=result.spanish,
        translated=result.translated,
        spoken=result.spoken,
        audio_url=_audio_url(result.audio),
    )


@app.get("/api/audio/{audio_id}.wav")
def get_audio(audio_id: str) -> Response:
    data = audios.get(audio_id)
    if data is None:
        raise HTTPException(404, "Audio no encontrado.")
    return Response(data, media_type="audio/wav")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


def _lan_ip() -> str:
    """IP del ordenador en la red local (para abrir la app desde el móvil)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))  # dirección de documentación: no se envía nada
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    log.info("Abre en el móvil: http://%s:%d", _lan_ip(), config.SERVER_PORT)
    uvicorn.run(app, host=config.SERVER_HOST, port=config.SERVER_PORT)
