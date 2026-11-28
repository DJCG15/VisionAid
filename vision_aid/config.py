"""Configuración central. Todo se controla con variables de entorno para poder
cambiar de modelo/dispositivo según el ordenador sin tocar el código."""

import os

# Modelo de descripción de imágenes (image-to-text).
# BLIP large: ~470M parámetros, 1.9 GB. Funciona en CPU (~7 s/imagen) y en GPU (<2 GB VRAM).
CAPTION_MODEL = os.getenv("CAPTION_MODEL", "Salesforce/blip-image-captioning-large")

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "40"))

# Traducción inglés -> español.
# Helsinki-NLP/opus-mt-tc-big-en-es: MarianMT dedicado a inglés -> español, 466 MB, CPU (~0.8 s).
# Alternativas probadas y descartadas: facebook/nllb-200-distilled-600M (2.5 GB, ~2.5 s) y
# Helsinki-NLP/opus-mt-en-es (312 MB): traducciones poco precisas con textos más complejos.
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-tc-big-en-es")
TRANSLATION_MAX_NEW_TOKENS = int(os.getenv("TRANSLATION_MAX_NEW_TOKENS", "64"))  # mínimo por trozo
# Los textos largos (OCR) se traducen por trozos de como mucho estos caracteres.
TRANSLATION_CHUNK_CHARS = int(os.getenv("TRANSLATION_CHUNK_CHARS", "400"))

# Modelos multilingües: necesitan saber el idioma de origen y el de destino (origen, destino).
# Los modelos dedicados a un solo par (opus-mt-*) no aparecen aquí: no lo necesitan.
TRANSLATION_LANG_CODES = {
    "facebook/nllb-200-distilled-600M": ("eng_Latn", "spa_Latn"),
}

# Detección de texto (¿hay texto en la imagen?), para ofrecer el OCR solo cuando haga falta.
# OWLv2 base: detector de vocabulario abierto (~155M parámetros, ~620 MB). Necesita scipy.
# Alternativa: IDEA-Research/grounding-dino-tiny (689 MB, más lento y menos fiable en las pruebas).
TEXT_DETECTOR_MODEL = os.getenv("TEXT_DETECTOR_MODEL", "google/owlv2-base-patch16-ensemble")
# Lo que se le pide buscar, separado por comas.
TEXT_DETECTOR_LABELS = [
    label.strip()
    for label in os.getenv("TEXT_DETECTOR_LABELS", "text,a sign,a label,writing").split(",")
    if label.strip()
]
# Puntuación mínima de una caja para considerar que hay texto (0-1).
# Vacío = valor por modelo: OWLv2 0.1, Grounding DINO 0.35 (sus puntuaciones tienen escalas distintas).
TEXT_DETECTOR_THRESHOLD = float(os.getenv("TEXT_DETECTOR_THRESHOLD") or 0) or None

# OCR (leer el texto de la imagen). Solo se ejecuta al pulsar "Leer texto".
# GLM-OCR: visión-lenguaje de 0.9B, 2.65 GB. Necesita torchvision. CPU lento (~30-90 s), GPU ~2 GB VRAM.
# Alternativa: florence-community/Florence-2-base (230M, 0.46 GB, mucho más rápido en CPU).
OCR_MODEL = os.getenv("OCR_MODEL", "zai-org/GLM-OCR")
# Instrucción que se envía con la imagen. Vacío = la de cada modelo:
# GLM-OCR "Text Recognition:", Florence-2 "<OCR>".
OCR_PROMPT = os.getenv("OCR_PROMPT", "")
OCR_MAX_NEW_TOKENS = int(os.getenv("OCR_MAX_NEW_TOKENS", "1024"))

# Text-to-speech en español.
# SpeechT5 afinado en VoxPopuli español (~144M parámetros, 585 MB) + vocoder HiFi-GAN (51 MB). CPU.
TTS_MODEL = os.getenv("TTS_MODEL", "Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish")
TTS_VOCODER = os.getenv("TTS_VOCODER", "microsoft/speecht5_hifigan")
# Voz: un x-vector del dataset CMU ARCTIC. slt = voz femenina (el ejemplo estándar de SpeechT5).
TTS_SPEAKER_REPO = "Matthijs/cmu-arctic-xvectors"
TTS_SPEAKER = os.getenv("TTS_SPEAKER", "cmu_us_slt_arctic-wav-arctic_a0508")
# Alternativa: TTS_MODEL=suno/bark-small (1.7 GB, multilingüe, muy lento en CPU).
# Voz de Bark: presets españoles v2/es_speaker_0 ... v2/es_speaker_9.
TTS_BARK_VOICE = os.getenv("TTS_BARK_VOICE", "v2/es_speaker_0")
# La voz se genera frase a frase; una frase más larga que esto se parte por comas/palabras.
TTS_CHUNK_CHARS = int(os.getenv("TTS_CHUNK_CHARS", "200"))

# Servidor web (app.py). 0.0.0.0 = accesible desde otros dispositivos de la red (el móvil).
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
# 3000: el puerto que ya permite el cortafuegos (ufw) del portátil de desarrollo.
SERVER_PORT = int(os.getenv("SERVER_PORT", "3000"))
# Las fotos del móvil son enormes (12 MP): se reducen a este lado máximo antes de analizarlas.
# Los modelos trabajan a menos resolución y el OCR va mucho más rápido.
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
