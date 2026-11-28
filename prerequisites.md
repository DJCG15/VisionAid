# Requisitos previos — instalar Vision Aid en un ordenador nuevo

Todo lo que hay que instalar o ejecutar antes de arrancar la app.
Funciona en Linux, Windows y macOS. Cuando los comandos cambian según el sistema, se indican para cada uno.

---

## 1. Requisitos del sistema

| Elemento | Mínimo | Notas |
|---|---|---|
| Python | 3.11 – 3.13 (el proyecto fija la **3.12**) | Python 3.14 **todavía no** es compatible con las librerías de IA. `uv` descarga la 3.12 automáticamente. |
| Disco | ~8 GB (CPU) — ~11 GB (GPU), +1,7 GB con Bark | Entorno virtual ≈ 1,3 GB (torch para CPU) o ≈ 4 GB (torch con CUDA); descripción ≈ 1,9 GB; traducción ≈ 0,5 GB; voz ≈ 0,65 GB; detector de texto ≈ 0,6 GB; OCR ≈ 2,65 GB. |
| RAM | 8 GB | Se recomiendan 16 GB (con todos los modelos cargados la app usa ~6 GB en CPU). |
| GPU (opcional) | NVIDIA, ≥ 2 GB de VRAM | Va mucho más rápido. No es obligatoria: todo funciona en CPU. |
| Internet | Solo la primera vez | Los modelos se descargan de Hugging Face una vez y se guardan en caché. |

### Modelo de descripción de imágenes

[`Salesforce/blip-image-captioning-large`](https://huggingface.co/Salesforce/blip-image-captioning-large)
(~470M parámetros, 1,9 GB). Usa la GPU en fp16 si hay CUDA (< 2 GB de VRAM); si no, la CPU (~7 s por imagen en un i7).

> Sustituyó al modelo pedido inicialmente, `paragon-AI/blip2-image-to-text`, que no tiene pesos (solo carga
> `Salesforce/blip2-opt-2.7b`: 15 GB de descarga y ~8 GB de VRAM en fp16, demasiado para equipos de 6 GB o sin GPU).

### Modelo de traducción (inglés → español)

[`Helsinki-NLP/opus-mt-tc-big-en-es`](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es): MarianMT dedicado a
inglés → español, **466 MB**, ~0,8 s por frase en CPU. Siempre se ejecuta en CPU. Su tokenizador necesita
`sentencepiece` (ya incluido en `pyproject.toml`).

Alternativas probadas y descartadas (traducciones poco precisas con textos más complejos):
- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M): multilingüe, 2,5 GB,
  ~2,5 s por frase, licencia no comercial. Sus códigos de idioma (`eng_Latn` → `spa_Latn`) están en
  `TRANSLATION_LANG_CODES`, en `vision_aid/config.py`.
- [`Helsinki-NLP/opus-mt-en-es`](https://huggingface.co/Helsinki-NLP/opus-mt-en-es): 312 MB, ~0,5 s.

Se activan con `TRANSLATION_MODEL=<modelo>`.

### Modelo de voz (español)

[`Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish`](https://huggingface.co/Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish)
(SpeechT5, 585 MB) + vocoder [`microsoft/speecht5_hifigan`](https://huggingface.co/microsoft/speecht5_hifigan) (51 MB)
+ archivo de voz `spkrec-xvect.zip` del dataset [`Matthijs/cmu-arctic-xvectors`](https://huggingface.co/datasets/Matthijs/cmu-arctic-xvectors) (18 MB).
Los tres se descargan solos. Funciona en CPU (~5 s por frase). No necesita paquetes del sistema (ni espeak ni ffmpeg).

Alternativa: [`suno/bark-small`](https://huggingface.co/suno/bark-small) (MIT, **1,7 GB**, ~2 GB de RAM/VRAM).
Usa la GPU si la hay. En CPU es muy lento (~1–1,5 min por frase). Se activa con
`TTS_MODEL=suno/bark-small`; voces en español `v2/es_speaker_0` … `v2/es_speaker_9` (`TTS_BARK_VOICE`).

### Detector de texto (¿la imagen tiene texto?)

[`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble) (OWLv2, Apache-2.0, ~620 MB).
Detector de objetos de vocabulario abierto: busca "text", "a sign", "a label" y "writing"; si alguna caja puntúa ≥ 0,1,
la app pregunta si se quiere leer el texto. Usa la GPU si la hay; en CPU ~11 s por imagen. Su procesador de imágenes
necesita **`scipy`** (ya incluido en `pyproject.toml`).

Alternativa: [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (689 MB,
~18 s por imagen en CPU, menos fiable en nuestras pruebas). Se activa con `TEXT_DETECTOR_MODEL=IDEA-Research/grounding-dino-tiny`.

### Modelo de OCR (leer el texto de la imagen)

[`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) (MIT, 0,9B parámetros, **2,65 GB**). Modelo de visión y lenguaje,
instrucción `Text Recognition:`. Solo se ejecuta si se ha detectado texto y el usuario responde **Sí**.
GPU: bf16, ~2 GB de VRAM. CPU: fp32, ~3,6 GB de RAM y lento (~30 s para un cartel, ~90 s para una página).
Su procesador necesita **`torchvision`**, que se instala desde el mismo índice de PyTorch que `torch` (ya configurado
en `pyproject.toml` para los extras `cpu` y `cuda`).

Alternativa (no elegida): [`florence-community/Florence-2-base`](https://huggingface.co/florence-community/Florence-2-base)
(MIT, 230M parámetros, **0,46 GB**; la copia nativa de transformers de `microsoft/Florence-2-base`, que necesita código propio).
Mucho más rápido en CPU (~4 s para un cartel, ~20–45 s para una página), pero comete más errores en documentos.
Se activa con `OCR_MODEL=florence-community/Florence-2-base`.

---

## 2. Instalar las herramientas básicas (una vez por ordenador)

### Git
- Linux (Arch/CachyOS): `sudo pacman -S git` · Debian/Ubuntu: `sudo apt install git`
- Windows: `winget install Git.Git`
- macOS: `xcode-select --install`

### uv (gestor de paquetes y entornos de Python)
- Linux / macOS:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- Windows (PowerShell):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- Comprobar: `uv --version`

**No** hace falta instalar Python: `uv` lee `.python-version` (3.12) y lo descarga.

### Driver de NVIDIA (solo ordenadores con GPU)
- Instala un driver de NVIDIA reciente (compatible con CUDA 12.8, driver ≥ 570).
  - Linux (Arch/CachyOS): `sudo pacman -S nvidia` (o `nvidia-open`) · Ubuntu: `sudo ubuntu-drivers install`
  - Windows: desde nvidia.com o la NVIDIA App.
- Comprobar: `nvidia-smi` debe mostrar la GPU.
- **No** hace falta instalar el CUDA Toolkit: los paquetes de PyTorch traen su propio CUDA.

---

## 3. Descargar el proyecto y crear el entorno

```bash
git clone https://github.com/DJCG15/VisionAid.git
cd VisionAid
```

Elige **una** de estas opciones según el ordenador:

```bash
# Ordenador SIN GPU NVIDIA (torch solo para CPU, ~1,2 GB)
uv sync --extra cpu

# Ordenador CON GPU NVIDIA (torch con CUDA, ~4 GB)
uv sync --extra cuda
```

Esto crea `.venv/` con todo lo de `pyproject.toml` (fastapi, uvicorn, transformers, accelerate, torch...).

> **Importante:** pasa siempre el mismo `--extra` a `uv run` (ver paso 5). Un `uv run` sin el extra vuelve a
> sincronizar el entorno **sin** él, y `accelerate` instala el torch por defecto de PyPI (versión CUDA, ~3 GB más).
> Si pasa, vuelve a ejecutar `uv sync --extra cpu` (o `cuda`).

Comprobar:
```bash
uv run --extra cpu  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# o
uv run --extra cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
En ordenadores con GPU debe salir `True`.

### Alternativa sin uv (pip)
```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# GPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install fastapi uvicorn python-multipart "transformers>=5.24" "accelerate>=1.0" "huggingface_hub>=0.34" pillow sentencepiece scipy
```

---

## 4. (Opcional) Descargar los modelos antes

Los modelos se descargan solos la primera vez que arranca la app. Para hacerlo antes:

```bash
uv run --extra cpu hf download Salesforce/blip-image-captioning-large --include "*.json" "*.txt" "model.safetensors"
uv run --extra cpu hf download Helsinki-NLP/opus-mt-tc-big-en-es --include "*.json" "*.spm" "model.safetensors"
uv run --extra cpu hf download Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish --include "*.json" "*.model" "model.safetensors"
uv run --extra cpu hf download microsoft/speecht5_hifigan
uv run --extra cpu hf download Matthijs/cmu-arctic-xvectors spkrec-xvect.zip --repo-type dataset
uv run --extra cpu hf download google/owlv2-base-patch16-ensemble --include "*.json" "*.txt" "model.safetensors"
uv run --extra cpu hf download zai-org/GLM-OCR
# Alternativas opcionales:
uv run --extra cpu hf download Helsinki-NLP/opus-mt-en-es --include "*.json" "*.spm" "pytorch_model.bin"
uv run --extra cpu hf download facebook/nllb-200-distilled-600M --include "*.json" "*.model" "pytorch_model.bin"
uv run --extra cpu hf download suno/bark-small                      # 1,7 GB
uv run --extra cpu hf download IDEA-Research/grounding-dino-tiny --include "*.json" "*.txt" "model.safetensors"
uv run --extra cpu hf download florence-community/Florence-2-base
```

Modelo probado en la práctica (ver `models.md`) que la app no usa:

```bash
# nlpconnect/vit-gpt2-image-captioning, 982 MB. Solo tiene pytorch_model.bin (necesita torch >= 2.6).
uv run --extra cpu hf download nlpconnect/vit-gpt2-image-captioning
```
Al cargarlo, transformers muestra `masked_bias | UNEXPECTED`: son restos de una versión antigua de GPT-2 y se puede ignorar.

Los modelos se guardan en `~/.cache/huggingface/hub` (Windows: `%USERPROFILE%\.cache\huggingface\hub`).
Para guardarlos en otro sitio (por ejemplo, otro disco), define `HF_HOME` antes de arrancar:
`export HF_HOME=/ruta/a/hf-cache` (PowerShell: `$env:HF_HOME="D:\hf-cache"`).

No hace falta cuenta ni token de Hugging Face: todos los modelos son públicos.

---

## 5. Arrancar la app

```bash
# Ordenador sin GPU
uv run --extra cpu python app.py

# Ordenador con GPU NVIDIA
uv run --extra cuda python app.py
```

Cargar los 5 modelos tarda ~30 s. La app está lista cuando el log muestra `Uvicorn running on http://0.0.0.0:3000`.
La primera línea del log indica la dirección para el móvil, por ejemplo `Abre en el móvil: http://192.168.1.141:3000`.

- En el ordenador: http://127.0.0.1:3000
- En el móvil: `http://<ip-del-ordenador>:3000`, con el móvil en la **misma red Wi-Fi** que el ordenador.

En CPU, describir una foto tarda ~20–40 s y leer su texto ~40 s o más (mucho menos con una GPU NVIDIA).

### Configuración (variables de entorno)

| Variable | Valores (el primero es el de por defecto) | Efecto |
|---|---|---|
| `CAPTION_MODEL` | `Salesforce/blip-image-captioning-large` | Cualquier modelo BLIP de descripción, p. ej. `Salesforce/blip-image-captioning-base` (más pequeño y rápido). |
| `MAX_NEW_TOKENS` | `40` | Longitud máxima de la descripción. |
| `TRANSLATION_MODEL` | `Helsinki-NLP/opus-mt-tc-big-en-es` | Cualquier modelo de traducción inglés→español de transformers, p. ej. `facebook/nllb-200-distilled-600M`. Los modelos multilingües necesitan además una entrada en `TRANSLATION_LANG_CODES` (`vision_aid/config.py`). |
| `TRANSLATION_MAX_NEW_TOKENS` | `64` | Tokens mínimos por trozo traducido (aumenta con la longitud del texto). |
| `TRANSLATION_CHUNK_CHARS` | `400` | Los textos largos (OCR) se traducen en trozos de como mucho estos caracteres. |
| `TTS_MODEL` | `Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish` | Cualquier modelo SpeechT5, o uno de Bark (`suno/bark-small`, `suno/bark`). |
| `TTS_VOCODER` | `microsoft/speecht5_hifigan` | Vocoder que convierte el espectrograma de SpeechT5 en audio. |
| `TTS_SPEAKER` | `cmu_us_slt_arctic-wav-arctic_a0508` | Voz: cualquier nombre de `.npy` dentro de `spkrec-xvect.zip` (sin la extensión). `slt`/`clb` = mujer, `bdl`/`rms` = hombre. Solo SpeechT5. |
| `TTS_BARK_VOICE` | `v2/es_speaker_0` | Voz de Bark (`v2/es_speaker_0` … `9`). Solo Bark. |
| `TTS_CHUNK_CHARS` | `200` | La voz se genera frase a frase; las frases más largas se parten por comas o palabras. |
| `TEXT_DETECTOR_MODEL` | `google/owlv2-base-patch16-ensemble` | Detector de texto: OWLv2 o `IDEA-Research/grounding-dino-tiny`. |
| `TEXT_DETECTOR_LABELS` | `text,a sign,a label,writing` | Lo que busca el detector, separado por comas. |
| `TEXT_DETECTOR_THRESHOLD` | (vacío) | Puntuación mínima para decidir que hay texto. Vacío = la de cada modelo (OWLv2 0,1; Grounding DINO 0,35). |
| `OCR_MODEL` | `zai-org/GLM-OCR` | Modelo de OCR: `zai-org/GLM-OCR` o `florence-community/Florence-2-base`. |
| `OCR_PROMPT` | (vacío) | Instrucción que se envía con la imagen. Vacío = la de cada modelo (GLM-OCR `Text Recognition:`, Florence-2 `<OCR>`). |
| `OCR_MAX_NEW_TOKENS` | `1024` | Longitud máxima del texto leído. |
| `SERVER_HOST` | `0.0.0.0`, `127.0.0.1` | `0.0.0.0` = accesible desde otros dispositivos de la red (el móvil). `127.0.0.1` = solo este ordenador. |
| `SERVER_PORT` | `3000` | Puerto de la app web. |
| `IMAGE_MAX_SIDE` | `1600` | Las fotos se reducen a este tamaño (lado mayor, en píxeles) antes de analizarlas; las del móvil son enormes y así el OCR va mucho más rápido. |

Ejemplo:
```bash
CAPTION_MODEL=Salesforce/blip-image-captioning-base uv run --extra cpu python app.py
```
PowerShell: `$env:CAPTION_MODEL="Salesforce/blip-image-captioning-base"; uv run --extra cpu python app.py`

### Usarla desde el móvil

1. El móvil y el ordenador, en la misma red Wi-Fi.
2. Abre la dirección que muestra el log (`http://<ip-del-ordenador>:3000`). Para saber la IP:
   Linux `ip -4 addr` (busca `wlan0`/`eth0`), Windows `ipconfig`, macOS `ipconfig getifaddr en0`.
3. **Hacer una foto** abre la cámara del propio móvil (funciona con HTTP normal, no hace falta HTTPS);
   **Subir una imagen** abre la galería.

Si el móvil no carga la página, el cortafuegos del ordenador está bloqueando el puerto 3000:
- Linux con ufw (p. ej. CachyOS, que por defecto bloquea las conexiones entrantes):
  `sudo ufw allow from 192.168.1.0/24 to any port 3000 proto tcp` (solo dispositivos de la red de casa; ajusta la red
  a la tuya, ver `ip -4 addr`), o `sudo ufw allow 3000/tcp` para abrirlo a cualquier red.
  Comprobar con `sudo ufw status`.
- Linux con firewalld: `sudo firewall-cmd --add-port=3000/tcp` (añade `--permanent` para que se mantenga).
- Windows: la primera vez, permite Python en el aviso del "Firewall de Windows Defender" para redes **privadas**.

El audio suena solo después de cada respuesta. Si el móvil lo bloquea, pulsa **Escuchar de nuevo**.

---

## 6. Problemas frecuentes

| Problema | Solución |
|---|---|
| `uv run` empieza a descargar paquetes de nvidia/CUDA en un ordenador sin GPU | Has ejecutado `uv run` sin `--extra cpu`. Ejecuta `uv sync --extra cpu`. |
| El móvil no abre `http://<ip>:3000` | ¿Misma Wi-Fi? ¿Cortafuegos abierto (ver "Usarla desde el móvil")? ¿`SERVER_HOST` es `0.0.0.0`? Sin permisos de administrador, arranca en un puerto que el cortafuegos ya permita, p. ej. `SERVER_PORT=8080 uv run --extra cpu python app.py` (`sudo ufw status` los muestra). Escribe `http://` en el móvil. |
| No se usa la GPU (el log dice `cpu`) en un ordenador con NVIDIA | Sincronizaste con `--extra cpu`. Ejecuta `uv sync --extra cuda` y comprueba `nvidia-smi`. |
| Errores con Python 3.14 | El proyecto fija la 3.12 en `.python-version`; deja que `uv` gestione Python. |
