# Vision Aid

**Práctica III - Hugging Face** · IA y Big Data · Daniel José Campelo García

Aplicación web para personas ciegas o con baja visión. Desde el móvil se hace una foto (o se sube una imagen)
y la app **describe en voz alta, en español, lo que hay en ella**. Si la imagen contiene texto (un cartel,
una etiqueta, un documento), pregunta si se quiere escuchar y, si el usuario responde **Sí**, **lee el texto en voz alta**.

Todos los modelos son de Hugging Face y se ejecutan en local con la librería `transformers`.

## Cómo funciona

La foto es el origen de **dos caminos**, cada uno con sus propias tareas:

1. **Describir la escena**: la foto se describe en inglés, la descripción se traduce al español y se dice en voz alta.
2. **Leer el texto de la foto**: un detector comprueba si la foto tiene texto. Si lo tiene, el audio de la descripción
   termina con «La imagen contiene texto. ¿Quieres que lo lea para ti?». Si el usuario responde **Sí**, el texto se
   lee con OCR, se traduce si no está en español y se dice en voz alta.

```
        ┌─► Image to Text ─► Translation ─► Text to Speech                         (descripción)
foto ───┤
        └─► Text Detection ─► «Sí» ─► OCR ─► Translation* ─► Text to Speech        (texto de la foto)

* solo si el texto no está en español
```

## Requisitos (resumen)

- Python 3.12 (lo instala `uv`), [uv](https://docs.astral.sh/uv/) y Git.
- 16 GB de RAM recomendados y ~8 GB de disco para el entorno y los modelos.
- GPU NVIDIA opcional: todo funciona en CPU, pero más lento (~20–40 s por foto).
- Móvil y ordenador en la misma red Wi-Fi.

## Puesta en marcha

```bash
git clone https://github.com/DJCG15/VisionAid.git
cd VisionAid
uv sync --extra cpu                  # o: uv sync --extra cuda  (con GPU NVIDIA)
uv run --extra cpu python app.py     # o: uv run --extra cuda python app.py
```

La primera vez se descargan los modelos (~6 GB). Cuando el log muestre `Uvicorn running`, abre en el móvil la
dirección que indica (`http://<ip-del-ordenador>:3000`). Si no carga, abre el puerto 3000 en el cortafuegos.

Instrucciones completas, configuración y problemas frecuentes: [prerequisites.md](prerequisites.md).

## Modelos

Para cada tarea se probaron dos modelos (resultados en [models.md](models.md)). Tiempos medidos en CPU.

| Tarea | Modelo usado | Alternativa probada |
|---|---|---|
| Descripción de la imagen | [BLIP large](https://huggingface.co/Salesforce/blip-image-captioning-large) (1,9 GB, ~5 s) | ViT-GPT2 (más rápido, descripciones más genéricas) |
| Traducción inglés → español | [Helsinki opus-mt-tc-big-en-es](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es) (466 MB, ~0,8 s) | NLLB-200 600M y Helsinki opus-mt-en-es (traducciones poco precisas con textos más complejos) |
| Voz en español | [SpeechT5 español](https://huggingface.co/Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish) (0,6 GB, ~5 s por frase) | Bark small (lee bien los acentos, pero ~1 min por frase en CPU) |
| ¿La imagen tiene texto? | [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) (0,6 GB, ~11 s; acertó 6 de 6) | Grounding DINO tiny (más lento; acertó 5 de 6) |
| OCR (leer el texto) | [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) (2,65 GB, 30–180 s; sin errores en las pruebas) | Florence-2 base (4–8 veces más rápido, pero con muchos errores en documentos) |

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Servidor web (FastAPI) y API. |
| `web/` | Interfaz para el móvil (HTML, CSS y JavaScript). |
| `vision_aid/` | Un módulo por paso (`captioning`, `translation`, `text_detection`, `ocr`, `tts`), el flujo completo (`pipeline`) y la configuración (`config`). |
| `images/` | Imágenes de prueba: `images*.jpg` sin texto, `text_*` con texto. |
| `results/` | Resultados de las pruebas que no caben en la tabla de `models.md`: audios generados y textos completos del OCR. |
| `models.md` | Modelos investigados y resultados de las pruebas. |
| `prerequisites.md` | Guía de instalación completa. |
| `VisionAid - Práctica III.pdf` | Presentación de la práctica: flujo, comparación de modelos y decisiones. |
