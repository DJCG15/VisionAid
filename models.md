# Modelos investigados

Dos modelos por tarea.

## 1. Image-to-text (descripción de imagen)

| # | Modelo | Enlace |
|---|---|---|
| 1 | Salesforce/blip-image-captioning-large | https://huggingface.co/Salesforce/blip-image-captioning-large |
| 2 | nlpconnect/vit-gpt2-image-captioning | https://huggingface.co/nlpconnect/vit-gpt2-image-captioning |

## 2. Traducción EN → ES

| # | Modelo | Enlace |
|---|---|---|
| 1 | Helsinki-NLP/opus-mt-en-es | https://huggingface.co/Helsinki-NLP/opus-mt-en-es |
| 2 | facebook/nllb-200-distilled-600M | https://huggingface.co/facebook/nllb-200-distilled-600M |
| 3 | Helsinki-NLP/opus-mt-tc-big-en-es (versión grande y más nueva de opus-mt-en-es) | https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-es |

## 3. Text-to-speech (español)

| # | Modelo | Enlace |
|---|---|---|
| 1 | Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish | https://huggingface.co/Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish |
| 2 | suno/bark-small | https://huggingface.co/suno/bark-small |

## 4. Detección de texto (¿la imagen tiene texto?)

| # | Modelo | Enlace |
|---|---|---|
| 1 | google/owlv2-base-patch16-ensemble | https://huggingface.co/google/owlv2-base-patch16-ensemble |
| 2 | IDEA-Research/grounding-dino-tiny | https://huggingface.co/IDEA-Research/grounding-dino-tiny |

## 5. OCR

| # | Modelo | Enlace |
|---|---|---|
| 1 | zai-org/GLM-OCR | https://huggingface.co/zai-org/GLM-OCR |
| 2 | florence-community/Florence-2-base | https://huggingface.co/florence-community/Florence-2-base |

---

## Resultados de las pruebas

Tiempo = solo la inferencia (sin contar la carga del modelo), en CPU (i7, sin GPU NVIDIA), fp32, `max_new_tokens=40`.
BLIP: búsqueda greedy (por defecto). ViT-GPT2: `num_beams=4` (recomendado en su model card).
Traducción: el texto de entrada es la descripción de BLIP large de esa imagen; el tiempo es solo el de la traducción.
Text-to-speech: el texto de entrada es la traducción de NLLB de esa imagen; el resultado es el archivo de audio generado en `results/`; el tiempo es solo el de generar el audio. Voz SpeechT5: x-vector `cmu_us_slt_arctic-wav-arctic_a0508`. Voz Bark: preset `v2/es_speaker_0` (Bark es aleatorio: cada ejecución suena distinta).
Detección de texto: se buscan `text`, `a sign`, `a label`, `writing`; umbral OWLv2 0.1, Grounding DINO 0.35. Resultado = la mejor caja (etiqueta, puntuación). Imágenes con texto: `text_sign.jpg` (cartel añadido con PIL sobre images_3.jpg), `text_form.jpg` y `text_page.png` (documentos de ejemplo de Hugging Face, dataset `hf-internal-testing/fixtures_got_ocr`). Los tiempos de esta tarea se midieron con el ordenador muy cargado (la app estaba en uso a la vez); en una prueba con menos carga OWLv2 tardó ~11 s y Grounding DINO ~18 s por imagen.
OCR: solo se prueban las imágenes con texto (las demás no llegan al OCR). Instrucción `Text Recognition:`, `max_new_tokens=1024`, CPU fp32. Florence-2: tarea `<OCR>`, `num_beams=3` (como en su documentación); devuelve todo en una sola línea, sin saltos (pega líneas: «FORMName»). Los textos largos completos están en `results/*_glm-ocr.txt` y `results/*_florence2.txt`.
Los tiempos varían según la carga del ordenador (images_3.jpg repetido: ViT-GPT2 3.3–6.2 s, BLIP 5.8–9.6 s); se anota la primera ejecución.

| Input | Tarea | Modelo | Resultado | Tiempo | Bien/Mal | Comentario |
|---|---|---|---|---|---|---|
| images.jpg | Image to Text | Salesforce/blip-image-captioning-large | there is a stream running through a rocky area with grass | 4.74 s | Bien | |
| images_2.jpg | Image to Text | Salesforce/blip-image-captioning-large | arafed stone steps leading to a waterfall in a lush green park | 3.66 s | Bien | |
| images_3.jpg | Image to Text | Salesforce/blip-image-captioning-large | a wooden walkway leading to a beach with a body of water | 9.60 s | Bien | |
| images.jpg | Image to Text | nlpconnect/vit-gpt2-image-captioning | a body of water with rocks and a waterfall | 1.67 s | Bien | Poco descriptivo |
| images_2.jpg | Image to Text | nlpconnect/vit-gpt2-image-captioning | a walkway leading to a park filled with trees | 1.36 s | Bien | Poco descriptivo |
| images_3.jpg | Image to Text | nlpconnect/vit-gpt2-image-captioning | a row of wooden stairs leading up to a beach | 6.24 s | Bien | Poco descriptivo |
| there is a stream running through a rocky area with grass | Translation | Helsinki-NLP/opus-mt-en-es | hay un arroyo que corre a través de una zona rocosa con hierba | 0.45 s | Bien | Traducciones poco precisas con textos más complejos |
| arafed stone steps leading to a waterfall in a lush green park | Translation | Helsinki-NLP/opus-mt-en-es | pasos de piedra arafed que conducen a una cascada en un exuberante parque verde | 0.52 s | Bien | Traducciones poco precisas con textos más complejos |
| a wooden walkway leading to a beach with a body of water | Translation | Helsinki-NLP/opus-mt-en-es | una pasarela de madera que conduce a una playa con un cuerpo de agua | 0.39 s | Bien | Traducciones poco precisas con textos más complejos |
| there is a stream running through a rocky area with grass | Translation | facebook/nllb-200-distilled-600M | Hay un arroyo que corre a través de una zona rocosa con hierba | 2.58 s | Bien | Traducciones poco precisas con textos más complejos |
| arafed stone steps leading to a waterfall in a lush green park | Translation | facebook/nllb-200-distilled-600M | escaleras de piedra que conducen a una cascada en un parque verde exuberante | 2.73 s | Bien | Traducciones poco precisas con textos más complejos |
| a wooden walkway leading to a beach with a body of water | Translation | facebook/nllb-200-distilled-600M | una pasarela de madera que conduce a una playa con un cuerpo de agua | 2.33 s | Bien | Traducciones poco precisas con textos más complejos |
| there is a stream running through a rocky area with grass | Translation | Helsinki-NLP/opus-mt-tc-big-en-es | hay un arroyo que corre a través de una zona rocosa con hierba | 0.96 s | Bien | |
| arafed stone steps leading to a waterfall in a lush green park | Translation | Helsinki-NLP/opus-mt-tc-big-en-es | escalones de piedra Arafed que conducen a una cascada en un exuberante parque verde | 0.85 s | Bien | |
| a wooden walkway leading to a beach with a body of water | Translation | Helsinki-NLP/opus-mt-tc-big-en-es | una pasarela de madera que conduce a una playa con un cuerpo de agua | 0.71 s | Bien | |
| Hay un arroyo que corre a través de una zona rocosa con hierba | Text to Speech | Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish | results/images_speecht5.wav (5.0 s de audio) | 4.77 s | Bien | |
| escaleras de piedra que conducen a una cascada en un parque verde exuberante | Text to Speech | Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish | results/images_2_speecht5.wav (6.6 s de audio) | 5.72 s | Bien | |
| una pasarela de madera que conduce a una playa con un cuerpo de agua | Text to Speech | Sandiago21/speecht5_finetuned_facebook_voxpopuli_spanish | results/images_3_speecht5.wav (5.3 s de audio) | 4.99 s | Bien | |
| Hay un arroyo que corre a través de una zona rocosa con hierba | Text to Speech | suno/bark-small | results/images_bark.wav (3.6 s de audio) | 60.02 s | Bien | Tarda más que el otro modelo sin tener resultados especialmente mejores |
| escaleras de piedra que conducen a una cascada en un parque verde exuberante | Text to Speech | suno/bark-small | results/images_2_bark.wav (6.0 s de audio) | 95.75 s | Bien | Tarda más que el otro modelo sin tener resultados especialmente mejores |
| una pasarela de madera que conduce a una playa con un cuerpo de agua | Text to Speech | suno/bark-small | results/images_3_bark.wav (4.2 s de audio) | 72.47 s | Bien | Tarda más que el otro modelo sin tener resultados especialmente mejores |
| images.jpg | Text Detection | google/owlv2-base-patch16-ensemble | No hay texto | 13.23 s | Bien | |
| images_2.jpg | Text Detection | google/owlv2-base-patch16-ensemble | No hay texto | 12.95 s | Bien | |
| images_3.jpg | Text Detection | google/owlv2-base-patch16-ensemble | No hay texto | 13.06 s | Bien | |
| text_sign.jpg | Text Detection | google/owlv2-base-patch16-ensemble | Sí hay texto (a sign, 0.51) | 13.00 s | Bien | |
| text_form.jpg | Text Detection | google/owlv2-base-patch16-ensemble | Sí hay texto (text, 0.56) | 13.50 s | Bien | |
| text_page.png | Text Detection | google/owlv2-base-patch16-ensemble | Sí hay texto (text, 0.40) | 13.25 s | Bien | |
| images.jpg | Text Detection | IDEA-Research/grounding-dino-tiny | No hay texto | 25.61 s | Bien | |
| images_2.jpg | Text Detection | IDEA-Research/grounding-dino-tiny | No hay texto | 21.13 s | Bien | |
| images_3.jpg | Text Detection | IDEA-Research/grounding-dino-tiny | Sí hay texto (a sign, 0.39) | 17.67 s | Mal | La imagen no contiene texto |
| text_sign.jpg | Text Detection | IDEA-Research/grounding-dino-tiny | Sí hay texto (a sign, 0.61) | 16.31 s | Bien | |
| text_form.jpg | Text Detection | IDEA-Research/grounding-dino-tiny | Sí hay texto (a label, 0.56) | 15.21 s | Bien | |
| text_page.png | Text Detection | IDEA-Research/grounding-dino-tiny | Sí hay texto (a sign, 0.41) | 14.70 s | Bien | |
| text_sign.jpg | OCR | zai-org/GLM-OCR | PLAYA 200 m | 30.20 s | Bien | |
| text_form.jpg | OCR | zai-org/GLM-OCR | «R&D QUALITY IMPROVEMENT…» (126 palabras, texto completo en results/text_form_glm-ocr.txt) | 88.36 s | Bien | |
| text_page.png | OCR | zai-org/GLM-OCR | «Reducing the number of images…» (426 palabras, texto completo en results/text_page_glm-ocr.txt) | 180.43 s | Bien | |
| text_sign.jpg | OCR | florence-community/Florence-2-base | PLAYA 200 m | 3.84 s | Bien | |
| text_form.jpg | OCR | florence-community/Florence-2-base | «REDRED QUALITY IMPROVEMENTSUGGESTION/SOLUTION FORM…» (107 palabras, texto completo en results/text_form_florence2.txt) | 18.57 s | Mal | Comete algunos errores |
| text_page.png | OCR | florence-community/Florence-2-base | «Advanced Template and Styling TricksReducing the number of images…» (372 palabras, texto completo en results/text_page_florence2.txt) | 44.24 s | Mal | Comete algunos errores |
