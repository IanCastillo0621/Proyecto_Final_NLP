# De cero a preentrenado: traducción automática neuronal EN → ES

Proyecto final integrador de Procesamiento de Lenguaje Natural (TC3009C), Tecnológico de Monterrey.
Concentración en Inteligencia Artificial Avanzada para la Ciencia de Datos.

**Integrantes:** Dorian Sen Calderón Ramírez e Ian Fernando Castillo Cortés

## Resumen ejecutivo

Entrenamos y comparamos cuatro modelos de traducción de inglés a español sobre las mismas particiones del corpus Tatoeba/ManyThings:

- **Modelo A:** BiLSTM encoder-decoder con atención (desde cero).
- **Modelo B:** Transformer compacto (desde cero).
- **Modelo C:** Transformer base de *Attention Is All You Need* (desde cero).
- **Modelo D:** ajuste fino del Transformer preentrenado `Helsinki-NLP/opus-mt-en-es`.

Hallazgos principales:

1. **El preentrenamiento pesó más que cualquier decisión de arquitectura.** D obtuvo 58.82 de BLEU, 21 puntos más que el mejor modelo desde cero, y es el único que no pierde calidad en oraciones largas (58.55).
2. **Recurrencia contra autoatención.** Con 29 mil pares, A (BiLSTM) superó a B por 6 puntos de BLEU y fue el modelo más rápido. Un experimento de control con warmup (B2, evaluado solo en validación) mostró que cerca del 70 % de la ventaja de A en pérdida de validación venía de la tasa de aprendizaje con la que entrenamos a B y no de la arquitectura. Lo que queda es consistente con que leer en orden ayuda con pocos datos, pero no podemos separarlo de que A tiene más parámetros.
3. **Más capacidad empeoró el resultado.** Escalar el Transformer de 3.7 M a 55 M de parámetros (B → C) sobreajustó antes, deshizo la alineación en la atención y dio el peor BLEU (19.63). La brecha entre entrenamiento y validación crece de A (0.8) a B (1.3) y a C (1.7).
4. **Los modelos desde cero empeoran en oraciones largas** (en entrenamiento solo hay 224 de más de 18 palabras), mientras que D no.

## Resultados en el conjunto de prueba

| Métrica | A (BiLSTM+Attn) | B (Transf. compacto) | C (Transf. base) | D (Fine-tuning) |
|---|---|---|---|---|
| BLEU global (sacrebleu) | 37.82 | 31.67 | 19.63 | **58.82** |
| BLEU oraciones medias (8–18 pal.) | 37.99 | 31.84 | 19.87 | **58.82** |
| BLEU oraciones largas (> 18 pal.) | 30.07 | 23.71 | 8.24 | **58.55** |
| Pérdida / perplejidad en prueba | 1.730 / 5.64 | 2.245 / 9.44 | 2.677 / 14.54 | 0.532 / 1.70 * |
| Parámetros entrenables | 7,637,025 | 3,663,905 | 55,067,425 | 59,028,992 |
| Tiempo por época (GPU) | 9 s | 11 s | 78 s | 135 s |
| Latencia (ms por oración) | 16.3 | 50.2 | 143.6 | 139.2 |

\* La pérdida de D está medida sobre subpalabras, así que no es comparable con la de A, B y C.

Las traducciones usan *beam search* con 5 haces en los cuatro modelos. Para el BLEU se aplica la misma función de normalización a las traducciones y a las referencias. El grupo de oraciones largas tiene solo 31 oraciones (3,611 medias), por lo que sus intervalos de confianza (bootstrap de 1,000 muestras) son amplios y los de A y B se traslapan. En el BLEU global ningún intervalo se traslapa con otro.

## Datos y protocolo experimental

- Corpus: Tatoeba/ManyThings (`spa.txt`), 144,215 pares originales.
- Filtro: al menos 8 palabras en inglés y máximo 120 palabras por idioma. Quedan 36,413 pares.
- Mezcla determinista con semilla 23 y partición 80 / 10 / 10 %.

| Partición | Pares |
|---|---|
| Entrenamiento | 29,130 |
| Validación | 3,641 |
| Prueba | 3,642 |

**SHA-256 Test Audit ID: `dbac04ac5648`**

- **Sin fuga de datos:** los vocabularios de A, B y C se construyen solo con `train_pairs` (5,388 palabras en inglés y 7,969 en español, frecuencia mínima de 2). Todo lo demás se mapea a `<unk>`.
- **Aislamiento de prueba:** `test_pairs` se usa solo en la evaluación final. La selección de época y el *early stopping* se hacen con validación.
- **Normalización simétrica:** A, B y C se entrenan con texto en minúsculas, sin acentos, puntuación ni números. D recibe el texto original con su tokenizador de subpalabras. Para el BLEU, las traducciones y las referencias pasan por la misma función de limpieza.

## Modelos

| Modelo | Configuración | Optimización |
|---|---|---|
| A | BiLSTM bidireccional (embeddings y estado oculto de 256, dropout 0.3) con atención de producto punto escalado (Luong), empaquetado de secuencias y teacher forcing | Adam, lr 1e-3, hasta 30 épocas, paciencia 3 |
| B | Transformer: d_model 128, 4 cabezas, d_ff 512, 2 capas, dropout 0.1 | Adam, lr 1e-4, hasta 30 épocas, paciencia 3 |
| C | Transformer: d_model 512, 8 cabezas, d_ff 2048, 6 capas, dropout 0.1 | Adam, lr 1e-4, hasta 30 épocas, paciencia 3 |
| D | `Helsinki-NLP/opus-mt-en-es` (MarianMT), ajuste fino | AdamW, weight decay 0.01, warmup del 10 %, hasta 5 épocas, paciencia 2 |

- **Corrección posicional (B y C):** los lotes tienen forma `[batch, seq_len, d_model]`, así que la matriz sinusoidal se guarda con forma `(1, max_seq_len, d_model)` y se suma sobre la dimensión temporal con `x.size(1)`. El notebook incluye una comprobación de esto.
- **Experimento de control (B2):** el mismo B con el esquema de tasa de aprendizaje del artículo original (warmup de 2,000 pasos). Se compara solo en validación y no entra en la evaluación final.
- **Exploración de hiperparámetros en D:**

| Config. | Qué cambia | Parámetros entrenables | Mejor pérdida de validación |
|---|---|---|---|
| D1 | todo el modelo, lr 5e-5 | 77,943,296 | 0.566 |
| D2 | capas del encoder congeladas, lr 2e-5 | 59,028,992 | 0.558 |

Sin ajuste fino, la pérdida de validación de D es 0.700. Elegimos D2 por su menor pérdida de validación y menor sobreajuste. En D2 se congelan las capas del encoder pero no los embeddings, porque se comparten con el decoder.

## Contenido del repositorio

- `PROYECTO_NLP_FINAL.ipynb`: notebook completo con código, salidas, gráficas y análisis.
- `requirements.txt`: dependencias.
- `README.md`: este archivo.

## Resultados guardados en Google Drive

Todos los resultados y hallazgos del proyecto están en esta carpeta de Google Drive, incluidos los pesos de los modelos, las gráficas, los historiales de entrenamiento y las traducciones:

**https://drive.google.com/drive/folders/1NBqs8uv5rtEB9L3BXQw2ICD2vDbSVO1t**

Contiene, entre otros archivos:

- Pesos entrenados (`modelo_A.pt`, `modelo_B.pt`, `modelo_C.pt`, `modelo_D1.pt`, `modelo_D2.pt`) y sus historiales de pérdida por época (`*_historial.json`).
- Traducciones del conjunto de prueba de los cuatro modelos (`traducciones_A.json`, `traducciones_B.json`, `traducciones_C.json`, `traducciones_D.json`).
- Gráficas: `curvas_aprendizaje.png`, `mapas_atencion.png` y `control_B2.png`.

## Cómo reproducir los resultados

### En Google Colab (recomendado)

1. Abre `PROYECTO_NLP_FINAL.ipynb` en Colab y activa una GPU (*Entorno de ejecución → Cambiar tipo de entorno de ejecución*).
2. Ejecuta las celdas en orden. El notebook instala `sacrebleu`, `sentencepiece` y `sacremoses`, descarga el corpus con `wget`, aplica el filtrado y la partición, e imprime el conteo de cada partición y el identificador de auditoría. Comprueba que el identificador sea `dbac04ac5648`.
3. El notebook monta tu Google Drive y guarda los resultados en `MyDrive/Proyecto_NLP_final`.
4. **Para reutilizar nuestros resultados sin reentrenar:** copia los archivos de la carpeta compartida a `MyDrive/Proyecto_NLP_final`. Si el historial de un modelo ya existe ahí, el notebook carga su checkpoint y vuelve a imprimir sus pérdidas por época en lugar de entrenarlo.
5. **Para reentrenar desde cero:** usa una carpeta de resultados vacía (cambia `SAVE_DIR` o borra los archivos del modelo).

### En local

```bash
pip install torch transformers sentencepiece sacremoses sacrebleu numpy pandas matplotlib
jupyter notebook PROYECTO_NLP_FINAL.ipynb
```

- Si no se detecta Colab, los resultados se guardan en la carpeta `resultados/`. Coloca ahí los archivos de Drive para saltarte el entrenamiento.
- El notebook usa comandos de shell (`!wget`, `!unzip`), por lo que funciona en Linux, macOS o WSL. En Windows, descarga `spa-eng.zip` de [ManyThings](https://www.manythings.org/anki/spa-eng.zip) y descomprime `spa.txt` junto al notebook.
- Se recomienda GPU. Con la GPU de Colab que usamos, una época tarda unos 9 s (A), 11 s (B), 78 s (C) y 135 s (D).
- Fijamos la semilla 23, pero la GPU introduce algo de no determinismo, así que las cifras pueden variar ligeramente entre corridas.

## Limitaciones

- Cada modelo se entrenó una sola vez, sin repetir con otras semillas.
- El grupo de oraciones largas es muy pequeño (31 oraciones de prueba).
- El BLEU usa una sola referencia y castiga traducciones válidas que no coinciden con ella.
- Los modelos desde cero no pueden generar cerca del 4 % de las palabras de las referencias en español (vocabulario cerrado), algo que no le pasa a D.
- La pérdida de D está en subpalabras y no es comparable con la de A, B y C.
