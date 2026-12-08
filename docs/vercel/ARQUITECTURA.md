# Arquitectura de Audio Semantic Search

## Propósito

La aplicación indexa un debate de audio y permite encontrar intervenciones a partir de consultas escritas. Combina recuperación semántica de transcripciones, recuperación cruzada texto-audio y clasificación acústica; la interfaz puede reproducir el fragmento correspondiente.

## Flujo general

```mermaid
flowchart LR
  YT[Video de YouTube] --> LOCAL[Pipeline local de ingesta]
  LOCAL --> WAV[Audio normalizado y segmentado]
  WAV --> ASR[Whisper: segmentos y transcripción]
  WAV --> EG[EmbeddingGemma 2: embeddings de audio]
  WAV --> YAM[YAMNet: clases acústicas]
  ASR --> MINI[MiniLM: embeddings de texto]
  ASR --> CLIPS[Clips Opus por segmento]
  EG --> EXPORT[Publicador local]
  MINI --> EXPORT
  YAM --> EXPORT
  CLIPS --> EXPORT
  EXPORT --> DB[(Neon Postgres + pgvector)]
  EXPORT --> BLOB[(Vercel Blob privado)]
  UI[Interfaz web en Vercel] --> API[API Vercel / Eve]
  API --> DB
  API --> GW[Vercel AI Gateway]
  API --> EGAPI[Servicio HTTP de embeddings EmbeddingGemma 2]
  API --> SIGN[API de firma de clips]
  SIGN --> DB
  SIGN --> BLOB
  SIGN --> UI
```

## Componentes

### Ingesta local

El pipeline se ejecuta en la máquina local y no en Vercel. Descarga y normaliza el audio, genera segmentos y transcripción, produce los embeddings y las etiquetas acústicas, y crea un clip Opus por segmento. El conjunto publicado que se está usando contiene 1.201 segmentos del debate, 1.201 vectores de transcripción de 384 dimensiones, 1.201 vectores de audio EmbeddingGemma 2 de 768 dimensiones y 1.201 clips.

El procesamiento de EmbeddingGemma 2 recibe ventanas de audio de 10 segundos con solapamiento de 2 segundos. Si un segmento tiene varias ventanas, el pipeline promedia sus vectores y normaliza el resultado. Las transcripciones se vectorizan por separado con `sentence-transformers/all-MiniLM-L6-v2`.

### Publicación

El script `scripts/publish_dataset_neon.py` prepara y publica los registros en Neon, junto con los vectores pgvector y las publicaciones invertidas de YAMNet. Los clips se suben al store privado `audio-search-clips` de Vercel Blob. El publicador Python usa el SDK oficial de Vercel Blob y credenciales OIDC locales; no guarda un token permanente en el repositorio.

La separación lógica por `dataset_id`, la compatibilidad de espacios de embeddings y el flujo para cargar otros corpus están descritos en [MULTI_DATASET_NEON.md](MULTI_DATASET_NEON.md).

### Búsqueda y modelos

- **Índice de texto:** consultas con embeddings MiniLM de 384 dimensiones comparadas con los embeddings MiniLM de las transcripciones. El modelo de consulta debe coincidir con el de indexación.
- **Índice de audio:** la consulta se traduce al inglés mediante Vercel AI Gateway antes de generar su embedding, tanto para CLAP como para EmbeddingGemma 2. Ese vector se compara con los embeddings de los clips mediante similitud coseno.
- **Índice acústico:** búsqueda por etiquetas AudioSet/YAMNet y sus puntuaciones. La traducción de términos de sonido al inglés puede usar Vercel AI Gateway.
- **Generación y planificación textual:** el chat del agente, la reformulación en Vercel y la traducción necesaria usan Vercel AI Gateway. En Vercel, OIDC proporciona autenticación al Gateway; el modelo se configura con `TEXT_GENERATION_MODEL` (por defecto `openai/gpt-4o-mini`). La interfaz local reformula con Ollama (`OLLAMA_MODEL`, por defecto `qwen3.8:27b`) y envía las consultas reformuladas a los recuperadores locales.
- **Servicio de embeddings de consulta:** las funciones de Vercel consultan el servicio HTTP de EmbeddingGemma 2. Ese servicio utiliza el mismo prompt `SearchQuery` que la inferencia local y devuelve vectores normalizados de 768 dimensiones. Los embeddings de la transcripción siguen en MiniLM para mantener compatibilidad con el corpus ya indexado.

### Reproducción privada de audio

Neon guarda la URL privada de Blob. La API entrega a la interfaz una ruta interna que identifica dataset y segmento, no la URL del objeto. Al solicitar reproducción, una función verifica la fila en Neon, firma un enlace `GET` limitado a ese objeto y redirige al navegador. El enlace de Blob caduca a los cinco minutos; la ruta interna vuelve a emitir uno nuevo en cada solicitud. Así no se publica el objeto y el audio viaja desde Blob al navegador sin pasar el cuerpo del archivo por la función.

## Idioma y formato de EmbeddingGemma 2

En la **indexación**, el modelo recibe audio directamente (`model.encode({"audio": ruta})`), no una transcripción ni una traducción. En la **consulta**, la aplicación traduce el texto al inglés antes de codificarlo con `prompt_name="SearchQuery"`. Esto aplica tanto a la búsqueda local como a la de Vercel. La respuesta incluye la consulta traducida. No hace falta recalcular los vectores de audio del dataset.

CLAP usa la misma política de traducción. Aunque EmbeddingGemma 2 es multilingüe, Google advierte que el rendimiento puede variar entre idiomas. Se adopta la consulta en inglés como estrategia de recuperación; su mejora queda pendiente de evaluación. El servicio de embeddings sólo codifica el texto recibido; la traducción ocurre antes, en la aplicación. `QUERY_LANGUAGE=en` permite omitir la traducción cuando todas las entradas ya son inglesas. Si la traducción falla, la búsqueda informa un error en lugar de consultar silenciosamente en español.

La observación de menor rendimiento frente a CLAP no se puede atribuir sólo al idioma con los artefactos disponibles: el dataset publicado que se inspeccionó contiene embeddings de EmbeddingGemma 2, pero no contiene embeddings CLAP para comparar los mismos segmentos. También hay diferencias de modelo y de agregación: EmbeddingGemma 2 promedia varias ventanas de 10 s, mientras CLAP tiene otra receta de audio/texto. Para medir una diferencia real hay que ejecutar una evaluación pareada sobre los mismos segmentos y consultas, registrar Recall@k/MRR/nDCG, y comparar como mínimo la consulta original en español frente a su traducción al inglés con el mismo índice de audio.

## Entornos

- **Local:** ingesta y publicación; la interfaz de consulta puede ejecutarse con `bash scripts/run_local_search.sh`.
- **Vercel Preview:** aplicación, API, servicio de embeddings, Neon y Blob conectados al entorno Preview. La protección del Preview puede requerir iniciar sesión en Vercel.
- **Producción:** no se considera habilitada por este documento; requiere configuración y validación específicas antes de promover el despliegue.

## Referencias de implementación

- `src/simple_dataset_pipeline.py`: segmentos y generación de embeddings.
- `src/embeddinggemma_embeddings.py`: codificación local multimodal y prompt de consulta.
- `deploy/vercel/embeddinggemma-service/main.py`: endpoint de consulta de EmbeddingGemma 2.
- `src/neon_exporter.py` y `scripts/publish_dataset_neon.py`: publicación de datos y clips privados.
- `deploy/vercel/src/db.ts`: recuperación Neon/pgvector.
- `deploy/vercel/api/clips/[segmentId].ts`: URL firmada de reproducción.
- `deploy/vercel/src/direct-search.ts`, `deploy/vercel/api/agent-chat.ts`: búsqueda y generación a través de AI Gateway.

## Fuentes del comportamiento del modelo

- [Guía oficial de Google para EmbeddingGemma 2](https://developers.googleblog.com/embeddinggemma-2-the-developer-guide/)
- [Documentación de EmbeddingGemma 2 en Transformers](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2)
- [Vercel Blob privado](https://vercel.com/docs/vercel-blob/private-storage)
- [URLs firmadas de Vercel Blob](https://vercel.com/docs/vercel-blob/vercel-signed-urls)
