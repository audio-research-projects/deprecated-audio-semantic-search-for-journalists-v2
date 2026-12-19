# Plan de Evolución: Ejecución de CLAP e Infraestructura de Inferencia para el Stack Vercel + Neon

Para ejecutar un modelo como **CLAP (Contrastive Language-Audio Pretraining)**, que puede superar los límites
tradicionales de tamaño y cómputo de funciones serverless, conviene separar la aplicación web de la
infraestructura de inferencia pesada, o aprovechar estratégicamente la división entre su *audio encoder* y su
*text encoder*.

Considerando el stack **Vercel + Neon (`pgvector`) + Eve Agents / React**, la primera opción para inferencia
dedicada es **Google Cloud Run**, con alternativas muy competitivas como **Vercel Large Functions (Fluid
Compute)**, **Modal**, **Hugging Face Inference Endpoints** y **AWS SageMaker**.

---

## 1. Arquitectura recomendada

```text
                  Vercel
            Web App / Frontend
                    |
                    v
             Vercel Function
         (API Route / Eve Agent)
                    |
                    | HTTP Request
                    v
             Google Cloud Run
             (Docker Container)
                    |
                    v
               CLAP Model
             (PyTorch / HF)
                    |
                    v
             Audio Embedding
               [512 dims]
                    |
                    v
             Neon PostgreSQL
               + pgvector
```

La idea central es que el modelo pesado de CLAP no necesariamente se descargue ni se ejecute dentro del bundle
web de Vercel:

1. **Vercel** recibe una solicitud para analizar un audio o calcular el embedding de una consulta acústica.
2. Una **API Route** o **Tool de Eve Agent** en Vercel llama por HTTP a un servicio de inferencia
   (`CUSTOM_EMBEDDING_API_URL` en `deploy/vercel/src/embeddings.ts`).
3. **Cloud Run** ejecuta CLAP y genera el embedding normalizado de `512` dimensiones.
4. El embedding se almacena o consulta en **Neon PostgreSQL** utilizando `pgvector`.
5. La aplicación consulta los vectores para realizar búsquedas semánticas cross-modales
   (`1 - (audio_embedding <=> query_vector)`).

Esto también permite **reutilizar el mismo servicio de CLAP** desde otras aplicaciones o desde ambos despliegues
(GCP y Vercel), independientemente del frontend.

---

## 2. Una novedad importante: Vercel ahora permite funciones de hasta 5 GB

Desde junio de 2026, Vercel soporta **Large Functions de hasta 5 GB** (actualmente en beta) mediante **Fluid Compute**.

- Esto cambia sustancialmente la evaluación inicial: un modelo como CLAP (~1.7 GB de checkpoint + PyTorch CPU)
  podría empaquetarse y ejecutarse directamente en Vercel si entra dentro de los límites de memoria y CPU.
- Los proyectos nuevos tienen esta capacidad habilitada automáticamente. Para proyectos anteriores puede
  activarse configurando la variable de entorno:

  ```dotenv
  VERCEL_SUPPORT_LARGE_FUNCTIONS=1
  ```

- **Fuente:**

<https://vercel.com/changelog/vercel-functions-can-now-be-up-to-5-gb-in-package-size-7yAwSyCig0IQDXUIDistvS/eadf06d6c3>

Sin embargo, que el modelo entre en el paquete no significa que siempre sea conveniente ejecutarlo ahí: CLAP
utiliza PyTorch, procesamiento de audio y operaciones tensoriales que pueden beneficiarse considerablemente de
una GPU (especialmente en el *audio encoder*), y **Vercel Functions no ofrece GPU dedicada**.

---

## 3. Comparación de alternativas

| Plataforma | CPU | GPU | Scale to zero | Complejidad | Uso recomendado |
| --- | --- | --- | --- | --- | --- |
| **Vercel Large Functions** | Sí | No | Sí | Muy baja | Modelos pequeños/medianos en CPU y *text encoder* |
| **Google Cloud Run** | Sí | Sí (NVIDIA L4 y otras) | Sí | Baja-media | Inferencia en producción e integración con contenedores existentes |
| **Modal** | Sí | Sí | Sí | Baja | Modelos ML en Python y GPU serverless bajo demanda |
| **Hugging Face Endpoints** | Sí | Sí | Según configuración | Muy baja | Modelos alojados en Hugging Face |
| **AWS SageMaker** | Sí | Sí | Según modalidad | Media-alta | ML empresarial |
| **AWS ECS / Fargate** | Sí | No en Fargate | Mediante escalamiento | Media | Inferencia CPU en contenedores |
| **VM con GPU** | Sí | Sí | No automáticamente | Alta | Procesamiento continuo de alto volumen |

- **Cloud Run** permite utilizar GPUs **NVIDIA L4 de 24 GB** y escalar a cero (`min-instances=0`) cuando no hay
  solicitudes. Esto resulta ideal para CLAP porque evita mantener una GPU encendida permanentemente.
- **Modal** también es muy atractivo: permite desplegar funciones y clases PyTorch directamente desde Python sin
  administrar Kubernetes ni infraestructura compleja.

---

## 4. ¿Qué elegir según el caso de uso?

### Caso A: CLAP para pocas inferencias por día

- **Opción recomendada:** Probar primero **Vercel Large Functions** con CPU (`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`).
- Si el modelo carga correctamente, la memoria alcanza y la latencia es aceptable, no hace falta agregar
  infraestructura externa.
- El punto crítico a medir es el tiempo de inicialización del modelo en *cold start*.

### Caso B: CLAP para una aplicación interactiva (búsqueda periodística en vivo)

- **Opción recomendada:** Utilizar **Modal** o **Google Cloud Run** (con CPU pre-calentada o GPU).
- Mantener CLAP cargado en memoria mientras la instancia esté activa, evitando descargar los pesos y reinicializar
  el modelo en cada solicitud (tal como hace `Dockerfile.search-service`).
- Para evitar latencias elevadas por *cold starts* en demos o redacciones activas, considerar mantener
  `min-instances=1` durante el horario de uso, asumiendo ese costo fijo controlado.

### Caso C: Procesamiento masivo de miles de archivos de audio (Ingesta)

- **Opción recomendada:** Arquitectura asíncrona por lotes:

```text
Vercel
   |
   v
Cloud Storage / S3 / Vercel Blob
   |
   v
Queue
   |
   v
Cloud Run Job (GPU)
   |
   v
CLAP embeddings [512 dims]
   |
   v
Neon + pgvector
```

- En este escenario, **Cloud Run Jobs con GPU** permite ejecutar el procesamiento por lotes sin depender de la
  duración de una solicitud HTTP interactiva.

---

## 5. Optimización clave para CLAP: separar Audio Encoder y Text Encoder

CLAP tiene dos componentes principales que proyectan al mismo espacio vectorial compartido de `512` dimensiones:

- **Audio encoder (HTSAT):** convierte ventanas de audio en embeddings.
- **Text encoder (RoBERTa):** convierte consultas de texto en embeddings.

No es necesario ejecutar ambos permanentemente en el mismo lugar:

1. **Ingesta offline / batch:** Se procesan los archivos de audio **una sola vez** (localmente o mediante un
   batch con GPU en Cloud Run Jobs / Modal) usando el **audio encoder**.
2. **Almacenamiento:** Se guardan los vectores resultantes (`512` dims) en **Neon PostgreSQL (`pgvector`)**
   mediante `scripts/publish_dataset_neon.py --audio-embedding-source clap`.
3. **Consulta en tiempo real:** Cuando llega una consulta del periodista, se ejecuta **solamente el encoder de
   texto** (mucho más liviano y rápido en CPU que el audio encoder) y se buscan los vectores más cercanos en Neon
   con `pgvector`.

Esto reduce drásticamente la necesidad de GPU en tiempo real. Incluso permite ejecutar únicamente el **text
encoder de CLAP en CPU dentro de Vercel Large Functions** (o exportado a ONNX Runtime en Node/Python), dejando el
**audio encoder** en Cloud Run / Modal sólo para la ingesta de nuevos audios.

---

## 6. Orden de experimentación recomendado para este proyecto

1. **Vercel Large Functions (`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`) / Text Encoder ligero:** Comprobar si el *text
   encoder* de CLAP funciona aceptablemente en CPU dentro de Vercel sin infraestructura adicional para responder
   consultas sobre vectores ya indexados en Neon.
2. **Modal:** Si se requiere GPU bajo demanda con mínima fricción operativa desde Python.
3. **Google Cloud Run (con soporte GPU o contenedor existente):** Cuando el servicio opere como API de inferencia
   estable (`CUSTOM_EMBEDDING_API_URL`), aprovechando el `Dockerfile.search-service` que ya hornea el checkpoint
   `630k-audioset-best.pt` y sumando IAM, observabilidad y Cloud Run Jobs para lotes grandes.

> **Criterio rector:** Definir siempre si la operación requiere **procesar audio nuevo en tiempo real** o
> **consultar sobre embeddings de audio generados offline**. Esa distinción determina mucho más la arquitectura y
> el costo que el tamaño bruto del modelo.

---

## 7. Reemplazo de CLAP: EmbeddingGemma 2 (octubre 2026)

[EmbeddingGemma 2](https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/)
(`google/embeddinggemma-2`, **Apache 2.0**) es el candidato para reemplazar CLAP en este stack: un único modelo
de **740M params** que mapea texto, imagen, video y **audio** al mismo espacio vectorial de **768d**, sin
`laion-clap` ni fusión RoBERTa+HTSAT.

- **Ingesta (offline, local o batch):** `src/embeddinggemma_embeddings.py` embebe las mismas ventanas WAV que usa
  CLAP vía `sentence-transformers>=6.1` — `model.encode({"audio": path})`. Se activa con
  `EMBEDDINGS_ACTIVE=text,embeddinggemma` y se publica en Neon con `--audio-embedding-source embeddinggemma`.
- **Encoder modular:** cargando solo texto+audio (`config_kwargs={"vision_config": None}`) usa ~570M params —
  mucho más liviano que el stack CLAP (~1.7 GB).
- **MRL:** los vectores se truncan a 512/256/128 dims (`EMBEDDINGGEMMA_OUTPUT_DIMENSIONALITY`) con degradación
  mínima → menor almacenamiento en Neon.
- **Consulta (lado Vercel):** el modelo corre igual que CLAP (local, no API hosted), así que la estrategia de
  este documento aplica tal cual: servir `POST /embed {text, modality}` con el prompt `SearchQuery`. El servicio
  de referencia `deploy/vercel/embeddinggemma-service/` (FastAPI + Dockerfile para Cloud Run) ya implementa ese
  contrato; en Vercel se conecta con `AUDIO_EMBEDDING_PROVIDER=embeddinggemma` + `EMBEDDINGGEMMA_API_URL`.
- **Texto→audio sin traducción obligatoria:** a diferencia de `laion/clap-htsat-unfused` (text encoder en
  inglés), EmbeddingGemma 2 es multilingüe nativo — la traducción ES→EN deja de ser un requisito y pasa a ser
  opcional.

## 8. Ingesta desde YouTube

`scripts/ingest_youtube_neon.py` orquesta la ingesta end-to-end para el deploy de Vercel:

```text
YouTube URL(s)
   │  yt-dlp (bestaudio → .m4a, src/youtube_download.py)
   v
./youtube-audio/  (persistente → pipeline incremental)
   │  run_pipeline(): WAV 16k → Whisper → segmentos → embeddings → YAMNet → clips .opus → FAISS
   v
./dataset-youtube/ (mismo artefacto que la ingesta local)
   │  publish_processed_dataset() + publish_bundle_to_neon()
   v
Neon pgvector + Vercel Blob
```

Permite alimentar el índice con links de YouTube (`--youtube-url url1 url2 ...`) y luego consultarlos desde la
SPA/agente desplegados en Vercel.
