# Varios datasets en una misma app con Neon

Este documento explica cómo la app separa los datasets, qué significa el
`dataset_id` en las consultas y cómo publicar otro dataset para que aparezca en
la interfaz de Vercel.

## Qué separa `dataset_id`

Neon usa una sola base y las mismas tablas para todos los datasets:

- `datasets`: una fila de configuración y metadatos por dataset. `id` es la
  clave primaria; guarda el nombre visible (`label`), el idioma, la versión,
  los índices disponibles, el total de segmentos y si es el dataset por
  defecto.
- `audio_segments`: una fila por segmento. Su clave primaria es
  `(dataset_id, segment_id)`, y `dataset_id` referencia `datasets.id`.
- `segment_yamnet_postings`: filas invertidas por token y clase de audio; cada
  una también incluye `dataset_id` y una clave foránea al segmento de ese
  dataset.

Por eso, `dataset_id` es un **filtro lógico dentro de las consultas SQL**. Al
listar, la API devuelve las filas de `datasets`. Al buscar, primero resuelve el
dataset elegido y luego limita la consulta a ese ID:

```sql
SELECT ...
FROM audio_segments
WHERE dataset_id = $dataset_id
  AND text_embedding IS NOT NULL
ORDER BY text_embedding <=> $query_embedding
LIMIT $k;
```

La búsqueda de audio hace lo mismo con `audio_embedding`; YAMNet filtra
`segment_yamnet_postings.dataset_id` y une al segmento con ambos campos. La
consulta de un segmento o de un clip también requiere el ID del dataset. Dos
datasets pueden tener ambos un segmento `segment_id = 1`: la clave compuesta
los mantiene separados.

Esto **no crea una base, esquema ni índice vectorial físico por dataset**. Las
filas conviven en las mismas tablas. Hay un índice B-tree por `(dataset_id,
duration)` y otro por `(dataset_id, token)` para YAMNet; el esquema actual no
crea índices vectoriales HNSW/IVFFlat. La búsqueda pgvector ordena por
distancia vectorial dentro de las filas filtradas por dataset.

## Separación de los espacios de embeddings

Cada segmento tiene columnas separadas para `text_embedding` y
`audio_embedding`. Esto separa modalidades; **no separa modelos por dataset**.
La app usa la configuración global de Vercel (`TEXT_EMBEDDING_PROVIDER` y
`TEXT_EMBEDDING_MODEL` para texto; `AUDIO_EMBEDDING_PROVIDER` y
`AUDIO_EMBEDDING_MODEL` para audio). La tabla `datasets` no registra actualmente
el proveedor, nombre de modelo ni dimensión de cada índice.

Todos los datasets que se consulten con la misma configuración deben usar
embeddings compatibles por modalidad: mismo modelo, dimensión, instrucciones
de consulta y receta de normalización. Una dimensión distinta suele causar un
error al comparar vectores; dos modelos distintos con la misma dimensión pueden
devolver resultados sin error, pero las similitudes no son válidas porque sus
vectores ocupan espacios semánticos distintos.

Así que `dataset_id` evita mezclar filas y resultados, pero **no vuelve
compatibles los espacios semánticos**. Para admitir modelos diferentes por
dataset haría falta guardar la configuración de embeddings en metadatos y
seleccionar el encoder de consulta de acuerdo al dataset, o usar columnas/tablas
vectoriales separadas por modelo. Eso todavía no está implementado.

## Cómo cargar otro dataset

El mismo esquema soporta varios datasets. Para sumar uno sin reemplazar el
existente:

1. Procesá el audio localmente a un directorio de salida nuevo. Elegí los
   embeddings activos y el idioma del corpus; comprobá que el modelo de cada
   modalidad sea compatible con la configuración global que usará Vercel.
2. Validá el manifiesto y los índices locales. Confirmá que el dataset tenga
   los metadatos y vectores esperados, y que los clips existan si se habilitará
   reproducción.
3. Configurá localmente las credenciales del entorno de destino: `DATABASE_URL`
   de la base Neon donde correrá la app y credenciales OIDC de Vercel Blob para
   el store privado conectado a ese mismo entorno. No mezcles credenciales de
   Preview y Production.
4. Publicá con un `dataset_id` nuevo y estable. Por ejemplo:

   ```bash
   uv run --extra neon python scripts/publish_dataset_neon.py \
     --dataset ./dataset/entrevista-portuguesa \
     --dataset-id entrevista-portuguesa \
     --label "Entrevista en portugués" \
     --language pt \
     --audio-embedding-source embeddinggemma \
     --no-default
   ```

   El publicador aplica el esquema si falta, sube los clips privados cuando
   dispone de OIDC y `BLOB_STORE_ID`, escribe los metadatos y segmentos en Neon,
   y agrega las publicaciones YAMNet disponibles. Ajustá
   `--audio-embedding-source` al índice presente en el dataset: acepta `auto`,
   `gemini`, `embeddinggemma` o `clap`.
5. Verificá que el publicador informó el ID, cantidad de segmentos, índices
   activos, postings YAMNet y clips con URL correctos. Después comprobá
   `GET /api/datasets`: el nuevo dataset debe aparecer con su ID, etiqueta,
   idioma e índices activos.
6. En la interfaz, seleccioná el nuevo dataset y probá cada índice que declara
   como activo. Si tiene clips, probá su reproducción mediante la ruta interna
   que recibe `dataset_id`; confirmá que el navegador recibe una URL Blob
   firmada y temporal.

La app carga el catálogo desde Neon al iniciar; si sólo se agregan filas y el
esquema y los modelos ya son compatibles, no hace falta cambiar el código de la
interfaz ni desplegar otro build. El dataset debe publicarse en la base a la
que apunta el entorno de Vercel que se quiere probar. Preview y Production
pueden apuntar a bases o branches diferentes; publicar en una no carga datos en
la otra.

## Precauciones al publicar

- Usá un `dataset_id` distinto para un corpus nuevo. Reutilizar un ID existente
  **reemplaza ese dataset**: el publicador actualiza sus metadatos, borra sus
  segmentos y postings anteriores, y luego inserta los nuevos.
- Para agregar un dataset sin convertirlo en el predeterminado, usá
  `--no-default`. Sin esa opción, el nuevo dataset queda como default y los
  demás dejan de serlo. El default se usa cuando una petición no especifica
  `dataset_id`.
- El nombre visible (`--label`) no identifica al dataset. La API y la UI usan
  el ID estable para filtrar y para reproducir clips.
- Mantener un único `DATABASE_URL` y un store Blob coherentes por entorno. La
  app no copia automáticamente filas, archivos Blob ni metadatos de Preview a
  Production.

## Código relacionado

- [`deploy/vercel/db/schema.sql`](../deploy/vercel/db/schema.sql): claves,
  relaciones y los índices SQL actuales.
- [`deploy/vercel/src/db.ts`](../deploy/vercel/src/db.ts): resolución del
  dataset y filtros de búsqueda, segmento y clip.
- [`deploy/vercel/src/embeddings.ts`](../deploy/vercel/src/embeddings.ts):
  configuración global de los encoders de consulta.
- [`scripts/publish_dataset_neon.py`](../scripts/publish_dataset_neon.py): CLI
  para preparar y publicar un dataset.
- [`src/neon_exporter.py`](../src/neon_exporter.py): inserción idempotente de
  metadatos y reemplazo del contenido para un ID existente.
