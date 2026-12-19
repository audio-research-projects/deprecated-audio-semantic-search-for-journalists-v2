# Consultar el dataset procesado en local

La UI de `deploy/vercel/web` puede consultar el dataset local sin Neon ni un
servicio de agentes. Usa el entorno Python y los modelos ya descargados.

Desde la raíz del repositorio:

```bash
# Compilar la interfaz si todavía no existe dist-web.
cd deploy/vercel
npm run build:web
cd ../..
bash scripts/run_local_search.sh
```

Abrir <http://localhost:8080>. **Reformular con IA** usa Ollama local; el modelo
predeterminado es `qwen3.8:27b`. Debe estar iniciado Ollama antes de enviar la
búsqueda. El modelo se configura con `OLLAMA_MODEL` y el servicio con
`OLLAMA_BASE_URL`.

- **Texto** consulta las transcripciones con MiniLM.
- **Audio** traduce la consulta al inglés con Vercel AI Gateway, la convierte con EmbeddingGemma 2 y busca en los
  1.201 vectores de audio ya generados; no vuelve a analizar los clips.
- **YAMNet** traduce la consulta al inglés y busca las clases AudioSet almacenadas mediante el índice invertido `indices/yamnet_inverted_index.json`.

Para traducir, configurar `AI_GATEWAY_API_KEY` o un `VERCEL_OIDC_TOKEN` vigente
en `.env`, y opcionalmente `TEXT_GENERATION_MODEL` (default: `openai/gpt-4o-mini`).
El launcher también carga `deploy/vercel/.env.local` si existe; `.env` tiene prioridad.
Con `QUERY_LANGUAGE=es`, las búsquedas de audio y YAMNet requieren acceso al
Gateway para traducir la consulta; la reformulación, el embedding y la
recuperación se ejecutan localmente.
Usar `QUERY_LANGUAGE=en` sólo cuando las consultas ya estén escritas en inglés.

El índice YAMNet del debate ya contiene los 1.201 segmentos, 172 términos y
10.677 entradas. Se validó contra las clasificaciones almacenadas y contra la
copia publicada en Neon. El valor predeterminado ahora es
`MIN_SEGMENT_DURATION_SECONDS=0`, por lo que también se incluyen los segmentos
cortos. Esto amplía los resultados de los tres índices que aplican este filtro.

Los resultados permiten reproducir clips desde el mismo servidor HTTP,
incluyendo soporte de rangos para avanzar en el audio.

`DATASET_PATH` se toma de `.env`. El encoder de texto de EmbeddingGemma debe
existir en `deploy/vercel/embeddinggemma-service/model/` (se genera con
`prepare_model.py`, según el README de ese servicio). El servidor escucha
únicamente en la máquina local y serializa las consultas para limitar memoria.

Validado con consultas reales de texto y audio, y reproducción HTTP 206 de un
clip del corpus. Los logs de la sesión actual están en `.cache/local-search.log`.
