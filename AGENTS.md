# AGENTS.md

Instrucciones para agentes Codex que trabajen en este repositorio.

## Proyecto

Este proyecto es una CLI Python pequeña. El entrypoint es `main.py`.

Objetivo actual:

1. Recibir un `audio_id`.
2. Validar registros en `audios` y `posts`.
3. Leer la transcripción desde `texts`.
4. Generar Markdown con OpenAI.
5. Guardar el Markdown en `posts.content`.
6. Reportar uso y costo estimado de OpenAI por `stderr`.

## Comandos

Usar `uv` para ejecutar todo:

```bash
uv run python main.py AUDIO_ID
uv run python main.py AUDIO_ID --overwrite
uv run pytest
```

No asumir que MySQL local está disponible. Para verificación automática,
priorizar tests unitarios con SQLite/fakes.

## Configuración

La app carga `.env` con `python-dotenv`.

Variables requeridas:

- `DATABASE_URL`
- `OPENAI_MODEL`
- `OPENAI_API_KEY` o `OPENAI_SECRET_KEY`

No imprimir, copiar ni exponer valores secretos del `.env`.

## Base de datos

Tablas y campos usados:

- `audios.id`
- `audios.post_id`
- `audios.speech_to_text_status`
- `posts.id`
- `posts.content`
- `texts.audio_id`
- `texts.time`
- `texts.text`

Reglas de negocio:

- Solo procesar audios con `speech_to_text_status == 2`.
- Por defecto, solo actualizar posts cuyo `content` esté vacío.
- Con `--overwrite`, saltar la validación inicial de `posts.content` vacío y
  reemplazar el contenido existente.
- `content` vacío significa `NULL`, `""` o solo espacios.
- La actualización final escribe el Markdown generado en `posts.content`.

## OpenAI

La integración usa el SDK oficial:

```python
client.responses.create(...)
```

El modelo viene exclusivamente de `OPENAI_MODEL`; no hardcodear defaults nuevos
en el código.

El cliente debe recibir la API key explícitamente desde `load_openai_api_key()`.

`summarize_transcript()` devuelve un `SummaryResult` con el Markdown, tokens de
uso y costo estimado. Si se agregan modelos nuevos, actualizar `MODEL_PRICING`
con precios por 1M tokens y tests correspondientes. No inventar precios: usar
la página oficial de pricing de OpenAI como fuente.

## Prompt

`SUMMARY_INSTRUCTIONS` es parte central del comportamiento.

Mantener estas reglas salvo pedido explícito:

- Markdown válido.
- El contenido debe resumir solo lo presente en la transcripción.
- Cada ítem significativo debe empezar con timestamp.
- Formato del timestamp: `[0:01:30](#play-0:01:30)`.
- Convertir segundos de la transcripción a `H:MM:SS`.
- No poner timestamps al final de los ítems.

## Tests

Agregar o actualizar tests en `tests/test_main.py` para cualquier cambio de
comportamiento.

No hacer llamadas reales a OpenAI desde tests. Usar fakes/mocks.

No depender de MySQL en tests. Usar SQLite en memoria para validar lógica SQL
compatible.

Antes de finalizar cambios de código, correr:

```bash
uv run pytest
```
