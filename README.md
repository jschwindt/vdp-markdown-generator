# VDP Markdown Generator

CLI en Python para generar el contenido Markdown de un post a partir de la
transcripción de un audio.

El script toma un `audio_id`, valida que el audio esté listo para procesar,
genera un resumen con OpenAI y actualiza el campo `posts.content` del post
asociado.

## Requisitos

- Python compatible con el proyecto (`requires-python = ">=3.14"`).
- `uv` instalado.
- Acceso a la base de datos indicada por `DATABASE_URL`.
- Una API key de OpenAI.

## Configuración

Crear o actualizar `.env` en la raíz del proyecto:

```env
DATABASE_URL=mysql://user:password@localhost:3306/database_name
OPENAI_MODEL=gpt-5.4-mini
OPENAI_API_KEY=sk-...
```

También se acepta `OPENAI_SECRET_KEY` como alternativa a `OPENAI_API_KEY`.

`DATABASE_URL` puede usar `mysql://`; la aplicación lo normaliza internamente a
`mysql+pymysql://` para SQLAlchemy.

## Uso

```bash
uv run python main.py AUDIO_ID
```

Ejemplo:

```bash
uv run python main.py 123
```

Para regenerar y reemplazar el contenido de un post que ya tiene
`posts.content`, usar:

```bash
uv run python main.py 123 --overwrite
```

Si el proceso termina correctamente, no imprime el Markdown. El resultado queda
guardado en `posts.content` para el `post_id` asociado al audio.

## Validaciones

Antes de llamar a OpenAI, el script verifica:

- Que exista `audios.id = AUDIO_ID`.
- Que `audios.speech_to_text_status` sea `2`.
- Que exista `posts.id = audios.post_id`.
- Que `posts.content` esté vacío.

Para `posts.content`, vacío significa `NULL`, cadena vacía o solo espacios.

Con `--overwrite`, se omite la validación inicial de `posts.content` vacío y el
campo se reemplaza con el Markdown nuevo.

Si alguna validación falla, el proceso aborta y escribe el error en `stderr`.

## Flujo de procesamiento

1. Carga `.env`.
2. Conecta a la base de datos.
3. Busca y valida el audio.
4. Busca y valida el post asociado.
5. Lee `texts.text` para el `audio_id`, ordenado por `texts.time ASC`.
6. Concatena la transcripción.
7. Envía la transcripción a OpenAI usando el modelo indicado por
   `OPENAI_MODEL`.
8. Actualiza `posts.content` con el Markdown generado.

## Formato esperado del resumen

El prompt interno pide Markdown estructurado para el programa
`La venganza será terrible`.

Cada ítem significativo debe comenzar con un timestamp en formato:

```md
• [0:01:30](#play-0:01:30) Entrada
```

El timestamp se obtiene convirtiendo los segundos de la transcripción a
`H:MM:SS`.

## Tests

```bash
uv run pytest
```

Los tests usan SQLite en memoria y clientes fake para OpenAI; no hacen llamadas
reales a la API ni requieren MySQL.
