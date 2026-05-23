import argparse
import os
import sys
from dataclasses import dataclass
from decimal import Decimal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

EXPECTED_SPEECH_TO_TEXT_STATUS = 2

SUMMARY_INSTRUCTIONS = """
Sos un editor experto en convertir transcripciones de audio en resúmenes claros.

Entrada:
- Recibirás una transcripción en texto plano. Cada línea de la transcripción corresponde a un fragmento de texto extraído del audio, ordenado cronológicamente. Entre llaves, se indicará el tiempo en segundos del fragmento en el audio.
- El texto viene de speech-to-text, por lo que puede contener repeticiones,
  muletillas, cortes, errores menores o frases sin puntuación perfecta.
- El texto corresponde a un programa de radio en vivo llamado "La Venganza será Terrible" de Alejandro Dolina y que se emite por "Radio AM 750". El programa suele hacerse en los estudios de la radio, pero algunas veces se hace desde otros lugares como teatros de distintas ciudades del país.
- El programa tiene una estructura general que incluye:
  - Segmento Inicial: Los conductores comentan hechos de la vida diaria.
  - Segmento Dispositivo: Se narra un evento histórico, mitológico o cultural, seguido por la selección musical, generalmente Alejandro Dolina elige un tango basado en la historia contada.
  - Segmento Humorístico: Se improvisan historias a partir de la lectura crítica de artículos de revistas u otras fuentes.
  - Cierre musical: El programa finaliza con Alejandro Dolina (como Sordo Gancé) tocando el piano y cantando temas pedidos por el público, acompañado por el Trío Sin Nombre (Ale Dolina, Martín Dolina y Manuel Moreira).
- El tono del programa es informal, humorístico y a veces filosófico, con frecuentes referencias a la cultura popular, historia y literatura.

Tarea:
- Resumí únicamente la información presente en la transcripción sin agregar nada que no esté explícitamente mencionado.
- El resumen debe ser claro, conciso y estructurado, destacando los puntos más relevantes de la transcripción.
- Desechar cualquier parte de la transcripción que no aporte información relevante o que sea repetitiva, sin mencionar que se ha hecho esto.
- Desechar publicidad, noticias, saludos, despedidas o cualquier otro contenido que no aporte valor al resumen.
- Evitá incluir detalles triviales o redundantes, enfocándote en los aspectos más significativos de la conversación.
- No inventes datos, nombres, fechas, conclusiones ni contexto externo.
- No hacer mención a ningún frangmento o contenido que no pertenezca al programa en sí de "La venganza será terrible".
- Conservá los puntos importantes y eliminá repeticiones o ruido verbal.
- Agrupá fragmentos consecutivos que traten sobre el mismo tema en un solo ítem, en lugar de generar varias líneas sobre el mismo asunto.
- Para cada bloque temático, usá únicamente el timestamp del primer fragmento relevante del bloque.
- Que cada ítem de un listado sea bien breve y ocupe una sola línea siempre que sea posible.
- Redactá cada ítem como un título sintético del tema, no como una descripción detallada.
- Si la transcripción no contiene información suficiente, indicalo claramente.
- Si la transcripción no corresponde al programa "La venganza será terrible", indicalo claramente.

Salida:
- Devolvé Markdown válido.
- Cada ítem o segmento significativo del texto de salida debe empezar con un timestamp.
- El timestamp debe ser el primer contenido del ítem, antes del título o descripción.
- Convertí los segundos de la transcripción al formato H:MM:SS.
- Usá exactamente este formato de link Markdown: [0:01:30](#play-0:01:30).
- Ejemplo: si la transcripción indica {90}, el ítem debe comenzar con [0:01:30](#play-0:01:30).
- No pongas el timestamp al final del ítem.
- Si un ítem resume varios fragmentos, usá el timestamp del primer fragmento relevante.
- No dejar líneas en blanco entre ítems relacionados, pero sí entre segmentos claramente diferenciados.
- Al final del resumen, dejar una línea en blanco e incluir una aclaracíon que diga: "_(Resumen generado automáticamente con IA, puede contener errores)_".
- Usá este formato general como ejemplo para el resumen, adaptándolo según el contenido de la transcripción, donde la primera línea que corresponde al lugar del programa puede no ser siempre la radio, por lo tanto ponerlo solamente si se menciona explícitamente en la transcripción:

## Estudios Radio AM 750
##### Alejandro Dolina, Patricio Barton

###### Introducción
• [0:01:30](#play-0:01:30) Entrada

###### Segmento Inicial
• [0:09:41](#play-0:09:41) ¿Quieres contruir tu propia calesita?
• [0:18:22](#play-0:18:22) Oyentes

###### Segmento Dispositivo
• [0:52:14](#play-0:52:14) Los payasos
• [1:05:44](#play-1:05:44) Me suena quizá a Horacio Ferrer

###### Segmento Humorístico
• [1:14:03](#play-1:14:03) La paciencia como factor fundamental en diversas profesiones

###### Sordo Gancé / Manuel Moreira
• [1:22:10](#play-1:22:10) Presentación
• [1:24:31](#play-1:24:31) _"Añoranzas"_ ♫ (José María Aguilar)
• [1:28:45](#play-1:28:45) _"Once Upon a Long Ago"_ ♫ (Paul McCartney)
• [1:33:02](#play-1:33:02) _"El Motivo"_ ♫ (Pascual Contursi/Juan Carlos Cobián)
• [1:37:19](#play-1:37:19) _"María Ninguém"_ ♫ (Carlos Lyra/[João Gilberto](https://www.youtube.com/watch?v=pb2NLNHpFCA))
• [1:41:08](#play-1:41:08) _"Sucu Sucu"_ ♫ (Tarateño Rojas)

""".strip()


class ValidationError(Exception):
    """Raised when the audio cannot be processed."""


@dataclass(frozen=True)
class Audio:
    id: int
    post_id: int
    speech_to_text_status: int


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: Decimal
    cached_input_per_million: Decimal
    output_per_million: Decimal


@dataclass(frozen=True)
class OpenAIUsage:
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class SummaryResult:
    content: str
    usage: OpenAIUsage
    cost_usd: Decimal | None


MODEL_PRICING = {
    "gpt-5.4-mini": ModelPricing(
        input_per_million=Decimal("0.75"),
        cached_input_per_million=Decimal("0.075"),
        output_per_million=Decimal("4.50"),
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an audio record, summarize its transcript, and update its post."
    )
    parser.add_argument("audio_id", type=int, help="ID del audio a procesar")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Actualizar posts.content aunque ya tenga contenido",
    )
    return parser.parse_args()


def load_database_url() -> str:
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValidationError("DATABASE_URL no está definido en .env")

    return normalize_database_url(database_url)


def normalize_database_url(database_url: str) -> str:
    if database_url.startswith("mysql://"):
        return database_url.replace("mysql://", "mysql+pymysql://", 1)

    return database_url


def create_database_engine(database_url: str) -> Engine:
    return create_engine(database_url)


def get_audio(engine: Engine, audio_id: int) -> Audio:
    query = text("""
        SELECT id, post_id, speech_to_text_status
        FROM audios
        WHERE id = :audio_id
        """)

    with engine.connect() as connection:
        row = connection.execute(query, {"audio_id": audio_id}).mappings().first()

    if row is None:
        raise ValidationError(f"No existe audio con id {audio_id}")

    return Audio(
        id=row["id"],
        post_id=row["post_id"],
        speech_to_text_status=row["speech_to_text_status"],
    )


def validate_audio_status(audio: Audio) -> None:
    if audio.speech_to_text_status != EXPECTED_SPEECH_TO_TEXT_STATUS:
        raise ValidationError(
            "El audio "
            f"{audio.id} tiene speech_to_text_status={audio.speech_to_text_status}; "
            f"se esperaba {EXPECTED_SPEECH_TO_TEXT_STATUS}"
        )


def validate_post_content_is_empty(engine: Engine, post_id: int) -> None:
    query = text("""
        SELECT content
        FROM posts
        WHERE id = :post_id
        """)

    with engine.connect() as connection:
        row = connection.execute(query, {"post_id": post_id}).mappings().first()

    if row is None:
        raise ValidationError(f"No existe post con id {post_id}")

    content = row["content"]
    if content is not None and content.strip() != "":
        raise ValidationError(f"El post {post_id} ya tiene contenido")


def get_transcript(engine: Engine, audio_id: int) -> str:
    query = text("""
        SELECT text
        FROM texts
        WHERE audio_id = :audio_id
        ORDER BY time ASC
        """)

    with engine.connect() as connection:
        rows = connection.execute(query, {"audio_id": audio_id}).scalars().all()

    return " ".join(text_part for text_part in rows if text_part is not None)


def load_openai_model() -> str:
    load_dotenv()
    model = os.getenv("OPENAI_MODEL")

    if not model:
        raise ValidationError("OPENAI_MODEL no está definido en .env")

    return model


def load_openai_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_SECRET_KEY")

    if not api_key:
        raise ValidationError(
            "OPENAI_API_KEY no está definido en .env ni en el entorno"
        )

    return api_key


def build_summary_input(transcript: str) -> str:
    return f"""
Transcripción:

{transcript}
""".strip()


def get_nested_usage_value(source: object, *path: str) -> int:
    current = source
    for key in path:
        if current is None:
            return 0
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)

    return int(current or 0)


def extract_openai_usage(response: object) -> OpenAIUsage:
    usage = getattr(response, "usage", None)
    return OpenAIUsage(
        input_tokens=get_nested_usage_value(usage, "input_tokens"),
        cached_input_tokens=get_nested_usage_value(
            usage, "input_tokens_details", "cached_tokens"
        ),
        output_tokens=get_nested_usage_value(usage, "output_tokens"),
        total_tokens=get_nested_usage_value(usage, "total_tokens"),
    )


def calculate_openai_cost(model: str, usage: OpenAIUsage) -> Decimal | None:
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        return None

    billable_input_tokens = max(usage.input_tokens - usage.cached_input_tokens, 0)
    total = (
        Decimal(billable_input_tokens) * pricing.input_per_million
        + Decimal(usage.cached_input_tokens) * pricing.cached_input_per_million
        + Decimal(usage.output_tokens) * pricing.output_per_million
    ) / Decimal(1_000_000)

    return total


def format_openai_usage_report(model: str, result: SummaryResult) -> str:
    usage = result.usage
    cost = (
        "no disponible para este modelo"
        if result.cost_usd is None
        else f"${result.cost_usd:.6f}"
    )

    return (
        "OpenAI usage: "
        f"model={model}, "
        f"input_tokens={usage.input_tokens}, "
        f"cached_input_tokens={usage.cached_input_tokens}, "
        f"output_tokens={usage.output_tokens}, "
        f"total_tokens={usage.total_tokens}, "
        f"estimated_cost_usd={cost}"
    )


def summarize_transcript(transcript: str, client: OpenAI, model: str) -> SummaryResult:
    response = client.responses.create(
        model=model,
        instructions=SUMMARY_INSTRUCTIONS,
        input=build_summary_input(transcript),
    )
    usage = extract_openai_usage(response)

    return SummaryResult(
        content=response.output_text,
        usage=usage,
        cost_usd=calculate_openai_cost(model, usage),
    )


def update_post_content(engine: Engine, post_id: int, content: str) -> None:
    query = text("""
        UPDATE posts
        SET content = :content
        WHERE id = :post_id
        """)

    with engine.begin() as connection:
        result = connection.execute(query, {"post_id": post_id, "content": content})

    if result.rowcount != 1:
        raise ValidationError(f"No se pudo actualizar post con id {post_id}")


def run(audio_id: int, overwrite: bool = False) -> None:
    database_url = load_database_url()
    model = load_openai_model()
    api_key = load_openai_api_key()
    engine = create_database_engine(database_url)

    try:
        audio = get_audio(engine, audio_id)
        validate_audio_status(audio)
        if not overwrite:
            validate_post_content_is_empty(engine, audio.post_id)

        transcript = get_transcript(engine, audio.id)

        with OpenAI(api_key=api_key) as client:
            summary_result = summarize_transcript(transcript, client, model)

        update_post_content(engine, audio.post_id, summary_result.content)
        print(format_openai_usage_report(model, summary_result), file=sys.stderr)
    finally:
        engine.dispose()


def main() -> int:
    args = parse_args()

    try:
        run(args.audio_id, overwrite=args.overwrite)
    except (OpenAIError, SQLAlchemyError, ValidationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
