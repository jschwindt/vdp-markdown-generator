import pytest

from sqlalchemy import create_engine, text

from main import (
    ValidationError,
    build_summary_input,
    get_audio,
    get_transcript,
    load_openai_api_key,
    load_openai_model,
    summarize_transcript,
    validate_audio_status,
    validate_post_content_is_empty,
)


def build_test_engine():
    engine = create_engine("sqlite+pysqlite:///:memory:")

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE audios (
                    id INTEGER PRIMARY KEY,
                    post_id INTEGER NOT NULL,
                    speech_to_text_status INTEGER NOT NULL
                )
                """
            )
        )
        connection.execute(
            text(
                """
                CREATE TABLE posts (
                    id INTEGER PRIMARY KEY,
                    content TEXT
                )
                """
            )
        )
        connection.execute(
            text(
                """
                CREATE TABLE texts (
                    id INTEGER PRIMARY KEY,
                    audio_id INTEGER NOT NULL,
                    time INTEGER NOT NULL,
                    text TEXT
                )
                """
            )
        )

    return engine


@pytest.fixture
def engine():
    test_engine = build_test_engine()
    try:
        yield test_engine
    finally:
        test_engine.dispose()


def test_missing_audio_aborts(engine):
    with pytest.raises(ValidationError, match="No existe audio"):
        get_audio(engine, 999)


def test_invalid_audio_status_aborts(engine):
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO audios (id, post_id, speech_to_text_status)
                VALUES (1, 10, 1)
                """
            )
        )

    audio = get_audio(engine, 1)

    with pytest.raises(ValidationError, match="speech_to_text_status=1"):
        validate_audio_status(audio)


def test_missing_post_aborts(engine):
    with pytest.raises(ValidationError, match="No existe post"):
        validate_post_content_is_empty(engine, 10)


def test_post_with_content_aborts(engine):
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO posts (id, content) VALUES (10, 'already done')")
        )

    with pytest.raises(ValidationError, match="ya tiene contenido"):
        validate_post_content_is_empty(engine, 10)


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_post_content_is_allowed(content):
    test_engine = build_test_engine()
    try:
        with test_engine.begin() as connection:
            connection.execute(
                text("INSERT INTO posts (id, content) VALUES (:id, :content)"),
                {"id": 10, "content": content},
            )

        validate_post_content_is_empty(test_engine, 10)
    finally:
        test_engine.dispose()


def test_transcript_is_joined_in_time_order(engine):
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO texts (audio_id, time, text)
                VALUES
                    (1, 20, 'mundo'),
                    (1, 10, 'hola'),
                    (2, 10, 'ignorado')
                """
            )
        )

    assert get_transcript(engine, 1) == "hola mundo"


def test_build_summary_input_wraps_transcript():
    assert build_summary_input("hola mundo") == "Transcripción:\n\nhola mundo"


def test_load_openai_model_reads_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")

    assert load_openai_model() == "gpt-test"


def test_load_openai_model_requires_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("main.load_dotenv", lambda: None)

    with pytest.raises(ValidationError, match="OPENAI_MODEL"):
        load_openai_model()


def test_load_openai_api_key_reads_standard_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "standard-key")
    monkeypatch.setenv("OPENAI_SECRET_KEY", "legacy-key")

    assert load_openai_api_key() == "standard-key"


def test_load_openai_api_key_reads_legacy_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_SECRET_KEY", "legacy-key")

    assert load_openai_api_key() == "legacy-key"


def test_load_openai_api_key_requires_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_SECRET_KEY", raising=False)
    monkeypatch.setattr("main.load_dotenv", lambda: None)

    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        load_openai_api_key()


def test_summarize_transcript_calls_openai_responses_api():
    class FakeResponse:
        output_text = "# Resumen\n\nTexto resumido"

    class FakeResponses:
        def __init__(self):
            self.request = None

        def create(self, **kwargs):
            self.request = kwargs
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    client = FakeClient()

    summary = summarize_transcript("transcripción completa", client, "gpt-test")

    assert summary == "# Resumen\n\nTexto resumido"
    assert client.responses.request["model"] == "gpt-test"
    assert "Sos un editor experto" in client.responses.request["instructions"]
    assert client.responses.request["input"] == (
        "Transcripción:\n\ntranscripción completa"
    )
