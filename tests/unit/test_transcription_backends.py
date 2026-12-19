from types import ModuleType, SimpleNamespace

from src.audio_transcription import transcribe_files


def test_faster_whisper_backend_preserves_segments_and_detected_language(tmp_path, monkeypatch):
    audio = tmp_path / "interview.wav"
    audio.write_bytes(b"wav")
    created = {}

    class FakeWhisperModel:
        def __init__(self, model_name, *, device, compute_type):
            created.update(model=model_name, device=device, compute_type=compute_type)

        def transcribe(self, path, **options):
            created["options"] = options
            return iter(
                [SimpleNamespace(text=" Olá, mundo! ", start=0.2, end=1.4,
                                 avg_logprob=-0.1, no_speech_prob=0.0)]
            ), SimpleNamespace(language="pt")

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", fake_module)

    segments = transcribe_files(
        [audio], model_name="small", language="pt", backend="faster-whisper",
        device="cpu", compute_type="int8",
    )

    assert created == {
        "model": "small",
        "device": "cpu",
        "compute_type": "int8",
        "options": {"language": "pt"},
    }
    assert len(segments) == 1
    assert segments[0].text == "Olá, mundo!"
    assert segments[0].language == "pt"
    assert segments[0].start_time == 0.2
    assert segments[0].end_time == 1.4


def test_pipeline_signature_changes_for_transcription_backend():
    from src.embedding_config import EmbeddingConfig
    from src.simple_dataset_pipeline import _pipeline_signature

    common = {
        "whisper_model": "base",
        "language": "en",
        "chunk_strategy": "whisper",
        "chunk_duration_sec": 30.0,
        "chunk_overlap_sec": 5.0,
        "max_chunk_text_chars": 500,
        "audio_window_duration_sec": 10.0,
        "audio_window_overlap_sec": 2.0,
        "mock_audio": False,
        "embedding_config": EmbeddingConfig(active_embeddings=frozenset({"text"})),
    }

    standard = _pipeline_signature(**common)
    faster = _pipeline_signature(**{**common, "transcription_backend": "faster-whisper"})

    assert standard != faster
