"""Tests for the Piper TTS backend (German voices)."""

from __future__ import annotations

import io
import sys
import types
import wave

import pytest

from openjarvis.core.registry import TTSRegistry


class _FakeChunk:
    def __init__(self, data: bytes) -> None:
        self.audio_int16_bytes = data


class _FakeVoice:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(sample_rate=16000)
        self.calls = []

    def synthesize(self, text, syn_config=None):
        self.calls.append((text, syn_config))
        yield _FakeChunk(b"\x01\x00" * 8000)
        yield _FakeChunk(b"\x02\x00" * 8000)


@pytest.fixture
def fake_piper(monkeypatch, tmp_path):
    loaded = []
    downloads = []
    voice = _FakeVoice()

    class SynthesisConfig:
        def __init__(self, length_scale=None):
            self.length_scale = length_scale

    class PiperVoice:
        @staticmethod
        def load(model_path, use_cuda=False):
            loaded.append(model_path)
            return voice

    module = types.ModuleType("piper_tts")
    module.PiperVoice = PiperVoice
    module.SynthesisConfig = SynthesisConfig
    dl = types.ModuleType("piper_tts.download_voices")

    def download_voice(name, download_dir):
        downloads.append(name)
        (download_dir / f"{name}.onnx").write_bytes(b"onnx")
        return name

    dl.download_voice = download_voice
    module.download_voices = dl
    monkeypatch.setitem(sys.modules, "piper_tts", module)
    monkeypatch.setitem(sys.modules, "piper_tts.download_voices", dl)
    return types.SimpleNamespace(
        voice=voice, loaded=loaded, downloads=downloads, dir=tmp_path
    )


def test_piper_registered():
    from openjarvis.speech.piper_tts import PiperTTSBackend

    TTSRegistry.register_value("piper", PiperTTSBackend)
    assert TTSRegistry.contains("piper")


def test_piper_synthesize_downloads_once_and_writes_wav(fake_piper):
    from openjarvis.speech.piper_tts import PiperTTSBackend

    backend = PiperTTSBackend(voices_dir=str(fake_piper.dir))
    result = backend.synthesize("Hallo", voice_id="de_DE-karlsson-low", speed=2.0)
    backend.synthesize("Nochmal", voice_id="de_DE-karlsson-low")

    assert fake_piper.downloads == ["de_DE-karlsson-low"]
    assert len(fake_piper.loaded) == 1
    assert fake_piper.voice.calls[0][1].length_scale == 0.5
    assert result.format == "wav"
    assert result.sample_rate == 16000
    assert result.duration_seconds == pytest.approx(1.0)
    with wave.open(io.BytesIO(result.audio)) as wav_file:
        assert wav_file.getframerate() == 16000
        assert wav_file.getnframes() == 16000


def test_piper_without_auto_download_reports_missing_voice(fake_piper):
    from openjarvis.speech.piper_tts import PiperTTSBackend

    backend = PiperTTSBackend(voices_dir=str(fake_piper.dir), auto_download=False)
    with pytest.raises(RuntimeError, match="not found"):
        backend.synthesize("Hallo", voice_id="de_DE-thorsten-high")


def test_piper_health_false_without_package(monkeypatch):
    from openjarvis.speech.piper_tts import PiperTTSBackend

    monkeypatch.setitem(sys.modules, "piper_tts", None)
    assert PiperTTSBackend().health() is False


def test_piper_default_voice_is_german():
    from openjarvis.speech._tts_discovery import default_voice_for

    assert default_voice_for("piper").startswith("de_DE-")
