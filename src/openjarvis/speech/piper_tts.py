"""Piper TTS backend: local open-source voice synthesis via ONNX.

Requires the piper-tts package: pip install piper-tts

Piper fills the language gap left by Kokoro, which ships no German voices.
Voice IDs are Piper voice names such as ``de_DE-thorsten-high``. A voice that
is not on disk yet is downloaded once from the rhasspy/piper-voices repository
into ``<config dir>/piper_voices``. Piper bundles its own espeak-ng data, so no
system espeak-ng is needed for phonemization.
"""

from __future__ import annotations

import io
import logging
import threading
import wave
from pathlib import Path
from typing import Any, Dict, List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

_DEFAULT_VOICE_ID = "de_DE-thorsten-high"


def _default_voices_dir() -> Path:
    from openjarvis.core.paths import get_config_dir

    return Path(get_config_dir()) / "piper_voices"


def _import_piper() -> Any:
    try:
        import piper_tts
    except ImportError as exc:
        raise RuntimeError(
            "piper-tts package not installed. Install with: pip install piper-tts"
        ) from exc
    return piper_tts


@TTSRegistry.register("piper")
class PiperTTSBackend(TTSBackend):
    """Piper TTS: local voice synthesis, including German voices."""

    backend_id = "piper"

    def __init__(
        self,
        *,
        voices_dir: str = "",
        use_cuda: bool = False,
        auto_download: bool = True,
    ) -> None:
        self._voices_dir = Path(voices_dir) if voices_dir else _default_voices_dir()
        self._use_cuda = use_cuda
        self._auto_download = auto_download
        self._voices: Dict[str, Any] = {}
        self._lock = threading.RLock()

    def _model_path(self, voice_id: str) -> Path:
        return self._voices_dir / f"{voice_id}.onnx"

    def _ensure_voice(self, voice_id: str) -> Any:
        with self._lock:
            voice = self._voices.get(voice_id)
            if voice is not None:
                return voice
            piper_tts = _import_piper()
            model_path = self._model_path(voice_id)
            if not model_path.exists():
                if not self._auto_download:
                    raise RuntimeError(
                        f"Piper voice {voice_id!r} not found in {self._voices_dir}"
                    )
                from piper_tts.download_voices import download_voice

                self._voices_dir.mkdir(parents=True, exist_ok=True)
                logger.info("Downloading Piper voice %s", voice_id)
                # download_voice may resolve a renamed voice to its new name.
                current = download_voice(voice_id, self._voices_dir)
                model_path = self._model_path(current)
            voice = piper_tts.PiperVoice.load(model_path, use_cuda=self._use_cuda)
            self._voices[voice_id] = voice
            return voice

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = _DEFAULT_VOICE_ID,
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        voice_id = voice_id or _DEFAULT_VOICE_ID
        if speed <= 0:
            raise ValueError("speed must be positive")
        piper_tts = _import_piper()
        syn_config = piper_tts.SynthesisConfig(length_scale=1.0 / speed)

        with self._lock:
            voice = self._ensure_voice(voice_id)
            sample_rate = voice.config.sample_rate
            frames = b"".join(
                chunk.audio_int16_bytes
                for chunk in voice.synthesize(text, syn_config=syn_config)
            )

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(frames)

        return TTSResult(
            audio=buf.getvalue(),
            format="wav",
            voice_id=voice_id,
            sample_rate=sample_rate,
            duration_seconds=len(frames) / 2 / sample_rate,
            metadata={"backend": "piper"},
        )

    def available_voices(self) -> List[str]:
        # Curated German voices; any Piper voice name works as voice_id.
        return [
            "de_DE-thorsten-high",
            "de_DE-thorsten-medium",
            "de_DE-kerstin-medium",
            "de_DE-ramona-low",
            "de_DE-eva_k-x_low",
            "de_DE-karlsson-low",
            "de_DE-pavoque-low",
        ]

    def health(self) -> bool:
        try:
            _import_piper()
            return True
        except RuntimeError:
            return False
