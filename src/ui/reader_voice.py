"""In-memory Piper synthesis for the PDF reader."""

import logging
import wave
from io import BytesIO
from os.path import abspath, isfile
from threading import Lock, local

from src.voice.laugh_try import load_piper_voice
from src.voice.tts_config import resolve_tts_config

MAX_PASSAGE_CHARS = 250  # The reader normally sends at most 220.
MAX_VOICE_BODY_BYTES = 4096  # Includes JSON escapes for up to 250 Unicode characters.
_MODEL_LOCKS = {}
_MODEL_LOCKS_GUARD = Lock()
_PIPER_LOG_STATE = local()


def _allow_piper_record(_record):
    # Piper logs input and phonemes. Suppress records from reader synthesis
    # threads only, keeping the filter stable during concurrent requests.
    return not getattr(_PIPER_LOG_STATE, "synthesizing", False)


for _name in ("piper.voice", "piper.phoneme_ids"):
    logging.getLogger(_name).addFilter(_allow_piper_record)


class ReaderVoiceError(RuntimeError):
    """A short, safe message about the unavailable voice."""


def synthesize_passage(text: str, lang: str) -> bytes:
    # The reader always requests Piper. Resolve paths without probing both models
    # or using the listener's engine selection.
    model = abspath(resolve_tts_config(exists=lambda _: False).piper_model_for(lang))
    with _MODEL_LOCKS_GUARD:
        lock = _MODEL_LOCKS.setdefault(model, Lock())

    # Piper locks eSpeak internally. Serialize use of each cached voice as
    # well, including its first load, without assuming a reentrant voice API.
    with lock:
        try:
            if not isfile(model):
                raise FileNotFoundError
            voice = load_piper_voice(model)
            # Piper can fetch auxiliary resources for Pinyin and Arabic.
            config = voice.config
            if config.phoneme_type not in ("espeak", "text") or config.espeak_voice == "ar":
                raise ReaderVoiceError("Modelo de voz incompatível com o leitor.")

            _PIPER_LOG_STATE.synthesizing = True
            try:
                with BytesIO() as buffer:
                    with wave.open(buffer, "wb") as wav:
                        voice.synthesize_wav(text, wav)
                    return buffer.getvalue()
            finally:
                _PIPER_LOG_STATE.synthesizing = False
        except ReaderVoiceError:
            raise
        except ImportError:
            raise ReaderVoiceError("Piper indisponível.") from None
        except FileNotFoundError:
            raise ReaderVoiceError("Modelo de voz do Cortex indisponível.") from None
        except Exception:
            raise ReaderVoiceError("Não consegui gerar a voz do Cortex.") from None
