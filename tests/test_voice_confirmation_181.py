"""Voice confirmations with scripted audio captures, decoder, playback and HTTP."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.voice import listener, stt
from src.voice.telemetry import VoiceTelemetry


LIVE_PHANTOM = ("See you next time.  See you next time.  " + "Bye.  " * 8).strip()
COMMAND = "Desligar o PS5."
QUESTION_PT = "Colocar o PS5 em repouso? Responda sim ou não."
QUESTION_EN = "Put the PS5 into rest mode? Say yes or no."
REPROMPT_PT = "Não ouvi. Responda sim ou não."
REPROMPT_EN = "I didn't catch that. Say yes or no."


def pcm(seconds=2.72):
    return np.zeros(round(seconds * listener.SAMPLE_RATE), dtype=np.int16)


class FakeWhisper:
    def __init__(self):
        self.calls = []
        self.results = []

    def transcribe(self, audio, *, language, hotwords=None, initial_prompt=None, **kwargs):
        self.calls.append((language, hotwords, initial_prompt))
        text, detected, speech_s = self.results.pop(0)
        return iter([SimpleNamespace(text=text)]), SimpleNamespace(
            language=language or detected, language_probability=0.95,
            duration_after_vad=speech_s,
        )


class FakeResponse:
    def __init__(self, frames):
        self.frames = frames

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def iter_lines(self):
        return (b"data: " + json.dumps(frame).encode() for frame in self.frames)


class WakeLoopResumed(Exception):
    pass


class FakeStream:
    read_available = 0

    def __init__(self):
        self.reads = 0

    def read(self, frames):
        self.reads += 1
        if self.reads > 26:  # 25 startup reads, then the initial wake frame
            raise WakeLoopResumed
        return np.full((frames, 1), 100, dtype=np.int16), False

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture
def voice(monkeypatch, tmp_path):
    audit = Mock()
    telem = VoiceTelemetry(audit)
    state = SimpleNamespace(
        stream=FakeStream(), whisper=FakeWhisper(), telem=telem,
        sent=[], spoken=[], replies=[], followup=Mock(),
        events=lambda name: [call.kwargs["payload"] for call in audit.log.call_args_list
                             if call.args[2] == name],
    )

    def post(_url, *, json, **_kwargs):
        state.sent.append(json)
        return FakeResponse(state.replies.pop(0))

    def run_turn():
        telem.wake()
        listener.handle_utterance(COMMAND, state.stream, state.whisper,
                                  telem=telem, stt_lang="pt")

    state.run_turn = run_turn
    monkeypatch.setattr(listener.requests, "post", post)
    monkeypatch.setattr(listener, "listen_followup", state.followup)
    monkeypatch.setattr(listener.utterance_recorder, "save", lambda *a: None)
    monkeypatch.setattr(listener, "SILENCE_FLAG", str(tmp_path / "silence"))
    monkeypatch.setattr(listener, "prepare_tts", lambda text, lang, *a, **k: (lang, text))
    monkeypatch.setattr(listener, "subprocess", SimpleNamespace(
        Popen=lambda args: state.spoken.append(args) or Mock(),
    ))
    local = Mock(side_effect=lambda phrases, lang: state.spoken.append((lang, phrases[lang])))
    state.local = local
    monkeypatch.setattr(listener, "_speak_local_phrase", local)
    return state


def reply(text=None, lang=None, status="AGENT_AWAITING_CONFIRMATION"):
    return ([{"language": lang}, {"chunk": text}] if text else []) + [
        {"done": True, "language": lang, "status_mode": status},
    ]


@pytest.mark.parametrize("question,announced,expected,answer", [
    (QUESTION_PT, "pt", "pt", "sim"),
    (QUESTION_EN, "en", "en", "yes"),
    (QUESTION_PT, "en", "pt", "sim"),  # voice overrides SSE language
    (None, "en", "en", "yes"),  # language frame available, no speech
    (None, None, "pt", "sim"),
])
def test_confirmation_uses_question_language(voice, question, announced, expected, answer):
    voice.replies.extend([reply(question, announced), reply(status="AGENT_ACTION_DONE")])
    voice.followup.return_value = (pcm(), False)
    voice.whisper.results = [(answer, "de", 0.8)]
    voice.run_turn()
    assert voice.whisper.calls == [(expected, None, None)]
    assert voice.sent[-1] == {"user_input": answer, "language": expected}
    assert voice.events("confirmation_language_forced") == [
        {"context": "followup", "duration_s": 2.72, "lang": expected},
    ]


@pytest.mark.parametrize("question,lang,first,second,expected,hotwords", [
    (QUESTION_PT, "pt", "Sabe.", "Sim.", "sim", "sim não pode cancela"),
    (QUESTION_EN, "en", "Know.", "No.", "no", "yes no cancel"),
    (QUESTION_PT, "pt", "Sabe.", "Desligar.", "Sabe.", "sim não pode cancela"),
])
def test_short_one_word_can_retry(voice, question, lang, first, second, expected, hotwords):
    voice.replies.extend([reply(question, lang), reply(status="AGENT_ACTION_DONE")])
    captured_s = listener.REC_SILENCE_S + 0.65
    voice.followup.return_value = (pcm(captured_s), False)
    # Whisper's VAD can retain the capture's entire trailing silence.
    voice.whisper.results = [(first, lang, captured_s), (second, lang, captured_s)]
    voice.run_turn()
    assert voice.whisper.calls == [(lang, None, None), (lang, hotwords, None)]
    assert voice.sent[-1]["user_input"] == expected


@pytest.mark.parametrize("text,speech_s", [
    ("Sim, pode desligar.", 0.85), ("Não quero.", 0.85), ("Não.", 0.7), ("Sabe.", 3.5),
])
def test_sentence_known_answer_and_long_clip_keep_first_pass(voice, text, speech_s):
    voice.replies.extend([reply(QUESTION_PT, "pt"), reply(status="OFFLINE")])
    voice.followup.return_value = (pcm(listener.REC_SILENCE_S + speech_s), False)
    voice.whisper.results = [(text, "pt", speech_s)]
    voice.run_turn()
    assert voice.whisper.calls == [("pt", None, None)]
    assert voice.sent[-1]["user_input"] == text


def test_two_live_phantoms_never_reach_server(voice):
    voice.replies.append(reply(QUESTION_PT, "pt"))
    voice.followup.return_value = (pcm(), False)
    voice.whisper.results = [(LIVE_PHANTOM, "en", 0.8)] * 2
    voice.run_turn()
    assert voice.sent == [{"user_input": COMMAND, "language": "pt"}]
    assert voice.followup.call_count == 2
    assert voice.local.call_count == 1
    assert voice.spoken[-1] == ("pt", REPROMPT_PT)
    assert voice.whisper.calls == [("pt", None, None)] * 2
    assert voice.events("phantom_dropped") == [{
        "context": "followup", "duration_s": 2.72, "lang": "pt",
        "text_length": len(LIVE_PHANTOM), "text": LIVE_PHANTOM[:120],
    }] * 2
    assert [event["text"] for event in voice.events("transcribed_extra")] == ["", ""]


@pytest.mark.parametrize("silence", [True, False], ids=["no-speech", "empty-transcript"])
def test_retry_window_accepts_answer_after_a_miss(voice, silence):
    voice.replies.extend([reply(QUESTION_EN, "en"), reply(status="AGENT_ACTION_DONE")])
    voice.followup.side_effect = [(None if silence else pcm(), False), (pcm(), False)]
    voice.whisper.results = ([] if silence else [("", "en", 0.0)]) + [("yes", "en", 0.8)]
    voice.run_turn()
    assert voice.sent == [{"user_input": COMMAND, "language": "pt"},
                          {"user_input": "yes", "language": "en"}]
    assert voice.followup.call_count == 2
    assert voice.local.call_count == 1
    assert voice.spoken[-1] == ("en", REPROMPT_EN)


def test_ordinary_chat_does_not_reprompt(voice):
    voice.replies.append(reply("Anything else?", "en", status="OFFLINE"))
    voice.followup.return_value = (None, False)
    voice.run_turn()
    voice.followup.assert_not_called()
    voice.local.assert_not_called()
    assert len(voice.sent) == 1


def test_wake_command_auto_detects_and_drops_phantom(voice, monkeypatch):
    wake = Mock(predict=lambda _mono: {listener.WAKE_CONFIG.lookup_key: 1.0})
    monkeypatch.setattr(listener, "WakeModel", lambda **_kwargs: wake)
    monkeypatch.setattr(listener, "WhisperModel", lambda *a, **k: voice.whisper)
    monkeypatch.setattr(listener, "VoiceTelemetry", lambda: voice.telem)
    monkeypatch.setattr(listener, "SpeakerVerifier", lambda: Mock(is_available=lambda: False))
    monkeypatch.setattr(listener, "find_macbook_mic", lambda: 0)
    monkeypatch.setattr(listener.sd, "query_devices", lambda _: {"name": "fake"})
    monkeypatch.setattr(listener, "open_mic_stream", lambda _: voice.stream)
    monkeypatch.setattr(listener, "calibrate_threshold", lambda _: None)
    monkeypatch.setattr(listener, "acknowledge_wake", lambda _: None)
    monkeypatch.setattr(listener, "record_after_wake", lambda *a, **k: (pcm(), False))
    voice.whisper.results = [(LIVE_PHANTOM, "en", 0.8)]
    with pytest.raises(WakeLoopResumed):
        listener.main()
    assert voice.whisper.calls == [(None, None, None)]
    assert voice.sent == []
    voice.local.assert_not_called()
    assert voice.events("phantom_dropped")[0]["context"] == "command"


def test_barge_in_keeps_auto_detect_and_pt_fallback(voice, monkeypatch):
    stream_and_speak = Mock(return_value=("BARGE_IN", ""))
    monkeypatch.setattr(listener, "stream_and_speak", stream_and_speak)
    monkeypatch.setattr(listener, "record_after_wake", lambda _: (pcm(), False))
    voice.whisper.results = [("strange", "de", 0.8), ("Tchau!", "pt", 0.8)]
    voice.run_turn()
    assert voice.whisper.calls == [(None, None, None), ("pt", None, None)]
    assert stream_and_speak.call_count == 1
    assert voice.events("phantom_dropped")[0]["context"] == "barge_in"
    voice.local.assert_not_called()


@pytest.mark.parametrize("text", [
    "bYE!", "See, you next time…", "Thank you for watching.", "Thanks for watching!",
    "Thank you.", "Subscribe…", "Please subscribe to the channel!",  # stock forms
    "Obrigado por assistir.", "Tchau!", "Legendas pela Comunidade Amara.org",
    "Inscreva-se…", "Inscreva-se no canal.", "Obrigado. OBRIGADO! Obrigado?", LIVE_PHANTOM,
])
def test_phantom_phrases(text):
    assert stt.is_whisper_phantom(text)


@pytest.mark.parametrize("text", [
    "tchau, Cortex", "obrigado pela ajuda", "bye, see you tomorrow at 9", "sim", "não",
    "Thank you, now turn off the PS5", "Subscribe to the chess newsletter",
    "Obrigado. Obrigado. Obrigado. Agora pode desligar.", "Check the time. Check the time.",
    "This is a longer sentence with seven words. " * 3,
])
def test_real_speech_passes(text):
    assert not stt.is_whisper_phantom(text)


def test_phantom_telemetry_redacts_before_capping(voice, monkeypatch):
    text = "Obrigado. " * 18
    redacted = "[REDACTED] " + "x" * 150
    redact = Mock(return_value=redacted)
    monkeypatch.setattr("src.voice.telemetry.redact_text", redact)
    voice.telem.wake()
    voice.telem.phantom_dropped("barge_in", 1.236, "pt", text)
    redact.assert_called_once_with(text)
    assert voice.events("phantom_dropped") == [{
        "context": "barge_in", "duration_s": 1.24, "lang": "pt",
        "text_length": len(text), "text": redacted[:120],
    }]


def test_voice_note_uses_same_phantom_filter(monkeypatch):
    import faster_whisper

    whisper = FakeWhisper()
    whisper.results = [(LIVE_PHANTOM, "en", 0.8)]
    monkeypatch.setattr(stt, "_model", whisper)
    monkeypatch.setattr(faster_whisper, "decode_audio", lambda *a, **k: pcm())
    assert stt.transcribe_file("unused") == ("", "en")
