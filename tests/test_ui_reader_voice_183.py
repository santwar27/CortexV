"""Exercise local reader audio without Piper, files, a browser or an audio device."""

import asyncio
import logging
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.ui import reader_voice
from src.voice import laugh_try
from tests.test_ui_pdf_reader import client, ui_app  # noqa: F401
from tests.test_ui_pdf_reader_182 import EN, PT, _node

VOICE_URL = "/ui/leitor/voz"
AUTH = {"X-Cortex-Key": "test-key-xyz"}
TEXT = "Um trecho de teste."


class StubVoice:
    config = SimpleNamespace(phoneme_type="espeak", espeak_voice="pt-br")

    def __init__(self):
        self.calls = []
        self.busy = Lock()

    def synthesize_wav(self, text, wav):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        assert self.busy.acquire(blocking=False)
        try:
            self.calls.append(text)
            logging.getLogger("piper.voice").debug("text=%s", text)
            logging.getLogger("piper.phoneme_ids").warning("phonemes=%s", text)
            wav.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x00\x00" * 4)
        finally:
            self.busy.release()


@pytest.fixture
def piper_stub(monkeypatch):
    monkeypatch.setattr(laugh_try, "_VOICES", {})
    monkeypatch.setattr(reader_voice, "isfile", Mock(return_value=True))
    load = Mock(side_effect=lambda _path: StubVoice())
    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=SimpleNamespace(load=load)))
    return load


def test_route_requires_auth_before_parsing(client, piper_stub):
    assert client.post(VOICE_URL, content=b"invalid").status_code == 401
    piper_stub.assert_not_called()


def test_route_reuses_models_and_keeps_passages_off_disk_and_out_of_logs(
    client, monkeypatch, tmp_path, piper_stub, caplog, capsys,
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CORTEX_PIPER_VOICE_PT", raising=False)
    monkeypatch.delenv("CORTEX_PIPER_VOICE_EN", raising=False)
    monkeypatch.setenv("CORTEX_TTS", "say")  # The reader independently uses Piper.
    before = set(tmp_path.rglob("*"))
    caplog.set_level(logging.DEBUG, "piper.voice")
    caplog.set_level(logging.DEBUG, "piper.phoneme_ids")

    def request(lang):
        return client.post(VOICE_URL, headers=AUTH, json={"text": TEXT, "lang": lang})

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(request, ["pt", "en"] * 6))
    for response in results:
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.headers["cache-control"] == "no-store"
        with wave.open(BytesIO(response.content)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 22050)
            assert wav.readframes(wav.getnframes()) == bytes(8)
    expected = [Path.cwd() / "data/voice/piper" / model for model in
                ("pt_BR-faber-medium.onnx", "en_GB-alba-medium.onnx")]
    assert sorted(call.args[0] for call in piper_stub.call_args_list) == sorted(map(str, expected))
    assert [laugh_try._VOICES[str(path)].calls for path in expected] == [[TEXT] * 6] * 2
    assert set(tmp_path.rglob("*")) == before
    assert not any(record.name.startswith("piper.") for record in caplog.records)
    assert TEXT not in "".join(capsys.readouterr())
    logging.getLogger("piper.voice").debug("Outside reader synthesis")
    assert caplog.messages[-1] == "Outside reader synthesis"


def test_route_uses_configured_path_and_accepts_250_unicode_characters(client, monkeypatch, piper_stub):
    monkeypatch.setenv("CORTEX_PIPER_VOICE_EN", " override.onnx ")
    text = "🌍" * 250
    response = client.post(
        VOICE_URL, headers=AUTH, content=('{"text": "' + r"\ud83c\udf0d" * 250 + '", "lang":"en"}')
    )
    assert response.status_code == 200
    path = str(Path.cwd() / "override.onnx")
    piper_stub.assert_called_once_with(path)
    assert laugh_try._VOICES[path].calls == [text]


@pytest.mark.parametrize("text,lang", [
    ("", "pt"), (" \n ", "pt"), ("x" * 251, "pt"), ("x" * 5000, "pt"),
    (TEXT, "fr"), (TEXT, ["pt"]), (2, "en"),
])
def test_route_rejects_invalid_passages_without_echoing_the_request(client, piper_stub, text, lang):
    response = client.post(VOICE_URL, headers=AUTH, json={"text": text, "lang": lang})
    assert response.status_code == 422
    assert TEXT not in response.text
    piper_stub.assert_not_called()


@pytest.mark.parametrize("error,detail", [
    ("model", "Modelo de voz do Cortex indisponível."),
    ("config", "Modelo de voz do Cortex indisponível."),
    ("import", "Piper indisponível."),
    ("synthesis", "Não consegui gerar a voz do Cortex."),
    ("incompatible", "Modelo de voz incompatível com o leitor."),
])
def test_route_returns_safe_unavailable_reason(
    client, monkeypatch, piper_stub, error, detail, caplog, capsys,
):
    if error == "model":
        reader_voice.isfile.return_value = False
    elif error == "config":
        piper_stub.side_effect = FileNotFoundError("missing model config")
    elif error == "import":
        monkeypatch.setitem(sys.modules, "piper", None)
    else:
        voice = StubVoice()
        voice.synthesize_wav = Mock(side_effect=RuntimeError(TEXT))
        piper_stub.side_effect = None
        piper_stub.return_value = voice
        if error == "incompatible":
            voice.config = SimpleNamespace(phoneme_type="pinyin", espeak_voice="")
    response = client.post(VOICE_URL, headers=AUTH, json={"text": TEXT, "lang": "pt"})
    assert response.status_code == 503
    assert response.json() == {"detail": detail}
    assert TEXT not in caplog.text + "".join(capsys.readouterr())
    if error == "incompatible":
        voice.synthesize_wav.assert_not_called()


def test_cortex_prefetches_one_passage_across_pages_and_keeps_the_same_audio_element():
    _node("""
const ui = reader({fetchVoice: async () => ({ok: true, blob: async () => ({})})});
const [pt, en] = input;
await ui.open([pt + ' Outra frase.', '', en]);
const {elements: el, audio, played, revoked, requests, spoken} = ui;
const [first, second] = ui.marks();
assert.equal(el.voice.children[0].textContent, 'Voz do Cortex');
assert.equal(el.voice.value, cortex);
ui.click('play');
assert.ok(played[0].src.startsWith('data:'));
assert.equal(played[0].gesture, true);
assert.deepEqual(requests.map(r => [r.text, r.lang]), [[pt, 'pt']]);
await ui.settle();
assert.equal(played[1].gesture, false);
assert.equal(first.attributes['aria-current'], undefined);
audio.onplaying();
assert.equal(first.attributes['aria-current'], 'true');
assert.deepEqual(requests.map(r => r.text), [pt, 'Outra frase.']);

ui.click('play');
assert.equal(el.play.textContent, 'Continuar');
assert.equal(audio.paused, true);
ui.click('play');
assert.equal(audio.paused, false);
audio.onplaying();
assert.equal(requests.length, 2);
el.speed.value = '1.5';
el.speed.fire('change');

await ui.settle();
audio.onended();
await ui.settle();
assert.deepEqual(revoked, ['blob:reader/1']);
assert.equal(played.at(-1).rate, 1.5);
assert.equal(audio.preservesPitch, true);
assert.equal(second.attributes['aria-current'], undefined);
audio.onplaying();
assert.equal(first.attributes['aria-current'], undefined);
assert.equal(second.attributes['aria-current'], 'true');
assert.deepEqual(requests.map(r => [r.text, r.lang]), [[pt, 'pt'], ['Outra frase.', 'pt'], [en, 'en']]);

await ui.settle();
audio.onended();
await ui.settle();
assert.equal(requests.length, 3, 'the next page uses its prefetched WAV');
assert.equal(el['page-number'].value, 3);
assert.equal(el.voice.value, cortex);
assert.equal(ui.marks()[0].attributes['aria-current'], undefined);
audio.onplaying();
assert.equal(ui.marks()[0].attributes['aria-current'], 'true');
audio.onended();
assert.equal(el.status.textContent, 'Leitura concluída.');
assert.equal(audio.src, undefined);
assert.deepEqual(revoked, ['blob:reader/1', 'blob:reader/2', 'blob:reader/3']);
assert.equal(played.filter(p => p.src.startsWith('data:')).length, 1);
assert.equal(spoken.length, 0);
""", [PT, EN])


def test_tap_stop_and_manual_navigation_cancel_audio_and_pending_requests():
    _node("""
const ok = {ok: true, blob: async () => ({})};
const ui = reader({fetchVoice: request => {
  if (request.text === 'Segunda frase.') {
    // A stale response can arrive even when abort races with delivery.
    return new Promise(resolve => { request.deliver = () => resolve(ok); });
  }
  return Promise.resolve(ok);
}});
await ui.open(['Primeira frase. Segunda frase. Terceira frase.', input]);
const {audio, requests, revoked, played} = ui;
const [first, , third] = ui.marks();
ui.click('play');
await ui.settle();
audio.onplaying();
const staleEnd = audio.onended;
assert.equal(requests[1].text, 'Segunda frase.');
ui.click('page-text', {target: third});
assert.equal(requests[1].signal.aborted, true);
assert.deepEqual(revoked, ['blob:reader/1']);
assert.equal(first.attributes['aria-current'], undefined);
assert.equal(played.at(-1).gesture, true);
assert.equal(requests[2].text, 'Terceira frase.');
requests[1].deliver();
staleEnd();
await ui.settle();
audio.onplaying();
assert.equal(third.attributes['aria-current'], 'true');
assert.equal(requests[3].text, input);
ui.click('stop');
assert.equal(requests[3].signal.aborted, true);
assert.equal(audio.paused, true);
assert.equal(audio.src, undefined);
assert.deepEqual(revoked, ['blob:reader/1', 'blob:reader/2']);
assert.equal(third.attributes['aria-current'], undefined);

ui.click('page-text', {target: ui.marks()[1]});
assert.equal(requests[4].text, 'Segunda frase.');
ui.click('next');
assert.equal(requests[4].signal.aborted, true);
requests[4].deliver();
await ui.settle();
assert.equal(ui.marks()[0].textContent, input);
assert.equal(audio.src, undefined);
""", EN)


def test_pause_while_first_wav_is_loading():
    _node("""
let deliver;
const ui = reader({fetchVoice: () => new Promise(resolve => { deliver = resolve; })});
await ui.open([input]);
ui.click('play');
ui.click('play');
assert.equal(ui.elements.play.textContent, 'Continuar');
deliver({ok: true, blob: async () => ({})});
await ui.settle();
assert.equal(ui.played.length, 1, 'only the silent primer has played');
assert.equal(ui.marks()[0].attributes['aria-current'], undefined);
ui.click('play');
assert.equal(ui.played.length, 2);
assert.equal(ui.requests.length, 1);
ui.audio.onplaying();
assert.equal(ui.marks()[0].attributes['aria-current'], 'true');
ui.click('stop');
""", PT)


@pytest.mark.parametrize("failure", ["503", "network", "timeout"])
def test_failed_prefetch_falls_back_once_from_the_same_passage(failure):
    _node("""
const ui = reader({fetchVoice: async request => {
  if (request.text === 'Primeira frase.') return {ok: true, blob: async () => ({})};
  if (input.failure === '503') return {ok: false, status: 503};
  if (input.failure === 'network') throw new TypeError('network');
  return {ok: true, blob: () => new Promise((_, reject) => {
    request.signal.addEventListener('abort', () => reject(new Error('timeout')));
  })};
}});
const notice = 'A voz do Cortex não respondeu; usando a voz do navegador.';
await ui.open(['Primeira frase. Segunda frase. Terceira frase.', input.en]);
const {elements: el, requests, audio, spoken} = ui;
ui.click('play');
await ui.settle();
audio.onplaying();
await ui.settle();
if (input.failure === 'timeout') {
  const [timer] = ui.timers.values();
  assert.equal(timer.delay, 4000);
  timer.fn();
  assert.equal(requests[1].signal.aborted, true);
}
assert.equal(spoken.length, 0, 'the current WAV keeps playing');
audio.onended();
await ui.settle();
assert.equal(el.status.textContent, notice);
assert.equal(spoken[0].text, 'Segunda frase.');
assert.equal(spoken[0].voice, luciana);
spoken[0].onend();
assert.equal(spoken[1].text, 'Terceira frase.');
spoken[1].onend();
assert.equal(spoken[2].text, input.en);
assert.equal(spoken[2].voice, daniel);
assert.equal(el.status.messages.filter(text => text === notice).length, 1);
assert.equal(requests.length, 2);
""", {"failure": failure, "en": EN})


def test_remembered_browser_voices_win_and_make_no_voice_requests():
    _node("""
const storage = new Map([[voiceKey, JSON.stringify({pt: 'Joana', en: 'Kate'})]]);
const ui = reader({storage});
await ui.open(input);
assert.equal(ui.elements.voice.value, 'Joana');
ui.click('play');
assert.equal(ui.spoken[0].voice, joana);
ui.spoken[0].onend();
assert.equal(ui.elements.voice.value, 'Kate');
assert.equal(ui.spoken[1].voice, kate);
ui.spoken[1].onend();
assert.equal(ui.requests.length, 0);
""", [PT, EN])
