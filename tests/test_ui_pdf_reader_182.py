"""Exercise the PDF upload and the actual reader script with offline doubles."""

import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from src.core import pdf_runner
from src.tools import ocr
from src.ui.pdf_reader import MAX_OCR_PAGES
from tests.test_pdf_layout_read import WORDS, _pdf, _run
from tests.test_ui_pdf_reader import EXTRACT, HEADERS, client, ui_app  # noqa: F401

SCRIPT = Path(__file__).resolve().parents[1] / "src/ui/static/pdf-reader.js"
PT = "O leitor pode acompanhar o texto enquanto ele ouve."
EN = "The reader can follow the text while they listen."


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CORTEX_OCR", "1")
    monkeypatch.setattr(ocr, "available", lambda: False)
    monkeypatch.setattr(pdf_runner, "run_tool", lambda *_args: pytest.fail("Real runner forbidden"))


def _upload(client, path):
    return client.post(EXTRACT, headers=HEADERS, content=Path(path).read_bytes())


def _scan(path, count):
    writer = PdfWriter()
    image = DecodedStreamObject()
    image.set_data(b"\x00")
    for key, value in {
        "/Type": NameObject("/XObject"), "/Subtype": NameObject("/Image"),
        "/Width": NumberObject(1), "/Height": NumberObject(1),
        "/BitsPerComponent": NumberObject(8), "/ColorSpace": NameObject("/DeviceGray"),
    }.items():
        image[NameObject(key)] = value
    image_ref = writer._add_object(image)
    for _ in range(count):
        page = writer.add_blank_page(width=100, height=100)
        page["/Resources"][NameObject("/XObject")] = DictionaryObject({NameObject("/Im0"): image_ref})
        stream = DecodedStreamObject()
        stream.set_data(b"q 100 0 0 100 0 0 cm /Im0 Do Q")
        page.replace_contents(stream)
    writer.write(path)
    return path


def _private_upload(path):
    path = Path(path)
    assert path.read_bytes().startswith(b"%PDF-")
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    return path


def test_ocr_helper_reads_only_requested_one_based_pages(monkeypatch):
    document = object()
    quartz = SimpleNamespace(CGPDFDocumentCreateWithURL=Mock(return_value=document))
    vision = SimpleNamespace()
    foundation = SimpleNamespace(NSURL=SimpleNamespace(fileURLWithPath_=str))
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "Vision", vision)
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    monkeypatch.setattr(ocr, "available", lambda: True)
    read = Mock(side_effect=["page two", RuntimeError("render failed"), "page nine"])
    monkeypatch.setattr(ocr, "_pdf_page_text", read)
    assert ocr.ocr_pdf_pages("upload.pdf", [2, 5, 9]) == {2: "page two", 9: "page nine"}
    quartz.CGPDFDocumentCreateWithURL.assert_called_once_with("upload.pdf")
    assert [args for args, _ in read.call_args_list] == [
        (quartz, vision, document, number) for number in (2, 5, 9)
    ]


def test_scan_uses_ocr_with_a_notice_a_cap_and_original_page_numbers(client, tmp_path, monkeypatch):
    path = _scan(tmp_path / "scan.pdf", MAX_OCR_PAGES + 2)
    uploads = []

    def recognise(path, numbers):
        uploads.append(_private_upload(path))
        assert numbers == list(range(1, MAX_OCR_PAGES + 1))
        return {number: f"Texto da pagina {number}." for number in numbers if number != 2}

    monkeypatch.setattr(ocr, "ocr_pdf_pages", recognise)
    response = _upload(client, path)
    assert response.status_code == 200
    data = response.json()
    assert data["pages"] == [
        "" if number == 2 or number > MAX_OCR_PAGES else f"Texto da pagina {number}."
        for number in range(1, MAX_OCR_PAGES + 3)
    ]
    assert data["ocr_pages"] == [number for number in range(1, MAX_OCR_PAGES + 1) if number != 2]
    assert data["ocr_skipped_pages"] == [MAX_OCR_PAGES + 1, MAX_OCR_PAGES + 2]
    assert data["ocr_notice"] == "Texto reconhecido por OCR no dispositivo. Pode conter erros de reconhecimento."
    assert not uploads[0].parent.exists()
    _node("""
const ui = reader();
await ui.open(input.pages, {data: input});
assert.equal(ui.marks()[0].textContent, 'Texto da pagina 1.');
const notice = ui.elements['document-details'].textContent;
assert.ok(notice.includes(input.ocr_notice));
assert.ok(notice.includes('Páginas com texto reconhecido: ' + input.ocr_pages.join(', ') + '.'));
assert.ok(notice.includes('Páginas não lidas pelo OCR: ' + input.ocr_skipped_pages.join(', ') + '.'));
assert.ok(notice.includes('Páginas sem texto legível: 2.'));
""", data)


def test_image_only_with_ocr_disabled_keeps_current_422(client, tmp_path, monkeypatch):
    path = _scan(tmp_path / "scan.pdf", 1)
    monkeypatch.setenv("CORTEX_OCR", "0")
    recognise = Mock()
    monkeypatch.setattr(ocr, "ocr_pdf_pages", recognise)
    response = _upload(client, path)
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "O PDF não tem texto selecionável. Se for digitalizado, aplique OCR antes de abrir."
    )
    recognise.assert_not_called()


def test_ocr_exception_removes_the_private_upload(client, tmp_path, monkeypatch):
    uploads = []

    def fail(path, _numbers):
        uploads.append(_private_upload(path))
        raise RuntimeError("test failure")

    monkeypatch.setattr(ocr, "ocr_pdf_pages", fail)
    response = _upload(client, _scan(tmp_path / "scan.pdf", MAX_OCR_PAGES + 1))
    assert response.status_code == 422
    assert f"Páginas não lidas pelo OCR: {MAX_OCR_PAGES + 1}." in response.json()["detail"]
    assert len(uploads) == 1 and not uploads[0].parent.exists()


@pytest.mark.parametrize("mostly_thin", [True, False])
def test_ocr_uses_blank_pages_and_replaces_thin_layers_only_when_it_reads_more(
    client, tmp_path, monkeypatch, mostly_thin,
):
    raw = ["barcode", PT, "", "short" if mostly_thin else EN]
    recognise = Mock(return_value={1: EN, 3: PT, 4: "no"})
    monkeypatch.setattr(ocr, "ocr_pdf_pages", recognise)
    response = _upload(client, _pdf(tmp_path / "mixed.pdf", *raw))
    assert response.status_code == 200
    assert recognise.call_args.args[1] == ([1, 3, 4] if mostly_thin else [3])
    data = response.json()
    assert data["pages"] == [EN if mostly_thin else raw[0], PT, PT, raw[3]]
    assert data["ocr_pages"] == ([1, 3] if mostly_thin else [3])


@pytest.mark.parametrize("runner_fails", [False, True])
def test_poppler_rule_joins_layout_spacing_and_cleans_both_scratch_paths(
    client, tmp_path, monkeypatch, runner_fails,
):
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
    raw = " ".join(WORDS[5:])
    layout = "\t     ".join(WORDS)  # Exactly 5% of distinct words are missing in the text layer.
    staged_paths = []
    upload_paths = []
    stage = pdf_runner.PdfJob.stage

    def capture_upload(job, paths):
        upload_paths.append(_private_upload(paths[0]))
        return stage(job, paths)

    def run(job, tool, args):
        assert tool == "pdftotext"
        assert args[:9] == ["-layout", "-enc", "UTF-8", "-eol", "unix", "-f", "1", "-l", "2"]
        staged_paths.append(Path(args[9]))
        assert staged_paths[-1].parent == job.input_dir
        if runner_fails:
            raise RuntimeError("test failure")
        return _run(layout, "")

    monkeypatch.setattr(pdf_runner.PdfJob, "stage", capture_upload)
    monkeypatch.setattr(pdf_runner, "run_tool", run)
    response = _upload(client, _pdf(tmp_path / "broken.pdf", raw, ""))
    assert response.status_code == 200
    assert response.json()["pages"] == [raw if runner_fails else " ".join(WORDS), ""]
    assert len(upload_paths) == len(staged_paths) == 1
    assert not upload_paths[0].parent.exists()
    assert not staged_paths[0].parent.parent.exists()


def test_poppler_and_ocr_can_supply_different_pages(client, tmp_path, monkeypatch):
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
    monkeypatch.setattr(ocr, "ocr_pdf_pages", Mock(return_value={2: PT}))
    monkeypatch.setattr(pdf_runner, "run_tool", Mock(return_value=_run(" ".join(WORDS), "")))
    path = _pdf(tmp_path / "mixed.pdf", " ".join(WORDS[5:]), "")
    data = _upload(client, path).json()
    assert data["pages"] == [" ".join(WORDS), PT]
    assert data["ocr_pages"] == [2]


def test_wrapped_pdf_is_rendered_and_read_as_whole_sentences(client, tmp_path):
    path = Path(_pdf(
        tmp_path / "wrapped.pdf",
        "A leitura ajuda a manter a atencao no texto quando o\ndocumento e longo.\n"
        "A segunda frase termina aqui.\n \nAgora a pessoa vira e a pa-\ngina seguinte comeca.",
        "The reader can follow the text while the voice reads\nthe whole sentence.\n"
        "Listening helps the reader stay with\nthe text.",
    ))
    # Give Helvetica a single-byte accented character without changing PDF offsets.
    path.write_bytes(path.read_bytes().replace(b"pa-", b"p\xe1-"))
    response = _upload(client, path)
    assert response.status_code == 200
    _node(r"""
const ui = reader();
await ui.open(input);
const pt = ui.marks().map(mark => mark.textContent);
assert.deepEqual(pt, [
  'A leitura ajuda a manter a atencao no texto quando o documento e longo.',
  'A segunda frase termina aqui.',
  'Agora a pessoa vira e a página seguinte comeca.',
]);
assert.ok(ui.elements['page-text'].textContent.includes('aqui.\n\nAgora'));
assert.equal(ui.elements['page-text'].textContent, input[0]);
ui.click('next');
assert.deepEqual(ui.marks().map(mark => mark.textContent), [
  'The reader can follow the text while the voice reads the whole sentence.',
  'Listening helps the reader stay with the text.',
]);
""", response.json()["pages"])


NODE = r"""
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[2], 'utf8');
const vm = require('node:vm');
const pagesKey = 'cortex.pdf-reader.pages';
const voiceKey = 'cortex.pdf-reader.voices';
const speedKey = 'cortex.pdf-reader.speed';
const cortex = 'cortex:piper';
const voice = (name, lang, localService = true) => ({name, lang, localService, voiceURI: name});
const eddy = voice('Eddy (Portuguese (Brazil))', 'pt-BR');
const luciana = voice('Luciana', 'pt-BR');
const joana = voice('Joana', 'pt-BR');
const daniel = Object.assign(voice('Daniel', 'en-GB'), {default: true});
const kate = voice('Kate', 'en-GB');
const fred = voice('Fred', 'en-GB');
const measuredOrder = [eddy, joana, daniel, fred, luciana, kate];

class Element {
  constructor() {
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.handlers = {};
    this.value = '';
    this.disabled = false;
    this.validity = {valid: true};
  }
  get textContent() { return this.children.map(child => child.textContent ?? child).join(''); }
  set textContent(value) { this.children = [value]; this.messages?.push(value); }
  append(...children) {
    this.children.push(...children.flatMap(child => child.fragment ? child.children : [child]));
  }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  add(option) { this.append(option); }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  scrollIntoView() {}
  addEventListener(name, fn) { this.handlers[name] = fn; }
  fire(name, detail = {}) { return this.handlers[name]?.({target: this, preventDefault() {}, ...detail}); }
}

function reader({voiceList = measuredOrder, storage = new Map(), blocked = false,
                 fetchVoice = async () => ({ok: false, status: 503})} = {}) {
  const elements = {};
  const document = {
    getElementById: id => elements[id] ??= new Element(),
    createDocumentFragment: () => Object.assign(new Element(), {fragment: true}),
    createElement: () => new Element(),
  };
  const speed = document.getElementById('speed');
  speed.value = '1';
  speed.options = ['0.75', '1', '1.25', '1.5', '2'].map(value => ({value}));
  const spoken = [], events = [];
  const audio = document.getElementById('reader-audio');
  const played = [], revoked = [], requests = [], timers = new Map();
  document.getElementById('status').messages = [];
  let gesture = false, unlocked = false, objectUrls = 0, timerId = 0;
  Object.assign(audio, {
    play() {
      if (this.src.startsWith('data:audio/wav;base64,')) {
        assert.ok(gesture, 'the audio element must be unlocked during a gesture');
        const wav = Buffer.from(this.src.split(',')[1], 'base64');
        assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
        assert.equal(wav.length, wav.readUInt32LE(4) + 8);
        assert.equal(wav.length, wav.readUInt32LE(40) + 44);
        assert.ok(wav.subarray(44).every(sample => sample === 0));
        unlocked = true;
      } else {
        assert.ok(unlocked, 'the same audio element must play the later WAVs');
      }
      played.push({src: this.src, rate: this.playbackRate, gesture});
      this.paused = false;
      return Promise.resolve();
    },
    pause() { this.paused = true; },
    removeAttribute(name) { delete this[name]; },
    load() {},
  });
  const selection = {isCollapsed: true};
  const speech = {
    getVoices: () => voiceList,
    addEventListener(name, fn) { this[name] = fn; },
    speak(utterance) { spoken.push(utterance); events.push(utterance.text); utterance.onstart(); },
    cancel() { events.push('cancel'); spoken.at(-1)?.onend(); },
    pause() { this.paused = true; },
    resume() { this.paused = false; },
  };
  let response;
  const window = {
    get localStorage() {
      if (blocked === 'getter') throw new Error('SecurityError');
      return {
        getItem(key) { if (blocked) throw new Error('SecurityError'); return storage.get(key) ?? null; },
        setItem(key, value) { if (blocked) throw new Error('QuotaExceededError'); storage.set(key, value); },
      };
    },
    speechSynthesis: speech,
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
    getSelection: () => selection,
    addEventListener() {},
    scrollTo() {},
  };
  class Option {
    constructor(text, value) { this.textContent = text; this.value = value; }
  }
  vm.runInNewContext(source, {
    document, window, Option, AbortController, TextEncoder,
    URL: {
      createObjectURL: () => `blob:reader/${++objectUrls}`,
      revokeObjectURL: url => revoked.push(url),
    },
    setTimeout(fn, delay) { const id = ++timerId; timers.set(id, {fn, delay}); return id; },
    clearTimeout: id => timers.delete(id),
    fetch: async (url, options) => {
      if (url === '/ui/leitor/pdf') return {ok: true, json: async () => response};
      assert.equal(url, '/ui/leitor/voz');
      const request = {...JSON.parse(options.body), signal: options.signal};
      requests.push(request);
      return fetchVoice(request);
    },
  });
  function activate(id, event, detail) {
    gesture = true;
    try { return elements[id].fire(event, detail); }
    finally { gesture = false; }
  }
  return {
    elements, storage, spoken, events, selection, speech, audio, played, revoked, requests, timers,
    settle: () => new Promise(resolve => setImmediate(resolve)),
    marks: () => elements['page-text'].children.filter(child => child.className === 'passage'),
    click: (id, detail) => activate(id, 'click', detail),
    keydown: (id, detail) => activate(id, 'keydown', detail),
    async open(pages, {name = 'Sample.pdf', size = 123, data = {pages}} = {}) {
      response = data;
      elements['pdf-file'].files = [{name, size}];
      await elements['pdf-file'].fire('change');
    },
  };
}
"""


def _node(code, data=None):
    command = NODE + "\nconst input = " + json.dumps(data) + ";\n"
    command += "(async () => {\n" + code + "\n})().catch(error => { console.error(error); process.exitCode = 1; });"
    result = subprocess.run(
        ["node", "-", str(SCRIPT)], input=command,
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_page_language_defaults_fallbacks_and_automatic_voice_switch():
    _node("""
const ui = reader();
const [pt, en] = input;
await ui.open(['One two three.', pt, en, 'Um dois três.', 'de o the and', 'One snowy hillside alone.']);
const {elements: el, spoken} = ui;
assert.equal(el['page-text'].lang, 'pt');
assert.equal(el.voice.value, cortex);
ui.click('next');
assert.equal(el['page-text'].lang, 'pt');
ui.click('play');
await ui.settle();
assert.equal(spoken.at(-1).voice, luciana);
spoken.at(-1).onend();
assert.equal(el['page-text'].lang, 'en');
assert.equal(el.voice.value, cortex);
assert.equal(spoken.at(-1).voice, daniel);
assert.equal(spoken.at(-1).text, en);
for (let i = 0; i < 3; i++) {
  ui.click('next');
  assert.equal(el['page-text'].lang, 'en');
  assert.equal(el.voice.value, cortex);
}
const fallback = reader({voiceList: [eddy, voice('Cloud', 'pt-BR', false), joana, fred, kate]});
await fallback.open([pt, en]);
assert.equal(fallback.elements.voice.value, cortex);
fallback.click('play');
await fallback.settle();
assert.equal(fallback.spoken.at(-1).voice, joana);
assert.ok(fallback.elements.voice.children.some(option => option.value === eddy.voiceURI));
assert.ok(!fallback.elements.voice.children.some(option => option.value === 'Cloud'));
fallback.spoken.at(-1).onend();
assert.equal(fallback.spoken.at(-1).voice, kate);
const base = reader({voiceList: [eddy, voice('Inês', 'pt-PT'), fred, voice('Samantha', 'en-US')]});
await base.open([pt, en]);
base.click('play');
await base.settle();
assert.equal(base.spoken.at(-1).voice.name, 'Inês');
base.spoken.at(-1).onend();
assert.equal(base.spoken.at(-1).voice.name, 'Samantha');
const named = reader({voiceList: [joana, voice('Luciana', 'pt')]});
await named.open([pt]);
named.click('play');
await named.settle();
assert.equal(named.spoken.at(-1).voice.name, 'Luciana');
const noveltyOnly = reader({voiceList: [eddy, fred]});
await noveltyOnly.open([pt]);
assert.equal(noveltyOnly.elements.voice.value, cortex);
assert.equal(noveltyOnly.elements.play.disabled, false);
noveltyOnly.click('play');
await noveltyOnly.settle();
assert.equal(noveltyOnly.spoken.length, 0);
assert.match(noveltyOnly.elements.status.textContent, /não há uma voz local/);
""", [PT, EN])


def test_voice_and_speed_preferences_are_live_and_remembered_per_language():
    _node("""
const ui = reader();
const [pt, en] = input;
await ui.open([pt + ' ' + pt, en]);
const {elements: el, spoken} = ui;
el.voice.value = luciana.voiceURI;
el.voice.fire('change');
ui.click('play');
assert.equal(el.voice.disabled, false);
assert.equal(el.speed.disabled, false);
el.voice.value = eddy.voiceURI;
el.voice.fire('change');
el.speed.value = '1.5';
el.speed.fire('change');
assert.equal(spoken[0].voice, luciana);
assert.equal(spoken[0].rate, 1);
spoken[0].onend();
assert.equal(spoken[1].voice, eddy);
assert.equal(spoken[1].rate, 1.5);
spoken[1].onend();
assert.equal(el.voice.value, cortex);
el.voice.value = 'Kate';
el.voice.fire('change');
assert.deepEqual(JSON.parse(ui.storage.get(voiceKey)), {pt: eddy.voiceURI, en: 'Kate'});
assert.equal(JSON.parse(ui.storage.get(speedKey)), '1.5');
const reopened = reader({storage: ui.storage});
await reopened.open([pt, en], {name: 'Next.pdf'});
assert.equal(reopened.elements.speed.value, '1.5');
assert.equal(reopened.elements.voice.value, eddy.voiceURI);
reopened.click('next');
assert.equal(reopened.elements.voice.value, 'Kate');
""", [PT, EN])


def test_storage_failures_leave_defaults_and_playback_working():
    _node("""
for (const blocked of ['getter', true]) {
  const ui = reader({blocked});
  await ui.open(input);
  assert.equal(ui.elements.voice.value, cortex);
  assert.equal(ui.elements.speed.value, '1');
  ui.elements.speed.value = '1.25';
  ui.elements.speed.fire('change');
  ui.click('next');
  assert.equal(ui.elements.voice.value, cortex);
  ui.elements.voice.value = daniel.voiceURI;
  ui.elements.voice.fire('change');
  ui.click('play');
  assert.equal(ui.spoken[0].voice, daniel);
  assert.equal(ui.spoken[0].rate, 1.25);
}
""", [PT, EN])


def test_last_page_resume_size_page_count_and_least_recently_used_limit():
    _node(r"""
const original = reader();
const pages = Array(12).fill(input[0]);
const file = {name: 'Private title.pdf', size: 4096};
await original.open(pages, file);
original.elements['page-number'].value = '12';
original.elements['page-number'].fire('change');
const saved = original.storage.get(pagesKey);
assert.match(saved, /^\[\["[a-f0-9]{16}",12,0\]\]$/);
const reopened = reader({storage: original.storage});
await reopened.open(pages, file);
assert.equal(reopened.elements['page-number'].value, 12);
assert.equal(reopened.elements.status.textContent, 'Continuando da página 12.');
reopened.speech.voiceschanged();
assert.equal(reopened.elements.status.textContent, 'Continuando da página 12.');
reopened.click('first');
assert.equal(reopened.elements['page-number'].value, 1);
await reopened.open(pages, {...file, size: 4097});
assert.equal(reopened.elements['page-number'].value, 1);
assert.equal(reopened.elements.status.textContent, '');
await reopened.open(pages.slice(1), file);
assert.equal(reopened.elements.status.textContent, '');

// A blank cover: a new file opens on its first page with text (as before 182).
const cover = reader();
await cover.open(['', '', input[0]], {name: 'Cover.pdf', size: 10});
assert.equal(cover.elements['page-number'].value, 3);
assert.ok(!cover.elements.play.disabled, 'the first page with text can be played');

const capped = reader();
for (let i = 0; i < 50; i++) await capped.open(pages, {name: 'File ' + i});
const entries = JSON.parse(capped.storage.get(pagesKey));
await capped.open(pages, {name: 'File 0'});
await capped.open(pages, {name: 'File 50'});
const after = JSON.parse(capped.storage.get(pagesKey));
assert.equal(after.length, 50);
assert.ok(after.some(([key]) => key === entries[0][0]), 'recently reopened file stays');
assert.ok(!after.some(([key]) => key === entries[1][0]), 'oldest file is evicted');
""", [PT])


def test_click_restart_selection_keyboard_and_utterance_length():
    _node("""
const ui = reader();
const long = 'Longo ' + 'longo '.repeat(39) + 'final.';
const text = 'Frase um. Frase dois. Frase três. Frase quatro. Frase cinco. ' + long;
await ui.open([text]);
const marks = ui.marks();
ui.elements.voice.value = luciana.voiceURI;
ui.elements.voice.fire('change');
assert.equal(ui.elements['page-text'].textContent, text);
assert.ok(marks.length > 6);
assert.ok(marks.every(mark => [...mark.textContent].length <= 220));
ui.selection.isCollapsed = false;
ui.click('page-text', {target: marks[4]});
assert.deepEqual(ui.events, []);
ui.selection.isCollapsed = true;
ui.click('page-text', {target: marks[4]});
assert.deepEqual(ui.events, ['Frase cinco.']);
assert.equal(marks[4].attributes['aria-current'], 'true');
ui.click('page-text', {target: marks[1]});
assert.deepEqual(ui.events.slice(1), ['cancel', 'Frase dois.']);
assert.equal(marks[4].attributes['aria-current'], undefined);
assert.equal(marks[1].attributes['aria-current'], 'true');
assert.equal(marks[0].tabIndex, 0);
ui.keydown('page-text', {key: 'Enter', target: marks[3]});
assert.deepEqual(ui.events.slice(-2), ['cancel', 'Frase quatro.']);
""")
