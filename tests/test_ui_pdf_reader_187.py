"""Exercise sentence-level PDF bookmarks with offline reader doubles."""

import pytest

from tests.test_ui_pdf_reader_182 import _node


PAGES = [
    "Página de abertura.",
    "Primeira frase. Segunda frase. Terceira frase. Quarta frase. Quinta frase.",
    "Página final.",
]


@pytest.mark.parametrize("voice", ["cortex", "browser"])
def test_reopen_resumes_the_third_passage_without_playing(voice):
    _node("""
const browser = input.voice === 'browser';
const storage = new Map();
const writes = [];
const set = storage.set.bind(storage);
storage.set = (key, value) => {
  if (key === pagesKey) writes.push(JSON.parse(value).at(-1).slice(1));
  return set(key, value);
};
const options = {storage, fetchVoice: async () => ({ok: true, blob: async () => ({})})};
const ui = reader(options);
await ui.open(input.pages);
ui.click('next');
if (browser) {
  ui.elements.voice.value = luciana.voiceURI;
  ui.elements.voice.fire('change');
}
writes.length = 0;
ui.click('play');
if (browser) {
  ui.spoken[0].onend();
  ui.spoken[1].onend();
} else {
  await ui.settle();
  ui.audio.onplaying();
  ui.audio.onended();
  await ui.settle();
  assert.deepEqual(writes, [[2, 0]], 'prefetching and preparing do not move the bookmark');
  ui.audio.onplaying();
  ui.click('play');
  ui.click('play');
  ui.audio.onplaying();
  assert.deepEqual(writes, [[2, 0], [2, 1]], 'resuming the same clip does not write again');
  ui.audio.onended();
  await ui.settle();
  ui.audio.onplaying();
}
assert.deepEqual(writes, [[2, 0], [2, 1], [2, 2]]);

const scrolled = [];
Element.prototype.scrollIntoView = function () { scrolled.push(this); };
const reopened = reader(options);
await reopened.open(input.pages);
const {elements: el, spoken, played, requests} = reopened;
assert.equal(el['page-number'].value, 2);
assert.equal(el.status.textContent, 'Continuando da página 2, frase 3.');
assert.deepEqual(reopened.marks().filter(mark => mark.attributes['aria-current'] === 'true'), [reopened.marks()[2]]);
assert.deepEqual(scrolled, [reopened.marks()[2]]);
assert.equal(el.play.textContent, 'Ouvir');
assert.equal(el.stop.disabled, true);
assert.deepEqual([spoken.length, played.length, requests.length], [0, 0, 0]);
reopened.click('play');
if (browser) {
  assert.equal(spoken[0].text, 'Terceira frase.');
  assert.equal(spoken[0].voice, luciana);
  assert.equal(requests.length, 0);
} else {
  assert.equal(requests[0].text, 'Terceira frase.');
  await reopened.settle();
  assert.ok(played.at(-1).src.startsWith('blob:'));
  assert.equal(spoken.length, 0);
}
""", {"pages": PAGES, "voice": voice})


def test_tap_is_saved_before_audio_starts():
    _node("""
const ui = reader({fetchVoice: () => new Promise(() => {})});
await ui.open(input);
ui.click('next');
ui.click('page-text', {target: ui.marks()[4]});
assert.deepEqual(JSON.parse(ui.storage.get(pagesKey))[0].slice(1), [2, 4]);

const reopened = reader({storage: ui.storage});
await reopened.open(input);
assert.equal(reopened.elements.status.textContent, 'Continuando da página 2, frase 5.');
assert.equal(reopened.marks()[4].attributes['aria-current'], 'true');
assert.equal(reopened.played.length, 0);
""", PAGES)


def test_automatic_and_manual_page_navigation_save_the_top_of_the_new_page():
    _node("""
const storage = new Map([[voiceKey, JSON.stringify({pt: luciana.voiceURI})]]);
const ui = reader({storage});
const position = () => JSON.parse(storage.get(pagesKey))[0].slice(1);
await ui.open(Array(4).fill(input));
ui.click('page-text', {target: ui.marks()[4]});
assert.deepEqual(position(), [1, 4]);
ui.spoken.at(-1).onend();
assert.equal(ui.spoken.at(-1).text, 'Primeira frase.');
assert.deepEqual(position(), [2, 0]);

for (const [button, page] of [['next', 3], ['previous', 2], ['first', 1]]) {
  ui.click('page-text', {target: ui.marks()[4]});
  assert.equal(position()[1], 4);
  ui.click(button);
  assert.deepEqual(position(), [page, 0]);
}
ui.click('page-text', {target: ui.marks()[4]});
ui.elements['page-number'].value = '4';
ui.elements['page-number'].fire('change');
assert.deepEqual(position(), [4, 0]);
""", PAGES[1])


@pytest.mark.parametrize("saved_position", [[2], [2, 99]])
def test_legacy_entry_and_out_of_range_passage_resume_at_the_top(saved_position):
    _node("""
const original = reader();
await original.open(input.pages);
const [[key]] = JSON.parse(original.storage.get(pagesKey));
original.storage.set(pagesKey, JSON.stringify([[key, ...input.position]]));
const ui = reader({storage: original.storage});
await ui.open(input.pages);
assert.equal(ui.elements['page-number'].value, 2);
assert.equal(ui.elements.status.textContent, 'Continuando da página 2.');
assert.equal(ui.marks()[0].attributes['aria-current'], 'true');
assert.equal(ui.played.length, 0);
assert.deepEqual(JSON.parse(original.storage.get(pagesKey)), [[key, 2, 0]]);
ui.click('play');
assert.equal(ui.requests[0].text, 'Primeira frase.');
""", {"pages": PAGES, "position": saved_position})


def test_bookmark_failures_leave_playback_working():
    _node("""
const storage = new Map();
storage.set = () => { throw new Error('QuotaExceededError'); };
for (const options of [{blocked: 'getter'}, {storage}]) {
  const ui = reader(options);
  await ui.open([input]);
  ui.click('page-text', {target: ui.marks()[2]});
  await ui.settle();
  assert.equal(ui.spoken[0].text, 'Terceira frase.');
  ui.spoken[0].onend();
  assert.equal(ui.spoken[1].text, 'Quarta frase.');
  assert.equal(ui.marks()[3].attributes['aria-current'], 'true');
}
""", PAGES[1])


def test_bookmarks_store_only_hashes_and_two_numbers_with_a_50_file_cap():
    _node("""
const ui = reader();
for (let i = 0; i < 51; i++) await ui.open(input, {name: `Sample ${i}.pdf`});
ui.click('next');
ui.click('page-text', {target: ui.marks()[4]});
const entries = JSON.parse(ui.storage.get(pagesKey));
assert.equal(entries.length, 50);
assert.equal(new Set(entries.map(([key]) => key)).size, 50);
for (const entry of entries) {
  assert.equal(entry.length, 3);
  assert.match(entry[0], /^[a-f0-9]{16}$/);
  assert.ok(entry.slice(1).every(Number.isInteger));
}
assert.deepEqual(entries.at(-1).slice(1), [2, 4]);
""", PAGES)


def test_completion_leaves_the_last_passage_bookmarked():
    _node("""
const options = {storage: new Map([[voiceKey, JSON.stringify({pt: luciana.voiceURI})]])};
const ui = reader(options);
await ui.open(input);
ui.click('next');
ui.click('page-text', {target: ui.marks()[3]});
ui.spoken.at(-1).onend();
ui.spoken.at(-1).onend();
assert.equal(ui.elements.status.textContent, 'Leitura concluída.');
assert.deepEqual(JSON.parse(options.storage.get(pagesKey))[0].slice(1), [2, 4]);
const reopened = reader(options);
await reopened.open(input);
assert.equal(reopened.elements.status.textContent, 'Continuando da página 2, frase 5.');
assert.equal(reopened.marks()[4].attributes['aria-current'], 'true');
""", PAGES[:2])
