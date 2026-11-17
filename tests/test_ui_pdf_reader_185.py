"""Check the reader's handling of pypdf word lines without a browser or real voices."""

import pytest

from src.core import pdf_runner
from src.ui import pdf_reader
from tests.test_pdf_layout_read import _pdf, _run
from tests.test_ui_pdf_reader_182 import _node


TITLE = "Feijoada: History, Colonization, and Culinary Traditions"
HEADING = "1. Cultural Identity & Culinary Origins"
SENTENCE_START = "Feijoada is not a static dish born from a single moment in time, but rather"
SENTENCE_END = "a complex transatlantic synthesis resulting from the intersection of many traditions."
SENTENCE = f"{SENTENCE_START} {SENTENCE_END}"
EXAMPLE = "● The first office offered flour and waffles."


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CORTEX_OCR", "0")
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "0")
    monkeypatch.setattr(pdf_runner, "run_tool", lambda *_args: pytest.fail("Real runner forbidden"))


def _word_lines(text):
    return "\n \n".join(text.split())


def _stub_pages(monkeypatch, *pages):
    monkeypatch.setattr(pdf_reader, "_extract_text_layer", lambda _contents: list(pages))
    return pdf_reader.extract_pdf_pages(b"%PDF-1.4")["pages"]


def test_google_docs_word_lines_preserve_paragraphs_and_reach_both_voices(monkeypatch):
    example = _word_lines("●\u200b The ﬁrst oﬃce oﬀered ﬂour and waﬄes.\ufeff")
    raw = (f"{_word_lines(TITLE)}\n  \n{_word_lines(HEADING)}\n  \n"
           f"{_word_lines(SENTENCE_START)}  \n{_word_lines(SENTENCE_END)}\n\n{example}")
    pages = _stub_pages(monkeypatch, raw)
    assert pages == [f"{TITLE}\n\n{HEADING}\n\n{SENTENCE}\n\n{EXAMPLE}"]
    _node("""
const ui = reader();
const {pages, title, sentence, example} = input;
await ui.open(pages);
const marks = ui.marks();
assert.equal(marks[0].textContent, title);
assert.deepEqual(marks.slice(-2).map(mark => mark.textContent), [sentence, example]);
ui.click('page-text', {target: marks.at(-1)});
await ui.settle();
assert.equal(ui.requests[0].text, example);
assert.equal(ui.spoken[0].text, example);
""", {"pages": pages, "title": TITLE, "sentence": SENTENCE, "example": EXAMPLE})


def test_table_keeps_pypdf_row_order_in_a_mixed_document(monkeypatch):
    raw = ("Era     Context     Culinary development\n\n"
           "16th– 17th Century\nColonial Foundations\nInitial convergence of ingredients and methods\n \n"
           "18th Century\nEarly trade networks\nRegional techniques spread across ports\n \n"
           "19th Century\nUrban markets\nRecipes circulated between communities.")
    baseline = ("Era Context Culinary development\n\n"
                "16th– 17th Century Colonial Foundations Initial convergence of ingredients and methods\n\n"
                "18th Century Early trade networks Regional techniques spread across ports\n\n"
                "19th Century Urban markets Recipes circulated between communities.")
    columns = ("Era 16th– 17th Century 18th Century 19th Century\n"
               "Context Colonial FoundationsInitial Early trade networks Urban markets\n"
               "Culinary development convergence of ingredients and methods "
               "Regional techniques spread across ports Recipes circulated between communities.")
    # The comparison tolerates this single glued word and keeps the row order.
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
    monkeypatch.setattr(pdf_runner, "run_tool", lambda *_args: _run(SENTENCE, columns))
    assert _stub_pages(monkeypatch, _word_lines(SENTENCE), raw) == [SENTENCE, baseline]


def test_normally_wrapped_paragraphs_keep_their_exact_text(monkeypatch):
    raw = "An ordinary paragraph wraps\nacross two lines.\n\nAnother starts\nwith a hyphen-\nated word."
    assert _stub_pages(monkeypatch, raw) == [
        "An ordinary paragraph wraps across two lines.\n\nAnother starts with a hyphenated word."
    ]


def test_seven_single_space_lines_keep_the_existing_paragraphs(monkeypatch):
    words = "One two three four five six seven eight"
    assert _stub_pages(monkeypatch, _word_lines(words)) == ["\n\n".join(words.split())]


def test_eight_single_space_lines_below_density_keep_the_existing_paragraphs(monkeypatch):
    paragraphs = [f"Paragraph {number} wraps\nacross three\nphysical lines." for number in range(1, 10)]
    raw = "\n \n".join(paragraphs)
    assert _stub_pages(monkeypatch, raw) == ["\n\n".join(p.replace("\n", " ") for p in paragraphs)]


def test_unicode_cleanup_also_applies_to_ordinary_pages(monkeypatch):
    assert _stub_pages(monkeypatch, "The bakery has ﬂour\u200b and waﬄes.\ufeff") == [
        "The bakery has flour and waffles."
    ]


def test_synthetic_pdf_preserves_the_space_only_lines_in_the_text_layer(tmp_path):
    raw = f"{_word_lines(TITLE)}\n  \n{_word_lines(SENTENCE_START)}  \n{_word_lines(SENTENCE_END)}"
    path = tmp_path / "word-lines.pdf"
    _pdf(path, raw)
    contents = path.read_bytes()
    assert pdf_reader._extract_text_layer(contents) == [raw]
    assert pdf_reader.extract_pdf_pages(contents)["pages"] == [f"{TITLE}\n\n{SENTENCE}"]


def test_list_number_reads_with_its_heading():
    """Reviewer: "1." was its own passage before any numbered heading."""
    from tests.test_ui_pdf_reader_182 import _node
    _node(r"""
const ui = reader();
await ui.open(input);
const marks = ui.marks().map(mark => mark.textContent.trim());
assert.ok(!marks.includes('1.'), JSON.stringify(marks));
assert.ok(!marks.includes('2)'), JSON.stringify(marks));
assert.ok(marks[0].startsWith('1. Cultural Identity'), JSON.stringify(marks));
assert.ok(marks.some(mark => mark.startsWith('2) Second item')), JSON.stringify(marks));
assert.equal(ui.elements['page-text'].textContent, input[0]);
""", ["1. Cultural Identity and Origins. Feijoada is not a static dish.\n\n2) Second item here. Last sentence."])
