"""Mixed PDFs through the reader, worksheet answers, and attachment upload."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from src.core import pdf_runner, staging_mixin
from src.core.exam_reader import parse_worksheet
from src.tools import ocr
from src.tools.local_reader import LocalFileReader, image_ocr_pages, read_by_ocr
from tests.test_dispatch_parity import _build_real_orch
from tests.test_exam_text_layer import _pdf
from tests.test_pdf_layout_read import WORDS


HEADER = "Independent practice worksheet for the autumn term, prepared for reading and discussion."
FOOTER = "Practice material for the reading group. Permission granted to print classroom copies. Page {} of 12."
POSTER = "OPEN GARDEN WEEKEND\nPick up a free seed packet at the gate on Saturday morning."
PHOTO_BODY = "The stone path beside the greenhouse was built by the volunteers last spring."
NOTE_EN = "(Page 3 is an image and was read by OCR — check the details.)"
NOTE_PT = "(A página 3 é imagem e foi lida por OCR — confira os detalhes.)"
BODIES = (
    "Text 1\nThe garden opened in spring after six months of work by local volunteers.",
    PHOTO_BODY,
    "Text 2",
    "Questions\n1. Using Text 2, what can visitors pick up at the gate?",
    "2. Using Text 1, when did the garden open? Please quote the passage.",
    "Use the remaining space for rough notes or to plan a response before writing it.",
)


def _with_images(path, bodies, images):
    path = Path(path)
    _pdf(path, *(f"{HEADER}\n{body}\n{FOOTER.format(n)}" for n, body in enumerate(bodies, 1)))
    writer = PdfWriter(clone_from=path)
    image = DecodedStreamObject()
    image.set_data(b"\x00\x80\xff")
    image.update({NameObject(key): value for key, value in {
        "/Type": NameObject("/XObject"), "/Subtype": NameObject("/Image"),
        "/Width": NumberObject(1), "/Height": NumberObject(1),
        "/BitsPerComponent": NumberObject(8), "/ColorSpace": NameObject("/DeviceRGB"),
    }.items()})
    for number, (width, height) in images.items():
        page = writer.pages[number - 1]
        page["/Resources"][NameObject("/XObject")] = DictionaryObject({NameObject("/Picture"): image})
        stream = DecodedStreamObject()
        stream.set_data(f"q {width} 0 0 {height} 0 0 cm /Picture Do Q\n".encode()
                        + page.get_contents().get_data())
        page.replace_contents(stream)
    writer.write(path)


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CORTEX_OCR", "1")
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    monkeypatch.setattr(ocr, "_MAX_PAGES", 20)
    monkeypatch.setattr(ocr, "available", Mock(return_value=True))
    monkeypatch.setattr(ocr, "ocr_pdf", Mock(side_effect=AssertionError("Unexpected scan OCR")))
    recognise = Mock(side_effect=lambda _, pages: {n: POSTER for n in pages})
    monkeypatch.setattr(ocr, "ocr_pdf_pages", recognise)
    path = tmp_path / "worksheet.pdf"
    _with_images(path, BODIES, {2: (80, 60), 3: (595, 842)})
    return LocalFileReader(str(tmp_path)), str(path), recognise


def test_whole_read_keeps_page_order_and_worksheet_heading(mixed):
    reader, path, recognise = mixed
    recognise.side_effect = None
    recognise.return_value = {3: f"{HEADER}\nTEXT 2\n{POSTER}\n{FOOTER.format(3)}"}
    content = reader.read_path(path)
    recognise.assert_called_once_with(path, [3])
    assert content.index(PHOTO_BODY) < content.index(POSTER) < content.index("Questions")
    assert content.count("Text 2\n") == 1 and "TEXT 2" not in content
    worksheet = parse_worksheet(content)
    assert worksheet.texts["2"].startswith(f"Text 2\n{POSTER}")
    assert worksheet.questions[0].texts == ["2"]
    assert read_by_ocr(content) and image_ocr_pages(content) == ((3,), ())


def test_long_photo_caption_and_sparse_nonimage_page_do_not_trigger_ocr(mixed):
    reader, path, recognise = mixed
    _with_images(path, BODIES, {2: (80, 60)})
    content = reader.read_path(path)
    recognise.assert_not_called()
    assert not read_by_ocr(content) and PHOTO_BODY in content and "Text 2" in content


@pytest.mark.parametrize("mode", ["off", "unavailable", "error", "empty", "short"])
def test_failed_or_disabled_ocr_keeps_the_text_layer(mixed, monkeypatch, mode):
    reader, path, recognise = mixed
    monkeypatch.setenv("CORTEX_OCR", "0")
    original = reader.read_path(path)
    if mode != "off":
        monkeypatch.setenv("CORTEX_OCR", "1")
    if mode == "unavailable":
        ocr.available.return_value = False
    elif mode == "error":
        recognise.side_effect = RuntimeError("OCR failed")
    elif mode in ("empty", "short"):
        recognise.side_effect = None
        recognise.return_value = ({} if mode == "empty" else
                                  {3: f"{HEADER}\nText 2\nOPEN\n{FOOTER.format(3)}"})
    content = reader.read_path(path)
    assert content == original and not read_by_ocr(content)
    assert recognise.call_count == (0 if mode in ("off", "unavailable") else 1)


def test_first_three_image_pages_win_and_the_rest_are_named(mixed, tmp_path):
    reader, path, recognise = mixed
    _with_images(path, ["Text 1", "Text 2", BODIES[3], "Text 3", "Text 4", "Text 5"],
                 {n: (595, 842) for n in (1, 2, 4, 5, 6)})
    content = reader.read_path(path, answer_questions=True)
    recognise.assert_called_once_with(path, [1, 2, 4])
    assert image_ocr_pages(content) == ((1, 2, 4), (5, 6))
    assert content.count(POSTER) == 3 and "Text 5" in content
    assert "Image pages skipped at the OCR limit: 5, 6." in content
    orch = _build_real_orch(tmp_path)
    orch._reply_lang = "en"
    assert orch._image_ocr_note(content) == (
        "(Pages 1, 2, 4 are images and were read by OCR — check the details."
        " Skipped at the OCR limit: 5, 6.)")


@pytest.mark.parametrize("pages", [None, [(3, 4)]])
def test_ocr_and_poppler_can_improve_different_pages(mixed, monkeypatch, pages):
    reader, path, recognise = mixed
    layout = " ".join(WORDS)
    chunks = [*BODIES[:2], "Incorrect layer for Text 2", layout, *BODIES[4:]]
    result = "\f".join(chunks if pages is None else chunks[2:4]) + "\f"
    poppler = Mock(return_value=pdf_runner.ToolRun("exited", 0, 0, result.encode(), "", []))
    monkeypatch.setattr(pdf_runner, "run_tool", poppler)
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
    content = reader.read_path(path, page_ranges=pages)
    recognise.assert_called_once_with(path, [3])
    poppler.assert_called_once()
    assert content.index(f"Text 2\n{POSTER}") < content.index(layout)
    assert "Incorrect layer for Text 2" not in content


@pytest.mark.parametrize("pages,lang", [(None, "en"), ([(3, 4)], "pt"), ([(4, 5)], "en")])
def test_question_routes_use_ocr_text_and_name_its_page(mixed, tmp_path, monkeypatch, pages, lang):
    reader, path, recognise = mixed
    orch = _build_real_orch(tmp_path)
    orch.reader = reader
    orch._reply_lang = lang
    chat = Mock(return_value={"message": {"content": "A free seed packet."}})
    monkeypatch.setattr(staging_mixin.ollama, "chat", chat)
    monkeypatch.setattr(orch, "_path_was_seen", lambda _: True)
    request = "responda às questões" if lang == "pt" else "answer the questions"
    reply, mode = orch._run_read_file_at({"path": path, "question": request,
                                         "page_ranges": pages, "lang": lang})
    recognise.assert_called_once_with(path, [3])
    assert mode == "LOCAL_RAG" and "**1.** A free seed packet." in reply
    assert (NOTE_PT if lang == "pt" else NOTE_EN) in reply
    system, user = (message["content"] for message in chat.call_args_list[0].kwargs["messages"])
    assert "Some source pages were read by OCR." in system
    assert "Pick up a free seed packet at the gate" in user


def test_attachment_upload_uses_mixed_ocr(mixed, monkeypatch):
    from src.ui import routes

    reader, path, recognise = mixed
    monkeypatch.setattr(routes, "_require_auth", lambda _: None)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        orchestrator=SimpleNamespace(reader=reader))))
    with open(path, "rb") as file:
        payload = routes.UploadPayload(name="worksheet.pdf", data_b64=base64.b64encode(file.read()).decode())
    response = routes.ui_upload(payload, request)
    assert recognise.call_args.args[1] == [3]
    assert response.status_code == 200 and POSTER in json.loads(response.body)["text"]
