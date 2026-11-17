"""The reader opens authenticated PDFs and keeps the original page numbers."""

from tests.test_pdf_layout_read import _pdf
from tests.test_ui_routes import client, ui_app  # noqa: F401

HEADERS = {"X-Cortex-Key": "test-key-xyz", "Content-Type": "application/pdf"}
EXTRACT = "/ui/leitor/pdf"


def test_reader_is_linked_and_requires_authentication(client):
    assert client.get("/ui/leitor", follow_redirects=False).headers["location"] == "/ui/login"
    assert client.post(EXTRACT, content=b"file").status_code == 401
    entry = client.get("/ui/novo", headers=HEADERS)
    assert 'href="/ui/leitor"' in entry.text
    reader = client.get("/ui/leitor", headers=HEADERS)
    assert reader.status_code == 200
    assert "Leitor de PDF" in reader.text


def test_pdf_text_returns_in_page_order_and_retains_blank_pages(client, tmp_path, monkeypatch):
    path = tmp_path / "lecture.pdf"
    _pdf(path, "Primeira frase. Segunda frase.", "", "Pagina final.")
    monkeypatch.setenv("CORTEX_OCR", "0")
    response = client.post(EXTRACT, headers=HEADERS, content=path.read_bytes())
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "pages": ["Primeira frase. Segunda frase.", "", "Pagina final."],
        "ocr_pages": [],
        "ocr_skipped_pages": [],
        "ocr_notice": "",
    }


def test_pdf_without_text_explains_ocr_requirement(client, tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    _pdf(path, "", "")
    monkeypatch.setenv("CORTEX_OCR", "0")
    response = client.post(EXTRACT, headers=HEADERS, content=path.read_bytes())
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "O PDF não tem texto selecionável. Se for digitalizado, aplique OCR antes de abrir."
    )


def test_invalid_and_oversized_uploads_are_rejected(client, monkeypatch):
    assert client.post(EXTRACT, headers=HEADERS, content=b"not a PDF").status_code == 422
    monkeypatch.setattr("src.ui.routes.MAX_PDF_BYTES", 5)
    assert client.post(EXTRACT, headers=HEADERS, content=b"%PDF-1.4").status_code == 413
