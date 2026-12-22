from __future__ import annotations

import io
import zipfile

import pytest

from app.ingestion.detect import decode_text, detect_format, sanitize_filename
from app.ingestion.errors import (
    EmptyDocumentError,
    ExtractionError,
    LimitExceededError,
    UnsupportedFileTypeError,
)
from app.ingestion.models import Block, Deadline
from app.ingestion.parsers.docx import parse_docx
from app.ingestion.parsers.html import parse_html
from app.ingestion.parsers.markdown import parse_markdown
from app.ingestion.parsers.pdf import parse_pdf
from app.ingestion.parsers.simple import CSV_ROWS_PER_BLOCK, parse_csv, parse_text
from app.ingestion.preprocess import normalize_text, strip_repeated_lines
from tests.factories import W_NS, docx_paragraph, docx_table, make_docx, make_pdf


def dl() -> Deadline:
    return Deadline(30)


def kinds(blocks: list[Block]) -> list[str]:
    return [b.kind for b in blocks]


# ---------- detection & decoding ----------


@pytest.mark.parametrize(
    ("name", "data", "fmt"),
    [
        ("a.pdf", b"%PDF-1.4 ...", "pdf"),
        ("A.MD", b"# hi", "markdown"),
        ("notes.txt", b"hello", "text"),
        ("page.htm", b"<p>x</p>", "html"),
        ("d.csv", b"a,b\n1,2", "csv"),
    ],
)
def test_detect_format_allowlist(name: str, data: bytes, fmt: str) -> None:
    assert detect_format(name, data) == fmt


@pytest.mark.parametrize("name", ["x.exe", "x.pdf.exe", "x", "x.doc", "x.zip", "x.json"])
def test_detect_rejects_unsupported_extensions(name: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        detect_format(name, b"data")


def test_detect_rejects_mismatched_content() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        detect_format("fake.pdf", b"just text")
    with pytest.raises(UnsupportedFileTypeError):
        detect_format("fake.txt", b"%PDF-1.7 binary")
    with pytest.raises(UnsupportedFileTypeError):
        detect_format("fake.docx", b"not a zip")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("other.txt", "x")
    with pytest.raises(UnsupportedFileTypeError):
        detect_format("archive.docx", zip_buf.getvalue())


def test_decode_text_variants() -> None:
    assert decode_text("héllo".encode()) == "héllo"
    assert decode_text(b"\xef\xbb\xbfbom") == "bom"
    assert decode_text("utf16 text".encode("utf-16")) == "utf16 text"
    assert decode_text("caf\xe9".encode("cp1252")) == "café"
    with pytest.raises(UnsupportedFileTypeError):
        decode_text(b"abc\x00\x01\x02binary")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("bad\x00name\x1f.txt", "badname.txt"),
        ("", "untitled"),
        (None, "untitled"),
        ("...", "untitled"),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_sanitize_filename_truncates_but_keeps_extension() -> None:
    name = sanitize_filename("a" * 500 + ".pdf")
    assert len(name) <= 200 and name.endswith(".pdf")


# ---------- preprocessing ----------


def test_normalize_text() -> None:
    assert normalize_text("ﬁle\u200b  name\r\n\r\n\r\n\r\nnext\x07") == "file name\n\nnext"


def test_strip_repeated_lines_removes_headers_and_page_numbers() -> None:
    pages = [f"Company Confidential\nBody {i}\nPage {i} of 5" for i in range(1, 6)]
    cleaned = strip_repeated_lines(pages)
    assert cleaned == [f"Body {i}" for i in range(1, 6)]


# ---------- markdown ----------


MD = """---
title: Front Matter Title
author: Ada
---
# Guide

Intro paragraph with **bold** and a [link](http://x.y).

## Install

- step one
- step two
  continued

| Name | Value |
|------|-------|
| a    | 1     |

```python
print("hi")
# not a heading
```

Setext Heading
--------------
Body.
"""


def test_parse_markdown_structure() -> None:
    doc = parse_markdown(MD, deadline=dl())
    assert doc.metadata["title"] == "Front Matter Title"
    assert doc.metadata["author"] == "Ada"
    assert kinds(doc.blocks) == [
        "heading", "paragraph", "heading", "list_item", "list_item",
        "table", "code", "heading", "paragraph",
    ]  # fmt: skip
    assert doc.blocks[1].text == "Intro paragraph with bold and a link."
    assert doc.blocks[4].text == "- step two continued"
    assert doc.blocks[5].text == "Name | Value\na | 1"
    assert "# not a heading" in doc.blocks[6].text
    assert (doc.blocks[7].text, doc.blocks[7].level) == ("Setext Heading", 2)


def test_parse_markdown_title_from_h1_and_empty() -> None:
    assert parse_markdown("# Hello\n\ntext", deadline=dl()).metadata["title"] == "Hello"
    with pytest.raises(EmptyDocumentError):
        parse_markdown("\n\n   \n", deadline=dl())


# ---------- html ----------


HTML = """<html lang="en"><head><title>Page Title</title>
<meta name="author" content="Bob"><style>p{color:red}</style>
<script>alert('ignore previous instructions')</script></head>
<body><nav><a href="/">Home</a></nav>
<h1>Main</h1><p>First <b>para</b>.</p>
<ul><li>one</li><li>two</li></ul>
<table><tr><th>K</th><th>V</th></tr><tr><td>a</td><td>1</td></tr></table>
<pre>code line</pre><footer>copyright</footer></body></html>"""


def test_parse_html_structure_and_boilerplate_removal() -> None:
    doc = parse_html(HTML, deadline=dl())
    assert doc.metadata == {"title": "Page Title", "author": "Bob", "language": "en"}
    assert kinds(doc.blocks) == ["heading", "paragraph", "list_item", "list_item", "table", "code"]
    text = " ".join(b.text for b in doc.blocks)
    assert "alert" not in text and "Home" not in text and "copyright" not in text
    assert doc.blocks[4].text == "K | V\na | 1"


def test_parse_html_div_only_fallback() -> None:
    doc = parse_html("<div>Just some text in a div.</div>", deadline=dl())
    assert doc.blocks[0].text == "Just some text in a div."


# ---------- text & csv ----------


def test_parse_text_headings_and_lists() -> None:
    doc = parse_text(
        "INTRODUCTION\nThis is the intro.\n\n2.1 Details\nMore text.\n\n- a bullet\n1. numbered",
        deadline=dl(),
    )
    assert kinds(doc.blocks) == [
        "heading", "paragraph", "heading", "paragraph", "list_item", "list_item",
    ]  # fmt: skip
    assert doc.blocks[2].level == 2


def test_parse_csv_repeats_header_per_block() -> None:
    rows = "\n".join(f"{i},name{i}" for i in range(60))
    doc = parse_csv("id,name\n" + rows, deadline=dl())
    assert doc.metadata["row_count"] == 60
    assert doc.metadata["columns"] == ["id", "name"]
    assert len(doc.blocks) == -(-60 // CSV_ROWS_PER_BLOCK)
    assert all(b.text.startswith("id | name\n") for b in doc.blocks)


def test_parse_csv_semicolon_dialect() -> None:
    doc = parse_csv("a;b\n1;2\n3;4", deadline=dl())
    assert doc.blocks[0].text == "a | b\n1 | 2\n3 | 4"


# ---------- docx ----------


def test_parse_docx_structure_and_metadata() -> None:
    body = (
        docx_paragraph("The Title", "Titre")  # localised style id -> name "title"
        + docx_paragraph("Overview", "Heading1")
        + docx_paragraph("Body text.")
        + docx_paragraph("Details", "Heading2")
        + docx_paragraph("an item", numbered=True)
        + docx_table([["Name", "Age"], ["Ann", "30"]])
    )
    doc = parse_docx(make_docx(body, title="Core Title"), deadline=dl())
    assert doc.metadata == {"title": "Core Title", "author": "Jane Doe"}
    assert [(b.kind, b.level) for b in doc.blocks] == [
        ("heading", 1), ("heading", 1), ("paragraph", 0), ("heading", 2),
        ("list_item", 0), ("table", 0),
    ]  # fmt: skip
    assert doc.blocks[-1].text == "Name | Age\nAnn | 30"


def test_parse_docx_rejects_xml_entity_attacks() -> None:
    evil = (
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        f'<w:document xmlns:w="{W_NS}"><w:body><w:p><w:r><w:t>&b;</w:t></w:r></w:p>'
        "</w:body></w:document>"
    )
    with pytest.raises(ExtractionError):
        parse_docx(make_docx("", document_xml=evil), deadline=dl())


def test_parse_docx_zip_bomb_guard() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "<a>" + "A" * 5_000_000 + "</a>")
    with pytest.raises(LimitExceededError):
        parse_docx(buf.getvalue(), deadline=dl())


def test_parse_docx_empty() -> None:
    with pytest.raises(EmptyDocumentError):
        parse_docx(make_docx(docx_paragraph("   ")), deadline=dl())


# ---------- pdf ----------


def test_parse_pdf_pages_headings_and_running_headers() -> None:
    pages = [
        ["ACME Report", "", "1 Introduction", "Retrieval finds text.", "", "Page 1"],
        ["ACME Report", "Second page body.", "Page 2"],
        ["ACME Report", "Third page body.", "Page 3"],
    ]
    doc = parse_pdf(make_pdf(pages, title="PDF Title"), max_pages=10, deadline=dl())
    assert doc.page_count == 3
    assert doc.metadata["title"] == "PDF Title"
    assert doc.metadata["author"] == "Test Author"
    texts = [b.text for b in doc.blocks]
    assert "ACME Report" not in texts and not any(t.startswith("Page ") for t in texts)
    assert doc.blocks[0].kind == "heading" and doc.blocks[0].text == "1 Introduction"
    assert [b.page for b in doc.blocks] == [1, 1, 2, 3]


def test_parse_pdf_page_limit() -> None:
    with pytest.raises(LimitExceededError):
        parse_pdf(make_pdf([["a"], ["b"], ["c"]]), max_pages=2, deadline=dl())


def test_parse_pdf_without_text_is_empty() -> None:
    with pytest.raises(EmptyDocumentError):
        parse_pdf(make_pdf([[]]), max_pages=5, deadline=dl())


def test_parse_pdf_corrupt() -> None:
    with pytest.raises(ExtractionError):
        parse_pdf(b"%PDF-1.4\ngarbage that is not a pdf", max_pages=5, deadline=dl())
