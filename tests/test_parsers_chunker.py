from __future__ import annotations

import io

import docx
import pytest
from myrag.chunker import chunk_document
from myrag.parsers import (
    ParseError,
    parse_docx,
    parse_html,
    parse_markdown,
    parse_pdf,
    parse_text,
)


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """生成带真实文本层的极简合法 PDF，供 pypdf 与 pdfplumber 测试使用。"""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_ids = [4 + i * 2 for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode()
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for idx, text in enumerate(pages):
        pid = page_ids[idx]
        cid = pid + 1
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode()
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_parse_and_chunk_markdown_locators() -> None:
    md = (
        "# 报销制度\n\n加班餐补标准为每晚 50 元。\n\n## 审批流程\n\n请在月底前提交发票。\n"
    ).encode()
    parsed = parse_markdown(md)
    assert parsed.source_type == "markdown"
    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].heading_path == ("报销制度",)
    assert parsed.blocks[0].start_line == 3
    assert parsed.blocks[1].heading_path == ("报销制度", "审批流程")

    chunks = chunk_document(parsed)
    assert len(chunks) == 2
    assert chunks[0].locator == {
        "type": "markdown",
        "headingPath": ["报销制度"],
        "startLine": 3,
        "endLine": 3,
    }
    assert chunks[1].locator["headingPath"] == ["报销制度", "审批流程"]


def test_parse_text_and_gb18030_fallback() -> None:
    raw = "第一段内容\n继续第一段\n\n第二段内容".encode("gb18030")
    parsed = parse_text(raw)
    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].start_line == 1
    assert parsed.blocks[0].end_line == 2
    assert parsed.blocks[1].start_line == 4


def test_parse_and_chunk_pdf_never_crosses_pages() -> None:
    pdf_bytes = _build_minimal_pdf(["Page one alpha", "Page two beta"])
    parsed = parse_pdf(pdf_bytes)
    assert len(parsed.blocks) == 2
    assert parsed.blocks[0].page == 1
    assert parsed.blocks[1].page == 2

    chunks = chunk_document(parsed, target_chars=5000, overlap_chars=100, max_chars=5000)
    assert len(chunks) == 2
    assert chunks[0].locator == {"type": "pdf", "page": 1}
    assert chunks[1].locator == {"type": "pdf", "page": 2}


def test_parse_docx_paragraphs_and_tables() -> None:
    doc = docx.Document()
    doc.add_heading("差旅标准", level=1)
    doc.add_paragraph("国内出差住宿上限为每天 500 元。")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "城市等级"
    table.cell(0, 1).text = "标准"
    table.cell(1, 0).text = "一线城市"
    table.cell(1, 1).text = "600 元"

    buf = io.BytesIO()
    doc.save(buf)

    parsed = parse_docx(buf.getvalue())
    chunks = chunk_document(parsed)
    assert any("500 元" in c.text for c in chunks)
    assert any("一线城市 | 600 元" in c.text for c in chunks)
    assert chunks[0].locator["type"] == "docx"
    assert chunks[0].locator["headingPath"] == ["差旅标准"]


def test_parse_html_strips_scripts_and_nav() -> None:
    html = (
        "<html><head><title>测试页面</title><script>alert(1)</script></head>"
        "<body><nav>导航菜单</nav><main><h1>章节</h1><p>正文核心信息。</p></main></body></html>"
    ).encode()
    parsed = parse_html(html, source_url="https://example.com/doc")
    assert parsed.detected_title == "测试页面"
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].text == "正文核心信息。"
    assert parsed.blocks[0].heading_path == ("章节",)


def test_parse_empty_markdown_raises() -> None:
    with pytest.raises(ParseError):
        parse_markdown(b"# Only Title\n")
