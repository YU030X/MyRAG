from __future__ import annotations

import io
import re
from dataclasses import dataclass

from markdown_it import MarkdownIt
from markdown_it.token import Token


class ParseError(Exception):
    """文档解析失败。"""


@dataclass(frozen=True)
class ParsedBlock:
    ordinal: int
    kind: str
    heading_path: tuple[str, ...]
    text: str
    start_line: int | None = None
    end_line: int | None = None
    page: int | None = None
    paragraph_index: int | None = None
    table_index: int | None = None
    row_index: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    source_type: str
    blocks: tuple[ParsedBlock, ...]
    source_url: str | None = None
    detected_title: str | None = None


_WHITESPACE_RE = re.compile(r"\s+")
_HEADING_STYLE_RE = re.compile(r"^(?:Heading|标题)\s*(\d+)$", re.IGNORECASE)


def decode_text_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ParseError("文本文件编码无法识别（请使用 UTF-8 或 GB18030）")


def _inline_plain_text(token: Token) -> str:
    if not token.children:
        return token.content.strip()
    parts: list[str] = []
    for child in token.children:
        if child.type in ("text", "code_inline"):
            parts.append(child.content)
        elif child.type == "softbreak":
            parts.append(" ")
        elif child.type == "hardbreak":
            parts.append("\n")
        elif child.type == "image":
            alt = child.content.strip() or str(child.attrGet("alt") or "").strip()
            if alt:
                parts.append(alt)
    return re.sub(r"[ \t]+", " ", "".join(parts)).strip()


def _update_heading_stack(stack: list[tuple[int, str]], level: int, title: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    if title:
        stack.append((level, title))


def _markdown_table(tokens: list[Token], start: int) -> tuple[str, int]:
    rows: list[str] = []
    cells: list[str] = []
    dividers: list[str] = []
    alignments = {
        "text-align:left": ":---",
        "text-align:center": ":---:",
        "text-align:right": "---:",
    }
    i = start + 1
    while tokens[i].type != "table_close":
        tok = tokens[i]
        if tok.type == "th_open":
            dividers.append(alignments.get(tok.attrGet("style"), "---"))
        elif tok.type == "inline":
            cells.append(tok.content.replace("|", r"\|"))
        elif tok.type == "tr_close":
            rows.append("| " + " | ".join(cells) + " |")
            cells.clear()
        i += 1
    rows.insert(1, "| " + " | ".join(dividers) + " |")
    return "\n".join(rows), i + 1


def parse_markdown(content: bytes) -> ParsedDocument:
    text = decode_text_bytes(content).replace("\r\n", "\n").replace("\r", "\n")
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(text)

    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    container_snapshots: list[list[tuple[int, str]]] = []
    list_depth = 0
    i = 0

    while i < len(tokens):
        tok = tokens[i]
        if tok.type in (
            "blockquote_open",
            "bullet_list_open",
            "ordered_list_open",
            "list_item_open",
        ):
            container_snapshots.append(list(heading_stack))
            if tok.type in ("bullet_list_open", "ordered_list_open"):
                list_depth += 1
            i += 1
            continue
        if tok.type in (
            "blockquote_close",
            "bullet_list_close",
            "ordered_list_close",
            "list_item_close",
        ):
            if tok.type in ("bullet_list_close", "ordered_list_close") and list_depth > 0:
                list_depth -= 1
            if container_snapshots:
                heading_stack = container_snapshots.pop()
            i += 1
            continue

        if tok.type == "heading_open":
            level = int(tok.tag[1:]) if len(tok.tag) > 1 and tok.tag[1:].isdigit() else 1
            title = _inline_plain_text(tokens[i + 1]) if i + 1 < len(tokens) else ""
            _update_heading_stack(heading_stack, level, title)
            i += 3
            continue

        if tok.type == "paragraph_open":
            inline_tok = tokens[i + 1] if i + 1 < len(tokens) else tok
            body = _inline_plain_text(inline_tok)
            if body and tok.map:
                blocks.append(
                    ParsedBlock(
                        ordinal=len(blocks),
                        kind="list_item" if list_depth > 0 else "paragraph",
                        heading_path=tuple(t for _, t in heading_stack),
                        text=body,
                        start_line=tok.map[0] + 1,
                        end_line=max(tok.map[0] + 1, tok.map[1]),
                    )
                )
            i += 3
            continue

        if tok.type == "table_open":
            body, i = _markdown_table(tokens, i)
            if tok.map:
                blocks.append(
                    ParsedBlock(
                        ordinal=len(blocks),
                        kind="table",
                        heading_path=tuple(t for _, t in heading_stack),
                        text=body,
                        start_line=tok.map[0] + 1,
                        end_line=tok.map[1],
                    )
                )
            continue

        if tok.type in ("fence", "code_block"):
            body = tok.content
            if tok.type == "fence":
                if body and not body.endswith("\n"):
                    body += "\n"
                body = f"{tok.markup}{tok.info}\n{body}{tok.markup}"
            if body.strip() and tok.map:
                blocks.append(
                    ParsedBlock(
                        ordinal=len(blocks),
                        kind="code_block",
                        heading_path=tuple(t for _, t in heading_stack),
                        text=body.rstrip("\n"),
                        start_line=tok.map[0] + 1,
                        end_line=max(tok.map[0] + 1, tok.map[1]),
                    )
                )
            i += 1
            continue

        i += 1

    if not blocks:
        raise ParseError("Markdown 文件中没有可索引的正文内容")
    return ParsedDocument(source_type="markdown", blocks=tuple(blocks))


def parse_text(content: bytes) -> ParsedDocument:
    raw = decode_text_bytes(content).replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.split("\n")
    blocks: list[ParsedBlock] = []
    buf: list[str] = []
    start_line = 1

    for line_no, line in enumerate(lines, start=1):
        if line.strip():
            if not buf:
                start_line = line_no
            buf.append(line.rstrip())
        elif buf:
            blocks.append(
                ParsedBlock(
                    ordinal=len(blocks),
                    kind="paragraph",
                    heading_path=(),
                    text="\n".join(buf),
                    start_line=start_line,
                    end_line=line_no - 1,
                )
            )
            buf = []

    if buf:
        blocks.append(
            ParsedBlock(
                ordinal=len(blocks),
                kind="paragraph",
                heading_path=(),
                text="\n".join(buf),
                start_line=start_line,
                end_line=len(lines),
            )
        )

    if not blocks:
        raise ParseError("文本文件中没有可索引的内容")
    return ParsedDocument(source_type="txt", blocks=tuple(blocks))


def parse_pdf(content: bytes) -> ParsedDocument:
    if not content.startswith(b"%PDF-"):
        raise ParseError("不是有效的 PDF 文件")

    import pdfplumber
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise ParseError("PDF 已加密，请先解密后再上传")
    except ParseError:
        raise
    except PdfReadError as exc:
        raise ParseError("PDF 文件结构损坏") from exc
    except Exception as exc:
        raise ParseError("PDF 预检失败") from exc

    blocks: list[ParsedBlock] = []
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page_no, page in enumerate(pdf.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    blocks.append(
                        ParsedBlock(
                            ordinal=len(blocks),
                            kind="pdf_page",
                            heading_path=(),
                            text=page_text,
                            page=page_no,
                        )
                    )
    except Exception as exc:
        raise ParseError("PDF 文本抽取失败") from exc

    if not blocks:
        raise ParseError("PDF 未包含可提取文本（可能是纯扫描件）")
    return ParsedDocument(source_type="pdf", blocks=tuple(blocks))


def parse_docx(content: bytes) -> ParsedDocument:
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise ParseError("无法读取 DOCX 文件，请确认格式有效") from exc

    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    para_idx = 0
    table_idx = 0

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            para_idx += 1
            text = _WHITESPACE_RE.sub(" ", para.text or "").strip()
            if not text:
                continue
            style_name = para.style.name if para.style and para.style.name else ""
            match = _HEADING_STYLE_RE.match(style_name.strip())
            if match:
                _update_heading_stack(heading_stack, int(match.group(1)), text)
                continue
            blocks.append(
                ParsedBlock(
                    ordinal=len(blocks),
                    kind="paragraph",
                    heading_path=tuple(t for _, t in heading_stack),
                    text=text,
                    paragraph_index=para_idx,
                )
            )
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            table_idx += 1
            for r_idx, row in enumerate(table.rows, start=1):
                cells_text = [
                    _WHITESPACE_RE.sub(" ", cell.text or "").strip() for cell in row.cells
                ]
                # 合并单元格在 python-docx 中会返回相同对象/文本，去重相邻重复项保持清晰
                deduped: list[str] = []
                for val in cells_text:
                    if val and (not deduped or deduped[-1] != val):
                        deduped.append(val)
                row_text = " | ".join(deduped).strip()
                if not row_text:
                    continue
                blocks.append(
                    ParsedBlock(
                        ordinal=len(blocks),
                        kind="table_row",
                        heading_path=tuple(t for _, t in heading_stack),
                        text=row_text,
                        table_index=table_idx,
                        row_index=r_idx,
                    )
                )

    if not blocks:
        raise ParseError("DOCX 文件中没有可索引的正文内容")
    return ParsedDocument(source_type="docx", blocks=tuple(blocks))


def parse_html(content: bytes, *, source_url: str | None = None) -> ParsedDocument:
    from bs4 import BeautifulSoup
    from bs4.element import Tag

    soup = BeautifulSoup(content, "lxml")
    detected_title: str | None = None
    if soup.title and soup.title.string:
        detected_title = _WHITESPACE_RE.sub(" ", soup.title.string).strip() or None

    for tag_name in ("script", "style", "template", "noscript", "nav", "aside", "header", "footer"):
        for el in soup.find_all(tag_name):
            el.decompose()

    root: Tag = soup.find("main") or soup.find("article") or soup.body or soup
    heading_tags = ("h1", "h2", "h3", "h4", "h5", "h6")
    block_tags = ("p", "li", "pre", "blockquote")
    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []

    for el in root.find_all([*heading_tags, *block_tags]):
        name = el.name
        if name in heading_tags:
            title = _WHITESPACE_RE.sub(" ", el.get_text(" ")).strip()
            _update_heading_stack(heading_stack, int(name[1]), title)
            continue
        if el.find_parent(list(block_tags)) is not None:
            continue
        text = (
            el.get_text().strip("\n").rstrip()
            if name == "pre"
            else _WHITESPACE_RE.sub(" ", el.get_text(" ")).strip()
        )
        if not text:
            continue
        blocks.append(
            ParsedBlock(
                ordinal=len(blocks),
                kind="code_block" if name == "pre" else "paragraph",
                heading_path=tuple(t for _, t in heading_stack),
                text=text,
            )
        )

    if not blocks:
        raise ParseError("网页正文中没有可提取的文本内容")
    return ParsedDocument(
        source_type="web",
        blocks=tuple(blocks),
        source_url=source_url,
        detected_title=detected_title,
    )


def parse_file_bytes(filename: str, content: bytes) -> ParsedDocument:
    lower = filename.lower()
    if lower.endswith((".md", ".markdown")):
        return parse_markdown(content)
    if lower.endswith(".txt"):
        return parse_text(content)
    if lower.endswith(".pdf"):
        return parse_pdf(content)
    if lower.endswith(".docx"):
        return parse_docx(content)
    if lower.endswith((".html", ".htm")):
        return parse_html(content)
    raise ParseError("不支持的文件类型，请上传 .md / .txt / .pdf / .docx / .html")
