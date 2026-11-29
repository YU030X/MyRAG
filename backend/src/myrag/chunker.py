from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from myrag.parsers import ParsedBlock, ParsedDocument

DEFAULT_TARGET_CHARS = 800
DEFAULT_OVERLAP_CHARS = 120
DEFAULT_MAX_CHARS = 1200
DEFAULT_CHILD_TARGET_CHARS = 300
DEFAULT_CHILD_MAX_CHARS = 360
DEFAULT_CHILD_OVERLAP_CHARS = 50


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    text: str
    heading_path: tuple[str, ...]
    locator: dict[str, Any]
    chunk_role: Literal["parent", "child"] = "parent"
    parent_index: int | None = None
    _blocks: tuple[ParsedBlock, ...] = field(default=(), repr=False, compare=False)
    context_prefix: str | None = None


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            # 尽量在换行或中文/英文句读处断句
            window = text[start:end]
            best_break = -1
            for sep in ("\n\n", "\n", "。", "！", "？", ". ", "; ", " "):
                pos = window.rfind(sep)
                if pos >= max_chars // 2:
                    best_break = pos + len(sep)
                    break
            if best_break > 0:
                end = start + best_break
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= length:
            break
        start = max(start + 1, end - overlap_chars)
    return parts


def _split_table(block: ParsedBlock, max_chars: int) -> list[ParsedBlock]:
    header, divider, *rows = block.text.split("\n")
    prefix = f"{header}\n{divider}"
    parts: list[ParsedBlock] = []
    text = prefix
    start = 0
    first_row = block.end_line - len(rows) + 1 if block.end_line is not None else None

    def append_part(end: int) -> None:
        start_line = first_row + start if parts and first_row is not None else block.start_line
        parts.append(
            replace(
                block,
                text=text,
                start_line=start_line,
                end_line=first_row + end - 1 if first_row is not None else None,
            )
        )

    for line, row in enumerate(rows):
        if line > start and len(text) + 1 + len(row) > max_chars:
            append_part(line)
            start, text = line, prefix
        text += f"\n{row}"
    append_part(len(rows))
    return parts


def _build_locator(
    source_type: str,
    blocks: list[ParsedBlock],
    heading_path: tuple[str, ...],
    source_url: str | None,
) -> dict[str, Any]:
    if source_type in ("markdown", "txt"):
        start_lines = [b.start_line for b in blocks if b.start_line is not None]
        end_lines = [b.end_line for b in blocks if b.end_line is not None]
        return {
            "type": source_type,
            "headingPath": list(heading_path),
            "startLine": min(start_lines) if start_lines else None,
            "endLine": max(end_lines) if end_lines else None,
        }
    if source_type == "pdf":
        pages = sorted({b.page for b in blocks if b.page is not None})
        return {
            "type": "pdf",
            "page": pages[0] if pages else None,
        }
    if source_type == "docx":
        first = blocks[0]
        return {
            "type": "docx",
            "headingPath": list(heading_path),
            "paragraphIndex": first.paragraph_index,
            "tableIndex": first.table_index,
            "rowIndex": first.row_index,
        }
    return {
        "type": "web",
        "headingPath": list(heading_path),
        "sourceUrl": source_url,
    }


def chunk_document(
    doc: ParsedDocument,
    *,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[ChunkData]:
    """按标题与页边界切分文档并保留可读的原文定位信息。"""

    chunks: list[ChunkData] = []
    buf_blocks: list[ParsedBlock] = []
    buf_len = 0
    has_new_blocks = False
    current_heading: tuple[str, ...] | None = None
    current_page: int | None = None

    def flush(*, carry_overlap: bool) -> None:
        nonlocal buf_blocks, buf_len, has_new_blocks
        if has_new_blocks:
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks),
                    text="\n\n".join(block.text for block in buf_blocks),
                    heading_path=current_heading or (),
                    locator=_build_locator(
                        doc.source_type, buf_blocks, current_heading or (), doc.source_url
                    ),
                    _blocks=tuple(buf_blocks),
                )
            )
        last_block = buf_blocks[-1] if buf_blocks else None
        if carry_overlap and last_block and len(last_block.text) <= overlap_chars:
            buf_blocks = [last_block]
            buf_len = len(last_block.text)
        else:
            buf_blocks = []
            buf_len = 0
        has_new_blocks = False

    for block in doc.blocks:
        # 标题路径变化或 PDF 跨页时先落盘当前 chunk（PDF 绝不跨页重叠）
        if buf_blocks:
            page_changed = doc.source_type == "pdf" and block.page != current_page
            heading_changed = block.heading_path != current_heading
            if page_changed or heading_changed:
                flush(carry_overlap=False)

        current_heading = block.heading_path
        current_page = block.page

        if len(block.text) > max_chars:
            flush(carry_overlap=False)
            if block.kind == "code_block":
                pieces = [block]
            elif block.kind == "table":
                pieces = _split_table(block, max_chars)
            else:
                pieces = [
                    replace(block, text=text)
                    for text in _split_long_text(block.text, max_chars, overlap_chars)
                ]
            for piece in pieces:
                buf_blocks = [piece]
                has_new_blocks = True
                flush(carry_overlap=False)
            continue

        projected = buf_len + 2 + len(block.text)
        if buf_blocks and projected > min(target_chars, max_chars):
            flush(carry_overlap=doc.source_type != "pdf")
            if buf_blocks and buf_len + 2 + len(block.text) > max_chars:
                flush(carry_overlap=False)

        buf_blocks.append(block)
        buf_len += (2 if len(buf_blocks) > 1 else 0) + len(block.text)
        has_new_blocks = True

    flush(carry_overlap=False)
    return chunks


def build_child_chunks(
    parents: list[ChunkData],
    *,
    child_target_chars: int = DEFAULT_CHILD_TARGET_CHARS,
    child_max_chars: int = DEFAULT_CHILD_MAX_CHARS,
    child_overlap_chars: int = DEFAULT_CHILD_OVERLAP_CHARS,
) -> list[ChunkData]:
    """按父块保存的结构切分，子块在文档内连续编号。"""
    children: list[ChunkData] = []
    for parent in parents:
        if len(parent.text) <= child_max_chars:
            pieces = [parent]
        else:
            pieces = chunk_document(
                ParsedDocument(
                    parent.locator["type"], parent._blocks, parent.locator.get("sourceUrl")
                ),
                target_chars=child_target_chars,
                max_chars=child_max_chars,
                overlap_chars=child_overlap_chars,
            )
        for piece in pieces:
            children.append(
                replace(
                    piece,
                    chunk_index=len(children),
                    chunk_role="child",
                    parent_index=parent.chunk_index,
                )
            )
    return children
