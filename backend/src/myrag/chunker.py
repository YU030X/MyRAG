from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from myrag.parsers import ParsedBlock, ParsedDocument

DEFAULT_TARGET_CHARS = 800
DEFAULT_OVERLAP_CHARS = 120
DEFAULT_MAX_CHARS = 1200


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    text: str
    heading_path: tuple[str, ...]
    locator: dict[str, Any]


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
    buf_texts: list[str] = []
    buf_len = 0
    current_heading: tuple[str, ...] | None = None
    current_page: int | None = None

    def flush(*, carry_overlap: bool) -> None:
        nonlocal buf_blocks, buf_texts, buf_len
        if not buf_blocks:
            return
        combined = "\n\n".join(buf_texts).strip()
        if combined:
            locator = _build_locator(
                doc.source_type,
                buf_blocks,
                current_heading or (),
                doc.source_url,
            )
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks),
                    text=combined,
                    heading_path=current_heading or (),
                    locator=locator,
                )
            )
        if carry_overlap and overlap_chars > 0 and buf_blocks:
            last_block = buf_blocks[-1]
            last_text = buf_texts[-1]
            if len(last_text) <= overlap_chars:
                buf_blocks = [last_block]
                buf_texts = [last_text]
                buf_len = len(last_text)
                return
        buf_blocks = []
        buf_texts = []
        buf_len = 0

    for block in doc.blocks:
        # 标题路径变化或 PDF 跨页时先落盘当前 chunk（PDF 绝不跨页重叠）
        if buf_blocks:
            page_changed = doc.source_type == "pdf" and block.page != current_page
            heading_changed = block.heading_path != current_heading
            if page_changed:
                flush(carry_overlap=False)
            elif heading_changed:
                flush(carry_overlap=False)

        current_heading = block.heading_path
        current_page = block.page

        if len(block.text) > max_chars:
            flush(carry_overlap=False)
            for piece in _split_long_text(block.text, max_chars, overlap_chars):
                chunks.append(
                    ChunkData(
                        chunk_index=len(chunks),
                        text=piece,
                        heading_path=block.heading_path,
                        locator=_build_locator(
                            doc.source_type,
                            [block],
                            block.heading_path,
                            doc.source_url,
                        ),
                    )
                )
            continue

        projected = buf_len + (2 if buf_texts else 0) + len(block.text)
        if buf_blocks and projected > target_chars:
            flush(carry_overlap=doc.source_type != "pdf")

        buf_blocks.append(block)
        buf_texts.append(block.text)
        buf_len += (2 if len(buf_texts) > 1 else 0) + len(block.text)

    flush(carry_overlap=False)
    return chunks
