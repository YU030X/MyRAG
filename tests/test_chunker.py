from myrag.chunker import build_child_chunks, chunk_document
from myrag.parsers import parse_markdown


def test_long_fence_is_atomic_at_both_levels() -> None:
    code = "```python\n" + "    print('keep the whole line')\n" * 60 + "\n```"
    doc = parse_markdown(f"# Example\n\nBefore\n\n{code}\n\nAfter\n".encode())
    assert doc.blocks[1].kind == "code_block"
    assert doc.blocks[1].text == code

    parents = chunk_document(doc)
    children = build_child_chunks(parents)
    assert [chunk.text for chunk in parents] == ["Before", code, "After"]
    assert [chunk.text for chunk in children] == ["Before", code, "After"]
    assert children[1].parent_index == parents[1].chunk_index
    assert children[1].locator == parents[1].locator


def test_large_markdown_table_repeats_headers_without_losing_rows() -> None:
    rows = [f"| row-{index:02} | {'value ' * 8}value |" for index in range(25)]
    doc = parse_markdown(("Key|Meaning\n---|---\n" + "\n".join(rows)).encode())
    header = ["| Key | Meaning |", "| --- | --- |"]
    (table,) = doc.blocks
    assert table.kind == "table"
    assert table.text.splitlines() == [*header, *rows]

    parents = chunk_document(doc)
    children = build_child_chunks(parents)
    assert 1 < len(parents) < len(children)
    for chunks, max_chars in ((parents, 1200), (children, 360)):
        data_rows = []
        for chunk in chunks:
            lines = chunk.text.splitlines()
            assert len(chunk.text) <= max_chars
            assert lines[:2] == header
            assert chunk.locator["endLine"] == 2 + len(data_rows) + len(lines[2:])
            data_rows.extend(lines[2:])
        assert data_rows == rows


def test_parent_and_child_numbering_and_text_budget() -> None:
    paragraph = "word " * 55
    doc = parse_markdown(("# Guide\n\n" + "\n\n".join([paragraph] * 7)).encode())
    parents = chunk_document(doc)
    children = build_child_chunks(parents)

    assert [p.chunk_index for p in parents] == [0, 1, 2, 3]
    assert all(p.chunk_role == "parent" and p.parent_index is None for p in parents)
    assert all(len(p.text) <= 1200 for p in parents)
    assert [c.chunk_index for c in children] == list(range(7))
    assert [c.parent_index for c in children] == [0, 0, 1, 1, 2, 2, 3]
    assert all(c.chunk_role == "child" and 250 <= len(c.text) <= 350 for c in children)
    assert children[-1].text == parents[-1].text


def test_long_plain_text_children_keep_overlap() -> None:
    text = "".join(f"{index:04}" for index in range(260))
    (parent,) = chunk_document(parse_markdown(text.encode()))
    children = build_child_chunks([parent])
    assert all(len(child.text) <= 360 for child in children)
    assert children[0].text.startswith(text[:100])
    assert children[-1].text.endswith(text[-100:])
    for left, right in zip(children, children[1:]):
        assert left.text[-50:] == right.text[:50]
