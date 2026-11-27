from __future__ import annotations

import re
import unicodedata

import jieba

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_VALID_TOKEN_RE = re.compile(r"[\w.\-]+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "在",
        "是",
        "我",
        "有",
        "和",
        "就",
        "不",
        "人",
        "都",
        "一",
        "一个",
        "上",
        "也",
        "很",
        "到",
        "说",
        "要",
        "去",
        "你",
        "会",
        "着",
        "没有",
        "看",
        "好",
        "自己",
        "这",
        "那",
        "什么",
        "怎么",
        "如何",
        "为什么",
        "哪些",
        "请问",
        "一下",
        "可以",
        "是否",
        "a",
        "an",
        "the",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "at",
        "from",
        "what",
        "how",
        "why",
        "which",
        "who",
    }
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def extract_tokens(text: str, *, filter_stopwords: bool = False) -> list[str]:
    """提取中英文检索词元，保留复合技术标识（如 gpt-4、error_code、v1.5）。"""

    normalized = _normalize(text)
    if not normalized.strip():
        return []

    tokens: list[str] = []

    # 先抽取带分隔符的复合标识及子串，避免精确标识符被 jieba 拆丢
    for match in _IDENTIFIER_RE.finditer(normalized):
        ident = match.group(0).strip("._-")
        if not ident:
            continue
        if any(sep in ident for sep in (".", "_", "-")):
            tokens.append(ident)
            for part in re.split(r"[._-]+", ident):
                if part and (not filter_stopwords or part not in _STOPWORDS):
                    tokens.append(part)

    # 再用 jieba 搜索分词切分整句
    for raw in jieba.cut_for_search(normalized):
        tok = raw.strip().strip("._-")
        if not tok or not _VALID_TOKEN_RE.fullmatch(tok):
            continue
        if filter_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)

    return tokens


def tokenize_for_index(text: str) -> str:
    """将文本转为适合写入 FTS5 `tokens` 列的词元流。"""

    return " ".join(extract_tokens(text, filter_stopwords=False))


def build_fts5_query(query: str, *, max_terms: int = 16) -> str | None:
    """构造安全的 FTS5 OR 查询，避免长问句全 AND 零召回或特殊字符语法报错。"""

    raw_tokens = extract_tokens(query, filter_stopwords=True)
    if not raw_tokens:
        raw_tokens = extract_tokens(query, filter_stopwords=False)

    unique_tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen:
            continue
        seen.add(tok)
        unique_tokens.append(tok)
        if len(unique_tokens) >= max_terms:
            break

    if not unique_tokens:
        return None

    quoted = ['"' + tok.replace('"', '""') + '"' for tok in unique_tokens]
    return " OR ".join(quoted)
