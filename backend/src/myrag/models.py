from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    """对外统一输出 camelCase JSON，内部使用 snake_case。"""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )


class StatusResponse(ApiModel):
    llm_configured: bool
    llm_model: str
    embedding_configured: bool
    embedding_model: str
    data_dir: str


class KnowledgeBaseCreate(ApiModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)


class KnowledgeBaseUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)


class KnowledgeBaseOut(ApiModel):
    id: str
    name: str
    description: str
    document_count: int
    chunk_count: int
    created_at: str
    updated_at: str


class WebIngestRequest(ApiModel):
    url: str = Field(min_length=1, max_length=2000)
    title: str | None = Field(default=None, max_length=200)


class DocumentOut(ApiModel):
    id: str
    kb_id: str
    title: str
    source_type: str
    source_url: str | None = None
    status: str
    error_message: str | None = None
    chunk_count: int
    created_at: str
    updated_at: str


class ChunkOut(ApiModel):
    id: str
    chunk_index: int
    heading_path: list[str]
    text: str
    locator: dict[str, Any]
    has_embedding: bool


class SearchRequest(ApiModel):
    kb_ids: list[str] = Field(min_length=1)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchCandidateOut(ApiModel):
    chunk_id: str
    doc_id: str
    kb_id: str
    document_title: str
    chunk_index: int
    text: str
    locator: dict[str, Any]
    vector_score: float | None = None
    keyword_score: float | None = None
    fusion_score: float


class SearchResponse(ApiModel):
    mode: Literal["hybrid", "keyword"]
    candidates: list[SearchCandidateOut]


class ConversationCreate(ApiModel):
    kb_ids: list[str] = Field(min_length=1)
    title: str | None = Field(default=None, max_length=120)


class ConversationUpdate(ApiModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    pinned: bool | None = None


class ConversationOut(ApiModel):
    id: str
    kb_ids: list[str]
    title: str | None = None
    pinned: bool
    created_at: str
    updated_at: str


class CitationItem(ApiModel):
    citation_id: str
    display_label: str
    doc_id: str
    document_title: str
    chunk_id: str
    locator: dict[str, Any]
    quote: str


class MessageOut(ApiModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationItem]
    insufficient_evidence: bool
    created_at: str


class AskRequest(ApiModel):
    question: str = Field(min_length=1, max_length=4000)
