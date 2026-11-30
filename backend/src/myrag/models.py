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
    rerank_configured: bool
    rerank_model: str
    data_dir: str
    stale_document_count: int = 0


class KnowledgeBaseCreate(ApiModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)
    sync_dir: str | None = Field(default=None, max_length=1000)
    sync_interval_minutes: int | None = Field(default=None, ge=0, le=1440)
    sync_on_startup: bool = False


class KnowledgeBaseUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)
    sync_dir: str | None = Field(default=None, max_length=1000)
    sync_interval_minutes: int | None = Field(default=None, ge=0, le=1440)
    sync_on_startup: bool | None = None


class SyncSummaryOut(ApiModel):
    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0
    failed: int = 0
    status: Literal["ok", "partial", "error"] = "ok"
    error: str | None = None


class KnowledgeBaseOut(ApiModel):
    id: str
    name: str
    description: str
    sync_dir: str | None = None
    sync_interval_minutes: int | None = None
    sync_on_startup: bool = False
    last_synced_at: str | None = None
    last_sync_summary: SyncSummaryOut | None = None
    document_count: int
    chunk_count: int
    created_at: str
    updated_at: str


class KnowledgeBaseImportOut(ApiModel):
    knowledge_base: KnowledgeBaseOut
    imported_documents: int
    skipped_documents: int
    warnings: list[str] = Field(default_factory=list)


class WebIngestRequest(ApiModel):
    url: str = Field(min_length=1, max_length=2000)
    title: str | None = Field(default=None, max_length=200)


class DocumentOut(ApiModel):
    id: str
    kb_id: str
    title: str
    source_type: str
    source_url: str | None = None
    source_rel_path: str | None = None
    tags: list[str] = Field(default_factory=list)
    status: Literal["INDEXING", "READY", "STALE", "FAILED"]
    error_message: str | None = None
    chunk_count: int
    created_at: str
    updated_at: str


class DocumentUpdate(ApiModel):
    tags: list[str] = Field(default_factory=list, max_length=20)


class KnowledgeBaseReindexOut(ApiModel):
    kb_id: str
    total: int
    succeeded: int
    failed: int
    documents: list[DocumentOut]


class FolderSyncResultOut(ApiModel):
    kb_id: str
    sync_dir: str
    added: int
    updated: int
    deleted: int
    unchanged: int
    failed: int
    errors: list[str] = Field(default_factory=list)


class TaskItemOut(ApiModel):
    title: str
    status: Literal["PENDING", "RUNNING", "READY", "SKIPPED", "FAILED"]
    doc_id: str | None = None
    error_message: str | None = None


class TaskOut(ApiModel):
    id: str
    kind: Literal["batch_upload", "reindex_kb", "reindex_stale", "sync_folder"]
    kb_id: str | None
    status: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"]
    total: int
    completed: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    items: list[TaskItemOut]
    created_at: str
    updated_at: str


class ReindexTaskRequest(ApiModel):
    kb_id: str | None = None
    stale_only: bool = False


class ChunkOut(ApiModel):
    id: str
    chunk_index: int
    heading_path: list[str]
    text: str
    locator: dict[str, Any]
    has_embedding: bool
    context_prefix: str | None = None


class ChunkContextOut(ApiModel):
    document: DocumentOut
    chunk: ChunkOut
    chunks: list[ChunkOut]


class _DocumentScope(ApiModel):
    doc_ids: list[str] | None = None
    source_types: list[str] | None = None
    path_prefix: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = None


class SearchRequest(_DocumentScope):
    kb_ids: list[str] = Field(min_length=1)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["auto", "hybrid", "keyword", "vector"] = "auto"
    rrf_k: float | None = Field(default=None, gt=0, le=1000)
    retrieval_min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    use_rerank: bool | None = None
    rerank_min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    map_to_parent: bool = True
    expand_adjacent: bool = False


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
    rerank_score: float | None = None


class SearchResponse(ApiModel):
    mode: Literal["hybrid", "keyword", "vector"]
    candidates: list[SearchCandidateOut]
    reranked: bool = False
    rerank_top_score: float | None = None
    degraded_reason: str | None = None
    keyword_hits: int = 0
    vector_hits: int = 0
    rerank_input_count: int = 0
    rerank_kept_count: int = 0
    filtered_out_count: int = 0
    retrieval_ms: int = 0
    rerank_ms: int = 0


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
    highlight: str | None = None


class TraceStep(ApiModel):
    step: Literal["rewrite", "retrieval", "rerank", "generate"]
    status: Literal["ok", "skipped", "degraded", "refused"]
    duration_ms: int
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


class MessageOut(ApiModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationItem]
    trace: list[TraceStep] = Field(default_factory=list)
    insufficient_evidence: bool
    created_at: str
    feedback: Literal["helpful", "retrieval_miss"] | None = None
    feedback_note: str | None = None


class RegenerateRequest(_DocumentScope):
    use_rerank: bool | None = None


class AskRequest(RegenerateRequest):
    question: str = Field(min_length=1, max_length=4000)


class MessageFeedbackRequest(ApiModel):
    feedback: Literal["helpful", "retrieval_miss"] | None = None
    note: str | None = Field(default=None, max_length=500)


class ModelSettingsOut(ApiModel):
    llm_base_url: str
    llm_model: str
    llm_api_key_set: bool
    llm_api_key_masked: str
    llm_configured: bool
    embedding_base_url: str
    embedding_model: str
    embedding_api_key_set: bool
    embedding_api_key_masked: str
    embedding_configured: bool
    rerank_base_url: str
    rerank_model: str
    rerank_api_key_set: bool
    rerank_api_key_masked: str
    rerank_configured: bool
    rerank_min_score: float = Field(ge=0.0, le=1.0)
    retrieval_top_k: int
    retrieval_min_score: float
    contextual_retrieval_enabled: bool = False


class ModelSettingsUpdate(ApiModel):
    llm_base_url: str | None = Field(default=None, max_length=500)
    llm_api_key: str | None = Field(default=None, max_length=500)
    llm_model: str | None = Field(default=None, max_length=200)
    embedding_base_url: str | None = Field(default=None, max_length=500)
    embedding_api_key: str | None = Field(default=None, max_length=500)
    embedding_model: str | None = Field(default=None, max_length=200)
    rerank_base_url: str | None = Field(default=None, max_length=500)
    rerank_api_key: str | None = Field(default=None, max_length=500)
    rerank_model: str | None = Field(default=None, max_length=200)
    rerank_min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    contextual_retrieval_enabled: bool | None = None


class ModelTestRequest(ApiModel):
    target: Literal["llm", "embedding", "rerank"]
    base_url: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=200)
    llm_api_key: str | None = Field(default=None, max_length=500)


class ModelTestResponse(ApiModel):
    ok: bool
    message: str
    dimension: int | None = None
    top_score: float | None = None
