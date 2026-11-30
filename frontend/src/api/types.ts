export interface SystemStatus {
  llmConfigured: boolean;
  llmModel: string;
  embeddingConfigured: boolean;
  embeddingModel: string;
  rerankConfigured: boolean;
  rerankModel: string;
  dataDir: string;
  staleDocumentCount: number;
}

export interface ModelSettings {
  llmBaseUrl: string;
  llmModel: string;
  llmApiKeySet: boolean;
  llmApiKeyMasked: string;
  llmConfigured: boolean;
  embeddingBaseUrl: string;
  embeddingModel: string;
  embeddingApiKeySet: boolean;
  embeddingApiKeyMasked: string;
  embeddingConfigured: boolean;
  rerankBaseUrl: string;
  rerankModel: string;
  rerankApiKeySet: boolean;
  rerankApiKeyMasked: string;
  rerankConfigured: boolean;
  rerankMinScore: number;
  retrievalTopK: number;
  retrievalMinScore: number;
  contextualRetrievalEnabled: boolean;
}

export interface ModelSettingsUpdate {
  llmBaseUrl?: string;
  llmApiKey?: string;
  llmModel?: string;
  embeddingBaseUrl?: string;
  embeddingApiKey?: string;
  embeddingModel?: string;
  rerankBaseUrl?: string;
  rerankApiKey?: string;
  rerankModel?: string;
  rerankMinScore?: number;
  retrievalTopK?: number;
  retrievalMinScore?: number;
  contextualRetrievalEnabled?: boolean;
}

export interface ModelTestRequest {
  target: "llm" | "embedding" | "rerank";
  baseUrl?: string;
  apiKey?: string;
  model?: string;
  llmApiKey?: string;
}

export interface ModelTestResponse {
  ok: boolean;
  message: string;
  dimension: number | null;
  topScore: number | null;
}

export interface SyncSummary {
  added: number;
  updated: number;
  deleted: number;
  unchanged: number;
  failed: number;
  status: "ok" | "partial" | "error";
  error: string | null;
}

export interface KnowledgeBase {
  id: string;
  name: string;
  description: string;
  syncDir: string | null;
  syncIntervalMinutes: number | null;
  syncOnStartup: boolean;
  lastSyncedAt: string | null;
  lastSyncSummary: SyncSummary | null;
  documentCount: number;
  chunkCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface KnowledgeBaseImportOut {
  knowledgeBase: KnowledgeBase;
  importedDocuments: number;
  skippedDocuments: number;
  warnings: string[];
}

export interface KnowledgeBaseInput {
  name: string;
  description?: string;
  syncDir?: string | null;
  syncIntervalMinutes?: number | null;
  syncOnStartup?: boolean;
}

export interface DocumentItem {
  id: string;
  kbId: string;
  title: string;
  sourceType: string;
  sourceUrl: string | null;
  sourceRelPath: string | null;
  tags: string[];
  status: "INDEXING" | "READY" | "STALE" | "FAILED";
  errorMessage: string | null;
  chunkCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface FolderSyncResult {
  kbId: string;
  syncDir: string;
  added: number;
  updated: number;
  deleted: number;
  unchanged: number;
  failed: number;
  errors: string[];
}

export interface TaskItem {
  title: string;
  status: "PENDING" | "RUNNING" | "READY" | "SKIPPED" | "FAILED";
  docId: string | null;
  errorMessage: string | null;
}

export interface TaskOut {
  id: string;
  kind: "batch_upload" | "reindex_kb" | "reindex_stale" | "sync_folder";
  kbId: string | null;
  status: "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
  total: number;
  completed: number;
  succeeded: number;
  skipped: number;
  failed: number;
  items: TaskItem[];
  createdAt: string;
  updatedAt: string;
}

export interface ChunkItem {
  id: string;
  chunkIndex: number;
  headingPath: string[];
  text: string;
  contextPrefix?: string | null;
  locator: Record<string, unknown>;
  hasEmbedding: boolean;
}

export interface CitationItem {
  citationId: string;
  displayLabel: string;
  docId: string;
  documentTitle: string;
  chunkId: string;
  locator: Record<string, unknown>;
  quote: string;
  highlight?: string | null;
}

export interface ConversationItem {
  id: string;
  kbIds: string[];
  title: string | null;
  pinned: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface TraceStep {
  step: "rewrite" | "retrieval" | "rerank" | "generate";
  status: "ok" | "skipped" | "degraded" | "refused";
  durationMs: number;
  summary: string;
  detail: Record<string, unknown>;
}

export type MessageFeedback = "helpful" | "retrieval_miss";

export interface MessageItem {
  id: string;
  conversationId: string;
  role: "user" | "assistant";
  content: string;
  citations: CitationItem[];
  trace: TraceStep[];
  insufficientEvidence: boolean;
  createdAt: string;
  feedback: MessageFeedback | null;
  feedbackNote: string | null;
}

export interface SearchFilters {
  docIds?: string[];
  sourceTypes?: string[];
  pathPrefix?: string;
  tags?: string[];
}

export interface SearchPayload extends SearchFilters {
  kbIds: string[];
  query: string;
  mode?: "auto" | "hybrid" | "keyword" | "vector";
  topK?: number | null;
  rrfK?: number | null;
  retrievalMinScore?: number | null;
  useRerank?: boolean | null;
  rerankMinScore?: number | null;
  mapToParent?: boolean;
  expandAdjacent?: boolean;
}

export interface SearchCandidate {
  chunkId: string;
  docId: string;
  kbId: string;
  documentTitle: string;
  chunkIndex: number;
  text: string;
  locator: Record<string, unknown>;
  vectorScore: number | null;
  keywordScore: number | null;
  fusionScore: number;
  rerankScore: number | null;
}

export interface SearchResponse {
  mode: "hybrid" | "keyword" | "vector";
  candidates: SearchCandidate[];
  reranked: boolean;
  rerankTopScore: number | null;
  degradedReason: string | null;
  keywordHits: number;
  vectorHits: number;
  rerankInputCount: number;
  rerankKeptCount: number;
  filteredOutCount: number;
  retrievalMs: number;
  rerankMs: number;
}

export function formatSyncSummary(summary: SyncSummary): string {
  if (summary.status === "error") return "上次同步失败";
  const parts = [
    summary.added > 0 ? `新增 ${summary.added}` : "",
    summary.updated > 0 ? `更新 ${summary.updated}` : "",
    summary.deleted > 0 ? `删除 ${summary.deleted}` : "",
    summary.failed > 0 ? `失败 ${summary.failed}` : "",
  ].filter(Boolean);
  return `上次同步：${parts.join("、") || "无变更"}`;
}

export function formatLocatorText(locator: Record<string, unknown>): string {
  const type = String(locator.type ?? "");
  const headingPath = Array.isArray(locator.headingPath)
    ? locator.headingPath.map(String).filter(Boolean).join(" / ")
    : "";

  if (type === "markdown" || type === "txt" || type === "text") {
    const start = locator.startLine;
    const end = locator.endLine;
    const lineText = start && end ? `第 ${start}-${end} 行` : "";
    return [headingPath, lineText].filter(Boolean).join(" · ") || "文本片段";
  }
  if (type === "pdf") {
    return locator.page ? `第 ${locator.page} 页` : "PDF 页面";
  }
  if (type === "docx") {
    const pos = locator.tableIndex
      ? `表格 ${locator.tableIndex} 第 ${locator.rowIndex} 行`
      : locator.paragraphIndex
        ? `第 ${locator.paragraphIndex} 段`
        : "";
    return [headingPath, pos].filter(Boolean).join(" · ") || "Word 段落";
  }
  if (type === "web") {
    return headingPath || String(locator.sourceUrl ?? "网页正文");
  }
  return "参考片段";
}
