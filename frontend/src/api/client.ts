import type {
  ChunkItem,
  ConversationItem,
  DocumentItem,
  FolderSyncResult,
  KnowledgeBase,
  KnowledgeBaseImportOut,
  KnowledgeBaseInput,
  MessageFeedback,
  MessageItem,
  ModelSettings,
  ModelSettingsUpdate,
  ModelTestRequest,
  ModelTestResponse,
  SearchFilters,
  SearchPayload,
  SearchResponse,
  SystemStatus,
  TaskOut,
  TraceStep,
} from "./types";

async function fetchResponse(url: string, init: RequestInit = {}): Promise<Response> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      // keep default status text
    }
    throw new Error(message);
  }
  return response;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetchResponse(url, init);
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

async function downloadAttachment(url: string, fallback: string): Promise<void> {
  const response = await fetchResponse(url);
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(disposition)?.[1];
  const filename = encoded ? decodeURIComponent(encoded) : fallback;
  const downloadUrl = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = downloadUrl;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
}

function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export const api = {
  getStatus: () => request<SystemStatus>("/api/status"),
  getSettings: () => request<ModelSettings>("/api/settings"),
  updateSettings: (payload: ModelSettingsUpdate) =>
    request<ModelSettings>("/api/settings", jsonInit("PUT", payload)),
  testModelConnection: (payload: ModelTestRequest) =>
    request<ModelTestResponse>("/api/settings/test", jsonInit("POST", payload)),

  // Knowledge Bases
  listKbs: () => request<KnowledgeBase[]>("/api/knowledge-bases"),
  createKb: (payload: KnowledgeBaseInput) =>
    request<KnowledgeBase>("/api/knowledge-bases", jsonInit("POST", payload)),
  updateKb: (
    kbId: string,
    patch: Partial<Omit<KnowledgeBaseInput, "syncOnStartup">> & { syncOnStartup?: boolean | null },
  ) =>
    request<KnowledgeBase>(`/api/knowledge-bases/${kbId}`, jsonInit("PATCH", patch)),
  deleteKb: (kbId: string) =>
    request<void>(`/api/knowledge-bases/${kbId}`, { method: "DELETE" }),
  exportKnowledgeBase: (kbId: string) =>
    downloadAttachment(`/api/knowledge-bases/${encodeURIComponent(kbId)}/export`, "knowledge-base.zip"),
  importKnowledgeBase: (file: File, name?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (name !== undefined) form.append("name", name);
    return request<KnowledgeBaseImportOut>("/api/knowledge-bases/import", {
      method: "POST",
      body: form,
    });
  },
  syncKnowledgeBase: (kbId: string) =>
    request<FolderSyncResult>(`/api/knowledge-bases/${kbId}/sync`, { method: "POST" }),
  syncKnowledgeBaseAsync: (kbId: string) =>
    request<TaskOut>(`/api/knowledge-bases/${kbId}/sync/async`, { method: "POST" }),

  // Documents
  listDocuments: (kbId: string, q = "", tag = "") => {
    const query = new URLSearchParams();
    if (q.trim()) query.set("q", q.trim());
    if (tag.trim()) query.set("tag", tag.trim());
    return request<DocumentItem[]>(`/api/knowledge-bases/${kbId}/documents${query.size ? `?${query}` : ""}`);
  },
  updateDocumentTags: (docId: string, tags: string[]) =>
    request<DocumentItem>(`/api/documents/${docId}`, jsonInit("PATCH", { tags })),
  uploadDocument: (kbId: string, file: File, title?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (title && title.trim()) form.append("title", title.trim());
    return request<DocumentItem>(`/api/knowledge-bases/${kbId}/documents`, {
      method: "POST",
      body: form,
    });
  },
  uploadDocumentsBatch: (kbId: string, files: File[]) => {
    const form = new FormData();
    for (const file of files) form.append("files", file);
    return request<TaskOut>(`/api/knowledge-bases/${kbId}/documents/batch`, {
      method: "POST",
      body: form,
    });
  },
  importWeb: (kbId: string, url: string, title?: string) =>
    request<DocumentItem>(
      `/api/knowledge-bases/${kbId}/documents/web`,
      jsonInit("POST", { url, title: title?.trim() || null }),
    ),
  getDocumentChunks: (docId: string) =>
    request<ChunkItem[]>(`/api/documents/${docId}/chunks`),
  reindexDocument: (docId: string) =>
    request<DocumentItem>(`/api/documents/${docId}/reindex`, { method: "POST" }),
  deleteDocument: (docId: string) =>
    request<void>(`/api/documents/${docId}`, { method: "DELETE" }),

  startReindexTask: (payload: { kbId?: string; staleOnly?: boolean }) =>
    request<TaskOut>("/api/tasks/reindex", jsonInit("POST", payload)),
  getTask: (taskId: string) => request<TaskOut>(`/api/tasks/${taskId}`),

  // Search
  search: (payload: SearchPayload) =>
    request<SearchResponse>("/api/search", jsonInit("POST", { ...payload, mode: payload.mode ?? "auto" })),

  // Conversations & Chat
  listConversations: () => request<ConversationItem[]>("/api/conversations"),
  exportConversationUrl: (convId: string) =>
    `/api/conversations/${encodeURIComponent(convId)}/export`,
  createConversation: (kbIds: string[], title?: string) =>
    request<ConversationItem>(
      "/api/conversations",
      jsonInit("POST", { kbIds, title: title?.trim() || null }),
    ),
  updateConversation: (convId: string, patch: { title?: string; pinned?: boolean }) =>
    request<ConversationItem>(`/api/conversations/${convId}`, jsonInit("PATCH", patch)),
  deleteConversation: (convId: string) =>
    request<void>(`/api/conversations/${convId}`, { method: "DELETE" }),
  listMessages: (convId: string) =>
    request<MessageItem[]>(`/api/conversations/${convId}/messages`),
  sendMessage: (convId: string, question: string, useRerank?: boolean | null, filters?: SearchFilters) =>
    request<MessageItem>(
      `/api/conversations/${convId}/messages`,
      jsonInit("POST", { ...filters, question, useRerank: useRerank ?? undefined }),
    ),
  updateMessageFeedback: (convId: string, msgId: string, feedback: MessageFeedback | null, note?: string | null) =>
    request<MessageItem>(
      `/api/conversations/${convId}/messages/${msgId}/feedback`,
      jsonInit("PATCH", { feedback, note }),
    ),
  downloadFeedbackEvalDataset: (feedback: MessageFeedback | "all" = "retrieval_miss", kbId?: string) => {
    const query = new URLSearchParams({ feedback });
    if (kbId) query.set("kbId", kbId);
    return downloadAttachment(`/api/feedback/eval-dataset?${query}`, "feedback-eval-dataset.json");
  },
};

export function downloadConversationMarkdown(convId: string): Promise<void> {
  return downloadAttachment(api.exportConversationUrl(convId), "conversation.md");
}

export async function pollTask(
  task: TaskOut,
  onUpdate: (task: TaskOut) => void,
): Promise<TaskOut> {
  onUpdate(task);
  while (task.status === "PENDING" || task.status === "RUNNING") {
    await new Promise<void>((resolve) => window.setTimeout(resolve, 500));
    task = await api.getTask(task.id);
    onUpdate(task);
  }
  return task;
}

export interface StreamCallbacks {
  onStage?: (stage: "retrieving" | "generating") => void;
  onTraceStep?: (step: TraceStep) => void;
  onDelta?: (text: string) => void;
  onDone?: (message: MessageItem) => void;
  onError?: (message: string) => void;
}

export interface RegenerateOptions {
  useRerank?: boolean | null;
  filters?: SearchFilters;
}

interface StreamOptions extends RegenerateOptions {
  signal?: AbortSignal;
}

export function askMessageStream(
  convId: string,
  question: string,
  callbacks: StreamCallbacks,
  options?: StreamOptions,
): Promise<void> {
  return streamMessage(`/api/conversations/${convId}/messages/stream`, { question }, callbacks, options);
}

export function regenerateMessageStream(
  convId: string,
  msgId: string,
  callbacks: StreamCallbacks,
  options?: StreamOptions,
): Promise<void> {
  return streamMessage(
    `/api/conversations/${convId}/messages/${msgId}/regenerate/stream`, {}, callbacks, options,
  );
}

async function streamMessage(
  url: string,
  body: { question?: string },
  callbacks: StreamCallbacks,
  options?: StreamOptions,
): Promise<void> {
  const payload = { ...options?.filters, ...body, useRerank: options?.useRerank ?? undefined };
  const response = await fetchResponse(url, { ...jsonInit("POST", payload), signal: options?.signal });

  if (!response.body) {
    throw new Error(`请求失败 (${response.status})`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    if (eventName === "stage") {
      const stage = payload.stage;
      if (stage === "retrieving" || stage === "generating") {
        callbacks.onStage?.(stage);
      }
    } else if (eventName === "trace_step") {
      callbacks.onTraceStep?.(payload as unknown as TraceStep);
    } else if (eventName === "delta") {
      if (typeof payload.text === "string") {
        callbacks.onDelta?.(payload.text);
      }
    } else if (eventName === "done") {
      callbacks.onDone?.(payload as unknown as MessageItem);
    } else if (eventName === "error") {
      callbacks.onError?.(String(payload.message ?? "生成失败"));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx = buffer.indexOf("\n\n");
    while (idx !== -1) {
      const block = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 2);
      if (block) processBlock(block);
      idx = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    processBlock(buffer.trim());
  }
}
