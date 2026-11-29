import { defineStore } from "pinia";
import { ref } from "vue";

import { api, pollTask } from "@/api/client";
import type { ChunkItem, DocumentItem, TaskOut } from "@/api/types";
import { useKbStore } from "./kb";

export const useDocumentsStore = defineStore("documents", () => {
  const documents = ref<DocumentItem[]>([]);
  const loading = ref(false);
  const uploading = ref(false);
  const task = ref<TaskOut | null>(null);
  const taskRunning = ref(false);
  const error = ref("");
  const searchQuery = ref("");
  let loadId = 0;

  const previewDoc = ref<DocumentItem | null>(null);
  const previewChunks = ref<ChunkItem[]>([]);
  const previewLoading = ref(false);

  async function loadDocuments(kbId: string): Promise<void> {
    const id = ++loadId;
    if (!kbId) {
      documents.value = [];
      loading.value = false;
      return;
    }
    loading.value = true;
    error.value = "";
    try {
      const list = await api.listDocuments(kbId, searchQuery.value);
      if (id === loadId) documents.value = list;
    } catch (err) {
      if (id === loadId) error.value = err instanceof Error ? err.message : "加载文档失败";
    } finally {
      if (id === loadId) loading.value = false;
    }
  }

  async function refreshIndexState(): Promise<void> {
    const kbStore = useKbStore();
    await Promise.all([kbStore.refreshStatus(), kbStore.loadKbs()]);
    await loadDocuments(kbStore.activeKbId);
  }

  async function runTask(start: () => Promise<TaskOut>): Promise<void> {
    if (taskRunning.value) return;
    taskRunning.value = true;
    task.value = null;
    error.value = "";
    try {
      await pollTask(await start(), (update) => {
        task.value = update;
      });
      await refreshIndexState();
    } catch (err) {
      error.value = err instanceof Error ? err.message : "文档任务请求失败";
    } finally {
      taskRunning.value = false;
    }
  }

  function uploadFiles(kbId: string, files: File[]): Promise<void> {
    return runTask(() => api.uploadDocumentsBatch(kbId, files));
  }

  function reindexKb(kbId: string): Promise<void> {
    return runTask(() => api.startReindexTask({ kbId }));
  }

  function syncKb(kbId: string): Promise<void> {
    return runTask(() => api.syncKnowledgeBaseAsync(kbId));
  }

  async function importWebUrl(kbId: string, url: string, title?: string): Promise<DocumentItem> {
    uploading.value = true;
    error.value = "";
    try {
      const doc = await api.importWeb(kbId, url, title);
      await Promise.all([loadDocuments(kbId), useKbStore().loadKbs()]);
      return doc;
    } catch (err) {
      error.value = err instanceof Error ? err.message : "导入网页失败";
      throw err;
    } finally {
      uploading.value = false;
    }
  }

  async function reindex(doc: DocumentItem): Promise<void> {
    error.value = "";
    await api.reindexDocument(doc.id);
    await refreshIndexState();
  }

  async function remove(doc: DocumentItem): Promise<void> {
    error.value = "";
    await api.deleteDocument(doc.id);
    await refreshIndexState();
  }

  async function openChunksPreview(doc: DocumentItem): Promise<void> {
    previewDoc.value = doc;
    previewChunks.value = [];
    previewLoading.value = true;
    try {
      previewChunks.value = await api.getDocumentChunks(doc.id);
    } finally {
      previewLoading.value = false;
    }
  }

  function closeChunksPreview(): void {
    previewDoc.value = null;
    previewChunks.value = [];
  }

  return {
    documents,
    loading,
    uploading,
    task,
    taskRunning,
    error,
    searchQuery,
    previewDoc,
    previewChunks,
    previewLoading,
    loadDocuments,
    uploadFiles,
    reindexKb,
    syncKb,
    refreshIndexState,
    importWebUrl,
    reindex,
    remove,
    openChunksPreview,
    closeChunksPreview,
  };
});
