import { defineStore } from "pinia";
import { computed, ref } from "vue";

import { api, pollTask } from "@/api/client";
import type { ChunkItem, DocumentItem, TaskOut } from "@/api/types";
import { useKbStore } from "./kb";

export const useDocumentsStore = defineStore("documents", () => {
  const titleMatches = ref<DocumentItem[]>([]);
  const availableTags = ref<string[]>([]);
  const tagFilter = ref("");
  const documents = computed(() => {
    const key = tagFilter.value.toLowerCase();
    return key ? titleMatches.value.filter((doc) => doc.tags.some((tag) => tag.toLowerCase() === key))
      : titleMatches.value;
  });
  const loading = ref(false);
  const uploading = ref(false);
  const task = ref<TaskOut | null>(null);
  const taskRunning = ref(false);
  const error = ref("");
  const searchQuery = ref("");
  let loadId = 0;
  let loadedKbId = "";

  const previewDoc = ref<DocumentItem | null>(null);
  const previewChunks = ref<ChunkItem[]>([]);
  const previewLoading = ref(false);

  async function loadDocuments(kbId: string): Promise<void> {
    const id = ++loadId;
    if (loadedKbId !== kbId) {
      loadedKbId = kbId;
      titleMatches.value = [];
      availableTags.value = [];
      tagFilter.value = "";
    }
    if (!kbId) {
      loading.value = false;
      return;
    }
    loading.value = true;
    error.value = "";
    try {
      const query = searchQuery.value.trim();
      const all = api.listDocuments(kbId);
      const [allDocs, matchingDocs] = await Promise.all([
        all,
        query ? api.listDocuments(kbId, query) : all,
      ]);
      if (id !== loadId) return;
      titleMatches.value = matchingDocs;
      const byKey = new Map<string, string>();
      for (const doc of allDocs) {
        for (const tag of doc.tags) {
          const key = tag.toLowerCase();
          if (!byKey.has(key)) byKey.set(key, tag);
        }
      }
      availableTags.value = [...byKey.values()].sort((left, right) => left.localeCompare(right));
      tagFilter.value = byKey.get(tagFilter.value.toLowerCase()) ?? "";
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

  async function updateTags(doc: DocumentItem, tags: string[]): Promise<void> {
    const updated = await api.updateDocumentTags(doc.id, tags);
    if (previewDoc.value?.id === updated.id) previewDoc.value = updated;
    if (loadedKbId === doc.kbId) await loadDocuments(doc.kbId);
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
    availableTags,
    tagFilter,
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
    updateTags,
    openChunksPreview,
    closeChunksPreview,
  };
});
