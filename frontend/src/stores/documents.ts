import { defineStore } from "pinia";
import { ref } from "vue";

import { api } from "@/api/client";
import type { ChunkItem, DocumentItem } from "@/api/types";
import { useKbStore } from "./kb";

export const useDocumentsStore = defineStore("documents", () => {
  const documents = ref<DocumentItem[]>([]);
  const loading = ref(false);
  const uploading = ref(false);
  const error = ref("");
  const searchQuery = ref("");

  const previewDoc = ref<DocumentItem | null>(null);
  const previewChunks = ref<ChunkItem[]>([]);
  const previewLoading = ref(false);

  async function loadDocuments(kbId: string): Promise<void> {
    if (!kbId) {
      documents.value = [];
      return;
    }
    loading.value = true;
    error.value = "";
    try {
      documents.value = await api.listDocuments(kbId, searchQuery.value);
    } catch (err) {
      error.value = err instanceof Error ? err.message : "加载文档失败";
    } finally {
      loading.value = false;
    }
  }

  async function uploadFile(kbId: string, file: File, title?: string): Promise<DocumentItem> {
    uploading.value = true;
    error.value = "";
    try {
      const doc = await api.uploadDocument(kbId, file, title);
      await Promise.all([loadDocuments(kbId), useKbStore().loadKbs()]);
      return doc;
    } catch (err) {
      error.value = err instanceof Error ? err.message : "上传文档失败";
      throw err;
    } finally {
      uploading.value = false;
    }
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
    await Promise.all([loadDocuments(doc.kbId), useKbStore().loadKbs()]);
  }

  async function remove(doc: DocumentItem): Promise<void> {
    error.value = "";
    await api.deleteDocument(doc.id);
    await Promise.all([loadDocuments(doc.kbId), useKbStore().loadKbs()]);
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
    error,
    searchQuery,
    previewDoc,
    previewChunks,
    previewLoading,
    loadDocuments,
    uploadFile,
    importWebUrl,
    reindex,
    remove,
    openChunksPreview,
    closeChunksPreview,
  };
});
