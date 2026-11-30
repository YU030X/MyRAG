import { defineStore } from "pinia";
import { ref } from "vue";

import { api } from "@/api/client";
import type { KnowledgeBase, KnowledgeBaseInput, SystemStatus } from "@/api/types";

export const useKbStore = defineStore("kb", () => {
  const status = ref<SystemStatus | null>(null);
  const kbs = ref<KnowledgeBase[]>([]);
  const activeKbId = ref("");
  const loading = ref(false);
  const error = ref("");
  let loadId = 0;

  async function refreshStatus(): Promise<void> {
    try {
      status.value = await api.getStatus();
    } catch {
      // status is non-blocking
    }
  }

  async function loadKbs(): Promise<void> {
    const id = ++loadId;
    loading.value = true;
    error.value = "";
    try {
      const list = await api.listKbs();
      if (id !== loadId) return;
      kbs.value = list;
      if (!activeKbId.value || !list.some((kb) => kb.id === activeKbId.value)) {
        activeKbId.value = list[0]?.id ?? "";
      }
    } catch (err) {
      if (id === loadId) error.value = err instanceof Error ? err.message : "加载知识库失败";
    } finally {
      if (id === loadId) loading.value = false;
    }
  }

  async function createKb(payload: KnowledgeBaseInput): Promise<KnowledgeBase> {
    const created = await api.createKb(payload);
    await loadKbs();
    activeKbId.value = created.id;
    return created;
  }

  async function updateKb(
    kbId: string,
    patch: Parameters<typeof api.updateKb>[1],
  ): Promise<void> {
    await api.updateKb(kbId, patch);
    await loadKbs();
  }

  async function removeKb(kbId: string): Promise<void> {
    await api.deleteKb(kbId);
    if (activeKbId.value === kbId) activeKbId.value = "";
    await loadKbs();
  }

  function selectKb(kbId: string): void {
    activeKbId.value = kbId;
  }

  return {
    status,
    kbs,
    activeKbId,
    loading,
    error,
    refreshStatus,
    loadKbs,
    createKb,
    updateKb,
    removeKb,
    selectKb,
  };
});
