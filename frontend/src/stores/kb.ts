import { defineStore } from "pinia";
import { ref } from "vue";

import { api } from "@/api/client";
import type { KnowledgeBase, SystemStatus } from "@/api/types";

export const useKbStore = defineStore("kb", () => {
  const status = ref<SystemStatus | null>(null);
  const kbs = ref<KnowledgeBase[]>([]);
  const activeKbId = ref("");
  const loading = ref(false);
  const error = ref("");

  async function refreshStatus(): Promise<void> {
    try {
      status.value = await api.getStatus();
    } catch {
      // status is non-blocking
    }
  }

  async function loadKbs(): Promise<void> {
    loading.value = true;
    error.value = "";
    try {
      const list = await api.listKbs();
      kbs.value = list;
      if (!activeKbId.value || !list.some((kb) => kb.id === activeKbId.value)) {
        activeKbId.value = list[0]?.id ?? "";
      }
    } catch (err) {
      error.value = err instanceof Error ? err.message : "加载知识库失败";
    } finally {
      loading.value = false;
    }
  }

  async function createKb(
    name: string,
    description: string,
    syncDir?: string | null,
  ): Promise<KnowledgeBase> {
    const created = await api.createKb(name, description, syncDir);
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
