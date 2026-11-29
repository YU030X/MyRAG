<script setup lang="ts">
import { storeToRefs } from "pinia";
import { onMounted, ref, type Component } from "vue";
import {
  FileTextIcon,
  LibraryIcon,
  MenuIcon,
  MessagesSquareIcon,
  PanelLeftCloseIcon,
  PanelLeftOpenIcon,
  SettingsIcon,
  SlidersHorizontalIcon,
} from "@lucide/vue";

import { api, pollTask } from "@/api/client";
import type { TaskOut } from "@/api/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { useDocumentsStore } from "@/stores/documents";
import { useKbStore } from "@/stores/kb";
import ChatView from "@/views/ChatView.vue";
import DocumentsView from "@/views/DocumentsView.vue";
import KnowledgeBasesView from "@/views/KnowledgeBasesView.vue";
import PlaygroundView from "@/views/PlaygroundView.vue";
import SettingsView from "@/views/SettingsView.vue";

type PageKey = "chat" | "knowledge-bases" | "documents" | "playground" | "settings";

const pages: { key: PageKey; label: string; icon: Component }[] = [
  { key: "chat", label: "AI 问答", icon: MessagesSquareIcon },
  { key: "knowledge-bases", label: "知识库", icon: LibraryIcon },
  { key: "documents", label: "文档管理", icon: FileTextIcon },
  { key: "playground", label: "检索实验台", icon: SlidersHorizontalIcon },
  { key: "settings", label: "模型设置", icon: SettingsIcon },
];

const kbStore = useKbStore();
const docStore = useDocumentsStore();
const { status } = storeToRefs(kbStore);
const activePage = ref<PageKey>("chat");
const collapsed = ref(false);
const mobileNavOpen = ref(false);
const staleTask = ref<TaskOut | null>(null);
const rebuildingStale = ref(false);
const staleRebuildError = ref("");

async function rebuildStale(): Promise<void> {
  rebuildingStale.value = true;
  staleTask.value = null;
  staleRebuildError.value = "";
  try {
    const result = await pollTask(await api.startReindexTask({ staleOnly: true }), (task) => {
      staleTask.value = task;
    });
    if (result.failed > 0) {
      staleRebuildError.value = `有 ${result.failed} 篇文档重建失败`;
    } else if (result.status === "FAILED") {
      staleRebuildError.value = "重建任务失败";
    }
    await docStore.refreshIndexState();
  } catch (err) {
    staleRebuildError.value = err instanceof Error ? err.message : "重建任务请求失败";
  } finally {
    rebuildingStale.value = false;
  }
}

function selectPage(page: PageKey): void {
  activePage.value = page;
  mobileNavOpen.value = false;
}

onMounted(() => {
  void Promise.all([kbStore.refreshStatus(), kbStore.loadKbs()]);
});
</script>

<template>
  <div class="flex h-dvh min-h-0 overflow-hidden bg-background text-foreground">
    <!-- Desktop primary sidebar -->
    <aside
      class="hidden shrink-0 flex-col border-r bg-card transition-[width] duration-200 lg:flex"
      :class="collapsed ? 'w-16' : 'w-52'"
    >
      <div
        class="flex h-12 shrink-0 items-center border-b px-3"
        :class="collapsed ? 'justify-center' : 'justify-between'"
      >
        <div v-if="!collapsed" class="flex items-center gap-2">
          <span
            class="grid size-6 place-items-center rounded bg-primary text-xs font-semibold text-primary-foreground"
          >
            知
          </span>
          <span class="text-sm font-semibold">MyRAG</span>
        </div>
        <Button
          variant="ghost"
          size="icon-sm"
          type="button"
          :aria-label="collapsed ? '展开侧栏' : '折叠侧栏'"
          @click="collapsed = !collapsed"
        >
          <PanelLeftOpenIcon v-if="collapsed" class="size-4" />
          <PanelLeftCloseIcon v-else class="size-4" />
        </Button>
      </div>

      <nav class="flex flex-1 flex-col gap-1 p-2">
        <button
          v-for="page in pages"
          :key="page.key"
          type="button"
          class="flex items-center gap-2 rounded-md border px-2.5 py-2 text-sm transition-colors"
          :class="[
            collapsed ? 'justify-center' : 'text-left',
            activePage === page.key
              ? 'border-border bg-secondary font-medium text-foreground'
              : 'border-transparent text-muted-foreground hover:bg-secondary/70 hover:text-foreground',
          ]"
          :title="collapsed ? page.label : undefined"
          @click="selectPage(page.key)"
        >
          <component :is="page.icon" class="size-4 shrink-0" />
          <span v-if="!collapsed">{{ page.label }}</span>
        </button>
      </nav>

      <button
        v-if="!collapsed && kbStore.status"
        type="button"
        class="flex flex-col gap-1.5 border-t p-3 text-left text-xs text-muted-foreground transition-colors hover:bg-secondary/50"
        @click="selectPage('settings')"
      >
        <div class="flex items-center justify-between gap-1">
          <span>对话</span>
          <Badge :variant="kbStore.status.llmConfigured ? 'secondary' : 'outline'">
            {{ kbStore.status.llmConfigured ? kbStore.status.llmModel : "未配置" }}
          </Badge>
        </div>
        <div class="flex items-center justify-between gap-1">
          <span>检索</span>
          <Badge :variant="kbStore.status.embeddingConfigured ? 'secondary' : 'outline'">
            {{ kbStore.status.embeddingConfigured ? "混合向量" : "纯关键词" }}
          </Badge>
        </div>
        <div class="flex items-center justify-between gap-1">
          <span>重排</span>
          <Badge :variant="kbStore.status.rerankConfigured ? 'secondary' : 'outline'">
            {{ kbStore.status.rerankConfigured ? "已开启" : "未开启" }}
          </Badge>
        </div>
      </button>
    </aside>

    <!-- Main workspace -->
    <div class="flex min-w-0 flex-1 flex-col overflow-hidden">
      <div class="flex h-12 shrink-0 items-center gap-2 border-b bg-card px-3 lg:hidden">
        <Button variant="ghost" size="icon-sm" type="button" @click="mobileNavOpen = true">
          <MenuIcon class="size-4" />
        </Button>
        <span class="text-sm font-semibold">MyRAG 个人知识库</span>
      </div>

      <div
        v-if="(status?.staleDocumentCount ?? 0) > 0 || rebuildingStale || staleRebuildError"
        class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-amber-300 bg-amber-50 px-4 py-2 text-sm text-amber-950 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-100"
      >
        <div role="status">
          <p v-if="status && status.staleDocumentCount > 0" class="font-medium">
            模型已变更，有 {{ status.staleDocumentCount }} 篇文档待重建
          </p>
          <p v-if="rebuildingStale">
            {{ staleTask ? `重建中 ${staleTask.completed}/${staleTask.total}` : "正在提交重建任务…" }}
          </p>
          <p v-if="staleRebuildError">{{ staleRebuildError }}</p>
        </div>
        <Button
          v-if="(status?.staleDocumentCount ?? 0) > 0"
          variant="outline"
          size="sm"
          type="button"
          :disabled="rebuildingStale"
          @click="rebuildStale"
        >
          一键重建
        </Button>
      </div>

      <main class="flex min-h-0 flex-1 flex-col overflow-y-auto">
        <ChatView v-if="activePage === 'chat'" @open-settings="selectPage('settings')" />
        <KnowledgeBasesView
          v-else-if="activePage === 'knowledge-bases'"
          @open-documents="selectPage('documents')"
          @open-chat="selectPage('chat')"
        />
        <DocumentsView v-else-if="activePage === 'documents'" />
        <PlaygroundView v-else-if="activePage === 'playground'" />
        <SettingsView v-else />
      </main>
    </div>

    <!-- Mobile nav drawer -->
    <Sheet v-model:open="mobileNavOpen">
      <SheetContent side="left" class="w-60 p-3">
        <SheetHeader class="mb-3 text-left">
          <SheetTitle>MyRAG</SheetTitle>
        </SheetHeader>
        <nav class="flex flex-col gap-1">
          <button
            v-for="page in pages"
            :key="page.key"
            type="button"
            class="flex items-center gap-2 rounded-md px-3 py-2 text-sm"
            :class="activePage === page.key ? 'bg-secondary font-medium' : 'text-muted-foreground'"
            @click="selectPage(page.key)"
          >
            <component :is="page.icon" class="size-4" />
            <span>{{ page.label }}</span>
          </button>
        </nav>
      </SheetContent>
    </Sheet>
  </div>
</template>
