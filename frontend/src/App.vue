<script setup lang="ts">
import { storeToRefs } from "pinia";
import { computed, nextTick, onMounted, ref, type Component } from "vue";
import {
  BookOpenIcon,
  BrainIcon,
  FileTextIcon,
  MenuIcon,
  MoonIcon,
  PanelLeftCloseIcon,
  PanelLeftOpenIcon,
  PlusIcon,
  SettingsIcon,
  SunIcon,
} from "@lucide/vue";

import { api, pollTask } from "@/api/client";
import type { TaskOut } from "@/api/types";
import ConversationList from "@/components/ConversationList.vue";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { useChatStore } from "@/stores/chat";
import { useDocumentsStore } from "@/stores/documents";
import { useKbStore } from "@/stores/kb";
import ChatView from "@/views/ChatView.vue";
import DocumentsView from "@/views/DocumentsView.vue";
import KnowledgeBasesView from "@/views/KnowledgeBasesView.vue";
import SettingsView from "@/views/SettingsView.vue";

type PageKey = "chat" | "knowledge-bases" | "documents" | "settings";

const pages: { key: PageKey; label: string; icon: Component }[] = [
  { key: "chat", label: "新对话", icon: PlusIcon },
  { key: "knowledge-bases", label: "知识库", icon: BookOpenIcon },
  { key: "documents", label: "文档管理", icon: FileTextIcon },
  { key: "settings", label: "模型设置", icon: SettingsIcon },
];

const kbStore = useKbStore();
const docStore = useDocumentsStore();
const chatStore = useChatStore();
const { status, kbs } = storeToRefs(kbStore);
const { conversations, activeConversationId } = storeToRefs(chatStore);

const activePage = ref<PageKey>("chat");
const collapsed = ref(false);
const mobileNavOpen = ref(false);
const darkMode = ref(false);
const mcpModalOpen = ref(false);
const chatViewRef = ref<InstanceType<typeof ChatView> | null>(null);

const staleTask = ref<TaskOut | null>(null);
const rebuildingStale = ref(false);
const staleRebuildError = ref("");

const totalDocCount = computed(() => kbs.value.reduce((sum, kb) => sum + kb.documentCount, 0));

const isNewChatNavActive = computed(
  () => activePage.value === "chat" && !activeConversationId.value,
);

function applyTheme(dark: boolean): void {
  darkMode.value = dark;
  document.documentElement.classList.toggle("dark", dark);
  try {
    window.localStorage.setItem("myrag-theme", dark ? "dark" : "light");
  } catch {
    // ignore storage errors
  }
}

function toggleTheme(): void {
  applyTheme(!darkMode.value);
}

function selectPage(page: PageKey): void {
  if (page === "chat") {
    void chatStore.selectConversation("");
    activePage.value = "chat";
    mobileNavOpen.value = false;
    void nextTick(() => chatViewRef.value?.focusInput());
    return;
  }
  activePage.value = page;
  mobileNavOpen.value = false;
}

function onSelectConversation(convId: string): void {
  activePage.value = "chat";
  mobileNavOpen.value = false;
  void chatStore.selectConversation(convId);
}

function onStartNewChat(): void {
  selectPage("chat");
}

function navItemCount(key: PageKey): number | null {
  if (key === "knowledge-bases") return kbs.value.length;
  if (key === "documents") return totalDocCount.value;
  return null;
}

function isNavActive(key: PageKey): boolean {
  if (key === "chat") return isNewChatNavActive.value;
  return activePage.value === key;
}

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

onMounted(() => {
  try {
    const saved = window.localStorage.getItem("myrag-theme");
    if (saved === "dark") applyTheme(true);
  } catch {
    // ignore
  }
  void Promise.all([kbStore.refreshStatus(), kbStore.loadKbs(), chatStore.loadConversations()]);
});
</script>

<template>
  <div class="flex h-dvh min-h-0 overflow-hidden bg-background text-foreground">
    <!-- Desktop unified sidebar -->
    <aside
      class="hidden shrink-0 flex-col border-r bg-card px-3 py-3.5 transition-[width] duration-200 lg:flex"
      :class="collapsed ? 'w-[66px]' : 'w-[244px]'"
    >
      <div
        class="flex items-center pb-3.5"
        :class="collapsed ? 'flex-col justify-center gap-2' : 'justify-between px-1'"
      >
        <div class="flex items-center gap-2.5">
          <span
            class="grid size-7 shrink-0 place-items-center rounded-lg bg-primary text-primary-foreground"
            aria-hidden="true"
          >
            <BrainIcon class="size-4" />
          </span>
          <span v-if="!collapsed" class="text-[14.5px] font-semibold tracking-tight">MyRAG</span>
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

      <nav class="flex flex-col gap-0.5" aria-label="主导航">
        <button
          v-for="page in pages"
          :key="page.key"
          type="button"
          class="flex items-center gap-2.5 rounded-[9px] px-2.5 py-2 text-[13.5px] transition-colors"
          :class="[
            collapsed ? 'justify-center px-0' : 'text-left',
            isNavActive(page.key)
              ? 'bg-[var(--selected-pill)] font-semibold text-foreground'
              : 'font-medium text-muted-foreground hover:bg-secondary hover:text-foreground',
          ]"
          :title="collapsed ? page.label : undefined"
          @click="selectPage(page.key)"
        >
          <component :is="page.icon" class="size-4 shrink-0" />
          <span v-if="!collapsed">{{ page.label }}</span>
          <span
            v-if="!collapsed && navItemCount(page.key) !== null"
            class="ml-auto rounded-full border bg-card px-1.5 font-mono text-[11px] font-normal text-muted-foreground"
          >
            {{ navItemCount(page.key) }}
          </span>
        </button>
      </nav>

      <div v-if="!collapsed" class="my-3 h-px bg-border" />

      <ConversationList
        v-if="!collapsed"
        :conversations="conversations"
        :active-id="activeConversationId"
        :highlight-active="activePage === 'chat'"
        @select="onSelectConversation"
        @create="onStartNewChat"
        @rename="chatStore.renameConversation"
        @toggle-pin="chatStore.togglePinConversation"
        @delete="chatStore.deleteConversation"
      />

      <div class="mt-auto flex flex-col gap-2 pt-2.5">
        <button
          v-if="!collapsed && status"
          type="button"
          class="flex flex-col gap-1.5 rounded-[11px] border bg-background px-2.5 py-2 text-left text-[11.5px] transition-colors hover:border-[var(--hairline-strong)] hover:bg-secondary"
          title="点击进入模型设置"
          @click="selectPage('settings')"
        >
          <div class="flex items-center gap-1.5">
            <span
              class="size-1.5 shrink-0 rounded-full"
              :class="status.llmConfigured ? 'bg-emerald-600 dark:bg-emerald-400' : 'bg-amber-600'"
            />
            <span class="text-muted-foreground">对话</span>
            <span class="ml-auto max-w-[120px] truncate font-mono text-foreground/80">
              {{ status.llmConfigured ? status.llmModel : "未配置" }}
            </span>
          </div>
          <div class="flex items-center gap-1.5">
            <span
              class="size-1.5 shrink-0 rounded-full"
              :class="status.embeddingConfigured ? 'bg-emerald-600 dark:bg-emerald-400' : 'bg-muted-foreground'"
            />
            <span class="text-muted-foreground">检索</span>
            <span class="ml-auto text-foreground/80">
              {{ status.embeddingConfigured ? "混合向量" : "纯关键词" }}
            </span>
          </div>
          <div class="flex items-center gap-1.5">
            <span
              class="size-1.5 shrink-0 rounded-full"
              :class="status.rerankConfigured ? 'bg-emerald-600 dark:bg-emerald-400' : 'bg-amber-600'"
            />
            <span class="text-muted-foreground">重排</span>
            <span class="ml-auto max-w-[120px] truncate font-mono text-foreground/80">
              {{ status.rerankConfigured ? "已开启" : "已关闭" }}
            </span>
          </div>
        </button>

        <div
          class="flex items-center gap-1.5"
          :class="collapsed ? 'justify-center' : 'justify-between'"
        >
          <button
            v-if="!collapsed"
            type="button"
            class="inline-flex items-center gap-1.5 rounded-full border bg-background px-2.5 py-1 text-[11.5px] text-muted-foreground transition-colors hover:border-[var(--hairline-strong)] hover:bg-secondary hover:text-foreground"
            @click="mcpModalOpen = true"
          >
            <span class="size-1.5 rounded-full bg-emerald-600 dark:bg-emerald-400" />
            <span class="font-mono">MCP · /mcp</span>
          </button>

          <Button
            variant="ghost"
            size="icon-sm"
            type="button"
            aria-label="切换明暗主题"
            title="切换明暗主题"
            @click="toggleTheme"
          >
            <SunIcon v-if="darkMode" class="size-4" />
            <MoonIcon v-else class="size-4" />
          </Button>
        </div>
      </div>
    </aside>

    <!-- Main workspace -->
    <div class="flex min-w-0 flex-1 flex-col overflow-hidden">
      <div class="flex h-12 shrink-0 items-center justify-between gap-2 border-b bg-card px-3 lg:hidden">
        <div class="flex items-center gap-2">
          <Button variant="ghost" size="icon-sm" type="button" @click="mobileNavOpen = true">
            <MenuIcon class="size-4" />
          </Button>
          <span class="grid size-6 place-items-center rounded-md bg-primary text-primary-foreground">
            <BrainIcon class="size-3.5" />
          </span>
          <span class="text-sm font-semibold">MyRAG</span>
        </div>
        <Button variant="ghost" size="icon-sm" type="button" aria-label="切换主题" @click="toggleTheme">
          <SunIcon v-if="darkMode" class="size-4" />
          <MoonIcon v-else class="size-4" />
        </Button>
      </div>

      <div
        v-if="(status?.staleDocumentCount ?? 0) > 0 || rebuildingStale || staleRebuildError"
        class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-amber-300 bg-amber-50 px-5 py-2 text-xs text-amber-950 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-100"
      >
        <div role="status" class="flex items-center gap-2">
          <span class="size-1.5 rounded-full bg-amber-600" />
          <span v-if="status && status.staleDocumentCount > 0" class="font-medium">
            模型已变更，有 {{ status.staleDocumentCount }} 篇文档待重建
          </span>
          <span v-if="rebuildingStale">
            {{ staleTask ? `重建中 ${staleTask.completed}/${staleTask.total}` : "正在提交重建任务…" }}
          </span>
          <span v-if="staleRebuildError">{{ staleRebuildError }}</span>
        </div>
        <Button
          v-if="(status?.staleDocumentCount ?? 0) > 0"
          variant="outline"
          size="sm"
          type="button"
          class="h-7 text-xs"
          :disabled="rebuildingStale"
          @click="rebuildStale"
        >
          一键重建
        </Button>
      </div>

      <main class="flex min-h-0 flex-1 flex-col overflow-y-auto">
        <ChatView
          v-if="activePage === 'chat'"
          ref="chatViewRef"
          @open-settings="selectPage('settings')"
        />
        <KnowledgeBasesView
          v-else-if="activePage === 'knowledge-bases'"
          @open-documents="selectPage('documents')"
          @open-chat="activePage = 'chat'"
        />
        <DocumentsView v-else-if="activePage === 'documents'" />
        <SettingsView v-else />
      </main>
    </div>

    <!-- Mobile nav drawer -->
    <Sheet v-model:open="mobileNavOpen">
      <SheetContent side="left" class="flex w-64 flex-col gap-3 p-3">
        <SheetHeader class="flex flex-row items-center gap-2 space-y-0 text-left">
          <span class="grid size-7 place-items-center rounded-lg bg-primary text-primary-foreground">
            <BrainIcon class="size-4" />
          </span>
          <SheetTitle>MyRAG</SheetTitle>
        </SheetHeader>
        <nav class="flex flex-col gap-1">
          <button
            v-for="page in pages"
            :key="page.key"
            type="button"
            class="flex items-center gap-2 rounded-lg px-3 py-2 text-sm"
            :class="
              isNavActive(page.key)
                ? 'bg-[var(--selected-pill)] font-medium text-foreground'
                : 'text-muted-foreground hover:bg-secondary'
            "
            @click="selectPage(page.key)"
          >
            <component :is="page.icon" class="size-4" />
            <span>{{ page.label }}</span>
          </button>
        </nav>
        <div class="h-px bg-border" />
        <ConversationList
          :conversations="conversations"
          :active-id="activeConversationId"
          :highlight-active="activePage === 'chat'"
          @select="onSelectConversation"
          @create="onStartNewChat"
          @rename="chatStore.renameConversation"
          @toggle-pin="chatStore.togglePinConversation"
          @delete="chatStore.deleteConversation"
        />
      </SheetContent>
    </Sheet>

    <!-- MCP Connection Dialog -->
    <Dialog v-model:open="mcpModalOpen">
      <DialogContent class="max-w-lg">
        <DialogHeader>
          <DialogTitle>MyRAG MCP Server 接入</DialogTitle>
        </DialogHeader>
        <div class="flex flex-col gap-3 text-xs">
          <p class="text-muted-foreground">
            单进程同时提供 Web UI 与标准 MCP 接口，外部客户端（Cursor / Claude Desktop / Codex）可直接检索并溯源本地知识库。
          </p>
          <div class="space-y-1">
            <div class="font-medium text-muted-foreground">Streamable HTTP（随 Web 主进程自动挂载）</div>
            <pre class="rounded-lg border bg-background p-2.5 font-mono">http://127.0.0.1:8000/mcp</pre>
          </div>
          <div class="space-y-1">
            <div class="font-medium text-muted-foreground">stdio 本地直连</div>
            <pre class="rounded-lg border bg-background p-2.5 font-mono">uv run python -m myrag.mcp_server</pre>
          </div>
          <div class="space-y-1">
            <div class="font-medium text-muted-foreground">暴露工具与资源</div>
            <pre class="overflow-x-auto rounded-lg border bg-background p-2.5 font-mono">Tools: list_knowledge_bases · list_documents · search_knowledge_base · get_chunk_context
Resource: myrag://kb/{kb_id}/doc/{doc_id}</pre>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  </div>
</template>
