<script setup lang="ts">
import { storeToRefs } from "pinia";
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  BookOpenIcon,
  CheckIcon,
  ChevronDownIcon,
  DownloadIcon,
  FileJson2Icon,
  MoreHorizontalIcon,
  SearchIcon,
  SlidersHorizontalIcon,
} from "@lucide/vue";

import { api, downloadConversationMarkdown } from "@/api/client";
import type { DocumentItem, MessageFeedback, SearchFilters } from "@/api/types";
import CitationPanel from "@/components/CitationPanel.vue";
import TraceCard from "@/components/TraceCard.vue";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { citationIdMap, renderMarkdown } from "@/lib/markdown";
import { useChatStore } from "@/stores/chat";
import { useKbStore } from "@/stores/kb";

const emit = defineEmits<{
  openSettings: [];
}>();

const kbStore = useKbStore();
const chatStore = useChatStore();
const { kbs, activeKbId, status } = storeToRefs(kbStore);
const {
  conversations,
  activeConversationId,
  messages,
  loadingMessages,
  creatingConversation,
  streaming,
  regeneratingMessageId,
  feedbackPendingIds,
  stage,
  streamingAnswer,
  streamingTrace,
  askError,
  activeCitation,
} = storeToRefs(chatStore);

const question = ref("");
const exporting = ref(false);
const exportingFeedback = ref(false);
const exportError = ref("");
const feedbackActions = [
  { value: "helpful", label: "有用" },
  { value: "retrieval_miss", label: "检索偏差" },
] as const satisfies readonly { value: MessageFeedback; label: string }[];
watch(activeConversationId, () => {
  exportError.value = "";
});
const selectedKbIds = ref<string[]>([]);
const kbPopoverOpen = ref(false);
const kbSearch = ref("");
const kbPickerRef = ref<HTMLElement | null>(null);
const kbSearchInputRef = ref<HTMLInputElement | null>(null);
const filterPopoverOpen = ref(false);
const filterPickerRef = ref<HTMLElement | null>(null);
const filterDocuments = ref<DocumentItem[]>([]);
const filterLoading = ref(false);
const filterError = ref("");
const filterDocIds = ref<string[]>([]);
const filterTags = ref<string[]>([]);
const pathPrefix = ref("");
const chatInputRef = ref<HTMLTextAreaElement | null>(null);
const messageListRef = ref<HTMLElement | null>(null);

const activeConversation = computed(
  () => conversations.value.find((c) => c.id === activeConversationId.value) ?? null,
);

const effectiveKbIds = computed(() =>
  selectedKbIds.value.length > 0 ? selectedKbIds.value : kbs.value.map((kb) => kb.id),
);
const conversationScopeChanged = computed(() => {
  const saved = activeConversation.value?.kbIds;
  const selected = effectiveKbIds.value;
  return saved && (saved.length !== selected.length || selected.some((id) => !saved.includes(id)));
});
const kbScopeKey = computed(() => JSON.stringify([...effectiveKbIds.value].sort()));
const tagOptions = computed(() => {
  const tags = new Map<string, string>();
  for (const doc of filterDocuments.value) {
    for (const tag of doc.tags) {
      const key = tag.toLowerCase();
      if (!tags.has(key)) tags.set(key, tag);
    }
  }
  return [...tags].sort(([, left], [, right]) => left.localeCompare(right));
});
const filterCount = computed(() =>
  filterDocIds.value.length + filterTags.value.length + Number(Boolean(pathPrefix.value.trim())),
);

const selectedKbs = computed(() =>
  selectedKbIds.value
    .map((id) => kbs.value.find((kb) => kb.id === id))
    .filter((kb): kb is (typeof kbs.value)[number] => Boolean(kb)),
);

const filteredKbs = computed(() => {
  const q = kbSearch.value.trim().toLowerCase();
  if (!q) return kbs.value;
  return kbs.value.filter((kb) => kb.name.toLowerCase().includes(q));
});

const canSend = computed(
  () =>
    Boolean(question.value.trim()) && !streaming.value && !loadingMessages.value &&
    !creatingConversation.value && kbs.value.length > 0,
);

watch(
  kbs,
  (list) => {
    const validIds = new Set(list.map((kb) => kb.id));
    selectedKbIds.value = selectedKbIds.value.filter((id) => validIds.has(id));
    if (selectedKbIds.value.length === 0 && list.length > 0) {
      selectedKbIds.value =
        activeKbId.value && validIds.has(activeKbId.value) ? [activeKbId.value] : [list[0]!.id];
    }
  },
  { immediate: true },
);

watch(
  () => activeConversation.value?.kbIds.join(","),
  () => {
    if (activeConversation.value?.kbIds.length) {
      selectedKbIds.value = [...activeConversation.value.kbIds];
    }
  },
  { immediate: true },
);

watch(kbScopeKey, () => {
  filterDocIds.value = [];
  filterTags.value = [];
  filterDocuments.value = [];
});

watch([filterPopoverOpen, kbScopeKey], async ([open], _, onCleanup) => {
  if (!open) return;
  let current = true;
  onCleanup(() => { current = false; });
  filterLoading.value = true;
  filterError.value = "";
  try {
    const lists = await Promise.all(effectiveKbIds.value.map((id) => api.listDocuments(id)));
    if (current) filterDocuments.value = lists.flat();
  } catch (err) {
    if (current) filterError.value = err instanceof Error ? err.message : "加载筛选选项失败";
  } finally {
    if (current) filterLoading.value = false;
  }
});

watch(
  [
    () => messages.value.length,
    () => regeneratingMessageId.value ? "" : streamingAnswer.value,
    () => regeneratingMessageId.value ? 0 : streamingTrace.value.length,
  ],
  async () => {
    await nextTick();
    if (messageListRef.value) {
      messageListRef.value.scrollTop = messageListRef.value.scrollHeight;
    }
  },
);

function syncTextareaHeight(): void {
  const el = chatInputRef.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
}

function toggleKbPopover(): void {
  kbPopoverOpen.value = !kbPopoverOpen.value;
  if (kbPopoverOpen.value) {
    filterPopoverOpen.value = false;
    kbSearch.value = "";
    void nextTick(() => kbSearchInputRef.value?.focus());
  }
}

function toggleFilterPopover(): void {
  filterPopoverOpen.value = !filterPopoverOpen.value;
  if (filterPopoverOpen.value) kbPopoverOpen.value = false;
}

function clearFilters(): void {
  filterDocIds.value = [];
  filterTags.value = [];
  pathPrefix.value = "";
}

function toggleKbSelection(kbId: string): void {
  if (selectedKbIds.value.includes(kbId)) {
    if (selectedKbIds.value.length > 1) {
      selectedKbIds.value = selectedKbIds.value.filter((id) => id !== kbId);
    }
  } else {
    selectedKbIds.value = [...selectedKbIds.value, kbId];
  }
}

function onDocumentClick(event: MouseEvent): void {
  const target = event.target as Node;
  if (kbPopoverOpen.value && !kbPickerRef.value?.contains(target)) {
    kbPopoverOpen.value = false;
  }
  if (filterPopoverOpen.value && !filterPickerRef.value?.contains(target)) {
    filterPopoverOpen.value = false;
  }
}

function onDocumentKeydown(event: KeyboardEvent): void {
  if (event.key === "Escape") {
    kbPopoverOpen.value = false;
    filterPopoverOpen.value = false;
  }
}

onMounted(() => {
  document.addEventListener("click", onDocumentClick);
  document.addEventListener("keydown", onDocumentKeydown);
});

onBeforeUnmount(() => {
  document.removeEventListener("click", onDocumentClick);
  document.removeEventListener("keydown", onDocumentKeydown);
});

function currentFilters(): SearchFilters {
  const filters: SearchFilters = {};
  if (filterDocIds.value.length) filters.docIds = [...filterDocIds.value];
  if (filterTags.value.length) filters.tags = [...filterTags.value];
  if (pathPrefix.value.trim()) filters.pathPrefix = pathPrefix.value.trim();
  return filters;
}

async function handleSend(): Promise<void> {
  const text = question.value.trim();
  if (!canSend.value) return;
  question.value = "";
  kbPopoverOpen.value = false;
  filterPopoverOpen.value = false;
  void nextTick(syncTextareaHeight);
  await chatStore.sendQuestion(text, effectiveKbIds.value, undefined, currentFilters());
}

async function handleRegenerate(msgId: string): Promise<void> {
  await chatStore.regenerateMessage(msgId, {
    filters: conversationScopeChanged.value ? undefined : currentFilters(),
  });
}

function handleStop(): void {
  chatStore.stopStreaming();
}

function onInputKeydown(event: KeyboardEvent): void {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    void handleSend();
  }
}

function handleMessageClick(event: MouseEvent): void {
  const target = event.target as HTMLElement | null;
  const button = target?.closest<HTMLButtonElement>(".md-citation");
  const citationId = button?.dataset.citationId;
  if (citationId) {
    chatStore.openCitation(citationId);
  }
}

async function exportConversation(): Promise<void> {
  const convId = activeConversationId.value;
  if (!convId || exporting.value) return;
  exporting.value = true;
  exportError.value = "";
  try {
    await downloadConversationMarkdown(convId);
  } catch (err) {
    if (activeConversationId.value === convId) {
      exportError.value = err instanceof Error ? err.message : "导出 Markdown 失败";
    }
  } finally {
    exporting.value = false;
  }
}

async function exportFeedbackDataset(): Promise<void> {
  if (exportingFeedback.value) return;
  exportingFeedback.value = true;
  exportError.value = "";
  try {
    await api.downloadFeedbackEvalDataset();
  } catch (err) {
    exportError.value = err instanceof Error ? err.message : "导出偏差评测集失败";
  } finally {
    exportingFeedback.value = false;
  }
}

function focusInput(): void {
  chatInputRef.value?.focus();
}

defineExpose({ focusInput });
</script>

<template>
  <div class="relative flex h-full min-h-0 flex-1 overflow-hidden bg-[var(--chat-bg)]">
    <!-- Main chat column -->
    <div class="flex min-w-0 flex-1 flex-col bg-[var(--chat-bg)]">
      <header class="flex h-[52px] shrink-0 items-center justify-between gap-3 border-b bg-[var(--chat-bg)] px-6">
        <span class="truncate text-sm font-semibold">
          {{ activeConversation?.title || "新对话" }}
        </span>
        <DropdownMenu>
          <DropdownMenuTrigger as-child>
            <Button
              variant="ghost"
              size="icon-sm"
              type="button"
              class="shrink-0 text-muted-foreground hover:text-foreground"
              aria-label="更多操作"
              title="更多操作"
            >
              <MoreHorizontalIcon class="size-4" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" class="w-44">
            <DropdownMenuItem
              v-if="activeConversation && messages.length > 0"
              :disabled="exporting"
              @select="exportConversation"
            >
              <DownloadIcon class="size-3.5" />
              导出 Markdown
            </DropdownMenuItem>
            <DropdownMenuItem
              :disabled="exportingFeedback"
              @select="exportFeedbackDataset"
            >
              <FileJson2Icon class="size-3.5" />
              导出偏差评测集
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </header>

      <div
        ref="messageListRef"
        class="flex-1 overflow-y-auto bg-[var(--chat-bg)] px-6 pt-7 pb-9"
        @click="handleMessageClick"
      >
        <div class="mx-auto flex w-full max-w-[740px] flex-col gap-6">
          <Alert v-if="exportError" variant="destructive">
            <AlertDescription>{{ exportError }}</AlertDescription>
          </Alert>
          <Alert v-if="status && !status.llmConfigured">
            <AlertDescription class="flex flex-wrap items-center justify-between gap-2">
              <span>尚未配置对话模型密钥，请配置模型地址与 API Key 后再提问。</span>
              <Button variant="outline" size="sm" type="button" @click="emit('openSettings')">
                前往模型设置
              </Button>
            </AlertDescription>
          </Alert>

          <div
            v-if="messages.length === 0 && !streaming"
            class="flex flex-col items-center justify-center py-20 text-center"
          >
            <h1 class="text-[26px] font-semibold tracking-tight text-foreground">问点什么吧</h1>
          </div>

          <template v-for="msg in messages" :key="msg.id">
            <div v-if="msg.role === 'user'" class="flex justify-end">
              <div
                class="max-w-[82%] rounded-[16px] rounded-br-[4px] bg-[var(--selected-pill)] px-4 py-2.5 text-sm leading-6 whitespace-pre-wrap text-foreground"
              >
                {{ msg.content }}
              </div>
            </div>

            <div v-else class="flex flex-col gap-2.5">
              <template v-if="regeneratingMessageId === msg.id">
                <TraceCard :trace="streamingTrace" live />
                <div
                  v-if="streamingAnswer"
                  class="markdown-body text-[14.5px] leading-[1.76] text-foreground"
                  v-html="renderMarkdown(streamingAnswer)"
                />
              </template>
              <template v-else>
                <TraceCard v-if="msg.trace.length > 0" :trace="msg.trace" />
                <div
                  v-if="msg.insufficientEvidence"
                  class="rounded-lg border border-amber-300/70 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
                >
                  当前知识库未覆盖该问题或证据不足，请参考以下说明。
                </div>
                <div
                  class="markdown-body text-[14.5px] leading-[1.76] text-foreground"
                  v-html="renderMarkdown(msg.content, citationIdMap(msg.citations))"
                />
                <div v-if="msg.citations.length > 0" class="flex flex-wrap gap-1.5 pt-0.5">
                  <button
                    v-for="cite in msg.citations"
                    :key="cite.citationId"
                    type="button"
                    class="inline-flex items-center gap-1.5 rounded-[7px] border bg-card px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-foreground/30 hover:text-foreground"
                    @click="chatStore.openCitation(cite.citationId)"
                  >
                    <strong class="font-mono text-[11px] text-foreground">[{{ cite.displayLabel }}]</strong>
                    <span class="max-w-[200px] truncate">{{ cite.documentTitle }}</span>
                  </button>
                </div>
              </template>
              <div
                v-if="!msg.id.startsWith('stopped-')"
                class="flex flex-wrap items-center gap-1 text-xs text-muted-foreground"
              >
                <button
                  v-if="regeneratingMessageId === msg.id"
                  type="button"
                  class="rounded-full px-2 py-1 hover:bg-secondary hover:text-foreground"
                  @click="handleStop"
                >
                  停止生成
                </button>
                <button
                  v-else
                  type="button"
                  class="rounded-full px-2 py-1 hover:bg-secondary hover:text-foreground disabled:opacity-50"
                  :disabled="streaming || loadingMessages || creatingConversation || feedbackPendingIds.has(msg.id)"
                  @click="handleRegenerate(msg.id)"
                >
                  重新生成
                </button>
                <button
                  v-for="action in feedbackActions"
                  :key="action.value"
                  type="button"
                  class="rounded-full px-2 py-1 hover:bg-secondary hover:text-foreground disabled:opacity-50"
                  :class="{ 'bg-secondary text-foreground': msg.feedback === action.value }"
                  :aria-pressed="msg.feedback === action.value"
                  :disabled="regeneratingMessageId === msg.id || feedbackPendingIds.has(msg.id)"
                  @click="chatStore.setMessageFeedback(msg.id, msg.feedback === action.value ? null : action.value)"
                >
                  {{ action.label }}
                </button>
              </div>
            </div>
          </template>

          <div v-if="stage && !regeneratingMessageId" class="flex flex-col gap-2.5">
            <TraceCard :trace="streamingTrace" live />
            <div
              v-if="streamingAnswer"
              class="markdown-body text-[14.5px] leading-[1.76] text-foreground"
              v-html="renderMarkdown(streamingAnswer)"
            />
          </div>

          <Alert v-if="askError" variant="destructive">
            <AlertDescription>{{ askError }}</AlertDescription>
          </Alert>
        </div>
      </div>

      <!-- Floating Rounded Composer Dock -->
      <div
        class="shrink-0 px-6 pt-2.5 pb-5"
        style="background: linear-gradient(to top, var(--chat-bg) 80%, transparent)"
      >
        <div
          class="mx-auto flex w-full max-w-[740px] flex-col gap-2.5 rounded-2xl border border-[var(--hairline-strong)] bg-card px-3.5 pt-3 pb-2.5 shadow-[0_10px_26px_-10px_rgba(23,23,22,0.08)] transition-all focus-within:border-foreground/40 focus-within:ring-2 focus-within:ring-foreground/8"
        >
          <textarea
            ref="chatInputRef"
            v-model="question"
            rows="1"
            placeholder="向本地知识库提问，Enter 发送 / Shift+Enter 换行..."
            class="max-h-[140px] min-h-[30px] w-full resize-none bg-card text-sm leading-relaxed text-foreground outline-none placeholder:text-muted-foreground"
            :disabled="streaming"
            @input="syncTextareaHeight"
            @keydown="onInputKeydown"
          />

          <div class="relative flex items-center gap-2.5">
            <!-- Searchable Collapsible KB Multi-Select -->
            <div ref="kbPickerRef" class="relative min-w-0">
              <button
                type="button"
                class="inline-flex min-h-8 max-w-full items-center gap-1.5 rounded-[9px] border px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-[var(--hairline-strong)] hover:bg-secondary hover:text-foreground"
                :class="kbPopoverOpen ? 'border-[var(--hairline-strong)] bg-secondary text-foreground' : 'border-border'"
                :aria-expanded="kbPopoverOpen"
                aria-haspopup="listbox"
                @click.stop="toggleKbPopover"
              >
                <BookOpenIcon class="size-3.5 shrink-0 opacity-75" />
                <span class="inline-flex min-w-0 items-center gap-1 overflow-hidden">
                  <template v-if="selectedKbs.length > 0">
                    <span
                      v-for="kb in selectedKbs.slice(0, 2)"
                      :key="kb.id"
                      class="max-w-[140px] truncate rounded-full bg-[var(--selected-pill)] px-2 py-0.5 text-[11.5px] font-medium text-foreground"
                    >
                      {{ kb.name }}
                    </span>
                    <span
                      v-if="selectedKbs.length > 2"
                      class="shrink-0 font-mono text-[11px] text-muted-foreground"
                    >
                      +{{ selectedKbs.length - 2 }}
                    </span>
                  </template>
                  <span v-else class="text-muted-foreground">选择知识库</span>
                </span>
                <ChevronDownIcon
                  class="size-3.5 shrink-0 text-muted-foreground transition-transform"
                  :class="kbPopoverOpen ? 'rotate-180' : ''"
                />
              </button>

              <div
                v-if="kbPopoverOpen"
                role="listbox"
                aria-multiselectable="true"
                class="absolute bottom-[calc(100%+8px)] left-0 z-30 flex w-[min(300px,calc(100vw-64px))] flex-col gap-1.5 rounded-xl border border-[var(--hairline-strong)] bg-card p-2 shadow-xl"
              >
                <div class="relative flex items-center">
                  <SearchIcon
                    class="pointer-events-none absolute left-2.5 size-3.5 text-muted-foreground"
                  />
                  <input
                    ref="kbSearchInputRef"
                    v-model="kbSearch"
                    type="search"
                    placeholder="搜索知识库..."
                    class="h-8 w-full rounded-lg border bg-card pr-2.5 pl-8 text-xs outline-none focus:border-foreground/30"
                  />
                </div>

                <div class="flex max-h-52 flex-col gap-0.5 overflow-y-auto">
                  <p
                    v-if="filteredKbs.length === 0"
                    class="py-3 text-center text-xs text-muted-foreground"
                  >
                    未找到匹配的知识库
                  </p>
                  <button
                    v-for="kb in filteredKbs"
                    :key="kb.id"
                    type="button"
                    role="option"
                    :aria-selected="selectedKbIds.includes(kb.id)"
                    class="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition-colors"
                    :class="
                      selectedKbIds.includes(kb.id)
                        ? 'bg-[var(--selected-pill)] font-medium text-foreground'
                        : 'text-muted-foreground hover:bg-secondary hover:text-foreground'
                    "
                    @click="toggleKbSelection(kb.id)"
                  >
                    <span
                      class="grid size-4 shrink-0 place-items-center rounded border transition-colors"
                      :class="
                        selectedKbIds.includes(kb.id)
                          ? 'border-primary bg-primary text-primary-foreground'
                          : 'border-[var(--hairline-strong)] bg-card text-transparent'
                      "
                    >
                      <CheckIcon class="size-2.5" />
                    </span>
                    <span class="min-w-0 flex-1 truncate">{{ kb.name }}</span>
                    <span class="shrink-0 font-mono text-[11px] text-muted-foreground">
                      {{ kb.documentCount }} 篇
                    </span>
                  </button>
                </div>
                <p v-if="conversationScopeChanged" class="px-2 py-1 text-xs text-muted-foreground">
                  更改知识库后，下一条提问将开启新会话。
                </p>
              </div>
            </div>

            <div ref="filterPickerRef" class="shrink-0">
              <button
                type="button"
                class="inline-flex min-h-8 items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs text-muted-foreground hover:bg-secondary hover:text-foreground"
                :class="{ 'bg-secondary text-foreground': filterCount || filterPopoverOpen }"
                :aria-expanded="filterPopoverOpen"
                aria-controls="chat-search-filters"
                @click="toggleFilterPopover"
              >
                <SlidersHorizontalIcon class="size-3.5" />
                筛选 <span v-if="filterCount" class="tabular-nums">{{ filterCount }}</span>
              </button>

              <section
                v-if="filterPopoverOpen"
                id="chat-search-filters"
                aria-label="检索筛选"
                class="absolute bottom-[calc(100%+8px)] left-0 z-30 flex max-h-[50dvh] w-full max-w-[340px] flex-col gap-3 overflow-y-auto rounded-xl border border-[var(--hairline-strong)] bg-card p-3 text-xs shadow-xl"
              >
                <div class="flex items-center justify-between">
                  <span class="font-medium">检索范围</span>
                  <button
                    type="button"
                    :disabled="!filterCount"
                    class="rounded-full bg-secondary px-2 py-1 disabled:opacity-50"
                    @click="clearFilters"
                  >清空</button>
                </div>
                <p v-if="filterLoading" role="status" class="text-muted-foreground">正在加载筛选选项…</p>
                <p v-else-if="filterError" role="alert" class="text-muted-foreground">{{ filterError }}</p>
                <template v-else>
                  <fieldset class="min-w-0">
                    <legend class="mb-1.5 font-medium">标签</legend>
                    <p v-if="!tagOptions.length" class="text-muted-foreground">暂无标签</p>
                    <div class="flex max-h-24 flex-wrap gap-1.5 overflow-y-auto">
                      <label
                        v-for="[key, tag] in tagOptions"
                        :key="key"
                        class="inline-flex max-w-full items-center gap-1.5 rounded-full bg-secondary px-2 py-1"
                      >
                        <input v-model="filterTags" type="checkbox" :value="key" />
                        <span class="break-all">{{ tag }}</span>
                      </label>
                    </div>
                  </fieldset>
                  <fieldset class="min-w-0">
                    <legend class="mb-1.5 font-medium">指定文档</legend>
                    <p v-if="!filterDocuments.length" class="text-muted-foreground">暂无文档</p>
                    <div class="max-h-32 space-y-1 overflow-y-auto">
                      <label v-for="doc in filterDocuments" :key="doc.id" class="flex items-center gap-1.5">
                        <input v-model="filterDocIds" class="shrink-0" type="checkbox" :value="doc.id" />
                        <span class="truncate" :title="doc.sourceRelPath ?? doc.title">{{ doc.title }}</span>
                        <span v-if="effectiveKbIds.length > 1" class="ml-auto shrink-0 text-muted-foreground">
                          {{ kbs.find((kb) => kb.id === doc.kbId)?.name }}
                        </span>
                      </label>
                    </div>
                  </fieldset>
                </template>
                <label class="grid gap-1.5 font-medium">
                  目录前缀
                  <input
                    v-model="pathPrefix"
                    type="text"
                    maxlength="500"
                    placeholder="例如 docs/guide/"
                    class="h-8 rounded-lg border bg-card px-2 font-normal"
                  />
                </label>
              </section>
            </div>

            <button
              type="button"
              class="composer-send-btn ml-auto shrink-0"
              :class="{ 'is-ready': streaming || canSend }"
              :disabled="!streaming && !canSend"
              :aria-label="streaming ? '停止生成' : '发送问题'"
              :title="streaming ? '停止生成' : '发送问题'"
              @click="streaming ? handleStop() : handleSend()"
            >
              <svg
                v-if="streaming"
                class="composer-stop-icon"
                viewBox="0 0 24 24"
                fill="currentColor"
                aria-hidden="true"
              >
                <rect x="4" y="4" width="16" height="16" rx="3" />
              </svg>
              <svg
                v-else
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
              >
                <path d="M5 12h14" />
                <path d="m13 6 6 6-6 6" />
              </svg>
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- On-demand citation drawer (no global blur/overlay) -->
    <aside
      v-if="activeCitation"
      class="absolute inset-y-0 right-0 z-30 flex w-[min(360px,92vw)] shrink-0 flex-col border-l bg-card shadow-lg lg:static lg:z-auto lg:w-[360px] lg:shadow-none"
    >
      <CitationPanel :citation="activeCitation" @close="chatStore.closeCitation" />
    </aside>
  </div>
</template>

<style scoped>
.composer-send-btn.is-ready .composer-stop-icon {
  transform: none;
}

.markdown-body :deep(p) {
  margin-bottom: 0.65rem;
}
.markdown-body :deep(p:last-child) {
  margin-bottom: 0;
}
.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  margin: 0.4rem 0 0.65rem 1.25rem;
  list-style: revert;
}
.markdown-body :deep(pre) {
  margin: 0.6rem 0;
  overflow-x: auto;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--secondary);
  padding: 0.75rem;
  font-size: 0.825rem;
}
.markdown-body :deep(code) {
  font-family: var(--font-mono);
}
.markdown-body :deep(.md-citation) {
  display: inline-flex;
  align-items: center;
  margin: 0 2px;
  border-radius: 4px;
  border: 1px solid var(--hairline-strong);
  padding: 0 5px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 500;
  color: var(--foreground);
  background: var(--secondary);
  cursor: pointer;
  transition: background-color 140ms, color 140ms, border-color 140ms;
}
.markdown-body :deep(.md-citation:hover) {
  background: var(--primary);
  color: var(--primary-foreground);
  border-color: var(--primary);
}
</style>
