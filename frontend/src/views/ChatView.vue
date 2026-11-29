<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { MenuIcon, SendIcon, SparklesIcon } from "@lucide/vue";

import CitationPanel from "@/components/CitationPanel.vue";
import ConversationList from "@/components/ConversationList.vue";
import TraceCard from "@/components/TraceCard.vue";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Textarea } from "@/components/ui/textarea";
import { citationIdMap, renderMarkdown } from "@/lib/markdown";
import { useChatStore } from "@/stores/chat";
import { useKbStore } from "@/stores/kb";

const emit = defineEmits<{
  openSettings: [];
}>();

const kbStore = useKbStore();
const chatStore = useChatStore();

const question = ref("");
const selectedKbIds = ref<string[]>([]);
const useRerank = ref(true);
const historySheetOpen = ref(false);
const messageListRef = ref<HTMLElement | null>(null);

const rerankConfigured = computed(() => Boolean(kbStore.status?.rerankConfigured));

const activeConversation = computed(
  () => chatStore.conversations.find((c) => c.id === chatStore.activeConversationId) ?? null,
);

const activeKbNames = computed(() => {
  const ids = activeConversation.value?.kbIds ?? selectedKbIds.value;
  return ids
    .map((id) => kbStore.kbs.find((kb) => kb.id === id)?.name)
    .filter((name): name is string => Boolean(name));
});

const effectiveKbIds = computed(() =>
  selectedKbIds.value.length > 0
    ? selectedKbIds.value
    : kbStore.kbs.map((kb) => kb.id),
);

onMounted(() => {
  void chatStore.loadConversations();
});

watch(
  () => kbStore.kbs,
  (kbs) => {
    if (selectedKbIds.value.length === 0 && kbs.length > 0) {
      selectedKbIds.value = kbStore.activeKbId ? [kbStore.activeKbId] : [kbs[0]!.id];
    }
  },
  { immediate: true },
);

watch(
  () => [chatStore.messages.length, chatStore.streamingAnswer, chatStore.streamingTrace.length],
  async () => {
    await nextTick();
    if (messageListRef.value) {
      messageListRef.value.scrollTop = messageListRef.value.scrollHeight;
    }
  },
);

function toggleKbSelection(kbId: string): void {
  if (selectedKbIds.value.includes(kbId)) {
    if (selectedKbIds.value.length > 1) {
      selectedKbIds.value = selectedKbIds.value.filter((id) => id !== kbId);
    }
  } else {
    selectedKbIds.value = [...selectedKbIds.value, kbId];
  }
}

async function handleSend(): Promise<void> {
  const text = question.value.trim();
  if (!text || chatStore.streaming) return;
  question.value = "";
  const rerankFlag = rerankConfigured.value ? useRerank.value : null;
  await chatStore.sendQuestion(text, effectiveKbIds.value, rerankFlag);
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

function startNewChat(): void {
  void chatStore.selectConversation("");
  historySheetOpen.value = false;
}

function onHeaderRerankClick(): void {
  if (rerankConfigured.value) {
    useRerank.value = !useRerank.value;
  } else {
    emit("openSettings");
  }
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-1 overflow-hidden">
    <!-- Desktop conversation sidebar -->
    <aside class="hidden w-64 shrink-0 border-r bg-card xl:block">
      <ConversationList
        :conversations="chatStore.conversations"
        :active-id="chatStore.activeConversationId"
        @select="chatStore.selectConversation"
        @create="startNewChat"
        @rename="chatStore.renameConversation"
        @toggle-pin="chatStore.togglePinConversation"
        @delete="chatStore.deleteConversation"
      />
    </aside>

    <!-- Main chat column -->
    <div class="flex min-w-0 flex-1 flex-col">
      <header class="flex h-12 shrink-0 items-center justify-between gap-2 border-b bg-card px-4">
        <div class="flex min-w-0 items-center gap-2">
          <Button
            variant="ghost"
            size="icon-sm"
            type="button"
            class="xl:hidden"
            aria-label="会话列表"
            @click="historySheetOpen = true"
          >
            <MenuIcon class="size-4" />
          </Button>
          <span class="truncate text-sm font-medium">
            {{ activeConversation?.title || "新对话" }}
          </span>
          <div class="hidden flex-wrap gap-1 sm:flex">
            <Badge v-for="name in activeKbNames" :key="name" variant="secondary">
              {{ name }}
            </Badge>
          </div>
        </div>

        <div v-if="kbStore.status" class="flex shrink-0 items-center gap-1.5">
          <Badge variant="outline">
            {{ kbStore.status.embeddingConfigured ? "混合检索" : "关键词检索" }}
          </Badge>
          <button
            type="button"
            class="inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs transition-colors"
            :class="
              rerankConfigured && useRerank
                ? 'border-primary/40 bg-primary/10 text-primary'
                : 'border-border text-muted-foreground hover:text-foreground'
            "
            :title="rerankConfigured ? '点击切换本次对话是否启用 Reranker 精排' : '前往模型设置配置 Reranker'"
            @click="onHeaderRerankClick"
          >
            <SparklesIcon class="size-3" />
            <span>
              {{
                rerankConfigured
                  ? useRerank
                    ? "Reranker 开"
                    : "Reranker 关"
                  : "配置 Reranker"
              }}
            </span>
          </button>
        </div>
      </header>

      <div
        ref="messageListRef"
        class="flex-1 overflow-y-auto px-4 py-6"
        @click="handleMessageClick"
      >
        <div class="mx-auto flex w-full max-w-3xl flex-col gap-5">
          <Alert v-if="kbStore.status && !kbStore.status.llmConfigured">
            <AlertDescription class="flex flex-wrap items-center justify-between gap-2">
              <span>尚未配置对话模型密钥，请配置模型地址与 API Key 后再提问。</span>
              <Button variant="outline" size="sm" type="button" @click="emit('openSettings')">
                前往模型设置
              </Button>
            </AlertDescription>
          </Alert>

          <div
            v-if="chatStore.messages.length === 0 && !chatStore.streaming"
            class="flex flex-col items-center gap-4 py-12 text-center"
          >
            <h2 class="text-lg font-semibold">基于个人资料库提问</h2>
            <p class="max-w-md text-sm text-muted-foreground">
              检索结果优先引用你上传的文档原文，每条结论都带可点击核对的出处编号。
            </p>
            <div v-if="!activeConversation && kbStore.kbs.length > 0" class="flex flex-wrap justify-center gap-2">
              <button
                v-for="kb in kbStore.kbs"
                :key="kb.id"
                type="button"
                class="rounded-full border px-3 py-1 text-xs transition-colors"
                :class="
                  selectedKbIds.includes(kb.id)
                    ? 'border-primary bg-primary text-primary-foreground'
                    : 'bg-card text-muted-foreground hover:text-foreground'
                "
                @click="toggleKbSelection(kb.id)"
              >
                {{ kb.name }}
              </button>
            </div>
          </div>

          <template v-for="msg in chatStore.messages" :key="msg.id">
            <div v-if="msg.role === 'user'" class="flex justify-end">
              <div class="max-w-[82%] rounded-lg bg-secondary px-4 py-2.5 text-sm leading-6 whitespace-pre-wrap">
                {{ msg.content }}
              </div>
            </div>

            <div v-else class="flex flex-col gap-2">
              <TraceCard v-if="msg.trace.length > 0" :trace="msg.trace" />
              <div
                v-if="msg.insufficientEvidence"
                class="rounded-md border bg-secondary/70 px-3 py-2 text-xs text-muted-foreground"
              >
                当前知识库未覆盖该问题或证据不足，请参考以下说明。
              </div>
              <div
                class="markdown-body text-sm leading-7 text-foreground"
                v-html="renderMarkdown(msg.content, citationIdMap(msg.citations))"
              />
            </div>
          </template>

          <div v-if="chatStore.stage" class="flex flex-col gap-2">
            <TraceCard :trace="chatStore.streamingTrace" live />
            <span class="text-xs text-muted-foreground">
              {{ chatStore.stage === "retrieving" ? "正在检索相关片段..." : "正在生成回答..." }}
            </span>
            <div
              v-if="chatStore.streamingAnswer"
              class="markdown-body text-sm leading-7 text-foreground"
              v-html="renderMarkdown(chatStore.streamingAnswer)"
            />
          </div>

          <Alert v-if="chatStore.askError" variant="destructive">
            <AlertDescription>{{ chatStore.askError }}</AlertDescription>
          </Alert>
        </div>
      </div>

      <div class="shrink-0 border-t bg-card px-4 py-3">
        <div class="mx-auto flex w-full max-w-3xl flex-col gap-2">
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
            <div class="flex flex-wrap items-center gap-2">
              <label
                v-if="rerankConfigured"
                class="inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-1 transition-colors"
                :class="
                  useRerank
                    ? 'border-primary/40 bg-primary/5 text-foreground'
                    : 'border-border bg-background text-muted-foreground'
                "
              >
                <input
                  v-model="useRerank"
                  type="checkbox"
                  class="accent-primary"
                  :disabled="chatStore.streaming"
                />
                <span>启用 Reranker 精排</span>
              </label>
              <button
                v-else
                type="button"
                class="inline-flex items-center gap-1 rounded-md border border-dashed px-2 py-1 text-xs text-muted-foreground transition-colors hover:border-foreground/40 hover:text-foreground"
                @click="emit('openSettings')"
              >
                <SparklesIcon class="size-3" />
                <span>未启用 Reranker，点击前往配置</span>
              </button>
            </div>
            <span class="hidden sm:inline">Enter 发送 · Shift+Enter 换行</span>
          </div>
          <div class="flex items-end gap-2">
            <Textarea
              v-model="question"
              rows="2"
              placeholder="输入问题，Enter 发送 / Shift+Enter 换行..."
              class="min-h-[44px] max-h-36 resize-none"
              :disabled="chatStore.streaming"
              @keydown="onInputKeydown"
            />
            <Button
              type="button"
              class="h-10 shrink-0"
              :disabled="!question.trim() || chatStore.streaming || kbStore.kbs.length === 0"
              @click="handleSend"
            >
              <SendIcon class="size-4" />
              发送
            </Button>
          </div>
        </div>
      </div>
    </div>

    <!-- Desktop citation panel -->
    <aside
      v-if="chatStore.activeCitation"
      class="hidden w-80 shrink-0 overflow-y-auto border-l bg-card p-4 lg:block"
    >
      <CitationPanel :citation="chatStore.activeCitation" @close="chatStore.closeCitation" />
    </aside>

    <!-- Mobile conversation drawer -->
    <Sheet v-model:open="historySheetOpen">
      <SheetContent side="left" class="w-72 p-0">
        <SheetHeader class="sr-only">
          <SheetTitle>会话列表</SheetTitle>
        </SheetHeader>
        <ConversationList
          :conversations="chatStore.conversations"
          :active-id="chatStore.activeConversationId"
          @select="(id) => { chatStore.selectConversation(id); historySheetOpen = false; }"
          @create="startNewChat"
          @rename="chatStore.renameConversation"
          @toggle-pin="chatStore.togglePinConversation"
          @delete="chatStore.deleteConversation"
        />
      </SheetContent>
    </Sheet>

    <!-- Mobile citation drawer -->
    <Sheet
      :open="chatStore.activeCitation !== null"
      @update:open="(v) => { if (!v) chatStore.closeCitation(); }"
    >
      <SheetContent side="right" class="w-80 p-4 lg:hidden">
        <SheetHeader class="sr-only">
          <SheetTitle>引用原文</SheetTitle>
        </SheetHeader>
        <CitationPanel :citation="chatStore.activeCitation" @close="chatStore.closeCitation" />
      </SheetContent>
    </Sheet>
  </div>
</template>

<style scoped>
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
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--secondary);
  padding: 0.75rem;
  font-size: 0.825rem;
}
.markdown-body :deep(code) {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.markdown-body :deep(.md-citation) {
  display: inline-flex;
  align-items: center;
  margin: 0 2px;
  border-radius: 4px;
  padding: 0 4px;
  font-size: 0.75rem;
  font-weight: 500;
  color: var(--primary);
  background: color-mix(in srgb, var(--primary) 10%, transparent);
  cursor: pointer;
}
.markdown-body :deep(.md-citation:hover) {
  background: color-mix(in srgb, var(--primary) 20%, transparent);
}
</style>
