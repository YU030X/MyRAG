import { defineStore } from "pinia";
import { ref } from "vue";

import { api, askMessageStream } from "@/api/client";
import type { CitationItem, ConversationItem, MessageItem, SearchFilters, TraceStep } from "@/api/types";

export const useChatStore = defineStore("chat", () => {
  const conversations = ref<ConversationItem[]>([]);
  const activeConversationId = ref("");
  const messages = ref<MessageItem[]>([]);
  const loadingConversations = ref(false);
  const loadingMessages = ref(false);
  const creatingConversation = ref(false);

  const streaming = ref(false);
  const stage = ref<"retrieving" | "generating" | "">("");
  const streamingAnswer = ref("");
  const streamingTrace = ref<TraceStep[]>([]);
  const askError = ref("");
  const activeCitation = ref<CitationItem | null>(null);
  let activeAbortController: AbortController | null = null;
  let messageLoadId = 0;

  function clearStreaming(): void {
    activeAbortController = null;
    streaming.value = false;
    stage.value = "";
    streamingAnswer.value = "";
    streamingTrace.value = [];
  }

  function stopStreaming(): void {
    if (!streaming.value || !activeAbortController) return;
    activeAbortController.abort();
    const answer = streamingAnswer.value.trim();
    if (answer) {
      messages.value.push({
        id: `stopped-${Date.now()}`,
        conversationId: activeConversationId.value,
        role: "assistant",
        content: `${answer}\n\n*（已手动停止生成）*`,
        citations: [],
        trace: [...streamingTrace.value],
        insufficientEvidence: false,
        createdAt: new Date().toISOString(),
      });
    }
    clearStreaming();
  }

  async function loadConversations(): Promise<void> {
    loadingConversations.value = true;
    try {
      conversations.value = await api.listConversations();
      if (
        activeConversationId.value &&
        !conversations.value.some((c) => c.id === activeConversationId.value)
      ) {
        await selectConversation("");
      }
    } finally {
      loadingConversations.value = false;
    }
  }

  async function selectConversation(convId: string): Promise<void> {
    stopStreaming();
    const loadId = ++messageLoadId;
    if (activeConversationId.value !== convId) messages.value = [];
    activeConversationId.value = convId;
    activeCitation.value = null;
    askError.value = "";
    loadingMessages.value = Boolean(convId);
    if (!convId) {
      messages.value = [];
      return;
    }
    try {
      const loaded = await api.listMessages(convId);
      if (loadId === messageLoadId) messages.value = loaded;
    } finally {
      if (loadId === messageLoadId) loadingMessages.value = false;
    }
  }

  async function createConversation(kbIds: string[]): Promise<ConversationItem> {
    const created = await api.createConversation(kbIds);
    await loadConversations();
    await selectConversation(created.id);
    return created;
  }

  async function renameConversation(convId: string, title: string): Promise<void> {
    await api.updateConversation(convId, { title });
    await loadConversations();
  }

  async function togglePinConversation(convId: string, pinned: boolean): Promise<void> {
    await api.updateConversation(convId, { pinned });
    await loadConversations();
  }

  async function deleteConversation(convId: string): Promise<void> {
    stopStreaming();
    await api.deleteConversation(convId);
    if (activeConversationId.value === convId) {
      await selectConversation("");
    }
    await loadConversations();
  }

  async function sendQuestion(
    question: string,
    fallbackKbIds: string[],
    useRerank?: boolean | null,
    filters?: SearchFilters,
  ): Promise<void> {
    const trimmed = question.trim();
    if (!trimmed || streaming.value || loadingMessages.value || creatingConversation.value) return;

    askError.value = "";
    streamingTrace.value = [];
    let convId = activeConversationId.value;
    const conversation = conversations.value.find((item) => item.id === convId);
    const scopeChanged = conversation && fallbackKbIds.length > 0 && (
      conversation.kbIds.length !== fallbackKbIds.length ||
      fallbackKbIds.some((id) => !conversation.kbIds.includes(id))
    );
    if (!convId || scopeChanged) {
      if (fallbackKbIds.length === 0) {
        askError.value = "请先创建一个知识库后再提问";
        return;
      }
      creatingConversation.value = true;
      try {
        const created = await createConversation(fallbackKbIds);
        convId = created.id;
      } catch (err) {
        askError.value = err instanceof Error ? err.message : "创建会话失败";
        return;
      } finally {
        creatingConversation.value = false;
      }
    }

    const tempUserMsg: MessageItem = {
      id: `temp-${Date.now()}`,
      conversationId: convId,
      role: "user",
      content: trimmed,
      citations: [],
      trace: [],
      insufficientEvidence: false,
      createdAt: new Date().toISOString(),
    };
    messages.value = [...messages.value, tempUserMsg];
    const controller = new AbortController();
    activeAbortController = controller;
    const isActive = () => activeAbortController === controller;
    streaming.value = true;
    stage.value = "retrieving";
    streamingAnswer.value = "";

    try {
      await askMessageStream(
        convId,
        trimmed,
        {
          onStage: (s) => {
            if (isActive()) stage.value = s;
          },
          onDelta: (text) => {
            if (isActive()) streamingAnswer.value += text;
          },
          onTraceStep: (step) => {
            if (isActive()) streamingTrace.value.push(step);
          },
          onDone: (finalMsg) => {
            if (!isActive()) return;
            messages.value = [...messages.value, finalMsg];
            clearStreaming();
          },
          onError: (msg) => {
            if (!isActive()) return;
            askError.value = msg;
            clearStreaming();
          },
        },
        { signal: controller.signal, useRerank, filters },
      );
      if (!controller.signal.aborted) await loadConversations();
    } catch (err) {
      if (controller.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
        if (isActive()) stopStreaming();
      } else if (isActive()) {
        askError.value = err instanceof Error ? err.message : "发送问题失败";
      }
    } finally {
      if (isActive()) clearStreaming();
    }
  }

  function openCitation(citationId: string): void {
    for (const msg of messages.value) {
      const found = msg.citations.find((c) => c.citationId === citationId);
      if (found) {
        activeCitation.value = found;
        return;
      }
    }
  }

  function closeCitation(): void {
    activeCitation.value = null;
  }

  return {
    conversations,
    activeConversationId,
    messages,
    loadingConversations,
    loadingMessages,
    creatingConversation,
    streaming,
    stage,
    streamingAnswer,
    streamingTrace,
    askError,
    activeCitation,
    loadConversations,
    selectConversation,
    createConversation,
    renameConversation,
    togglePinConversation,
    deleteConversation,
    sendQuestion,
    stopStreaming,
    openCitation,
    closeCitation,
  };
});
