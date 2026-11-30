import { defineStore } from "pinia";
import { ref } from "vue";

import { api, askMessageStream, regenerateMessageStream } from "@/api/client";
import type { RegenerateOptions, StreamCallbacks } from "@/api/client";
import type {
  CitationItem, ConversationItem, MessageFeedback, MessageItem, SearchFilters, TraceStep,
} from "@/api/types";

export const useChatStore = defineStore("chat", () => {
  const conversations = ref<ConversationItem[]>([]);
  const activeConversationId = ref("");
  const messages = ref<MessageItem[]>([]);
  const loadingConversations = ref(false);
  const loadingMessages = ref(false);
  const creatingConversation = ref(false);

  const streaming = ref(false);
  const regeneratingMessageId = ref<string | null>(null);
  const feedbackPendingIds = ref(new Set<string>());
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
    regeneratingMessageId.value = null;
    stage.value = "";
    streamingAnswer.value = "";
    streamingTrace.value = [];
  }

  function stopStreaming(): void {
    if (!streaming.value || !activeAbortController) return;
    activeAbortController.abort();
    const answer = streamingAnswer.value.trim();
    if (answer && !regeneratingMessageId.value) {
      messages.value.push({
        id: `stopped-${Date.now()}`,
        conversationId: activeConversationId.value,
        role: "assistant",
        content: `${answer}\n\n*（已手动停止生成）*`,
        citations: [],
        trace: [...streamingTrace.value],
        insufficientEvidence: false,
        createdAt: new Date().toISOString(),
        feedback: null,
        feedbackNote: null,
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

  function streamCallbacks(
    controller: AbortController, onDone: (message: MessageItem) => void,
  ): StreamCallbacks {
    const isActive = () => activeAbortController === controller;
    return {
      onStage: (nextStage) => {
        if (isActive()) stage.value = nextStage;
      },
      onDelta: (text) => {
        if (isActive()) streamingAnswer.value += text;
      },
      onTraceStep: (step) => {
        if (isActive()) streamingTrace.value.push(step);
      },
      onDone: (message) => {
        if (!isActive()) return;
        onDone(message);
        clearStreaming();
      },
      onError: (message) => {
        if (!isActive()) return;
        askError.value = message;
        clearStreaming();
      },
    };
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
      feedback: null,
      feedbackNote: null,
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
        streamCallbacks(controller, (message) => {
          messages.value = [...messages.value, message];
        }),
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

  async function regenerateMessage(msgId: string, options?: RegenerateOptions): Promise<void> {
    const convId = activeConversationId.value;
    const original = messages.value.find((item) => item.id === msgId);
    if (
      !convId || original?.role !== "assistant" || msgId.startsWith("stopped-") ||
      streaming.value || loadingMessages.value || creatingConversation.value ||
      feedbackPendingIds.value.has(msgId)
    ) return;

    askError.value = "";
    const controller = new AbortController();
    activeAbortController = controller;
    regeneratingMessageId.value = msgId;
    streaming.value = true;
    stage.value = "retrieving";
    let completed = false;

    try {
      await regenerateMessageStream(
        convId,
        msgId,
        streamCallbacks(controller, (message) => {
          messages.value = messages.value.map((item) => item.id === msgId ? message : item);
          if (original.citations.some((item) => item.citationId === activeCitation.value?.citationId)) {
            closeCitation();
          }
          completed = true;
        }),
        { ...options, signal: controller.signal },
      );
      if (activeAbortController === controller) askError.value = "重新生成中断，请重试";
      if (completed) await loadConversations();
    } catch (err) {
      if (activeAbortController === controller && !controller.signal.aborted) {
        askError.value = err instanceof Error ? err.message : "重新生成失败";
      } else if (completed && activeConversationId.value === convId && !streaming.value) {
        askError.value = err instanceof Error ? err.message : "刷新会话列表失败";
      }
    } finally {
      if (activeAbortController === controller) clearStreaming();
    }
  }

  async function setMessageFeedback(
    msgId: string, feedback: MessageFeedback | null, note?: string | null,
  ): Promise<void> {
    const convId = activeConversationId.value;
    const message = messages.value.find((item) => item.id === msgId);
    if (
      !convId || message?.role !== "assistant" || msgId.startsWith("stopped-") ||
      feedbackPendingIds.value.has(msgId) || regeneratingMessageId.value === msgId
    ) return;

    askError.value = "";
    feedbackPendingIds.value.add(msgId);
    try {
      const updated = await api.updateMessageFeedback(convId, msgId, feedback, note);
      if (activeConversationId.value === convId) {
        messages.value = messages.value.map((item) => item.id === msgId
          ? { ...item, feedback: updated.feedback, feedbackNote: updated.feedbackNote }
          : item);
      }
    } catch (err) {
      if (activeConversationId.value === convId) {
        askError.value = err instanceof Error ? err.message : "保存反馈失败";
      }
    } finally {
      feedbackPendingIds.value.delete(msgId);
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
    regeneratingMessageId,
    feedbackPendingIds,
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
    regenerateMessage,
    setMessageFeedback,
    stopStreaming,
    openCitation,
    closeCitation,
  };
});
