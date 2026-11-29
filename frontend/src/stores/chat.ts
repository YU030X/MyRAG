import { defineStore } from "pinia";
import { ref } from "vue";

import { api, askMessageStream } from "@/api/client";
import type { CitationItem, ConversationItem, MessageItem, TraceStep } from "@/api/types";

export const useChatStore = defineStore("chat", () => {
  const conversations = ref<ConversationItem[]>([]);
  const activeConversationId = ref("");
  const messages = ref<MessageItem[]>([]);
  const loadingConversations = ref(false);
  const loadingMessages = ref(false);

  const streaming = ref(false);
  const stage = ref<"retrieving" | "generating" | "">("");
  const streamingAnswer = ref("");
  const streamingTrace = ref<TraceStep[]>([]);
  const askError = ref("");
  const activeCitation = ref<CitationItem | null>(null);

  async function loadConversations(): Promise<void> {
    loadingConversations.value = true;
    try {
      conversations.value = await api.listConversations();
      if (
        activeConversationId.value &&
        !conversations.value.some((c) => c.id === activeConversationId.value)
      ) {
        activeConversationId.value = "";
        messages.value = [];
        activeCitation.value = null;
      }
    } finally {
      loadingConversations.value = false;
    }
  }

  async function selectConversation(convId: string): Promise<void> {
    activeConversationId.value = convId;
    activeCitation.value = null;
    askError.value = "";
    if (!convId) {
      messages.value = [];
      return;
    }
    loadingMessages.value = true;
    try {
      messages.value = await api.listMessages(convId);
    } finally {
      loadingMessages.value = false;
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
    await api.deleteConversation(convId);
    if (activeConversationId.value === convId) {
      activeConversationId.value = "";
      messages.value = [];
      activeCitation.value = null;
    }
    await loadConversations();
  }

  async function sendQuestion(
    question: string,
    fallbackKbIds: string[],
    useRerank?: boolean | null,
  ): Promise<void> {
    const trimmed = question.trim();
    if (!trimmed || streaming.value) return;

    askError.value = "";
    streamingTrace.value = [];
    let convId = activeConversationId.value;
    if (!convId) {
      if (fallbackKbIds.length === 0) {
        askError.value = "请先创建一个知识库后再提问";
        return;
      }
      const created = await createConversation(fallbackKbIds);
      convId = created.id;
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
    streaming.value = true;
    stage.value = "retrieving";
    streamingAnswer.value = "";

    try {
      await askMessageStream(
        convId,
        trimmed,
        {
          onStage: (s) => {
            stage.value = s;
          },
          onDelta: (text) => {
            streamingAnswer.value += text;
          },
          onTraceStep: (step) => {
            streamingTrace.value.push(step);
          },
          onDone: (finalMsg) => {
            messages.value = [...messages.value, finalMsg];
            streamingAnswer.value = "";
            streamingTrace.value = [];
            stage.value = "";
          },
          onError: (msg) => {
            askError.value = msg;
            streamingTrace.value = [];
            stage.value = "";
          },
        },
        { useRerank },
      );
      await loadConversations();
    } catch (err) {
      askError.value = err instanceof Error ? err.message : "发送问题失败";
    } finally {
      streaming.value = false;
      streamingTrace.value = [];
      stage.value = "";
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
    openCitation,
    closeCitation,
  };
});
