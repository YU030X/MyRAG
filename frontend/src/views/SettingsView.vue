<script setup lang="ts">
import { onMounted, ref } from "vue";
import { CheckCircle2Icon, PlugZapIcon, RotateCcwIcon, SaveIcon, XCircleIcon } from "@lucide/vue";

import { api } from "@/api/client";
import type { ModelSettings, ModelSettingsUpdate, ModelTestResponse } from "@/api/types";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useKbStore } from "@/stores/kb";

const kbStore = useKbStore();

const loading = ref(true);
const saving = ref(false);
const loadError = ref("");
const saveError = ref("");
const saveNotice = ref("");

const current = ref<ModelSettings | null>(null);
const clearLlmKey = ref(false);
const clearEmbeddingKey = ref(false);
const clearRerankKey = ref(false);
const rerankEnabled = ref(false);
const lastRerankModel = ref("BAAI/bge-reranker-v2-m3");

const activeLlmPreset = ref("");
const activeEmbPreset = ref("");
const activeRerankPreset = ref("");

const testingLlm = ref(false);
const llmTestResult = ref<ModelTestResponse | null>(null);
const testingEmbedding = ref(false);
const embeddingTestResult = ref<ModelTestResponse | null>(null);
const testingRerank = ref(false);
const rerankTestResult = ref<ModelTestResponse | null>(null);

const form = ref({
  llmBaseUrl: "",
  llmApiKey: "",
  llmModel: "",
  embeddingBaseUrl: "",
  embeddingApiKey: "",
  embeddingModel: "",
  rerankBaseUrl: "",
  rerankApiKey: "",
  rerankModel: "",
  rerankMinScore: 0.35,
  retrievalTopK: 6,
  retrievalMinScore: 0.25,
  contextualRetrievalEnabled: false,
});

function syncFromSettings(data: ModelSettings): void {
  current.value = data;
  form.value.llmBaseUrl = data.llmBaseUrl;
  form.value.llmApiKey = "";
  form.value.llmModel = data.llmModel;
  form.value.embeddingBaseUrl = data.embeddingBaseUrl;
  form.value.embeddingApiKey = "";
  form.value.embeddingModel = data.embeddingModel;
  form.value.rerankBaseUrl = data.rerankBaseUrl;
  form.value.rerankApiKey = "";
  form.value.rerankModel = data.rerankModel;
  form.value.rerankMinScore = data.rerankMinScore;
  rerankEnabled.value = Boolean(data.rerankModel.trim());
  if (data.rerankModel.trim()) {
    lastRerankModel.value = data.rerankModel.trim();
  }
  form.value.retrievalTopK = data.retrievalTopK;
  form.value.retrievalMinScore = data.retrievalMinScore;
  form.value.contextualRetrievalEnabled = data.contextualRetrievalEnabled;
  clearLlmKey.value = false;
  clearEmbeddingKey.value = false;
  clearRerankKey.value = false;
}

async function load(): Promise<void> {
  loading.value = true;
  loadError.value = "";
  try {
    const data = await api.getSettings();
    syncFromSettings(data);
  } catch (err) {
    loadError.value = err instanceof Error ? err.message : "加载模型配置失败";
  } finally {
    loading.value = false;
  }
}

onMounted(() => {
  void load();
});

function clearSavedLlmKey(): void {
  clearLlmKey.value = true;
  form.value.llmApiKey = "";
}

function clearSavedEmbeddingKey(): void {
  clearEmbeddingKey.value = true;
  form.value.embeddingApiKey = "";
}

function clearSavedRerankKey(): void {
  clearRerankKey.value = true;
  form.value.rerankApiKey = "";
}

function applyLlmPreset(provider: "deepseek" | "siliconflow" | "openai" | "ollama"): void {
  activeLlmPreset.value = provider;
  llmTestResult.value = null;
  if (provider === "deepseek") {
    form.value.llmBaseUrl = "https://api.deepseek.com/v1";
    form.value.llmModel = "deepseek-chat";
  } else if (provider === "siliconflow") {
    form.value.llmBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.llmModel = "deepseek-ai/DeepSeek-V3";
  } else if (provider === "openai") {
    form.value.llmBaseUrl = "https://api.openai.com/v1";
    form.value.llmModel = "gpt-4o-mini";
  } else {
    form.value.llmBaseUrl = "http://127.0.0.1:11434/v1";
    form.value.llmModel = "qwen2.5:7b";
  }
}

function applyEmbPreset(provider: "siliconflow" | "openai" | "ollama"): void {
  activeEmbPreset.value = provider;
  embeddingTestResult.value = null;
  if (provider === "siliconflow") {
    form.value.embeddingBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.embeddingModel = "BAAI/bge-m3";
  } else if (provider === "openai") {
    form.value.embeddingBaseUrl = "https://api.openai.com/v1";
    form.value.embeddingModel = "text-embedding-3-small";
  } else {
    form.value.embeddingBaseUrl = "http://127.0.0.1:11434/v1";
    form.value.embeddingModel = "bge-m3";
  }
}

function toggleRerankEnabled(enabled: boolean): void {
  rerankEnabled.value = enabled;
  rerankTestResult.value = null;
  if (enabled) {
    if (!form.value.rerankModel.trim()) {
      form.value.rerankModel = lastRerankModel.value || "BAAI/bge-reranker-v2-m3";
    }
  } else if (form.value.rerankModel.trim()) {
    lastRerankModel.value = form.value.rerankModel.trim();
  }
}

function onRerankToggleChange(event: Event): void {
  toggleRerankEnabled((event.target as HTMLInputElement).checked);
}

function applyRerankPreset(provider: "siliconflow" | "jina" | "cohere" | "ollama"): void {
  activeRerankPreset.value = provider;
  rerankTestResult.value = null;
  rerankEnabled.value = true;
  if (provider === "siliconflow") {
    form.value.rerankBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.rerankModel = "BAAI/bge-reranker-v2-m3";
  } else if (provider === "jina") {
    form.value.rerankBaseUrl = "https://api.jina.ai/v1";
    form.value.rerankModel = "jina-reranker-v2-base-multilingual";
  } else if (provider === "cohere") {
    form.value.rerankBaseUrl = "https://api.cohere.com/v2";
    form.value.rerankModel = "rerank-v3.5";
  } else {
    form.value.rerankBaseUrl = "http://127.0.0.1:11434/v1";
    form.value.rerankModel = "bge-reranker-v2-m3";
  }
  lastRerankModel.value = form.value.rerankModel;
}

function snapRerankScore(value: number): void {
  if (!rerankEnabled.value) return;
  form.value.rerankMinScore = value;
}

function resetRetrievalDefaults(): void {
  form.value.retrievalTopK = 6;
  form.value.retrievalMinScore = 0.25;
  form.value.contextualRetrievalEnabled = false;
}

async function save(): Promise<void> {
  if (saving.value) return;
  saving.value = true;
  saveError.value = "";
  saveNotice.value = "";

  const payload: ModelSettingsUpdate = {
    llmBaseUrl: form.value.llmBaseUrl.trim(),
    llmModel: form.value.llmModel.trim(),
    embeddingBaseUrl: form.value.embeddingBaseUrl.trim(),
    embeddingModel: form.value.embeddingModel.trim(),
    rerankBaseUrl: form.value.rerankBaseUrl.trim(),
    rerankModel: rerankEnabled.value ? form.value.rerankModel.trim() : "",
    rerankMinScore: form.value.rerankMinScore,
    retrievalTopK: Number(form.value.retrievalTopK),
    retrievalMinScore: Number(form.value.retrievalMinScore),
    contextualRetrievalEnabled: form.value.contextualRetrievalEnabled,
  };
  if (form.value.llmApiKey.trim()) {
    payload.llmApiKey = form.value.llmApiKey.trim();
  } else if (clearLlmKey.value) {
    payload.llmApiKey = "";
  }

  if (form.value.embeddingApiKey.trim()) {
    payload.embeddingApiKey = form.value.embeddingApiKey.trim();
  } else if (clearEmbeddingKey.value) {
    payload.embeddingApiKey = "";
  }

  if (form.value.rerankApiKey.trim() || clearRerankKey.value) {
    payload.rerankApiKey = form.value.rerankApiKey.trim();
  }

  try {
    const updated = await api.updateSettings(payload);
    syncFromSettings(updated);
    await kbStore.refreshStatus();
    saveNotice.value = "配置已保存并实时生效（无需重启服务）。";
  } catch (err) {
    saveError.value = err instanceof Error ? err.message : "保存配置失败";
  } finally {
    saving.value = false;
  }
}

async function testLlm(): Promise<void> {
  if (testingLlm.value) return;
  testingLlm.value = true;
  llmTestResult.value = null;
  try {
    llmTestResult.value = await api.testModelConnection({
      target: "llm",
      baseUrl: form.value.llmBaseUrl.trim(),
      model: form.value.llmModel.trim(),
      ...(form.value.llmApiKey.trim()
        ? { apiKey: form.value.llmApiKey.trim() }
        : clearLlmKey.value
          ? { apiKey: "" }
          : {}),
    });
  } catch (err) {
    llmTestResult.value = {
      ok: false,
      message: err instanceof Error ? err.message : "连接测试失败",
      dimension: null,
      topScore: null,
    };
  } finally {
    testingLlm.value = false;
  }
}

async function testEmbedding(): Promise<void> {
  if (testingEmbedding.value) return;
  testingEmbedding.value = true;
  embeddingTestResult.value = null;
  try {
    let apiKey: string | undefined;
    if (form.value.embeddingApiKey.trim()) {
      apiKey = form.value.embeddingApiKey.trim();
    } else if (clearEmbeddingKey.value) {
      apiKey = "";
    } else if (!current.value?.embeddingApiKeySet && form.value.llmApiKey.trim()) {
      apiKey = form.value.llmApiKey.trim();
    }
    embeddingTestResult.value = await api.testModelConnection({
      target: "embedding",
      baseUrl: form.value.embeddingBaseUrl.trim() || form.value.llmBaseUrl.trim(),
      model: form.value.embeddingModel.trim(),
      ...(apiKey !== undefined ? { apiKey } : {}),
    });
  } catch (err) {
    embeddingTestResult.value = {
      ok: false,
      message: err instanceof Error ? err.message : "向量连接测试失败",
      dimension: null,
      topScore: null,
    };
  } finally {
    testingEmbedding.value = false;
  }
}

async function testRerank(): Promise<void> {
  if (testingRerank.value) return;
  testingRerank.value = true;
  rerankTestResult.value = null;
  const { rerankBaseUrl, llmBaseUrl, rerankModel } = form.value;
  const apiKey = form.value.rerankApiKey.trim();
  const llmApiKey = form.value.llmApiKey.trim();
  try {
    rerankTestResult.value = await api.testModelConnection({
      target: "rerank",
      baseUrl: rerankBaseUrl.trim() || llmBaseUrl.trim(),
      model: rerankModel.trim(),
      ...(apiKey || clearRerankKey.value ? { apiKey } : {}),
      ...(llmApiKey || clearLlmKey.value ? { llmApiKey } : {}),
    });
  } catch (err) {
    rerankTestResult.value = {
      ok: false,
      message: err instanceof Error ? err.message : "重排连接测试失败",
      dimension: null,
      topScore: null,
    };
  } finally {
    testingRerank.value = false;
  }
}

function presetChipClass(active: boolean): string {
  return active
    ? "border-primary bg-primary text-primary-foreground"
    : "border-transparent bg-[var(--selected-pill)] text-muted-foreground hover:border-[var(--hairline-strong)] hover:text-foreground";
}
</script>

<template>
  <div class="mx-auto flex w-full max-w-[820px] flex-col gap-5 px-8 pt-7 pb-12">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <h1 class="text-2xl font-semibold tracking-tight">模型设置</h1>
      <div class="flex items-center gap-2">
        <Button variant="outline" size="sm" type="button" :disabled="saving" @click="load">
          <RotateCcwIcon class="size-3.5" />
          还原配置
        </Button>
        <Button type="button" :disabled="saving" @click="save">
          <SaveIcon class="size-4" />
          {{ saving ? "保存中..." : "保存并应用" }}
        </Button>
      </div>
    </div>

    <Alert v-if="loadError" variant="destructive">
      <AlertDescription>{{ loadError }}</AlertDescription>
    </Alert>
    <Alert v-if="saveError" variant="destructive">
      <AlertDescription>{{ saveError }}</AlertDescription>
    </Alert>
    <Alert v-else-if="saveNotice">
      <AlertDescription>{{ saveNotice }}</AlertDescription>
    </Alert>

    <div v-if="!loading" class="flex flex-col gap-5">
      <!-- Card 1: Chat LLM -->
      <section class="flex flex-col gap-4 rounded-[11px] border bg-card p-[22px] shadow-[0_1px_2px_rgba(23,23,22,0.04)]">
        <div class="flex items-start justify-between gap-3">
          <div>
            <h2 class="text-[15.5px] font-semibold tracking-tight">对话模型（OpenAI 兼容接口）</h2>
            <p class="mt-0.5 text-xs text-muted-foreground">用于回答生成、多轮追问改写与 SSE 流式输出。</p>
          </div>
          <span
            class="shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium"
            :class="
              current?.llmConfigured
                ? 'bg-emerald-600/10 text-emerald-700 dark:text-emerald-400'
                : 'bg-secondary text-muted-foreground'
            "
          >
            {{ current?.llmConfigured ? "已就绪" : "未配置" }}
          </span>
        </div>

        <div class="flex flex-wrap items-center gap-1.5">
          <span class="mr-0.5 text-xs text-muted-foreground">快捷预设</span>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeLlmPreset === 'deepseek')"
            @click="applyLlmPreset('deepseek')"
          >
            DeepSeek
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeLlmPreset === 'siliconflow')"
            @click="applyLlmPreset('siliconflow')"
          >
            硅基流动
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeLlmPreset === 'openai')"
            @click="applyLlmPreset('openai')"
          >
            OpenAI
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeLlmPreset === 'ollama')"
            @click="applyLlmPreset('ollama')"
          >
            本地 Ollama
          </button>
        </div>

        <div class="grid gap-3.5 sm:grid-cols-2">
          <div class="grid gap-1.5 sm:col-span-2">
            <Label for="llm-base-url" class="text-xs text-muted-foreground">模型接口地址（Base URL）</Label>
            <Input
              id="llm-base-url"
              v-model="form.llmBaseUrl"
              class="bg-card font-mono text-xs"
              placeholder="https://api.deepseek.com/v1"
            />
          </div>

          <div class="grid gap-1.5">
            <Label for="llm-model" class="text-xs text-muted-foreground">模型名称</Label>
            <Input
              id="llm-model"
              v-model="form.llmModel"
              class="bg-card font-mono text-xs"
              placeholder="deepseek-chat"
            />
          </div>

          <div class="grid gap-1.5">
            <div class="flex items-center justify-between">
              <Label for="llm-api-key" class="text-xs text-muted-foreground">API Key</Label>
              <button
                v-if="current?.llmApiKeySet && !clearLlmKey"
                type="button"
                class="text-xs text-muted-foreground underline hover:text-foreground"
                @click="clearSavedLlmKey"
              >
                清空已保存密钥
              </button>
              <span v-else-if="clearLlmKey" class="text-xs text-amber-600">保存后将清空</span>
            </div>
            <Input
              id="llm-api-key"
              v-model="form.llmApiKey"
              type="password"
              autocomplete="off"
              class="bg-card font-mono text-xs"
              :placeholder="
                current?.llmApiKeySet && !clearLlmKey
                  ? '已保存 (' + current.llmApiKeyMasked + ')，留空保持不变'
                  : 'sk-...（本地 Ollama 可留空）'
              "
              @input="clearLlmKey = false"
            />
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            type="button"
            :disabled="testingLlm || !form.llmBaseUrl.trim() || !form.llmModel.trim()"
            @click="testLlm"
          >
            <PlugZapIcon class="size-3.5" />
            {{ testingLlm ? "测试中..." : "测试对话连接" }}
          </Button>
          <span
            v-if="llmTestResult"
            class="inline-flex items-center gap-1.5 font-mono text-xs"
            :class="llmTestResult.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'"
          >
            <CheckCircle2Icon v-if="llmTestResult.ok" class="size-3.5" />
            <XCircleIcon v-else class="size-3.5" />
            {{ llmTestResult.message }}
          </span>
        </div>
      </section>

      <!-- Card 2: Embedding -->
      <section class="flex flex-col gap-4 rounded-[11px] border bg-card p-[22px] shadow-[0_1px_2px_rgba(23,23,22,0.04)]">
        <div class="flex items-start justify-between gap-3">
          <div>
            <h2 class="text-[15.5px] font-semibold tracking-tight">向量模型（Embedding）</h2>
            <p class="mt-0.5 text-xs text-muted-foreground">
              留空模型名称将自动降级为 SQLite FTS5 纯关键词检索；更换模型后自动标记旧文档待重建。
            </p>
          </div>
          <span
            class="shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium"
            :class="
              current?.embeddingConfigured
                ? 'bg-emerald-600/10 text-emerald-700 dark:text-emerald-400'
                : 'bg-secondary text-muted-foreground'
            "
          >
            {{ current?.embeddingConfigured ? "混合检索" : "纯关键词" }}
          </span>
        </div>

        <div class="flex flex-wrap items-center gap-1.5">
          <span class="mr-0.5 text-xs text-muted-foreground">快捷预设</span>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeEmbPreset === 'siliconflow')"
            @click="applyEmbPreset('siliconflow')"
          >
            硅基流动 · bge-m3
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeEmbPreset === 'openai')"
            @click="applyEmbPreset('openai')"
          >
            OpenAI · text-embedding-3-small
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeEmbPreset === 'ollama')"
            @click="applyEmbPreset('ollama')"
          >
            本地 Ollama · bge-m3
          </button>
        </div>

        <div class="grid gap-3.5 sm:grid-cols-2">
          <div class="grid gap-1.5 sm:col-span-2">
            <Label for="emb-base-url" class="text-xs text-muted-foreground">
              向量模型地址（Base URL，留空默认沿用对话地址）
            </Label>
            <Input
              id="emb-base-url"
              v-model="form.embeddingBaseUrl"
              class="bg-card font-mono text-xs"
              placeholder="https://api.siliconflow.cn/v1"
            />
          </div>

          <div class="grid gap-1.5">
            <Label for="emb-model" class="text-xs text-muted-foreground">向量模型名称</Label>
            <Input
              id="emb-model"
              v-model="form.embeddingModel"
              class="bg-card font-mono text-xs"
              placeholder="BAAI/bge-m3（留空关闭向量检索）"
            />
          </div>

          <div class="grid gap-1.5">
            <div class="flex items-center justify-between">
              <Label for="emb-api-key" class="text-xs text-muted-foreground">向量 API Key（留空沿用对话密钥）</Label>
              <button
                v-if="current?.embeddingApiKeySet && !clearEmbeddingKey"
                type="button"
                class="text-xs text-muted-foreground underline hover:text-foreground"
                @click="clearSavedEmbeddingKey"
              >
                清空独立密钥
              </button>
              <span v-else-if="clearEmbeddingKey" class="text-xs text-amber-600">保存后将清空</span>
            </div>
            <Input
              id="emb-api-key"
              v-model="form.embeddingApiKey"
              type="password"
              autocomplete="off"
              class="bg-card font-mono text-xs"
              :placeholder="
                current?.embeddingApiKeySet && !clearEmbeddingKey
                  ? '已保存 (' + current.embeddingApiKeyMasked + ')，留空保持不变'
                  : '留空则沿用上方对话模型密钥'
              "
              @input="clearEmbeddingKey = false"
            />
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            type="button"
            :disabled="testingEmbedding || !form.embeddingModel.trim()"
            @click="testEmbedding"
          >
            <PlugZapIcon class="size-3.5" />
            {{ testingEmbedding ? "测试中..." : "测试向量连接" }}
          </Button>
          <span
            v-if="embeddingTestResult"
            class="inline-flex items-center gap-1.5 font-mono text-xs"
            :class="embeddingTestResult.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'"
          >
            <CheckCircle2Icon v-if="embeddingTestResult.ok" class="size-3.5" />
            <XCircleIcon v-else class="size-3.5" />
            {{ embeddingTestResult.message }}
          </span>
        </div>
      </section>

      <!-- Card 3: Reranker -->
      <section class="flex flex-col gap-4 rounded-[11px] border bg-card p-[22px] shadow-[0_1px_2px_rgba(23,23,22,0.04)]">
        <div class="flex items-start justify-between gap-3">
          <div>
            <div class="flex items-center gap-2">
              <h2 class="text-[15.5px] font-semibold tracking-tight">重排模型（Reranker）</h2>
              <span
                class="rounded-full px-2 py-0.5 text-[11px] font-medium"
                :class="
                  current?.rerankConfigured
                    ? 'bg-emerald-600/10 text-emerald-700 dark:text-emerald-400'
                    : 'bg-secondary text-muted-foreground'
                "
              >
                {{ current?.rerankConfigured ? "已启用" : "已关闭" }}
              </span>
            </div>
            <p class="mt-0.5 text-xs text-muted-foreground">
              对召回片段重新评分，最高分低于置信阈值时直接拒答；接口异常时自动降级回退 RRF。
            </p>
          </div>

          <label class="relative inline-flex shrink-0 cursor-pointer items-center gap-2 select-none">
            <input
              type="checkbox"
              class="peer sr-only"
              :checked="rerankEnabled"
              @change="onRerankToggleChange"
            />
            <span
              class="inline-flex h-[18px] w-8 items-center rounded-full border border-[var(--hairline-strong)] bg-secondary p-0.5 transition-colors peer-checked:border-primary peer-checked:bg-primary"
            >
              <span
                class="size-3 rounded-full transition-transform"
                :class="rerankEnabled ? 'translate-x-3.5 bg-primary-foreground' : 'bg-muted-foreground'"
              />
            </span>
            <span class="text-xs text-muted-foreground">{{ rerankEnabled ? "开启" : "关闭" }}</span>
          </label>
        </div>

        <div class="flex flex-wrap items-center gap-1.5">
          <span class="mr-0.5 text-xs text-muted-foreground">快捷预设</span>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeRerankPreset === 'siliconflow')"
            @click="applyRerankPreset('siliconflow')"
          >
            硅基流动 · bge-reranker-v2-m3
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeRerankPreset === 'jina')"
            @click="applyRerankPreset('jina')"
          >
            Jina AI
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeRerankPreset === 'cohere')"
            @click="applyRerankPreset('cohere')"
          >
            Cohere
          </button>
          <button
            type="button"
            class="rounded-full border px-2.5 py-1 text-xs transition-colors"
            :class="presetChipClass(activeRerankPreset === 'ollama')"
            @click="applyRerankPreset('ollama')"
          >
            本地 Ollama
          </button>
        </div>

        <div
          class="grid gap-3.5 transition-opacity sm:grid-cols-2"
          :class="rerankEnabled ? '' : 'pointer-events-none opacity-45'"
        >
          <div class="grid gap-1.5 sm:col-span-2">
            <Label for="rerank-base-url" class="text-xs text-muted-foreground">
              重排接口地址（Base URL，留空沿用对话地址）
            </Label>
            <Input
              id="rerank-base-url"
              v-model="form.rerankBaseUrl"
              :disabled="!rerankEnabled"
              class="bg-card font-mono text-xs"
              placeholder="https://api.siliconflow.cn/v1"
            />
          </div>

          <div class="grid gap-1.5">
            <Label for="rerank-model" class="text-xs text-muted-foreground">重排模型名称</Label>
            <Input
              id="rerank-model"
              v-model="form.rerankModel"
              :disabled="!rerankEnabled"
              class="bg-card font-mono text-xs"
              placeholder="BAAI/bge-reranker-v2-m3"
            />
          </div>

          <div class="grid gap-1.5">
            <div class="flex items-center justify-between gap-2">
              <Label for="rerank-api-key" class="text-xs text-muted-foreground">API Key（留空沿用对话密钥）</Label>
              <button
                v-if="current?.rerankApiKeySet && !clearRerankKey"
                type="button"
                class="text-xs text-muted-foreground underline hover:text-foreground"
                @click="clearSavedRerankKey"
              >
                清空独立密钥
              </button>
              <span v-else-if="clearRerankKey" class="text-xs text-amber-600">保存后将清空</span>
            </div>
            <Input
              id="rerank-api-key"
              v-model="form.rerankApiKey"
              type="password"
              autocomplete="off"
              :disabled="!rerankEnabled"
              class="bg-card font-mono text-xs"
              :placeholder="
                current?.rerankApiKeySet && !clearRerankKey
                  ? '已保存 (' + current.rerankApiKeyMasked + ')，留空保持不变'
                  : '留空则沿用对话模型密钥'
              "
              @input="clearRerankKey = false"
            />
          </div>

          <div class="grid gap-1.5 sm:col-span-2">
            <div class="flex items-center justify-between gap-2">
              <Label for="rerank-min-score" class="text-xs text-muted-foreground">
                拒答置信度阈值（低于该分直接拒答）
              </Label>
              <output for="rerank-min-score" class="font-mono text-[13px] font-semibold tabular-nums">
                {{ form.rerankMinScore.toFixed(2) }}
              </output>
            </div>

            <div class="flex flex-col gap-1.5 pt-0.5">
              <input
                id="rerank-min-score"
                v-model.number="form.rerankMinScore"
                :disabled="!rerankEnabled"
                class="rerank-range"
                type="range"
                min="0"
                max="1"
                step="0.01"
              />
              <div class="range-ruler" aria-label="置信度参考刻度">
                <button
                  type="button"
                  class="ruler-tick tick-start"
                  @click="snapRerankScore(0)"
                >
                  <span class="ruler-tick-mark" />
                  <span class="ruler-tick-text"><span class="font-mono">0.00</span> 宽松召回</span>
                </button>
                <button
                  type="button"
                  class="ruler-tick tick-35"
                  @click="snapRerankScore(0.35)"
                >
                  <span class="ruler-tick-mark" />
                  <span class="ruler-tick-text"><span class="font-mono">0.35</span> 推荐平衡</span>
                </button>
                <button
                  type="button"
                  class="ruler-tick tick-70"
                  @click="snapRerankScore(0.7)"
                >
                  <span class="ruler-tick-mark" />
                  <span class="ruler-tick-text"><span class="font-mono">0.70+</span> 严格拒答</span>
                </button>
                <span class="ruler-tick tick-end" aria-hidden="true">
                  <span class="ruler-tick-mark" />
                </span>
              </div>
            </div>
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            type="button"
            :disabled="!rerankEnabled || testingRerank || !form.rerankModel.trim()"
            @click="testRerank"
          >
            <PlugZapIcon class="size-3.5" />
            {{ testingRerank ? "测试中..." : "测试重排连接" }}
          </Button>
          <span
            v-if="rerankTestResult"
            class="inline-flex items-center gap-1.5 font-mono text-xs"
            :class="rerankTestResult.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'"
            role="status"
          >
            <CheckCircle2Icon v-if="rerankTestResult.ok" class="size-3.5" />
            <XCircleIcon v-else class="size-3.5" />
            {{ rerankTestResult.message }}
          </span>
        </div>
      </section>

      <!-- Card 4: Retrieval Parameters -->
      <section class="flex flex-col gap-4 rounded-[11px] border bg-card p-[22px] shadow-[0_1px_2px_rgba(23,23,22,0.04)]">
        <div class="flex items-start justify-between gap-3">
          <div>
            <h2 class="text-[15.5px] font-semibold tracking-tight">检索参数</h2>
            <p class="mt-0.5 text-xs text-muted-foreground">
              控制双路召回的候选数量、向量相似度底线与上下文映射策略。
            </p>
          </div>
          <span class="shrink-0 rounded-full bg-secondary px-2 py-0.5 text-[11px] font-medium text-muted-foreground">
            即时生效
          </span>
        </div>

        <div class="flex items-start justify-between gap-3">
          <div>
            <Label for="contextual-retrieval" class="text-sm font-medium">
              上下文增强切片（Contextual Retrieval）
            </Label>
            <p id="contextual-retrieval-description" class="mt-0.5 text-xs text-muted-foreground">
              入库或重建时调用对话模型为切片补充 1–2 句文档语境摘要，提升跨章节检索准确度，同时增加入库耗时与模型调用。
            </p>
          </div>
          <label class="relative inline-flex shrink-0 cursor-pointer items-center gap-2 select-none">
            <input
              id="contextual-retrieval"
              v-model="form.contextualRetrievalEnabled"
              type="checkbox"
              class="peer sr-only"
              aria-describedby="contextual-retrieval-description"
            />
            <span
              class="inline-flex h-[18px] w-8 items-center rounded-full border border-[var(--hairline-strong)] bg-secondary p-0.5 transition-colors peer-checked:border-primary peer-checked:bg-primary peer-focus-visible:ring-2 peer-focus-visible:ring-ring"
              aria-hidden="true"
            >
              <span
                class="size-3 rounded-full transition-transform"
                :class="form.contextualRetrievalEnabled ? 'translate-x-3.5 bg-primary-foreground' : 'bg-muted-foreground'"
              />
            </span>
            <span class="text-xs text-muted-foreground" aria-hidden="true">
              {{ form.contextualRetrievalEnabled ? "开启" : "关闭" }}
            </span>
          </label>
        </div>

        <div class="grid gap-3.5 sm:grid-cols-2">
          <div class="grid gap-1.5">
            <Label for="top-k" class="text-xs text-muted-foreground">默认返回切片数（Top-K，1–20）</Label>
            <Input
              id="top-k"
              v-model.number="form.retrievalTopK"
              type="number"
              min="1"
              max="20"
              class="bg-card font-mono text-xs"
            />
          </div>
          <div class="grid gap-1.5">
            <Label for="min-score" class="text-xs text-muted-foreground">向量最小相似度（0.00–1.00）</Label>
            <Input
              id="min-score"
              v-model.number="form.retrievalMinScore"
              type="number"
              step="0.05"
              min="0"
              max="1"
              class="bg-card font-mono text-xs"
            />
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
          <Button variant="outline" size="sm" type="button" @click="resetRetrievalDefaults">
            恢复默认参数
          </Button>
          <span class="text-xs text-muted-foreground">保存后立即应用于后续问答与 MCP 检索</span>
        </div>
      </section>
    </div>
  </div>
</template>
