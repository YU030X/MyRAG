<script setup lang="ts">
import { onMounted, ref } from "vue";
import { CheckCircle2Icon, PlugZapIcon, RotateCcwIcon, SaveIcon, XCircleIcon } from "@lucide/vue";

import { api } from "@/api/client";
import type { ModelSettings, ModelSettingsUpdate, ModelTestResponse } from "@/api/types";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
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
  saveNotice.value = "";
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

function applyPreset(preset: "deepseek" | "openai" | "siliconflow" | "ollama"): void {
  saveNotice.value = "";
  llmTestResult.value = null;
  embeddingTestResult.value = null;
  rerankTestResult.value = null;
  if (preset === "deepseek") {
    form.value.llmBaseUrl = "https://api.deepseek.com/v1";
    form.value.llmModel = "deepseek-chat";
  } else if (preset === "openai") {
    form.value.llmBaseUrl = "https://api.openai.com/v1";
    form.value.llmModel = "gpt-4o-mini";
    form.value.embeddingBaseUrl = "https://api.openai.com/v1";
    form.value.embeddingModel = "text-embedding-3-small";
  } else if (preset === "siliconflow") {
    form.value.llmBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.llmModel = "deepseek-ai/DeepSeek-V3";
    form.value.embeddingBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.embeddingModel = "BAAI/bge-m3";
    form.value.rerankBaseUrl = "https://api.siliconflow.cn/v1";
    form.value.rerankModel = "BAAI/bge-reranker-v2-m3";
    rerankEnabled.value = true;
    lastRerankModel.value = form.value.rerankModel;
  } else {
    form.value.llmBaseUrl = "http://127.0.0.1:11434/v1";
    form.value.llmModel = "qwen2.5:7b";
    form.value.embeddingBaseUrl = "http://127.0.0.1:11434/v1";
    form.value.embeddingModel = "bge-m3";
    form.value.rerankBaseUrl = "";
    form.value.rerankModel = "";
    rerankEnabled.value = false;
  }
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
</script>

<template>
  <div class="mx-auto flex w-full max-w-4xl flex-col gap-5 p-6">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold">模型设置</h1>
        <p class="text-sm text-muted-foreground">
          配置对话、向量与重排模型及检索参数，保存后立即生效。
        </p>
      </div>
      <div class="flex flex-wrap gap-2">
        <Button variant="outline" size="sm" type="button" @click="applyPreset('deepseek')">
          DeepSeek
        </Button>
        <Button variant="outline" size="sm" type="button" @click="applyPreset('siliconflow')">
          硅基流动
        </Button>
        <Button variant="outline" size="sm" type="button" @click="applyPreset('openai')">
          OpenAI
        </Button>
        <Button variant="outline" size="sm" type="button" @click="applyPreset('ollama')">
          本地 Ollama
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
      <!-- Chat LLM Card -->
      <Card>
        <CardHeader class="pb-3">
          <div class="flex items-center justify-between gap-2">
            <div>
              <CardTitle class="text-base">对话模型（OpenAI 兼容接口）</CardTitle>
              <CardDescription>用于回答生成与流式输出。</CardDescription>
            </div>
            <Badge :variant="current?.llmConfigured ? 'secondary' : 'outline'">
              {{ current?.llmConfigured ? "已就绪" : "未配置" }}
            </Badge>
          </div>
        </CardHeader>
        <CardContent class="grid gap-4">
          <div class="grid gap-1.5">
            <Label for="llm-base-url">模型接口地址（Base URL）</Label>
            <Input
              id="llm-base-url"
              v-model="form.llmBaseUrl"
              placeholder="https://api.deepseek.com/v1"
            />
          </div>

          <div class="grid gap-4 sm:grid-cols-2">
            <div class="grid gap-1.5">
              <Label for="llm-model">模型名称</Label>
              <Input id="llm-model" v-model="form.llmModel" placeholder="deepseek-chat" />
            </div>

            <div class="grid gap-1.5">
              <div class="flex items-center justify-between">
                <Label for="llm-api-key">API Key</Label>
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
              class="inline-flex items-center gap-1.5 text-xs"
              :class="llmTestResult.ok ? 'text-emerald-600' : 'text-red-600'"
            >
              <CheckCircle2Icon v-if="llmTestResult.ok" class="size-3.5" />
              <XCircleIcon v-else class="size-3.5" />
              {{ llmTestResult.message }}
            </span>
          </div>
        </CardContent>
      </Card>

      <!-- Embedding Card -->
      <Card>
        <CardHeader class="pb-3">
          <div class="flex items-center justify-between gap-2">
            <div>
              <CardTitle class="text-base">向量模型（Embedding）</CardTitle>
              <CardDescription>
                留空模型名称将自动降级为 SQLite FTS5 纯关键词检索；配置后启用混合检索。
              </CardDescription>
            </div>
            <Badge :variant="current?.embeddingConfigured ? 'secondary' : 'outline'">
              {{ current?.embeddingConfigured ? "混合检索" : "纯关键词" }}
            </Badge>
          </div>
        </CardHeader>
        <CardContent class="grid gap-4">
          <div class="grid gap-1.5">
            <Label for="emb-base-url">向量模型地址（Base URL，留空默认沿用对话地址）</Label>
            <Input
              id="emb-base-url"
              v-model="form.embeddingBaseUrl"
              placeholder="例如 https://api.siliconflow.cn/v1 或 http://127.0.0.1:11434/v1"
            />
          </div>

          <div class="grid gap-4 sm:grid-cols-2">
            <div class="grid gap-1.5">
              <Label for="emb-model">向量模型名称</Label>
              <Input
                id="emb-model"
                v-model="form.embeddingModel"
                placeholder="例如 BAAI/bge-m3（留空关闭向量检索）"
              />
            </div>

            <div class="grid gap-1.5">
              <div class="flex items-center justify-between">
                <Label for="emb-api-key">向量模型 API Key（留空沿用对话密钥）</Label>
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
              class="inline-flex items-center gap-1.5 text-xs"
              :class="embeddingTestResult.ok ? 'text-emerald-600' : 'text-red-600'"
            >
              <CheckCircle2Icon v-if="embeddingTestResult.ok" class="size-3.5" />
              <XCircleIcon v-else class="size-3.5" />
              {{ embeddingTestResult.message }}
            </span>
          </div>

          <p class="text-xs text-muted-foreground">
            提示：更换向量模型或首次启用向量检索后，可到「文档管理」对已有文档点击「重建索引」生成新向量。
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader class="pb-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle class="text-base">重排模型（Reranker）</CardTitle>
              <CardDescription>对召回片段重新评分，最高分低于阈值时直接拒答。</CardDescription>
            </div>
            <div class="flex items-center gap-3">
              <label class="inline-flex cursor-pointer items-center gap-2 text-xs font-medium">
                <input
                  type="checkbox"
                  class="size-4 accent-primary"
                  :checked="rerankEnabled"
                  @change="onRerankToggleChange"
                />
                <span>{{ rerankEnabled ? "已启用" : "已关闭" }}</span>
              </label>
              <Badge :variant="current?.rerankConfigured ? 'secondary' : 'outline'">
                {{ current?.rerankConfigured ? "生效中" : "未生效" }}
              </Badge>
            </div>
          </div>
          <div class="flex flex-wrap items-center gap-1.5 pt-2">
            <span class="text-xs text-muted-foreground">快捷预设：</span>
            <Button variant="outline" size="sm" type="button" class="h-7 px-2.5 text-xs" @click="applyRerankPreset('siliconflow')">
              硅基流动 bge-reranker-v2-m3
            </Button>
            <Button variant="outline" size="sm" type="button" class="h-7 px-2.5 text-xs" @click="applyRerankPreset('jina')">
              Jina AI
            </Button>
            <Button variant="outline" size="sm" type="button" class="h-7 px-2.5 text-xs" @click="applyRerankPreset('cohere')">
              Cohere
            </Button>
            <Button variant="outline" size="sm" type="button" class="h-7 px-2.5 text-xs" @click="applyRerankPreset('ollama')">
              本地 Ollama
            </Button>
          </div>
        </CardHeader>
        <CardContent class="grid gap-4" :class="{ 'opacity-60': !rerankEnabled }">
          <div class="grid gap-1.5">
            <Label for="rerank-base-url">重排模型地址（留空沿用对话地址）</Label>
            <Input
              id="rerank-base-url"
              v-model="form.rerankBaseUrl"
              :disabled="!rerankEnabled"
              placeholder="https://api.siliconflow.cn/v1"
            />
          </div>

          <div class="grid gap-4 sm:grid-cols-2">
            <div class="grid gap-1.5">
              <Label for="rerank-model">重排模型名称</Label>
              <Input
                id="rerank-model"
                v-model="form.rerankModel"
                :disabled="!rerankEnabled"
                placeholder="BAAI/bge-reranker-v2-m3"
              />
            </div>

            <div class="grid gap-1.5">
              <div class="flex items-center justify-between gap-2">
                <Label for="rerank-api-key">重排模型 API Key</Label>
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
                :placeholder="
                  current?.rerankApiKeySet && !clearRerankKey
                    ? '已保存 (' + current.rerankApiKeyMasked + ')，留空保持不变'
                    : '留空则沿用对话模型密钥'
                "
                @input="clearRerankKey = false"
              />
            </div>
          </div>

          <div class="grid gap-1.5">
            <div class="flex items-center justify-between gap-2">
              <Label for="rerank-min-score">重排置信度阈值</Label>
              <output for="rerank-min-score" class="text-sm tabular-nums">
                {{ form.rerankMinScore.toFixed(2) }}
              </output>
            </div>
            <input
              id="rerank-min-score"
              v-model.number="form.rerankMinScore"
              :disabled="!rerankEnabled"
              class="w-full accent-primary"
              type="range"
              min="0"
              max="1"
              step="0.01"
            />
            <div class="flex justify-between text-[11px] text-muted-foreground">
              <span>0.00 宽松召回</span>
              <span>0.35 推荐平衡</span>
              <span>0.70+ 严格拒答</span>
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
              class="inline-flex items-center gap-1.5 text-xs"
              :class="rerankTestResult.ok ? 'text-emerald-600' : 'text-red-600'"
              role="status"
            >
              <CheckCircle2Icon v-if="rerankTestResult.ok" class="size-3.5" />
              <XCircleIcon v-else class="size-3.5" />
              {{ rerankTestResult.message }}
            </span>
          </div>
        </CardContent>
      </Card>

      <!-- Retrieval Tuning -->
      <Card>
        <CardHeader class="pb-3">
          <CardTitle class="text-base">检索参数</CardTitle>
          <CardDescription>控制单次问答选入的证据数量与向量相似度最低门槛。</CardDescription>
        </CardHeader>
        <CardContent class="grid gap-4 sm:grid-cols-2">
          <div class="grid gap-1.5">
            <Label for="top-k">返回证据片段数（1 – 20）</Label>
            <Input
              id="top-k"
              v-model.number="form.retrievalTopK"
              type="number"
              min="1"
              max="20"
            />
          </div>
          <div class="grid gap-1.5">
            <Label for="min-score">向量相似度最低阈值（0.0 – 1.0）</Label>
            <Input
              id="min-score"
              v-model.number="form.retrievalMinScore"
              type="number"
              step="0.05"
              min="0"
              max="1"
            />
          </div>
        </CardContent>
      </Card>

      <Separator />

      <div class="flex items-center justify-end gap-2">
        <Button variant="outline" type="button" :disabled="saving" @click="load">
          <RotateCcwIcon class="size-4" />
          还原当前配置
        </Button>
        <Button type="button" :disabled="saving" @click="save">
          <SaveIcon class="size-4" />
          {{ saving ? "保存中..." : "保存并应用" }}
        </Button>
      </div>
    </div>
  </div>
</template>
