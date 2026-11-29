<script setup lang="ts">
import { storeToRefs } from "pinia";
import { computed, ref, watch } from "vue";

import { api } from "@/api/client";
import { formatLocatorText, type SearchPayload, type SearchResponse } from "@/api/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useKbStore } from "@/stores/kb";

interface SearchRun {
  payload: SearchPayload;
  kbNames: string[];
  response: SearchResponse;
}

const numericFields = [
  { key: "topK", label: "Top K", min: 1, max: 20, step: 1, placeholder: "系统默认" },
  { key: "rrfK", label: "RRF K", min: 0, max: 1000, step: "any", placeholder: "60" },
  { key: "retrievalMinScore", label: "向量阈值", min: -1, max: 1, step: "any", placeholder: "系统默认" },
  { key: "rerankMinScore", label: "重排阈值", min: 0, max: 1, step: "any", placeholder: "系统默认" },
] as const;

const metrics = [
  { key: "keywordHits", label: "BM25 命中", unit: "" },
  { key: "vectorHits", label: "向量命中", unit: "" },
  { key: "rerankInputCount", label: "重排输入", unit: "" },
  { key: "rerankKeptCount", label: "重排保留", unit: "" },
  { key: "filteredOutCount", label: "重排过滤", unit: "" },
  { key: "retrievalMs", label: "召回耗时", unit: " ms" },
  { key: "rerankMs", label: "重排耗时", unit: " ms" },
] as const;

const { kbs, activeKbId, loading, error: kbError } = storeToRefs(useKbStore());
const kbIds = ref<string[]>([]);
const query = ref("");
const mode = ref<NonNullable<SearchPayload["mode"]>>("auto");
const numbers = ref<Record<(typeof numericFields)[number]["key"], number | string>>({
  topK: "",
  rrfK: "",
  retrievalMinScore: "",
  rerankMinScore: "",
});
const useRerank = ref<boolean | null>(null);
const mapToParent = ref(true);
const expandAdjacent = ref(false);
const pending = ref(false);
const error = ref("");
const current = ref<SearchRun | null>(null);
const baseline = ref<SearchRun | null>(null);

watch(kbs, (list, previous) => {
  if (previous?.length) return;
  const initial = list.find((kb) => kb.id === activeKbId.value) ?? list[0];
  if (initial) kbIds.value = [initial.id];
}, { immediate: true });

const columns = computed(() => [
  ...(baseline.value ? [{ key: "baseline", title: "对比基准", run: baseline.value }] : []),
  ...(current.value ? [{ key: "current", title: "当前结果", run: current.value }] : []),
]);
const baselineRanks = computed(() =>
  new Map(baseline.value?.response.candidates.map((hit, index) => [hit.chunkId, index])),
);

function signed(value: number): string {
  return value > 0 ? `+${value}` : String(value);
}

function rankChange(chunkId: string, index: number): string {
  const previous = baselineRanks.value.get(chunkId);
  if (previous === undefined) return "新进入";
  const change = previous - index;
  if (change === 0) return "持平";
  return `${change > 0 ? "↑" : "↓"} ${signed(change)}`;
}

function score(value: number | null): string {
  return value === null ? "-" : Number(value.toPrecision(5)).toString();
}

function optionalNumber(value: number | string): number | null {
  return value === "" ? null : Number(value);
}

async function runSearch(): Promise<void> {
  if (pending.value || !query.value.trim() || !kbIds.value.length) return;
  error.value = "";
  const rrfK = optionalNumber(numbers.value.rrfK);
  if (rrfK === 0) {
    error.value = "RRF K 必须大于 0";
    return;
  }
  const payload: SearchPayload = {
    kbIds: [...kbIds.value],
    query: query.value.trim(),
    mode: mode.value,
    topK: optionalNumber(numbers.value.topK),
    rrfK,
    retrievalMinScore: optionalNumber(numbers.value.retrievalMinScore),
    useRerank: useRerank.value,
    rerankMinScore: optionalNumber(numbers.value.rerankMinScore),
    mapToParent: mapToParent.value,
    expandAdjacent: mapToParent.value && expandAdjacent.value,
  };
  const kbNames = kbs.value.filter((kb) => payload.kbIds.includes(kb.id)).map((kb) => kb.name);
  pending.value = true;
  try {
    current.value = { payload, kbNames, response: await api.search(payload) };
  } catch (err) {
    error.value = err instanceof Error ? err.message : "检索失败";
  } finally {
    pending.value = false;
  }
}
</script>

<template>
  <div class="mx-auto w-full max-w-7xl space-y-6 p-4 sm:p-6">
    <h1 class="text-xl font-semibold">检索实验台</h1>

    <form class="space-y-4 rounded-lg border bg-card p-4" @submit.prevent="runSearch">
      <fieldset>
        <legend class="mb-2 text-sm font-medium">知识库</legend>
        <div class="flex flex-wrap gap-2">
          <label
            v-for="kb in kbs"
            :key="kb.id"
            class="flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm"
          >
            <input v-model="kbIds" type="checkbox" :value="kb.id" class="accent-primary" />
            {{ kb.name }}
          </label>
          <p v-if="!kbs.length" class="text-sm text-muted-foreground">
            {{ kbError || (loading ? "正在加载知识库…" : "请先创建知识库") }}
          </p>
        </div>
      </fieldset>

      <div class="flex flex-wrap items-end gap-2">
        <label class="grid min-w-52 flex-1 gap-1.5 text-sm font-medium">
          问句
          <Input v-model="query" required maxlength="4000" placeholder="输入要检索的问句" />
        </label>
        <Button type="submit" :disabled="pending || !query.trim() || !kbIds.length">
          {{ pending ? "检索中…" : "执行检索" }}
        </Button>
      </div>

      <div class="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
        <label class="grid min-w-0 gap-1.5 text-sm">
          检索模式
          <select v-model="mode" class="h-9 rounded-md border bg-background px-2">
            <option value="auto">自动</option>
            <option value="hybrid">混合</option>
            <option value="keyword">关键词</option>
            <option value="vector">向量</option>
          </select>
        </label>
        <label v-for="field in numericFields" :key="field.key" class="grid min-w-0 gap-1.5 text-sm">
          {{ field.label }}
          <Input
            v-model="numbers[field.key]"
            type="number"
            :min="field.min"
            :max="field.max"
            :step="field.step"
            :placeholder="field.placeholder"
          />
        </label>
        <label class="grid min-w-0 gap-1.5 text-sm">
          Rerank 重排
          <select v-model="useRerank" class="h-9 rounded-md border bg-background px-2">
            <option :value="null">遵循系统配置</option>
            <option :value="true">启用（已配置时）</option>
            <option :value="false">关闭</option>
          </select>
        </label>
      </div>

      <div class="flex flex-wrap gap-x-5 gap-y-2 text-sm">
        <label class="flex items-center gap-2">
          <input v-model="mapToParent" type="checkbox" class="accent-primary" />
          映射到 Parent
        </label>
        <label class="flex items-center gap-2 has-disabled:text-muted-foreground">
          <input
            v-model="expandAdjacent"
            type="checkbox"
            :disabled="!mapToParent"
            class="accent-primary"
          />
          扩展相邻 Parent
        </label>
      </div>
      <p v-if="error" role="alert" class="text-sm text-destructive">{{ error }}</p>
    </form>

    <div v-if="current" class="space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-base font-semibold">检索结果</h2>
        <div class="flex flex-wrap gap-2">
          <Button v-if="baseline" variant="ghost" size="sm" type="button" @click="baseline = null">
            清除基准
          </Button>
          <Button
            variant="outline"
            size="sm"
            type="button"
            :disabled="baseline === current"
            @click="baseline = current"
          >
            设为对比基准
          </Button>
        </div>
      </div>

      <div class="grid items-start gap-4" :class="{ 'md:grid-cols-2': baseline }">
        <section
          v-for="column in columns"
          :key="column.key"
          class="min-w-0 space-y-3"
        >
          <div class="space-y-3 rounded-lg border bg-card p-4">
            <div class="flex flex-wrap items-center gap-2">
              <h3 class="font-medium">{{ column.title }}</h3>
              <Badge variant="secondary">实际模式 {{ column.run.response.mode }}</Badge>
              <Badge variant="outline">返回 {{ column.run.response.candidates.length }} 条</Badge>
            </div>
            <div class="space-y-1 text-sm wrap-break-word">
              <p>{{ column.run.payload.query }}</p>
              <p class="text-xs text-muted-foreground">{{ column.run.kbNames.join(" · ") }}</p>
            </div>
            <details class="text-xs text-muted-foreground">
              <summary class="cursor-pointer">本次请求参数</summary>
              <div class="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                <div>请求模式 {{ column.run.payload.mode }}</div>
                <div v-for="field in numericFields" :key="field.key">
                  {{ field.label }} {{ column.run.payload[field.key] ?? field.placeholder }}
                </div>
                <div>
                  重排 {{ column.run.payload.useRerank == null ? "系统配置" : column.run.payload.useRerank ? "启用" : "关闭" }}
                </div>
                <div>Parent 映射 {{ column.run.payload.mapToParent ? "开启" : "关闭" }}</div>
                <div>相邻扩展 {{ column.run.payload.expandAdjacent ? "开启" : "关闭" }}</div>
              </div>
            </details>
            <dl class="grid grid-cols-2 gap-x-3 gap-y-2 border-t pt-3 text-sm sm:grid-cols-3">
              <div v-for="metric in metrics" :key="metric.key">
                <dt class="text-xs text-muted-foreground">{{ metric.label }}</dt>
                <dd class="font-medium tabular-nums">
                  {{ column.run.response[metric.key] }}{{ metric.unit }}
                  <span
                    v-if="column.key === 'current' && baseline"
                    class="text-xs font-normal text-muted-foreground"
                    title="相对基准的差值"
                  >
                    ({{ signed(column.run.response[metric.key] - baseline.response[metric.key]) }})
                  </span>
                </dd>
              </div>
            </dl>
            <p
              v-if="column.run.response.degradedReason"
              class="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-950 dark:bg-amber-950 dark:text-amber-100"
            >
              {{ column.run.response.degradedReason }}
            </p>
          </div>

          <p v-if="!column.run.response.candidates.length" class="rounded-lg border p-4 text-sm text-muted-foreground">
            没有符合当前策略的切片。
          </p>
          <ol v-else class="space-y-3">
            <li
              v-for="(candidate, index) in column.run.response.candidates"
              :key="candidate.chunkId"
              class="space-y-3 rounded-lg border bg-card p-4"
            >
              <div class="flex flex-wrap items-center gap-2">
                <Badge variant="secondary">#{{ index + 1 }}</Badge>
                <h4 class="min-w-0 flex-1 text-sm font-semibold wrap-break-word">
                  {{ candidate.documentTitle }}
                </h4>
                <Badge v-if="column.key === 'current' && baseline" variant="outline">
                  {{ rankChange(candidate.chunkId, index) }}
                </Badge>
              </div>
              <p class="text-xs wrap-break-word text-muted-foreground">
                {{ formatLocatorText(candidate.locator) }} · 切片 {{ candidate.chunkIndex + 1 }}
              </p>
              <dl class="grid grid-cols-2 gap-2 rounded-md bg-secondary/60 p-2 text-xs sm:grid-cols-4">
                <div>
                  <dt class="text-muted-foreground">BM25</dt>
                  <dd class="tabular-nums">{{ score(candidate.keywordScore) }}</dd>
                </div>
                <div>
                  <dt class="text-muted-foreground">余弦相似度</dt>
                  <dd class="tabular-nums">{{ score(candidate.vectorScore) }}</dd>
                </div>
                <div>
                  <dt class="text-muted-foreground">RRF</dt>
                  <dd class="tabular-nums">{{ score(candidate.fusionScore) }}</dd>
                </div>
                <div>
                  <dt class="text-muted-foreground">Rerank</dt>
                  <dd class="tabular-nums">{{ score(candidate.rerankScore) }}</dd>
                </div>
              </dl>
              <p class="text-sm leading-relaxed wrap-break-word whitespace-pre-wrap">{{ candidate.text }}</p>
            </li>
          </ol>
        </section>
      </div>
    </div>
  </div>
</template>
