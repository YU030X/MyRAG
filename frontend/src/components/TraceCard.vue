<script setup lang="ts">
import { computed } from "vue";
import { ChevronRightIcon } from "@lucide/vue";

import type { TraceStep } from "@/api/types";

const props = defineProps<{ trace: TraceStep[]; live?: boolean }>();

const stepLabels = {
  rewrite: "问题改写",
  retrieval: "检索召回",
  rerank: "候选重排",
  generate: "答案生成",
};
const statusLabels = {
  ok: "完成",
  skipped: "跳过",
  degraded: "降级",
  refused: "拒答",
};
const statusColors = {
  ok: "text-emerald-700 dark:text-emerald-400",
  skipped: "text-muted-foreground",
  degraded: "text-amber-800 dark:text-amber-300",
  refused: "text-destructive",
};

const rows = computed(() =>
  Object.entries(stepLabels).map(([key, label]) => ({
    key,
    label,
    step: props.trace.find((item) => item.step === key),
  })),
);
const degraded = computed(() => props.trace.some((step) => step.status === "degraded"));
const keywordOnly = computed(() =>
  props.trace.some((step) => step.step === "retrieval" && step.detail.mode === "keyword"),
);
</script>

<template>
  <details :open="live" class="group rounded-md border bg-card text-xs">
    <summary class="flex cursor-pointer list-none flex-wrap items-center gap-2 px-3 py-2 font-medium">
      <ChevronRightIcon class="size-3.5 transition-transform group-open:rotate-90" aria-hidden="true" />
      <span>问答轨迹</span>
      <span
        v-if="degraded"
        class="rounded-full bg-amber-100 px-2 py-0.5 text-amber-900 dark:bg-amber-950 dark:text-amber-200"
      >已降级</span>
      <span
        v-if="keywordOnly"
        class="rounded-full bg-amber-100 px-2 py-0.5 text-amber-900 dark:bg-amber-950 dark:text-amber-200"
      >纯关键词模式</span>
    </summary>

    <ol class="divide-y border-t px-3" :aria-live="live ? 'polite' : undefined">
      <li v-for="{ key, label, step } in rows" :key="key" class="space-y-1 py-2">
        <div class="flex flex-wrap items-center gap-x-2">
          <span :class="step ? 'font-medium' : 'text-muted-foreground'">{{ label }}</span>
          <template v-if="step">
            <span :class="statusColors[step.status]">{{ statusLabels[step.status] }}</span>
            <span class="ml-auto text-muted-foreground tabular-nums">{{ step.durationMs }} ms</span>
          </template>
          <span v-else class="text-muted-foreground">等待中</span>
        </div>
        <template v-if="step">
          <p class="text-muted-foreground">{{ step.summary }}</p>
          <dl
            v-if="step.step === 'rewrite' && step.status !== 'skipped'"
            class="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 gap-y-1 wrap-break-word"
          >
            <dt class="text-muted-foreground">原问题</dt>
            <dd>{{ step.detail.original }}</dd>
            <dt class="text-muted-foreground">检索问句</dt>
            <dd>{{ step.detail.rewritten }}</dd>
          </dl>
          <p v-if="step.step === 'retrieval'">选入证据 {{ step.detail.selectedCount }} 条</p>
          <p v-if="step.step === 'rerank' && step.status !== 'skipped'">
            输入 {{ step.detail.inputCount }} 条<span
              v-if="step.status !== 'degraded'"
            > · 通过阈值 {{ step.detail.keptCount }} 条</span><span
              v-if="step.detail.topScore != null"
            > · 最高分 {{ step.detail.topScore }}</span>
          </p>
          <p v-if="step.detail.degradedReason" class="text-muted-foreground">
            {{ step.detail.degradedReason }}
          </p>
        </template>
      </li>
    </ol>
  </details>
</template>
