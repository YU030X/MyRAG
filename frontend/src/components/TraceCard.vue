<script setup lang="ts">
import { computed } from "vue";
import { ChevronRightIcon } from "@lucide/vue";

import type { TraceStep } from "@/api/types";

const props = defineProps<{ trace: TraceStep[]; live?: boolean }>();

const stepLabels: Record<TraceStep["step"], string> = {
  rewrite: "问题改写",
  retrieval: "检索召回",
  rerank: "候选重排",
  generate: "答案生成",
};

const statusLabels: Record<TraceStep["status"], string> = {
  ok: "完成",
  skipped: "跳过",
  degraded: "降级",
  refused: "拒答",
};

const rows = computed(() =>
  (Object.entries(stepLabels) as [TraceStep["step"], string][]).map(([key, label]) => ({
    key,
    label,
    step: props.trace.find((item) => item.step === key),
  })),
);

const totalMs = computed(() => props.trace.reduce((sum, s) => sum + (s.durationMs || 0), 0));
const hasDegraded = computed(() => props.trace.some((s) => s.status === "degraded"));
const hasRefused = computed(() => props.trace.some((s) => s.status === "refused"));
const retrievalStep = computed(() => props.trace.find((s) => s.step === "retrieval"));
const rerankStep = computed(() => props.trace.find((s) => s.step === "rerank"));
const latestStep = computed(() => props.trace[props.trace.length - 1]);

const modeLabel = computed(() => {
  const mode = retrievalStep.value?.detail.mode;
  const reranked = Boolean(
    rerankStep.value && (rerankStep.value.status === "ok" || rerankStep.value.status === "refused"),
  );
  if (mode === "keyword") return reranked ? "关键词+重排" : "纯关键词";
  return reranked ? "混合+重排" : "混合 RRF";
});

const selectedCount = computed(() => {
  const val = retrievalStep.value?.detail.selectedCount;
  return typeof val === "number" ? val : 0;
});

const adjacentExpandedCount = computed(() => {
  const val = retrievalStep.value?.detail.adjacentExpandedCount;
  return typeof val === "number" && val > 0 ? val : 0;
});

function formatScore(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(3) : String(value ?? "");
}

function formatZScore(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "";
}

function formatLeadRatio(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(1)}x` : "";
}

function isAmbiguousStep(step?: TraceStep): boolean {
  return step?.step === "rerank" && step.detail?.zone === "ambiguous";
}

function stepStatusLabel(step: TraceStep): string {
  if (isAmbiguousStep(step)) return "灰区复核";
  return statusLabels[step.status];
}

function stepStatusClass(step: TraceStep): string {
  if (step.status === "degraded") return "text-amber-700 dark:text-amber-400";
  if (step.status === "refused") return "text-red-600 dark:text-red-400";
  if (isAmbiguousStep(step)) {
    return "rounded bg-secondary px-1.5 py-0.5 text-[10.5px] font-medium text-foreground/80";
  }
  return "text-muted-foreground";
}

const indicatorClass = computed(() => {
  if (props.live) return "bg-foreground animate-pulse";
  if (hasRefused.value) return "bg-red-600 dark:bg-red-400";
  if (hasDegraded.value) return "bg-amber-600 dark:bg-amber-400";
  return "bg-emerald-600 dark:bg-emerald-400";
});

function nodeDotClass(step?: TraceStep): string {
  if (isAmbiguousStep(step)) return "bg-sky-600 dark:bg-sky-400";
  if (step?.status === "ok") return "bg-emerald-600 dark:bg-emerald-400";
  if (step?.status === "degraded") return "bg-amber-600 dark:bg-amber-400";
  if (step?.status === "refused") return "bg-red-600 dark:bg-red-400";
  return "bg-muted-foreground";
}
</script>

<template>
  <details :open="live" class="group text-xs">
    <summary
      class="inline-flex cursor-pointer list-none flex-wrap items-center gap-1.5 py-0.5 text-muted-foreground transition-colors hover:text-foreground [&::-webkit-details-marker]:hidden"
    >
      <span class="size-1.5 shrink-0 rounded-full" :class="indicatorClass" />
      <template v-if="live">
        <span>正在执行 · {{ latestStep ? stepLabels[latestStep.step] : "检索知识库" }}…</span>
      </template>
      <template v-else>
        <span>已完成检索 · {{ modeLabel }}</span>
        <span v-if="hasRefused" class="text-red-600 dark:text-red-400">· 证据不足已拒答</span>
        <span v-else-if="hasDegraded" class="text-amber-700 dark:text-amber-400">
          · 命中 {{ selectedCount }} 条 · 已降级
        </span>
        <span v-else>· 命中 {{ selectedCount }} 条</span>
        <span class="font-mono tabular-nums">· {{ totalMs }}ms</span>
      </template>
      <ChevronRightIcon
        class="size-3.5 shrink-0 text-muted-foreground transition-transform group-open:rotate-90"
        aria-hidden="true"
      />
    </summary>

    <ol
      class="mt-2 ml-[3px] flex flex-col gap-2 border-l border-[var(--hairline-strong)] pl-4"
      :aria-live="live ? 'polite' : undefined"
    >
      <li v-for="{ key, label, step } in rows" :key="key" class="relative space-y-0.5">
        <span
          class="absolute top-[5px] -left-[19px] size-[5px] rounded-full"
          :class="nodeDotClass(step)"
        />
        <div class="flex flex-wrap items-baseline gap-2">
          <span class="font-medium text-foreground/85">{{ label }}</span>
          <template v-if="step">
            <span class="text-[11px]" :class="stepStatusClass(step)">
              {{ stepStatusLabel(step) }}
            </span>
            <span class="ml-auto font-mono text-[11px] text-muted-foreground tabular-nums">
              {{ step.durationMs }}ms
            </span>
          </template>
          <span v-else class="text-[11px] text-muted-foreground">等待中</span>
        </div>

        <template v-if="step">
          <p class="text-muted-foreground">{{ step.summary }}</p>
          <p
            v-if="step.step === 'rewrite' && step.status !== 'skipped' && step.detail.rewritten"
            class="text-muted-foreground"
          >
            检索问句：{{ step.detail.rewritten }}
          </p>
          <p v-if="step.step === 'rerank' && step.status !== 'skipped'" class="text-muted-foreground">
            输入 {{ step.detail.inputCount }} 条<span v-if="step.status !== 'degraded'">
              · 保留 {{ step.detail.keptCount }} 条</span
            ><span v-if="step.status === 'ok' && adjacentExpandedCount > 0">
              · 相邻扩展 +{{ adjacentExpandedCount }} 条</span
            ><span v-if="step.detail.topScore != null">
              · 最高分 {{ formatScore(step.detail.topScore) }}</span
            ><span v-if="formatZScore(step.detail.zScore)">
              · Z={{ formatZScore(step.detail.zScore) }}</span
            ><span v-else-if="formatLeadRatio(step.detail.leadRatio)">
              · 领先 {{ formatLeadRatio(step.detail.leadRatio) }}</span
            >
          </p>
          <p
            v-if="step.step === 'retrieval' && adjacentExpandedCount > 0 && (!rerankStep || rerankStep.status !== 'ok')"
            class="text-muted-foreground"
          >
            相邻上下文扩展 +{{ adjacentExpandedCount }} 条（共送入 {{ selectedCount }} 条）
          </p>
          <p v-if="step.detail.degradedReason" class="text-amber-700 dark:text-amber-400">
            {{ step.detail.degradedReason }}
          </p>
        </template>
      </li>
    </ol>
  </details>
</template>
