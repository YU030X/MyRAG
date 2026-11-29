<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { XIcon } from "@lucide/vue";

import { Button } from "@/components/ui/button";
import { formatLocatorText, type CitationItem } from "@/api/types";

const props = defineProps<{
  citation: CitationItem | null;
}>();

const emit = defineEmits<{
  close: [];
}>();

const locatorText = computed(() =>
  props.citation ? formatLocatorText(props.citation.locator) : "",
);

const quoteParts = computed(() => {
  const { quote, highlight } = props.citation ?? {};
  if (!quote || !highlight) return null;
  const start = quote.indexOf(highlight);
  if (start < 0) return null;
  return {
    before: quote.slice(0, start),
    highlight,
    after: quote.slice(start + highlight.length),
  };
});

const highlightMark = ref<HTMLElement | null>(null);
watch(
  [() => props.citation, highlightMark],
  () => highlightMark.value?.scrollIntoView({ behavior: "smooth", block: "nearest" }),
  { flush: "post" },
);
</script>

<template>
  <div v-if="citation" class="flex h-full min-h-0 flex-col">
    <div class="flex items-center justify-between gap-2 border-b px-4 py-3.5">
      <div class="flex min-w-0 items-center gap-2">
        <span
          class="inline-flex shrink-0 items-center rounded bg-secondary px-1.5 py-0.5 font-mono text-[11px] font-medium"
        >
          [{{ citation.displayLabel }}]
        </span>
        <h3 class="truncate text-sm font-semibold">{{ citation.documentTitle }}</h3>
      </div>
      <Button
        variant="ghost"
        size="icon-sm"
        type="button"
        aria-label="关闭引用"
        @click="emit('close')"
      >
        <XIcon class="size-4" />
      </Button>
    </div>

    <div class="flex flex-col gap-1 border-b bg-background px-4 py-2.5 text-xs text-muted-foreground">
      <div class="break-all">定位：{{ locatorText }}</div>
      <a
        v-if="citation.locator.sourceUrl"
        :href="String(citation.locator.sourceUrl)"
        target="_blank"
        rel="noopener noreferrer nofollow"
        class="break-all text-foreground underline underline-offset-2"
      >
        {{ citation.locator.sourceUrl }}
      </a>
    </div>

    <div class="flex flex-1 flex-col gap-2.5 overflow-y-auto p-4">
      <p class="text-[11.5px] text-muted-foreground">完整原文（核心支撑句已高亮）</p>
      <div
        :key="citation.citationId"
        class="rounded-xl border border-l-[3px] border-l-foreground bg-background p-3.5 text-[13.5px] leading-7 break-words whitespace-pre-wrap text-foreground"
      >
        <template v-if="quoteParts"
          >{{ quoteParts.before
          }}<mark
            ref="highlightMark"
            class="rounded-xs bg-[var(--mark-bg)] px-0.5 text-[var(--mark-ink)]"
            >{{ quoteParts.highlight }}</mark
          >{{ quoteParts.after }}</template
        >
        <template v-else>{{ citation.quote }}</template>
      </div>
    </div>
  </div>
</template>
