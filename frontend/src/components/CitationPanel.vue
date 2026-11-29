<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { XIcon } from "@lucide/vue";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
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
  <div v-if="citation" class="flex min-w-0 flex-col gap-3">
    <div class="flex items-start justify-between gap-2">
      <div class="flex min-w-0 flex-wrap items-center gap-2">
        <Badge variant="secondary">[{{ citation.displayLabel }}]</Badge>
        <span class="min-w-0 break-all text-sm font-medium">{{ citation.documentTitle }}</span>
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

    <dl class="grid grid-cols-[3.5rem_1fr] gap-y-1 text-xs">
      <dt class="text-muted-foreground">定位</dt>
      <dd class="min-w-0 break-all">{{ locatorText }}</dd>
      <dt v-if="citation.locator.sourceUrl" class="text-muted-foreground">链接</dt>
      <dd v-if="citation.locator.sourceUrl" class="min-w-0 break-all">
        <a
          :href="String(citation.locator.sourceUrl)"
          target="_blank"
          rel="noopener noreferrer nofollow"
          class="text-primary underline"
        >
          {{ citation.locator.sourceUrl }}
        </a>
      </dd>
    </dl>

    <Separator />

    <div class="flex min-w-0 flex-col gap-1.5">
      <p class="text-xs text-muted-foreground">原文节选</p>
      <div
        :key="citation.citationId"
        class="max-h-80 overflow-y-auto rounded-md border border-l-[3px] border-l-primary bg-secondary p-3 text-sm leading-6 break-words whitespace-pre-wrap text-foreground"
      >
        <template v-if="quoteParts">{{ quoteParts.before }}<mark
          ref="highlightMark"
          class="rounded-sm bg-amber-200 text-amber-950"
        >{{ quoteParts.highlight }}</mark>{{ quoteParts.after }}</template>
        <template v-else>{{ citation.quote }}</template>
      </div>
    </div>
  </div>
  <p v-else class="text-sm text-muted-foreground">点击回答中的 [1] 编号即可查看来源原文。</p>
</template>
