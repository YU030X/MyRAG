<script setup lang="ts">
import { storeToRefs } from "pinia";
import { computed, onMounted, ref, watch } from "vue";
import {
  DownloadIcon,
  EyeIcon,
  FolderSyncIcon,
  GlobeIcon,
  RefreshCwIcon,
  SearchIcon,
  TagIcon,
  Trash2Icon,
  UploadIcon,
  XIcon,
} from "@lucide/vue";

import { formatLocatorText, formatSyncSummary, type DocumentItem, type TaskOut } from "@/api/types";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useDocumentsStore } from "@/stores/documents";
import { useKbStore } from "@/stores/kb";

const kbStore = useKbStore();
const docStore = useDocumentsStore();
const { kbs, activeKbId } = storeToRefs(kbStore);
const {
  documents,
  availableTags,
  tagFilter,
  uploading,
  task,
  taskRunning,
  error: docError,
  searchQuery,
  previewDoc,
  previewChunks,
} = storeToRefs(docStore);

const statusLabels: Record<DocumentItem["status"], string> = {
  READY: "已就绪",
  INDEXING: "索引中",
  STALE: "待重建",
  FAILED: "失败",
};

const activeKb = computed(() => kbs.value.find((k) => k.id === activeKbId.value) ?? null);

onMounted(() => void kbStore.loadKbs());

const taskPct = computed(() => {
  if (!task.value || task.value.total <= 0) return 0;
  return Math.round((task.value.completed / task.value.total) * 100);
});

const taskLabels: Record<TaskOut["kind"], [running: string, completed: string]> = {
  batch_upload: ["批量入库中", "批量入库完成"],
  reindex_kb: ["重建中", "重建完成"],
  reindex_stale: ["重建中", "重建完成"],
  sync_folder: ["同步目录中", "目录同步完成"],
};
const taskIssues = computed(() => task.value?.items.filter((item) => item.errorMessage) ?? []);

const fileInputRef = ref<HTMLInputElement | null>(null);
const dragging = ref(false);
const actionNotice = ref("");

const webOpen = ref(false);
const webUrl = ref("");
const webTitle = ref("");
const webError = ref("");
const tagDoc = ref<DocumentItem | null>(null);
const draftTags = ref<string[]>([]);
const tagInput = ref("");
const tagError = ref("");
const savingTags = ref(false);

async function refreshCurrentKb(): Promise<void> {
  await docStore.loadDocuments(activeKbId.value);
}

watch(activeKbId, refreshCurrentKb, { immediate: true });

function editTags(doc: DocumentItem): void {
  tagDoc.value = doc;
  draftTags.value = [...doc.tags];
  tagInput.value = "";
  tagError.value = "";
}

function addTags(): boolean {
  const unique = new Map(draftTags.value.map((tag) => [tag.toLowerCase(), tag]));
  for (const tag of tagInput.value.split(/[,，\s]+/u).filter(Boolean)) {
    if (!unique.has(tag.toLowerCase())) unique.set(tag.toLowerCase(), tag);
  }
  if ([...unique.values()].some((tag) => [...tag].length > 40)) {
    tagError.value = "单个标签最多 40 个字符";
    return false;
  }
  if (unique.size > 20) {
    tagError.value = "最多可设置 20 个标签";
    return false;
  }
  draftTags.value = [...unique.values()];
  tagInput.value = "";
  tagError.value = "";
  return true;
}

function closeTagEditor(open: boolean): void {
  if (!open && !savingTags.value) tagDoc.value = null;
}

async function saveTags(): Promise<void> {
  if (!tagDoc.value || savingTags.value || !addTags()) return;
  savingTags.value = true;
  try {
    await docStore.updateTags(tagDoc.value, draftTags.value);
    tagDoc.value = null;
  } catch (err) {
    tagError.value = err instanceof Error ? err.message : "保存标签失败";
  } finally {
    savingTags.value = false;
  }
}

function triggerPicker(): void {
  fileInputRef.value?.click();
}

async function handleFiles(files: FileList | null): Promise<void> {
  if (!files?.length || !activeKbId.value || taskRunning.value) return;
  actionNotice.value = "";
  await docStore.uploadFiles(activeKbId.value, Array.from(files));
}

async function handleReindexKb(): Promise<void> {
  if (!activeKbId.value) return;
  actionNotice.value = "";
  await docStore.reindexKb(activeKbId.value);
}

function handleFolderSync(): void {
  if (!activeKb.value?.syncDir) return;
  actionNotice.value = "";
  void docStore.syncKb(activeKb.value.id);
}

function onFileChange(event: Event): void {
  const input = event.target as HTMLInputElement;
  void handleFiles(input.files);
  input.value = "";
}

function onDrop(event: DragEvent): void {
  dragging.value = false;
  void handleFiles(event.dataTransfer?.files ?? null);
}

async function submitWebImport(): Promise<void> {
  if (!activeKbId.value || !webUrl.value.trim()) return;
  webError.value = "";
  try {
    const doc = await docStore.importWebUrl(activeKbId.value, webUrl.value, webTitle.value);
    webOpen.value = false;
    webUrl.value = "";
    webTitle.value = "";
    actionNotice.value = `已导入网页「${doc.title}」（${doc.chunkCount} 个切片）`;
  } catch (err) {
    webError.value = err instanceof Error ? err.message : "导入失败";
  }
}

async function handleReindex(doc: DocumentItem): Promise<void> {
  actionNotice.value = "";
  await docStore.reindex(doc);
  actionNotice.value = `已重建「${doc.title}」索引`;
}

async function handleDelete(doc: DocumentItem): Promise<void> {
  actionNotice.value = "";
  await docStore.remove(doc);
  actionNotice.value = `已删除「${doc.title}」`;
}

function onPreviewOpenChange(open: boolean): void {
  if (!open) {
    docStore.closeChunksPreview();
  }
}

function statusPillClass(status: DocumentItem["status"]): string {
  if (status === "READY") return "bg-emerald-600/10 text-emerald-700 dark:text-emerald-400";
  if (status === "STALE") return "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300";
  if (status === "FAILED") return "bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-400";
  return "bg-secondary text-foreground";
}
</script>

<template>
  <div class="mx-auto flex w-full max-w-[1020px] flex-col gap-5 px-8 pt-7 pb-12">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-2xl font-semibold tracking-tight">文档管理</h1>
        <p v-if="activeKb?.description" class="mt-1 text-[13.5px] text-muted-foreground">
          {{ activeKb.description }}
        </p>
        <p
          v-if="activeKb?.lastSyncedAt || activeKb?.lastSyncSummary"
          class="mt-1 flex flex-wrap gap-x-2 text-xs text-muted-foreground"
          :title="activeKb.lastSyncSummary?.error ?? undefined"
        >
          <span v-if="activeKb.lastSyncSummary">{{ formatSyncSummary(activeKb.lastSyncSummary) }}</span>
          <span v-else>上次同步</span>
          <time v-if="activeKb.lastSyncedAt" :datetime="activeKb.lastSyncedAt">
            {{ new Date(activeKb.lastSyncedAt).toLocaleString() }}
          </time>
        </p>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <select
          v-model="activeKbId"
          class="h-9 rounded-[9px] border border-[var(--hairline-strong)] bg-card px-3 text-[13px] font-medium outline-none"
          aria-label="选择知识库"
        >
          <option v-if="kbs.length === 0" value="">暂无知识库</option>
          <option v-for="kb in kbs" :key="kb.id" :value="kb.id">
            {{ kb.name }}
          </option>
        </select>

        <Button
          variant="outline"
          type="button"
          :disabled="!activeKbId || uploading"
          @click="webOpen = true"
        >
          <GlobeIcon class="size-4" />
          导入网页
        </Button>

        <Button
          v-if="activeKb?.syncDir"
          variant="outline"
          type="button"
          :disabled="taskRunning"
          @click="handleFolderSync"
        >
          <FolderSyncIcon class="size-4" />
          同步目录
        </Button>

        <Button
          variant="outline"
          type="button"
          :disabled="!activeKbId || taskRunning"
          @click="handleReindexKb"
        >
          <RefreshCwIcon class="size-4" />
          重建当前库
        </Button>

        <Button type="button" :disabled="!activeKbId || taskRunning" @click="triggerPicker">
          <UploadIcon class="size-4" />
          上传文件
        </Button>
        <input
          ref="fileInputRef"
          type="file"
          multiple
          accept=".md,.markdown,.txt,.pdf,.docx,.html,.htm"
          class="hidden"
          @change="onFileChange"
        />
      </div>
    </div>

    <div
      v-if="activeKbId"
      role="button"
      tabindex="0"
      class="flex cursor-pointer items-center justify-center gap-3 rounded-[11px] border border-dashed border-[var(--hairline-strong)] bg-card px-6 py-5 transition-colors hover:border-foreground hover:bg-secondary"
      :class="dragging ? 'border-foreground bg-secondary' : ''"
      @click="triggerPicker"
      @keydown.enter.prevent="triggerPicker"
      @dragover.prevent="dragging = true"
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDrop"
    >
      <UploadIcon class="size-5 shrink-0 text-muted-foreground" />
      <p class="text-[13.5px] font-medium text-foreground">
        将 <code class="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs">.md</code> /
        <code class="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs">.txt</code> /
        <code class="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs">.pdf</code> /
        <code class="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs">.docx</code> /
        <code class="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs">.html</code>
        文件拖拽到此处，或点击选择文件
      </p>
    </div>

    <Alert v-if="docError" variant="destructive">
      <AlertDescription>{{ docError }}</AlertDescription>
    </Alert>
    <Alert v-else-if="actionNotice">
      <AlertDescription>{{ actionNotice }}</AlertDescription>
    </Alert>

    <section v-if="task || taskRunning" class="space-y-2 rounded-[11px] border bg-card p-3.5 text-xs">
      <div class="flex items-center justify-between gap-2 text-muted-foreground">
        <p role="status" class="font-medium text-foreground">
          <template v-if="!task">正在提交任务…</template>
          <template v-else-if="task.status === 'COMPLETED'">
            {{ taskLabels[task.kind][1] }} ·
            成功 {{ task.succeeded }}，跳过 {{ task.skipped }}，失败 {{ task.failed }}
          </template>
          <template v-else-if="task.status === 'FAILED'">任务失败</template>
          <template v-else-if="task.kind === 'sync_folder' && task.total === 0">
            {{ task.status === "PENDING" ? "等待同步目录…" : "正在扫描目录…" }}
          </template>
          <template v-else>
            {{ taskLabels[task.kind][0] }}
            {{ task.completed }}/{{ task.total }}
          </template>
        </p>
        <span v-if="task && task.total > 0" class="font-mono tabular-nums">{{ taskPct }}%</span>
      </div>
      <div v-if="task && task.total > 0" class="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
        <div
          class="h-full bg-foreground transition-[width] duration-200"
          :style="{ width: `${taskPct}%` }"
        />
      </div>
      <ul v-if="taskIssues.length" class="max-h-36 space-y-1 overflow-y-auto pt-1">
        <li
          v-for="(item, index) in taskIssues"
          :key="index"
          class="break-all"
          :class="item.status === 'FAILED' ? 'text-red-600 dark:text-red-400' : 'text-muted-foreground'"
        >
          {{ item.title }} · {{ item.status === "SKIPPED" ? "已跳过" : "失败" }} · {{ item.errorMessage }}
        </li>
      </ul>
    </section>

    <div class="rounded-[11px] border bg-card p-4 shadow-[0_1px_2px_rgba(23,23,22,0.04)]">
      <div class="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div class="flex w-full flex-wrap items-center gap-2 sm:w-auto">
          <div class="relative min-w-44 flex-1">
            <SearchIcon class="pointer-events-none absolute top-2.5 left-3 size-4 text-muted-foreground" />
            <Input
              v-model="searchQuery"
              placeholder="按文档标题筛选..."
              class="bg-card pl-9"
              @keydown.enter="refreshCurrentKb"
            />
          </div>
          <select
            v-model="tagFilter"
            aria-label="按标签筛选"
            :disabled="!availableTags.length"
            class="h-9 max-w-40 truncate rounded-[9px] border bg-card px-2.5 text-sm"
          >
            <option value="">全部标签</option>
            <option v-for="tag in availableTags" :key="tag" :value="tag">{{ tag }}</option>
          </select>
        </div>
        <span v-if="activeKb" class="font-mono text-xs text-muted-foreground">
          {{ activeKb.documentCount }} 篇文档 · {{ activeKb.chunkCount }} 个切片
        </span>
      </div>

      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>标题</TableHead>
            <TableHead class="w-24">类型</TableHead>
            <TableHead class="w-28">状态</TableHead>
            <TableHead class="w-24 text-right">切片数</TableHead>
            <TableHead class="w-44 text-right">操作</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          <TableRow v-if="documents.length === 0">
            <TableCell colspan="5" class="py-10 text-center text-sm text-muted-foreground">
              {{ !activeKbId ? "请先在「知识库」页面创建一个知识库。"
                : searchQuery.trim() || tagFilter ? "没有符合筛选条件的文档。" : "该知识库暂无文档。" }}
            </TableCell>
          </TableRow>

          <TableRow v-for="doc in documents" :key="doc.id">
            <TableCell class="font-medium">
              <div class="flex flex-col">
                <span class="break-all">{{ doc.title }}</span>
                <span v-if="doc.sourceRelPath" class="break-all text-xs text-muted-foreground">
                  {{ doc.sourceRelPath }}
                </span>
                <div v-if="doc.tags.length" class="mt-1 flex flex-wrap gap-1">
                  <span
                    v-for="tag in doc.tags"
                    :key="tag"
                    class="max-w-full rounded-full bg-secondary px-2 py-0.5 text-[11px] break-all"
                  >{{ tag }}</span>
                </div>
                <span v-if="doc.errorMessage" class="text-xs text-red-600 dark:text-red-400">
                  {{ doc.errorMessage }}
                </span>
              </div>
            </TableCell>
            <TableCell>
              <span class="inline-block rounded border bg-secondary px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                {{ doc.sourceType.toUpperCase() }}
              </span>
            </TableCell>
            <TableCell>
              <span
                class="inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium"
                :class="statusPillClass(doc.status)"
              >
                {{ statusLabels[doc.status] }}
              </span>
            </TableCell>
            <TableCell class="text-right font-mono text-muted-foreground tabular-nums">
              {{ doc.chunkCount }}
            </TableCell>
            <TableCell class="text-right">
              <div class="flex justify-end gap-0.5">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  type="button"
                  title="编辑标签"
                  aria-label="编辑标签"
                  @click="editTags(doc)"
                >
                  <TagIcon class="size-3.5" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  type="button"
                  title="查看切片"
                  @click="docStore.openChunksPreview(doc)"
                >
                  <EyeIcon class="size-3.5" />
                </Button>
                <a
                  :href="`/api/documents/${doc.id}/file`"
                  class="inline-flex size-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
                  title="下载原文件"
                >
                  <DownloadIcon class="size-3.5" />
                </a>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  type="button"
                  title="重建索引"
                  @click="handleReindex(doc)"
                >
                  <RefreshCwIcon class="size-3.5" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  type="button"
                  title="删除文档"
                  class="text-muted-foreground hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/50 dark:hover:text-red-400"
                  @click="handleDelete(doc)"
                >
                  <Trash2Icon class="size-3.5" />
                </Button>
              </div>
            </TableCell>
          </TableRow>
        </TableBody>
      </Table>
    </div>

    <Dialog :open="tagDoc !== null" @update:open="closeTagEditor">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>编辑标签</DialogTitle>
          <DialogDescription class="break-all">{{ tagDoc?.title }}</DialogDescription>
        </DialogHeader>
        <Alert v-if="tagError" variant="destructive">
          <AlertDescription>{{ tagError }}</AlertDescription>
        </Alert>
        <div v-if="draftTags.length" class="flex max-h-36 flex-wrap gap-1.5 overflow-y-auto">
          <button
            v-for="(tag, index) in draftTags"
            :key="tag"
            type="button"
            :aria-label="`移除标签 ${tag}`"
            :disabled="savingTags"
            class="inline-flex max-w-full items-center gap-1 rounded-full bg-secondary px-2.5 py-1 text-xs"
            @click="draftTags.splice(index, 1)"
          >
            <span class="break-all">{{ tag }}</span><XIcon class="size-3 shrink-0" />
          </button>
        </div>
        <div class="flex gap-2">
          <Input
            v-model="tagInput"
            aria-label="新标签"
            placeholder="用逗号或空格分隔"
            class="bg-card"
            :disabled="savingTags"
            @keydown.enter.prevent="addTags"
          />
          <Button variant="outline" type="button" :disabled="savingTags || !tagInput.trim()" @click="addTags">
            添加
          </Button>
        </div>
        <DialogFooter>
          <Button variant="outline" type="button" :disabled="savingTags" @click="closeTagEditor(false)">
            取消
          </Button>
          <Button type="button" :disabled="savingTags" @click="saveTags">保存</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>

    <Dialog v-model:open="webOpen">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>导入网页</DialogTitle>
          <DialogDescription>抓取静态网页正文并存入当前知识库。</DialogDescription>
        </DialogHeader>
        <div class="grid gap-3 py-2">
          <Alert v-if="webError" variant="destructive">
            <AlertDescription>{{ webError }}</AlertDescription>
          </Alert>
          <div class="grid gap-1.5">
            <Label for="web-url">网页地址</Label>
            <Input id="web-url" v-model="webUrl" placeholder="https://example.com/article" />
          </div>
          <div class="grid gap-1.5">
            <Label for="web-title">标题（可选，默认自动提取）</Label>
            <Input id="web-title" v-model="webTitle" />
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" type="button" @click="webOpen = false">取消</Button>
          <Button
            type="button"
            :disabled="!webUrl.trim() || uploading"
            @click="submitWebImport"
          >
            {{ uploading ? "导入中..." : "确认导入" }}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>

    <Dialog :open="previewDoc !== null" @update:open="onPreviewOpenChange">
      <DialogContent class="max-w-3xl">
        <DialogHeader>
          <DialogTitle>切片预览 · {{ previewDoc?.title }}</DialogTitle>
          <DialogDescription>共 {{ previewChunks.length }} 个检索片段</DialogDescription>
        </DialogHeader>
        <div class="flex max-h-[60vh] flex-col gap-3 overflow-y-auto pr-1">
          <div
            v-for="chunk in previewChunks"
            :key="chunk.id"
            class="rounded-lg border bg-background p-3 text-sm"
          >
            <div class="mb-1.5 flex items-center justify-between gap-2 text-xs text-muted-foreground">
              <span>#{{ chunk.chunkIndex + 1 }} · {{ formatLocatorText(chunk.locator) }}</span>
              <Badge variant="secondary">
                {{ chunk.hasEmbedding ? "向量+关键词" : "纯关键词" }}
              </Badge>
            </div>
            <p class="leading-6 break-words whitespace-pre-wrap">{{ chunk.text }}</p>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  </div>
</template>
