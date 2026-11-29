<script setup lang="ts">
import { storeToRefs } from "pinia";
import { ref, watch } from "vue";
import {
  DownloadIcon,
  EyeIcon,
  GlobeIcon,
  RefreshCwIcon,
  SearchIcon,
  Trash2Icon,
  UploadIcon,
} from "@lucide/vue";

import { formatLocatorText, type DocumentItem } from "@/api/types";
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
const { documents, uploading, task, taskRunning, error: docError, searchQuery, previewDoc, previewChunks } =
  storeToRefs(docStore);

const statusLabels: Record<DocumentItem["status"], string> = {
  READY: "已就绪",
  INDEXING: "索引中",
  STALE: "待重建",
  FAILED: "失败",
};

const fileInputRef = ref<HTMLInputElement | null>(null);
const dragging = ref(false);
const actionNotice = ref("");

const webOpen = ref(false);
const webUrl = ref("");
const webTitle = ref("");
const webError = ref("");

async function refreshCurrentKb(): Promise<void> {
  await docStore.loadDocuments(kbStore.activeKbId);
}

watch(() => kbStore.activeKbId, refreshCurrentKb, { immediate: true });

function triggerPicker(): void {
  fileInputRef.value?.click();
}

async function handleFiles(files: FileList | null): Promise<void> {
  if (!files?.length || !kbStore.activeKbId || taskRunning.value) return;
  actionNotice.value = "";
  await docStore.uploadFiles(kbStore.activeKbId, Array.from(files));
}

async function handleReindexKb(): Promise<void> {
  actionNotice.value = "";
  await docStore.reindexKb(kbStore.activeKbId);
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
  if (!kbStore.activeKbId || !webUrl.value.trim()) return;
  webError.value = "";
  try {
    const doc = await docStore.importWebUrl(kbStore.activeKbId, webUrl.value, webTitle.value);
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
</script>

<template>
  <div class="mx-auto flex w-full max-w-6xl flex-col gap-5 p-6">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold">文档管理</h1>
        <p class="text-sm text-muted-foreground">
          支持上传 Markdown、TXT、PDF、DOCX、HTML 或导入网页链接。
        </p>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <select
          v-model="kbStore.activeKbId"
          class="h-9 rounded-md border border-input bg-card px-3 text-sm"
          aria-label="选择知识库"
        >
          <option v-if="kbStore.kbs.length === 0" value="">暂无知识库</option>
          <option v-for="kb in kbStore.kbs" :key="kb.id" :value="kb.id">
            {{ kb.name }}
          </option>
        </select>

        <Button
          variant="outline"
          type="button"
          :disabled="!kbStore.activeKbId || uploading"
          @click="webOpen = true"
        >
          <GlobeIcon class="size-4" />
          导入网页
        </Button>

        <Button
          variant="outline"
          type="button"
          :disabled="!kbStore.activeKbId || taskRunning"
          @click="handleReindexKb"
        >
          <RefreshCwIcon class="size-4" />
          重建当前库
        </Button>

        <Button type="button" :disabled="!kbStore.activeKbId || taskRunning" @click="triggerPicker">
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
      v-if="kbStore.activeKbId"
      class="rounded-lg border border-dashed px-6 py-5 text-center transition-colors"
      :class="dragging ? 'border-primary bg-primary/5' : 'bg-card'"
      @dragover.prevent="dragging = true"
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDrop"
    >
      <p class="text-sm text-muted-foreground">
        将 `.md` / `.txt` / `.pdf` / `.docx` / `.html` 文件拖拽到此处，即可自动解析并写入本地索引
      </p>
    </div>

    <Alert v-if="docError" variant="destructive">
      <AlertDescription>{{ docError }}</AlertDescription>
    </Alert>
    <Alert v-else-if="actionNotice">
      <AlertDescription>{{ actionNotice }}</AlertDescription>
    </Alert>

    <section v-if="task || taskRunning" class="space-y-2 rounded-lg border bg-card p-3 text-sm">
      <p role="status" class="font-medium">
        <template v-if="!task">正在提交任务…</template>
        <template v-else-if="task.status === 'COMPLETED'">
          {{ task.kind === "batch_upload" ? "批量入库完成" : "重建完成" }} ·
          成功 {{ task.succeeded }}，跳过 {{ task.skipped }}，失败 {{ task.failed }}
        </template>
        <template v-else-if="task.status === 'FAILED'">任务失败</template>
        <template v-else>
          {{ task.kind === "batch_upload" ? "批量入库中" : "重建中" }}
          {{ task.completed }}/{{ task.total }}
        </template>
      </p>
      <template v-if="task">
        <progress
          v-if="task.total > 0"
          class="block h-2 w-full accent-primary"
          :value="task.completed"
          :max="task.total"
          aria-label="文档任务进度"
        />
        <ul class="max-h-40 space-y-1 overflow-y-auto">
          <li
            v-for="(item, index) in task.items"
            v-show="item.status === 'SKIPPED' || item.status === 'FAILED'"
            :key="index"
            class="break-all"
            :class="item.status === 'FAILED' ? 'text-red-600' : 'text-muted-foreground'"
          >
            {{ item.title }} · {{ item.status === "SKIPPED" ? "已跳过" : "失败" }} · {{ item.errorMessage }}
          </li>
        </ul>
      </template>
    </section>

    <div class="flex items-center gap-2">
      <div class="relative max-w-sm flex-1">
        <SearchIcon class="pointer-events-none absolute top-2.5 left-3 size-4 text-muted-foreground" />
        <Input
          v-model="searchQuery"
          placeholder="按标题过滤文档..."
          class="pl-9"
          @keydown.enter="refreshCurrentKb"
        />
      </div>
      <Button variant="outline" type="button" @click="refreshCurrentKb">筛选</Button>
    </div>

    <div class="rounded-lg border bg-card">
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
            <TableCell colspan="5" class="py-8 text-center text-sm text-muted-foreground">
              {{ kbStore.activeKbId ? "该知识库暂无文档。" : "请先在「知识库」页面创建一个知识库。" }}
            </TableCell>
          </TableRow>

          <TableRow v-for="doc in documents" :key="doc.id">
            <TableCell class="font-medium">
              <div class="flex flex-col">
                <span class="break-all">{{ doc.title }}</span>
                <span v-if="doc.errorMessage" class="text-xs text-red-600">{{ doc.errorMessage }}</span>
              </div>
            </TableCell>
            <TableCell>
              <Badge variant="outline">{{ doc.sourceType.toUpperCase() }}</Badge>
            </TableCell>
            <TableCell>
              <Badge
                :variant="doc.status === 'FAILED' ? 'destructive' : doc.status === 'READY' ? 'secondary' : 'outline'"
                :class="doc.status === 'STALE' ? 'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-100' : undefined"
              >
                {{ statusLabels[doc.status] }}
              </Badge>
            </TableCell>
            <TableCell class="text-right tabular-nums">{{ doc.chunkCount }}</TableCell>
            <TableCell class="text-right">
              <div class="flex justify-end gap-1">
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
                  class="inline-flex size-8 items-center justify-center rounded-md hover:bg-accent"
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
                  class="text-red-600 hover:text-red-700"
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
          <DialogTitle>切片预览：{{ previewDoc?.title }}</DialogTitle>
          <DialogDescription>共 {{ previewChunks.length }} 个检索片段</DialogDescription>
        </DialogHeader>
        <div class="flex max-h-[60vh] flex-col gap-3 overflow-y-auto pr-1">
          <div
            v-for="chunk in previewChunks"
            :key="chunk.id"
            class="rounded-md border bg-secondary/50 p-3 text-sm"
          >
            <div class="mb-1.5 flex items-center justify-between gap-2 text-xs text-muted-foreground">
              <span>#{{ chunk.chunkIndex + 1 }} · {{ formatLocatorText(chunk.locator) }}</span>
              <Badge variant="outline">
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
