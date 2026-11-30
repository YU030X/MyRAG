<script setup lang="ts">
import { storeToRefs } from "pinia";
import { computed, onMounted, ref } from "vue";
import {
  DownloadIcon,
  FolderSyncIcon,
  PencilLineIcon,
  PlusIcon,
  SearchIcon,
  Trash2Icon,
  UploadIcon,
} from "@lucide/vue";

import { api } from "@/api/client";
import { formatSyncSummary, type KnowledgeBase } from "@/api/types";
import { Alert, AlertDescription } from "@/components/ui/alert";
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
import { Textarea } from "@/components/ui/textarea";
import { useChatStore } from "@/stores/chat";
import { useDocumentsStore } from "@/stores/documents";
import { useKbStore } from "@/stores/kb";

const emit = defineEmits<{
  openDocuments: [];
  openChat: [];
}>();

const kbStore = useKbStore();
const chatStore = useChatStore();
const docStore = useDocumentsStore();
const { kbs, loading, error: kbError } = storeToRefs(kbStore);
const { taskRunning } = storeToRefs(docStore);

onMounted(() => void kbStore.loadKbs());

const filterText = ref("");
const draggingKbId = ref("");
const backupInput = ref<HTMLInputElement | null>(null);
const importing = ref(false);
const exporting = ref(false);
const backupError = ref("");
const backupNotice = ref("");
const backupWarnings = ref<string[]>([]);

async function importBackup(event: Event): Promise<void> {
  const input = event.currentTarget as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (!file || importing.value) return;
  importing.value = true;
  backupError.value = "";
  backupNotice.value = "";
  backupWarnings.value = [];
  try {
    const result = await api.importKnowledgeBase(file);
    filterText.value = "";
    await Promise.all([kbStore.loadKbs(), kbStore.refreshStatus()]);
    const skipped = result.skippedDocuments ? `，跳过 ${result.skippedDocuments} 篇` : "";
    backupNotice.value =
      `已导入「${result.knowledgeBase.name}」的 ${result.importedDocuments} 篇文档${skipped}。`;
    backupWarnings.value = result.warnings;
  } catch (err) {
    backupError.value = err instanceof Error ? err.message : "导入备份失败";
  } finally {
    importing.value = false;
  }
}

async function exportBackup(kbId: string): Promise<void> {
  if (exporting.value) return;
  exporting.value = true;
  backupError.value = "";
  try {
    await api.exportKnowledgeBase(kbId);
  } catch (err) {
    backupError.value = err instanceof Error ? err.message : "导出备份失败";
  } finally {
    exporting.value = false;
  }
}

const filteredKbs = computed(() => {
  const q = filterText.value.trim().toLowerCase();
  if (!q) return kbs.value;
  return kbs.value.filter(
    (kb) =>
      kb.name.toLowerCase().includes(q) || kb.description.toLowerCase().includes(q),
  );
});

const dialogOpen = ref(false);
const editingKb = ref<KnowledgeBase | null>(null);
const formName = ref("");
const formDescription = ref("");
const formSyncDir = ref("");
const formSyncInterval = ref(0);
const formSyncOnStartup = ref(false);
const syncIntervals = [5, 30, 60];
const customSyncInterval = computed(() => {
  const interval = editingKb.value?.syncIntervalMinutes;
  return interval && !syncIntervals.includes(interval) ? interval : null;
});
const formError = ref("");
const saving = ref(false);

function openCreate(): void {
  editingKb.value = null;
  formName.value = "";
  formDescription.value = "";
  formSyncDir.value = "";
  formSyncInterval.value = 0;
  formSyncOnStartup.value = false;
  formError.value = "";
  dialogOpen.value = true;
}

function openEdit(kb: KnowledgeBase): void {
  editingKb.value = kb;
  formName.value = kb.name;
  formDescription.value = kb.description;
  formSyncDir.value = kb.syncDir ?? "";
  formSyncInterval.value = kb.syncIntervalMinutes ?? 0;
  formSyncOnStartup.value = kb.syncOnStartup;
  formError.value = "";
  dialogOpen.value = true;
}

async function submitForm(): Promise<void> {
  const name = formName.value.trim();
  if (!name || saving.value) return;
  saving.value = true;
  formError.value = "";
  const syncDir = formSyncDir.value.trim() || null;
  const fields = {
    name,
    description: formDescription.value.trim(),
    syncIntervalMinutes: syncDir ? formSyncInterval.value || null : null,
    syncOnStartup: Boolean(syncDir && formSyncOnStartup.value),
  };
  try {
    if (editingKb.value) {
      await kbStore.updateKb(editingKb.value.id, {
        ...fields,
        ...(syncDir === editingKb.value.syncDir ? {} : { syncDir }),
      });
    } else {
      await kbStore.createKb({ ...fields, syncDir });
    }
    dialogOpen.value = false;
  } catch (err) {
    formError.value = err instanceof Error ? err.message : "保存失败";
  } finally {
    saving.value = false;
  }
}

const deleteTarget = ref<KnowledgeBase | null>(null);
const deleting = ref(false);

function onDeleteOpenChange(open: boolean): void {
  if (!open) deleteTarget.value = null;
}

async function confirmDelete(): Promise<void> {
  if (!deleteTarget.value || deleting.value) return;
  deleting.value = true;
  try {
    await kbStore.removeKb(deleteTarget.value.id);
    deleteTarget.value = null;
  } finally {
    deleting.value = false;
  }
}

function goDocuments(kb: KnowledgeBase): void {
  kbStore.selectKb(kb.id);
  emit("openDocuments");
}

function syncDirectory(kb: KnowledgeBase): void {
  void docStore.syncKb(kb.id);
  goDocuments(kb);
}

async function goChat(kb: KnowledgeBase): Promise<void> {
  kbStore.selectKb(kb.id);
  await chatStore.createConversation([kb.id]);
  emit("openChat");
}

function onCardDragOver(kbId: string): void {
  draggingKbId.value = kbId;
}

function onCardDragLeave(event: DragEvent, kbId: string): void {
  const currentTarget = event.currentTarget as HTMLElement | null;
  if (currentTarget && !currentTarget.contains(event.relatedTarget as Node | null)) {
    if (draggingKbId.value === kbId) draggingKbId.value = "";
  }
}

function onCardDrop(event: DragEvent, kb: KnowledgeBase): void {
  draggingKbId.value = "";
  const files = Array.from(event.dataTransfer?.files ?? []);
  if (files.length === 0) return;
  kbStore.selectKb(kb.id);
  emit("openDocuments");
  void docStore.uploadFiles(kb.id, files);
}
</script>

<template>
  <div class="mx-auto flex w-full max-w-[1020px] flex-col gap-5 px-8 pt-7 pb-12">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <h1 class="text-2xl font-semibold tracking-tight">知识库</h1>
      <div class="flex flex-wrap gap-2">
        <input ref="backupInput" type="file" accept=".zip,application/zip" hidden @change="importBackup" />
        <Button variant="outline" type="button" :disabled="importing" @click="backupInput?.click()">
          <UploadIcon class="size-4" />
          {{ importing ? "导入中…" : "导入备份" }}
        </Button>
        <Button type="button" @click="openCreate">
          <PlusIcon class="size-4" />
          新建知识库
        </Button>
      </div>
    </div>

    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="relative w-full max-w-xs">
        <SearchIcon class="pointer-events-none absolute top-2.5 left-3 size-4 text-muted-foreground" />
        <Input v-model="filterText" placeholder="搜索知识库名称或说明..." class="bg-card pl-9" />
      </div>
      <span class="text-xs text-muted-foreground">提示：直接拖入本地文件到卡片即可快速解析入库</span>
    </div>

    <Alert v-if="kbError" variant="destructive">
      <AlertDescription>{{ kbError }}</AlertDescription>
    </Alert>
    <Alert v-if="backupError" variant="destructive">
      <AlertDescription>{{ backupError }}</AlertDescription>
    </Alert>
    <Alert v-if="backupNotice" role="status">
      <AlertDescription>
        <p>{{ backupNotice }}</p>
        <ul v-if="backupWarnings.length" class="list-disc pl-5">
          <li v-for="(warning, index) in backupWarnings" :key="index">{{ warning }}</li>
        </ul>
      </AlertDescription>
    </Alert>

    <div
      v-if="filteredKbs.length === 0 && !loading"
      class="rounded-xl border border-dashed bg-card p-10 text-center"
    >
      <p class="text-sm text-muted-foreground">
        {{ kbs.length === 0 ? "还没有知识库，点击右上角「新建知识库」开始。" : "没有匹配的知识库。" }}
      </p>
    </div>

    <div v-else class="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      <article
        v-for="kb in filteredKbs"
        :key="kb.id"
        class="relative flex flex-col gap-3 rounded-[11px] border bg-card p-[18px] shadow-[0_1px_2px_rgba(23,23,22,0.04)] transition-all hover:border-[var(--hairline-strong)] hover:shadow-md"
        :class="draggingKbId === kb.id ? 'border-dashed border-foreground bg-secondary -translate-y-0.5' : ''"
        @dragover.prevent="onCardDragOver(kb.id)"
        @dragleave="onCardDragLeave($event, kb.id)"
        @drop.prevent="onCardDrop($event, kb)"
      >
        <div
          v-if="draggingKbId === kb.id"
          class="pointer-events-none absolute inset-0 z-10 grid place-items-center rounded-[11px] bg-card/90 p-4 text-center text-sm font-semibold text-foreground"
        >
          松开文件，直接上传至「{{ kb.name }}」
        </div>

        <div class="flex items-start justify-between gap-2">
          <h3
            class="cursor-pointer text-[15.5px] font-semibold tracking-tight hover:underline hover:underline-offset-4"
            @click="goDocuments(kb)"
          >
            {{ kb.name }}
          </h3>
          <div class="flex shrink-0 gap-0.5">
            <Button
              variant="ghost"
              size="icon-sm"
              type="button"
              title="导出备份"
              aria-label="导出备份"
              :disabled="exporting"
              @click="exportBackup(kb.id)"
            >
              <DownloadIcon class="size-3.5" />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              type="button"
              title="编辑知识库"
              @click="openEdit(kb)"
            >
              <PencilLineIcon class="size-3.5" />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              type="button"
              title="删除知识库"
              class="text-muted-foreground hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/50 dark:hover:text-red-400"
              @click="deleteTarget = kb"
            >
              <Trash2Icon class="size-3.5" />
            </Button>
          </div>
        </div>

        <p class="line-clamp-2 min-h-[2.5rem] text-[13px] leading-relaxed text-muted-foreground">
          {{ kb.description || "暂无说明" }}
        </p>

        <div v-if="kb.syncDir" class="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
          <FolderSyncIcon class="size-3.5 shrink-0" />
          <span class="truncate" :title="kb.syncDir">{{ kb.syncDir }}</span>
        </div>

        <div v-if="kb.syncDir" class="flex flex-wrap gap-1.5 text-[11px] text-muted-foreground">
          <span class="rounded-full bg-secondary px-2 py-0.5">
            {{ kb.syncIntervalMinutes ? `每 ${kb.syncIntervalMinutes} 分钟同步` : "定时同步关闭" }}
          </span>
          <span v-if="kb.syncOnStartup" class="rounded-full bg-secondary px-2 py-0.5">
            启动时同步
          </span>
        </div>
        <p
          v-if="kb.syncDir && kb.lastSyncSummary"
          class="text-xs text-muted-foreground"
          :title="kb.lastSyncSummary.error ?? undefined"
        >
          {{ formatSyncSummary(kb.lastSyncSummary) }}
        </p>

        <div class="flex flex-wrap gap-1.5">
          <span class="rounded-md bg-secondary px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
            {{ kb.documentCount }} 篇文档
          </span>
          <span class="rounded-md bg-secondary px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
            {{ kb.chunkCount }} 个切片
          </span>
        </div>

        <div class="mt-auto grid grid-cols-2 gap-2 border-t pt-3">
          <Button variant="outline" size="sm" type="button" @click="goDocuments(kb)">
            管理文档
          </Button>
          <Button size="sm" type="button" @click="goChat(kb)">
            开始问答
          </Button>
          <Button
            v-if="kb.syncDir"
            variant="outline"
            size="sm"
            type="button"
            class="col-span-2"
            :disabled="taskRunning"
            @click="syncDirectory(kb)"
          >
            <FolderSyncIcon class="size-4" />
            同步目录
          </Button>
        </div>
      </article>
    </div>

    <Dialog v-model:open="dialogOpen">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{{ editingKb ? "编辑知识库" : "新建知识库" }}</DialogTitle>
          <DialogDescription>填写知识库信息，可选绑定本机文件夹。</DialogDescription>
        </DialogHeader>
        <div class="grid gap-3 py-2">
          <Alert v-if="formError" variant="destructive">
            <AlertDescription>{{ formError }}</AlertDescription>
          </Alert>
          <div class="grid gap-1.5">
            <Label for="kb-name">名称</Label>
            <Input id="kb-name" v-model="formName" placeholder="例如：技术笔记 / 项目文档" maxlength="100" class="bg-card" />
          </div>
          <div class="grid gap-1.5">
            <Label for="kb-desc">说明（可选）</Label>
            <Textarea id="kb-desc" v-model="formDescription" rows="3" maxlength="500" class="bg-card" />
          </div>
          <div class="grid gap-1.5">
            <Label for="kb-sync-dir">本地同步目录（可选）</Label>
            <Input id="kb-sync-dir" v-model="formSyncDir" maxlength="1000" aria-describedby="kb-sync-dir-help" class="bg-card" />
            <p id="kb-sync-dir-help" class="text-xs text-muted-foreground">
              留空则不绑定。填写本机文件夹路径后，即可一键增量同步。
            </p>
          </div>
          <template v-if="formSyncDir.trim()">
            <div class="grid gap-1.5">
              <Label for="kb-sync-interval">自动同步间隔</Label>
              <select
                id="kb-sync-interval"
                v-model="formSyncInterval"
                class="h-9 rounded-md border border-input bg-card px-3 text-sm"
              >
                <option :value="0">关闭</option>
                <option v-for="minutes in syncIntervals" :key="minutes" :value="minutes">
                  每 {{ minutes }} 分钟
                </option>
                <option v-if="customSyncInterval !== null" :value="customSyncInterval">
                  每 {{ customSyncInterval }} 分钟
                </option>
              </select>
            </div>
            <div class="flex items-center gap-2">
              <input id="kb-sync-on-startup" v-model="formSyncOnStartup" type="checkbox" />
              <Label for="kb-sync-on-startup">服务启动时自动同步</Label>
            </div>
          </template>
        </div>
        <DialogFooter>
          <Button variant="outline" type="button" @click="dialogOpen = false">取消</Button>
          <Button type="button" :disabled="!formName.trim() || saving" @click="submitForm">
            {{ saving ? "保存中..." : "保存" }}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>

    <Dialog :open="deleteTarget !== null" @update:open="onDeleteOpenChange">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>删除知识库</DialogTitle>
          <DialogDescription>
            确定删除「{{ deleteTarget?.name }}」及其下全部文档、切片与本地原文件吗？此操作不可撤销。
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button variant="outline" type="button" @click="deleteTarget = null">取消</Button>
          <Button
            type="button"
            class="bg-red-600 text-white hover:bg-red-700"
            :disabled="deleting"
            @click="confirmDelete"
          >
            {{ deleting ? "删除中..." : "确认删除" }}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  </div>
</template>
