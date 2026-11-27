<script setup lang="ts">
import { computed, ref } from "vue";
import {
  FileTextIcon,
  MessageSquareIcon,
  PencilLineIcon,
  PlusIcon,
  SearchIcon,
  Trash2Icon,
} from "@lucide/vue";

import type { KnowledgeBase } from "@/api/types";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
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
import { useKbStore } from "@/stores/kb";

const emit = defineEmits<{
  openDocuments: [];
  openChat: [];
}>();

const kbStore = useKbStore();
const chatStore = useChatStore();

const filterText = ref("");
const filteredKbs = computed(() => {
  const q = filterText.value.trim().toLowerCase();
  if (!q) return kbStore.kbs;
  return kbStore.kbs.filter(
    (kb) =>
      kb.name.toLowerCase().includes(q) || kb.description.toLowerCase().includes(q),
  );
});

const dialogOpen = ref(false);
const editingKb = ref<KnowledgeBase | null>(null);
const formName = ref("");
const formDescription = ref("");
const formError = ref("");
const saving = ref(false);

function openCreate(): void {
  editingKb.value = null;
  formName.value = "";
  formDescription.value = "";
  formError.value = "";
  dialogOpen.value = true;
}

function openEdit(kb: KnowledgeBase): void {
  editingKb.value = kb;
  formName.value = kb.name;
  formDescription.value = kb.description;
  formError.value = "";
  dialogOpen.value = true;
}

async function submitForm(): Promise<void> {
  const name = formName.value.trim();
  if (!name || saving.value) return;
  saving.value = true;
  formError.value = "";
  try {
    if (editingKb.value) {
      await kbStore.updateKb(editingKb.value.id, {
        name,
        description: formDescription.value.trim(),
      });
    } else {
      await kbStore.createKb(name, formDescription.value.trim());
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

async function goChat(kb: KnowledgeBase): Promise<void> {
  kbStore.selectKb(kb.id);
  await chatStore.createConversation([kb.id]);
  emit("openChat");
}
</script>

<template>
  <div class="mx-auto flex w-full max-w-6xl flex-col gap-5 p-6">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-xl font-semibold">知识库</h1>
        <p class="text-sm text-muted-foreground">按主题组织你的本地文档与网页资料。</p>
      </div>
      <Button type="button" @click="openCreate">
        <PlusIcon class="size-4" />
        新建知识库
      </Button>
    </div>

    <div class="relative max-w-sm">
      <SearchIcon class="pointer-events-none absolute top-2.5 left-3 size-4 text-muted-foreground" />
      <Input v-model="filterText" placeholder="搜索知识库名称或说明..." class="pl-9" />
    </div>

    <Alert v-if="kbStore.error" variant="destructive">
      <AlertDescription>{{ kbStore.error }}</AlertDescription>
    </Alert>

    <div
      v-if="filteredKbs.length === 0 && !kbStore.loading"
      class="rounded-lg border border-dashed bg-card p-10 text-center"
    >
      <p class="text-sm text-muted-foreground">
        {{ kbStore.kbs.length === 0 ? "还没有知识库，点击右上角「新建知识库」开始。" : "没有匹配的知识库。" }}
      </p>
    </div>

    <div v-else class="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      <Card v-for="kb in filteredKbs" :key="kb.id" class="flex flex-col justify-between">
        <CardHeader class="pb-3">
          <div class="flex items-start justify-between gap-2">
            <CardTitle class="text-base">{{ kb.name }}</CardTitle>
            <div class="flex shrink-0 gap-1">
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
                class="text-red-600 hover:text-red-700"
                @click="deleteTarget = kb"
              >
                <Trash2Icon class="size-3.5" />
              </Button>
            </div>
          </div>
          <CardDescription class="line-clamp-2 min-h-[2.5rem]">
            {{ kb.description || "暂无说明" }}
          </CardDescription>
        </CardHeader>

        <CardContent class="pb-3">
          <div class="flex flex-wrap gap-2">
            <Badge variant="secondary">{{ kb.documentCount }} 篇文档</Badge>
            <Badge variant="outline">{{ kb.chunkCount }} 个切片</Badge>
          </div>
        </CardContent>

        <CardFooter class="gap-2 border-t pt-3">
          <Button variant="outline" size="sm" type="button" class="flex-1" @click="goDocuments(kb)">
            <FileTextIcon class="size-3.5" />
            管理文档
          </Button>
          <Button size="sm" type="button" class="flex-1" @click="goChat(kb)">
            <MessageSquareIcon class="size-3.5" />
            开始问答
          </Button>
        </CardFooter>
      </Card>
    </div>

    <Dialog v-model:open="dialogOpen">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{{ editingKb ? "编辑知识库" : "新建知识库" }}</DialogTitle>
          <DialogDescription>填写知识库名称与简要说明。</DialogDescription>
        </DialogHeader>
        <div class="grid gap-3 py-2">
          <Alert v-if="formError" variant="destructive">
            <AlertDescription>{{ formError }}</AlertDescription>
          </Alert>
          <div class="grid gap-1.5">
            <Label for="kb-name">名称</Label>
            <Input id="kb-name" v-model="formName" placeholder="例如：技术笔记 / 项目文档" maxlength="100" />
          </div>
          <div class="grid gap-1.5">
            <Label for="kb-desc">说明（可选）</Label>
            <Textarea id="kb-desc" v-model="formDescription" rows="3" maxlength="500" />
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" type="button" @click="dialogOpen = false">取消</Button>
          <Button type="button" :disabled="!formName.trim() || saving" @click="submitForm">
            {{ saving ? "保存中..." : "保存" }}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>

    <Dialog :open="deleteTarget !== null" @update:open="(v) => { if (!v) deleteTarget = null; }">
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
