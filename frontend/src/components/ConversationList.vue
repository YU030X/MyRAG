<script setup lang="ts">
import { ref } from "vue";
import {
  EllipsisIcon,
  PencilLineIcon,
  PinIcon,
  PinOffIcon,
  PlusIcon,
  Trash2Icon,
} from "@lucide/vue";

import type { ConversationItem } from "@/api/types";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

defineProps<{
  conversations: ConversationItem[];
  activeId: string;
}>();

const emit = defineEmits<{
  select: [id: string];
  create: [];
  rename: [id: string, title: string];
  togglePin: [id: string, pinned: boolean];
  delete: [id: string];
}>();

const renameOpen = ref(false);
const renameId = ref("");
const renameTitle = ref("");

function openRename(conv: ConversationItem): void {
  renameId.value = conv.id;
  renameTitle.value = conv.title ?? "";
  renameOpen.value = true;
}

function submitRename(): void {
  const title = renameTitle.value.trim();
  if (!title) return;
  emit("rename", renameId.value, title);
  renameOpen.value = false;
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-col">
    <div class="flex items-center justify-between border-b px-3 py-2.5">
      <span class="text-xs font-medium text-muted-foreground">历史会话</span>
      <Button variant="outline" size="sm" type="button" @click="emit('create')">
        <PlusIcon class="size-3.5" />
        新对话
      </Button>
    </div>

    <div class="flex-1 overflow-y-auto p-2">
      <p v-if="conversations.length === 0" class="px-2 py-6 text-center text-xs text-muted-foreground">
        暂无对话，直接在右侧提问即可开始。
      </p>

      <div v-else class="flex flex-col gap-1">
        <div
          v-for="conv in conversations"
          :key="conv.id"
          class="group flex items-center gap-1 rounded-md px-2 py-1.5 text-sm transition-colors"
          :class="
            conv.id === activeId
              ? 'bg-secondary font-medium text-foreground'
              : 'text-muted-foreground hover:bg-secondary/70 hover:text-foreground'
          "
        >
          <button
            type="button"
            class="flex min-w-0 flex-1 items-center gap-1.5 text-left"
            @click="emit('select', conv.id)"
          >
            <PinIcon v-if="conv.pinned" class="size-3 shrink-0 text-primary" />
            <span class="truncate">{{ conv.title || "未命名对话" }}</span>
          </button>

          <DropdownMenu>
            <DropdownMenuTrigger as-child>
              <Button
                variant="ghost"
                size="icon-sm"
                type="button"
                class="size-6 shrink-0 opacity-70 group-hover:opacity-100"
                aria-label="会话操作"
              >
                <EllipsisIcon class="size-3.5" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem @click="emit('togglePin', conv.id, !conv.pinned)">
                <PinOffIcon v-if="conv.pinned" class="mr-2 size-3.5" />
                <PinIcon v-else class="mr-2 size-3.5" />
                {{ conv.pinned ? "取消置顶" : "置顶对话" }}
              </DropdownMenuItem>
              <DropdownMenuItem @click="openRename(conv)">
                <PencilLineIcon class="mr-2 size-3.5" />
                重命名
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                class="text-red-600 focus:text-red-600"
                @click="emit('delete', conv.id)"
              >
                <Trash2Icon class="mr-2 size-3.5" />
                删除对话
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
    </div>

    <Dialog v-model:open="renameOpen">
      <DialogContent>
        <DialogHeader>
          <DialogTitle>重命名对话</DialogTitle>
          <DialogDescription>输入新的会话标题。</DialogDescription>
        </DialogHeader>
        <div class="grid gap-2 py-2">
          <Label for="conv-rename-input">标题</Label>
          <Input
            id="conv-rename-input"
            v-model="renameTitle"
            maxlength="120"
            @keydown.enter="submitRename"
          />
        </div>
        <DialogFooter>
          <Button variant="outline" type="button" @click="renameOpen = false">取消</Button>
          <Button type="button" :disabled="!renameTitle.trim()" @click="submitRename">保存</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  </div>
</template>
