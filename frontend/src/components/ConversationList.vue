<script setup lang="ts">
import { ref } from "vue";
import {
  EllipsisIcon,
  PencilLineIcon,
  PinIcon,
  PinOffIcon,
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
  highlightActive?: boolean;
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
  <div class="flex min-h-0 flex-1 flex-col gap-1.5">
    <div class="flex items-center justify-between px-2 text-[11.5px] text-muted-foreground">
      <span>最近对话</span>
      <button
        type="button"
        class="rounded-md px-1.5 py-0.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
        @click="emit('create')"
      >
        + 新建
      </button>
    </div>

    <div class="flex-1 overflow-y-auto">
      <p v-if="conversations.length === 0" class="px-2 py-4 text-xs text-muted-foreground">
        暂无对话
      </p>

      <div v-else class="flex flex-col gap-0.5">
        <div
          v-for="conv in conversations"
          :key="conv.id"
          class="group flex items-center gap-1 rounded-[9px] px-2.5 py-1.5 text-[13px] transition-colors"
          :class="
            highlightActive && conv.id === activeId
              ? 'bg-[var(--selected-pill)] font-medium text-foreground'
              : 'text-muted-foreground hover:bg-secondary hover:text-foreground'
          "
        >
          <button
            type="button"
            class="flex min-w-0 flex-1 items-center gap-1.5 text-left"
            @click="emit('select', conv.id)"
          >
            <PinIcon v-if="conv.pinned" class="size-3 shrink-0 opacity-75" />
            <span class="truncate">{{ conv.title || "未命名对话" }}</span>
          </button>

          <DropdownMenu>
            <DropdownMenuTrigger as-child>
              <Button
                variant="ghost"
                size="icon-sm"
                type="button"
                class="size-6 shrink-0 opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100"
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
