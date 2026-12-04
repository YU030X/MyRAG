# MyRAG

**轻量、零外部依赖的个人本地 RAG 知识库引擎。**

基于单进程 `FastAPI + SQLite (WAL / FTS5 / BLOB) + NumPy + Vue 3 SPA` 构建，一条命令启动。同时提供 **Web 工作台（REST / SSE）** 与 **标准 MCP Server（`stdio` / Streamable HTTP）** 双入口。

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![SQLite FTS5](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003B57?logo=sqlite&logoColor=white)
![Vue 3](https://img.shields.io/badge/Vue-3.5-4FC08D?logo=vue.js&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-181817)

---

## 界面预览

**问答工作台（浅色模式：白盒时间轴 Trace + 行内引用与原文高亮抽屉）**

![MyRAG 问答工作台浅色模式](assets/screenshots/chat-light.png)

| 深色模式问答 | 知识库管理与自动增量同步 |
| --- | --- |
| ![MyRAG 问答工作台深色模式](assets/screenshots/chat-dark.png) | ![MyRAG 知识库管理](assets/screenshots/knowledge-bases.png) |

**模型设置（Reranker 刻度校准滑块与 Contextual Retrieval 开关）**

![MyRAG 模型设置](assets/screenshots/settings.png)

---

## 核心特性

### 检索与精排引擎
- **结构感知分块 + Parent-Child 双层索引**：保护 Markdown 围栏代码块不被拦腰截断，大表格切分时自动在子块头部补全表头；用细粒度 Child 块建 FTS5 与向量索引，命中后聚合为完整 Parent 块供重排与生成。
- **双路混合检索与内存向量缓存**：SQLite FTS5 BM25（`jieba` 搜索分词 + 保留 `gpt-4`、`error_code` 等复合技术标识）与按 `kb_id` 隔离的进程内归一化 NumPy 向量矩阵 RRF 融合；未配置 Embedding 时自动降级为纯关键词检索。
- **父块前置 Reranker + 模型无关 CRAG 三态门控**：支持任意 OpenAI 兼容 `/rerank` 接口（SiliconFlow、Jina、Cohere、Ollama 等）；结合分数分布 Z-score 与上游双路共识将检索结果路由为 `confident`（直接放行）、`ambiguous`（中位数相对截断 + LLM 灰区审慎终审）或 `refused`（短路拒答，跳过 LLM 调用）。
- **可选 Contextual Retrieval**：支持在入库与重建时为子切片生成 1–2 句文档语境摘要，注入 BM25 与 Embedding 索引的同时保持原始引用正文纯净，失败自动降级。
- **四维精准范围检索**：支持按 `docIds`、`sourceTypes`、`pathPrefix`、`tags` 过滤，内存向量缓存内直接按 `doc_id` 掩码过滤，不触发额外读盘。

### 白盒流式问答与质量闭环
- **条件式多轮 Query 改写**：独立新问题直接跳过改写降低首字延迟；追问句采用 `<history>/<followup>` 结构化单轮改写，兼容思考型模型。
- **SSE 流式输出与随时中断**：前端 `AbortController` 与服务端断连监听联动，点击停止立即中止上游模型流并保留已生成内容。
- **无边框白盒 Trace 与引用溯源**：实时展示改写、召回、重排分区（含 Z-score 与相邻扩展计数）和生成耗时并持久化至 SQLite；点击行内 `[n]` 弹出右侧无遮罩引用抽屉并高亮核心支撑句。
- **单条就地重新生成与反馈沉淀评测集**：支持按前序历史就地重答、对助手回答标记「有用 / 检索偏差」，并一键导出为 `eval/run_eval.py` 兼容的 JSON 评测集。

### 知识生命周期与双入口
- **多格式导入与一致性保障**：支持 Markdown、TXT、PDF、DOCX、网页 URL（含私有地址与重定向校验）与卡片拖拽上传；内置 SHA-256 去重、`STALE` 索引一致性状态机与 `asyncio.Queue` 后台异步任务队列。
- **本地目录增量与定时同步**：知识库可绑定本机文件夹，按相对路径与 SHA-256 增量识别新增、修改与删除；支持手动同步、服务启动同步与定时轮询，并记录最近一次同步摘要。
- **便携导出与备份恢复**：支持对话一键导出带引用出处的 Markdown，以及知识库标准 ZIP 备份与跨机离线恢复（含路径穿越防护与凭据防泄漏校验）。
- **双入口 MCP Server**：单进程提供 `stdio` 与 `/mcp` Streamable HTTP，向 Cursor、Claude Desktop、Codex 等客户端暴露 4 个只读工具、2 个写入工具、1 个文档资源模板与 2 个标准 Prompts。
- **极简双主题 Web UI**：浅/深色自适应，支持在网页端实时配置对话、向量、重排模型与检索参数，测试连通性并热更新生效。

---

## 系统架构

```text
               [文件上传 / 网页 URL / 本地目录增量同步 / MCP 写入]
                                      │
                                      ▼
         [多格式解析 + 结构感知分块 (Parent-Child) + 可选 Contextual Retrieval]
           ├── Parent 块 (完整章节语境，用于重排与回答生成)
           └── Child 块  (细粒度语义，写入 FTS5 与 Embedding 索引)
                                      │
                                      ▼
       [asyncio.Queue 异步任务队列 + 轻量定时同步 + SHA-256 去重 + STALE 状态机]
                │                                           │
                ▼                                           ▼
     SQLite FTS5 (BM25)                      SQLite BLOB + 按 kb_id 隔离的
                                             进程内 NumPy 归一化向量缓存
                │                                           │
                └─────────────────────┬─────────────────────┘
                                      ▼
       ┌─────────────────────────────────────────────────────────────┐
       │             Core Retrieval Service (services.py)            │
       │  1. 条件式 Query 改写 (<history>/<followup> 隔离)            │
       │  2. 四维范围掩码过滤 + BM25 / 内存向量双路召回 → RRF 融合     │
       │  3. 父块前置聚合去重 → HTTP Reranker 精排                    │
       │  4. 模型无关 CRAG 三态门控 (Z-score + 上游双路共识)          │
       │     ├─ confident : 按阈值放行 + 相邻父块上下文扩展           │
       │     ├─ ambiguous : 中位数相对截断 (≤3 条) + LLM 灰区复核     │
       │     └─ refused   : 短路拒答，跳过 LLM 调用                   │
       └──────────────────┬───────────────────────────┬──────────────┘
                          │                           │
           ┌──────────────┘                           └──────────────┐
           ▼                                                         ▼
[入口 A：FastAPI REST / SSE + Vue 3 SPA]            [入口 B：MCP Server]
- 四栏极简双主题工作台 / 流式停止 / 就地重答         - stdio 本地直连
- 白盒 Trace / 引用高亮抽屉 / 反馈导出评测集         - Streamable HTTP (/mcp)
- 本地目录自动同步 / 标签筛选 / ZIP 备份导入         - 4 只读 + 2 写入 + 资源 + 2 Prompts
```

---

## 目录结构

```text
.
├── assets/screenshots/      # README 界面预览截图
├── backend/src/myrag/       # FastAPI 应用、SQLite 存储、分块、入库、检索、问答、任务队列与 MCP Server
├── frontend/                # Vue 3 + TypeScript + Tailwind CSS v4 + Pinia 单页应用
├── eval/                    # 8 篇内置语料、40 条正负样本评测集、离线/线上评测与万级向量压测脚本
├── scripts/                 # 跨模型重排探测脚本 (probe_rerank.py)
├── tests/                   # 基于确定性 FakeLLMClient 的零网络单元测试集
├── .env.example             # 环境变量模板
└── pyproject.toml           # Python 依赖与 Ruff / Pytest 配置
```

---

## 快速开始

### 1. 环境准备

- **Python 3.12+**（推荐使用 [uv](https://docs.astral.sh/uv/) 管理环境）
- **Node.js 20+**（用于构建前端静态资源；若仅使用后端 API / MCP 可跳过）

### 2. 安装依赖并构建前端

```powershell
uv sync
cd frontend
npm install
npm run build
cd ..
```

### 3. 配置模型并启动

复制环境变量模板并填写你的 API Key（也可启动后直接在网页「模型设置」页配置并热更新）：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`（兼容 DeepSeek、OpenAI、硅基流动、Jina、Cohere、本地 Ollama 等 OpenAI 兼容接口）：

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxxx
LLM_MODEL=deepseek-chat

# 可选：配置后启用混合向量检索；留空则自动使用 FTS5 关键词检索
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=sk-yyyy
EMBEDDING_MODEL=BAAI/bge-m3

# 可选：配置后启用 Reranker 与 CRAG 三态置信度门控
RERANK_BASE_URL=https://api.siliconflow.cn/v1
RERANK_API_KEY=sk-yyyy
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_MIN_SCORE=0.35
```

一条命令启动服务：

```powershell
uv run python -m myrag
```

启动后访问：
- Web 工作台：<http://127.0.0.1:8000>
- OpenAPI 文档：<http://127.0.0.1:8000/docs>
- Streamable HTTP MCP 端点：`http://127.0.0.1:8000/mcp`

---

## MCP Server 接入

| 类型 | 能力 |
| --- | --- |
| 只读工具 | `list_knowledge_bases` 列出知识库，`list_documents` 列出文档，`search_knowledge_base` 检索证据，`get_chunk_context` 读取切片上下文。 |
| 写入工具 | `ingest_web_url(kb_id, url, title?)` 抓取公开 HTTP(S) 网页，`ingest_markdown_note(kb_id, title, content)` 保存并索引 Markdown 笔记（同库重复内容返回错误）。 |
| 资源模板 | `myrag://kb/{kb_id}/doc/{doc_id}` 返回文档元信息及按原文顺序排列的父切片。 |
| Prompts 模板 | `summarize_kb_topic(kb_id, topic)` 生成带出处和证据缺口的技术总结指引；`qa_with_citations(question, kb_ids?)` 生成带行内引用的证据问答指引。 |

`search_knowledge_base` 支持可选过滤参数 `doc_ids`、`source_types`、`path_prefix` 和 `tags`（多条件取交集，标签列表内任一项命中即可且忽略大小写）。REST 搜索与问答接口使用对应的 `docIds`、`sourceTypes`、`pathPrefix` 和 `tags`。

### 接入方式一：Streamable HTTP（推荐，随 Web 主进程自动挂载）

启动 `uv run python -m myrag` 后，在支持 Streamable HTTP 的 MCP 客户端中配置：

```json
{
  "mcpServers": {
    "myrag": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

### 接入方式二：`stdio` 本地直连（无需常驻 Web 进程）

`stdio` 模式直接读取项目根目录 `.env` 与同一数据目录的 SQLite 设置（数据库内保存的设置优先）：

```json
{
  "mcpServers": {
    "myrag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/MyRAG", "python", "-m", "myrag.mcp_server"]
    }
  }
}
```

---

## 检索评测、跨模型探测与压测

### 1. 40 题量化评测套件（`eval/run_eval.py`）

内置 8 篇技术文档与 40 条标注样本（34 条正向样本 + 6 条域外负样本），输出 `Recall@3`、`Recall@5`、`MRR (Top-5)`、`Refusal Acc`、`Zones (C/A/R)` 与 `P50 Latency (ms)`：

```powershell
# 离线零网络基准（确定性本地模拟编码与重排）
uv run python eval/run_eval.py

# 使用当前配置的线上 Embedding + Reranker 模型评测
uv run python eval/run_eval.py --live

# 共享单次向量索引，横向对比多个 Reranker 模型
uv run python eval/run_eval.py --live --rerank-models BAAI/bge-reranker-v2-m3 Qwen/Qwen3-Reranker-8B

# 对比普通索引与 Contextual Retrieval 上下文增强索引差值
uv run python eval/run_eval.py --contextual

# 只读评测本地已有数据库与自定义标注集（支持直接读取从网页导出的偏差评测集）
uv run python eval/run_eval.py --live --db ./data/myrag.db --dataset ./feedback-eval-dataset.json
```

**参考实测数据**（内置 8 篇语料 / 40 条样本，Embedding `BAAI/bge-m3`，`min_score = 0.35`）：

| Strategy | Recall@3 | Recall@5 | MRR (Top-5) | Refusal Acc | Zones (C/A/R) | P50 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword | 0.647 | 0.706 | 0.564 | 0.167 | - | 14.57 |
| Hybrid (RRF) | 0.765 | 0.824 | 0.636 | 0.000 | - | 16.45 |
| Hybrid + Rerank (`BAAI/bge-reranker-v2-m3`) | 0.912 | 0.912 | 0.882 | 0.833 | 32/2/6 | 248.81 |
| Hybrid + Rerank (`Qwen/Qwen3-Reranker-8B`) | 0.971 | 0.971 | 0.922 | 1.000 | 34/0/6 | 469.30 |

### 2. 本地库跨模型重排探测（`scripts/probe_rerank.py`）

以只读方式在本地 `data/myrag.db` 上快速对比不同 Reranker 的分数分布、中位数、Z-score、双路共识与 CRAG 分区：

```powershell
uv run python scripts/probe_rerank.py
uv run python scripts/probe_rerank.py --model Qwen/Qwen3-Reranker-8B --queries "问题一" "问题二"
```

### 3. 万级切片内存向量缓存压测（`eval/bench_vector_cache.py`）

```powershell
uv run python eval/bench_vector_cache.py
```

---

## 开发模式与质量检查

后端热重载与前端独立开发服务器（自动将 `/api` 代理到后端 `8000` 端口）：

```powershell
# 终端 1：启动后端
uv run uvicorn myrag.app:create_app --factory --reload --port 8000

# 终端 2：启动前端 Vite 开发服务器
cd frontend
npm run dev
```

运行代码规范检查、全量零网络测试与前端构建：

```powershell
uv run ruff check backend tests eval scripts
uv run pytest -q
cd frontend; npm run build
```
