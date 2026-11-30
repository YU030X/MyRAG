# MyRAG — 个人本地 RAG 知识库

轻量、零外部依赖的个人知识库应用。

## 核心特性

- **零外部服务依赖**：单进程 FastAPI + SQLite（WAL + FTS5 全文检索 + 本地 `numpy` 向量相似度）+ 本地文件目录，一条命令启动。
- **开箱即用，无登录门槛**：无账号系统、无密码、无 ACL；启动即直接管理知识库、导入资料并问答。
- **多格式解析与精准定位**：支持 Markdown（标题路径 + 行区间）、TXT（行区间）、PDF（页号）、DOCX（段落/表格行）以及网页 URL 导入。
- **混合检索与优雅降级**：配置 Embedding 模型时自动启用「SQLite FTS5 BM25 + 向量余弦」RRF 融合检索；未配置 Embedding 时自动退化为 FTS5 关键词检索（支持中文 `jieba` 分词 + 保留 `gpt-4`、`error_code` 等复合技术标识）。
- **通用 OpenAI 兼容接口 + 网页实时设置**：Chat 与 Embedding 均支持自定义 `base_url` / `api_key` / `model`，兼容 DeepSeek、OpenAI、硅基流动、Ollama 等服务；可在网页端「模型设置」页直接修改、测试连接并热更新生效，持久化保存于 SQLite。
- **实时流式问答与可点击引用**：SSE 逐 token 流式输出回答，句末 `[n]` 内联引用可点击展开原文片段与来源定位。
- **Reranker 与白盒 Trace**：可接入 HTTP Reranker 二次排序，问答会按置信度判断证据是否充足。对话中可展开 Query 改写、召回、精排与降级详情。
- **检索实验台**：可实时调整检索模式和阈值，对比 BM25、向量、RRF 与 Rerank 得分。
- **按知识库缓存向量**：在 Web 进程内复用向量快照，降低重复检索的磁盘读取开销。

## 快速开始

### 1. 环境准备

- Python 3.12+（由 [uv](https://docs.astral.sh/uv/) 自动管理）
- Node.js 20+（用于构建前端静态资源，若仅调用 API 可跳过）

### 2. 安装依赖并构建前端

```powershell
uv sync
cd frontend
npm install
npm run build
cd ..
```

### 3. 配置模型并启动

复制环境变量模板并填写你的 API Key：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`（支持 DeepSeek / OpenAI / 本地 Ollama 等任意 OpenAI 兼容接口）：

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxxx
LLM_MODEL=deepseek-chat

# 可选：填写后启用混合向量检索；留空则自动使用 FTS5 关键词检索
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=sk-yyyy
EMBEDDING_MODEL=BAAI/bge-m3
```

一条命令启动服务：

```powershell
uv run python -m myrag
```

浏览器打开 <http://127.0.0.1:8000> 即可使用（接口文档位于 <http://127.0.0.1:8000/docs>）。

## MCP Server 接入

| 类型 | 能力 |
| --- | --- |
| 只读工具 | `list_knowledge_bases` 列出知识库，`list_documents` 列出文档，`search_knowledge_base` 检索证据，`get_chunk_context` 读取切片上下文。 |
| 写入工具 | `ingest_web_url(kb_id, url, title?)` 抓取公开的 HTTP(S) 网页，`ingest_markdown_note(kb_id, title, content)` 保存并索引 Markdown 笔记。同一知识库内的相同内容会返回重复错误。 |
| 资源模板 | `myrag://kb/{kb_id}/doc/{doc_id}` 返回文档元信息及按原文顺序排列的父切片。 |
| Prompts 模板 | `summarize_kb_topic(kb_id, topic)` 生成带出处和证据缺口的技术总结指引。`qa_with_citations(question, kb_ids?)` 生成带行内引用的证据问答指引，`kb_ids` 可传入逗号分隔的知识库 ID。 |

`search_knowledge_base` 支持可选的 `doc_ids`、`source_types`、`path_prefix` 和 `tags`。不同条件取交集，同一列表内任一值匹配即可，标签匹配忽略大小写。目录前缀基于同步文档相对路径，例如 `docs/guide/`。REST 搜索和问答请求使用 `docIds`、`sourceTypes`、`pathPrefix` 和 `tags`。

**stdio** 客户端在项目根目录运行以下命令。服务启动时读取 `.env` 和同一数据目录的 SQLite 设置，数据库中的配置优先。

```powershell
uv run python -m myrag.mcp_server
```

**Streamable HTTP** 客户端在 Web 服务启动后，将 MCP 服务 URL 设为 `http://127.0.0.1:8000/mcp`。网页保存的模型设置会立即用于后续 MCP 请求。

## 检索评测与压测

评测脚本默认使用 8 篇内置语料和 40 条样本（34 条正向、6 条域外负样本）离线对比关键词、混合检索和混合检索加 Rerank。报告包含 Recall@3、Recall@5、MRR、拒答准确率、置信度分区计数（Confident / Ambiguous / Refused）和 P50 耗时。

```powershell
uv run python eval/run_eval.py
uv run python eval/run_eval.py --live
uv run python eval/run_eval.py --live --rerank-models reranker-a reranker-b
uv run python eval/run_eval.py --contextual
uv run python eval/run_eval.py --live --db ./snapshot.sqlite3 --dataset ./my-dataset.json --kb-id my-kb
```

`--live` 使用已配置的 Embedding 和 Reranker API。使用 `--rerank-models` 时，将示例名称替换为服务端支持的模型名。`--contextual` 会另外构建启用上下文前缀的索引并报告指标差值，与 `--live` 一起使用时还需要配置聊天模型。`--db` 以只读方式读取已有 SQLite 库，建议使用稳定快照，并使用与建库时一致的 Embedding 模型；省略 `--kb-id` 时选取最近更新的知识库。

压测脚本使用一万条合成切片测量向量缓存表现。

```powershell
uv run python eval/bench_vector_cache.py
```

## 开发模式

后端热重载与前端独立开发服务器（自动将 `/api` 代理到后端 `8000` 端口）：

```powershell
# 终端 1：启动后端
uv run uvicorn myrag.app:create_app --factory --reload --port 8000

# 终端 2：启动前端 Vite 开发服务器
cd frontend
npm run dev
```

## 测试与检查

```powershell
uv run ruff check backend tests eval
uv run pytest -q
```
