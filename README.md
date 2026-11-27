# MyRAG — 个人本地 RAG 知识库

轻量、零外部依赖的个人知识库应用。从原多租户企业版重构而来，去掉了 Docker 六服务编排、PostgreSQL/Redis/Celery 运维依赖、多账号权限与大量防御性样板代码，保留并增强了文档解析定位、混合检索与可核对来源引用的核心体验。

## 核心特性

- **零外部服务依赖**：单进程 FastAPI + SQLite（WAL + FTS5 全文检索 + 本地 `numpy` 向量相似度）+ 本地文件目录，一条命令启动。
- **开箱即用，无登录门槛**：无账号系统、无密码、无 ACL；启动即直接管理知识库、导入资料并问答。
- **多格式解析与精准定位**：支持 Markdown（标题路径 + 行区间）、TXT（行区间）、PDF（页号）、DOCX（段落/表格行）以及网页 URL 导入。
- **混合检索与优雅降级**：配置 Embedding 模型时自动启用「SQLite FTS5 BM25 + 向量余弦」RRF 融合检索；未配置 Embedding 时自动退化为 FTS5 关键词检索（支持中文 `jieba` 分词 + 保留 `gpt-4`、`error_code` 等复合技术标识）。
- **通用 OpenAI 兼容接口 + 网页实时设置**：Chat 与 Embedding 均支持自定义 `base_url` / `api_key` / `model`，兼容 DeepSeek、OpenAI、硅基流动、Ollama 等服务；可在网页端「模型设置」页直接修改、测试连接并热更新生效，持久化保存于 SQLite。
- **实时流式问答与可点击引用**：SSE 逐 token 流式输出回答，句末 `[n]` 内联引用可点击展开原文片段与来源定位。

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
uv run ruff check backend tests
uv run pytest -q
```
