from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

OVERRIDABLE_KEYS = frozenset(
    {
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "embedding_base_url",
        "embedding_api_key",
        "embedding_model",
        "rerank_base_url",
        "rerank_api_key",
        "rerank_model",
        "rerank_min_score",
        "retrieval_top_k",
        "retrieval_min_score",
        "contextual_retrieval_enabled",
    }
)


def is_local_model_url(url: str) -> bool:
    """本地 OpenAI 兼容服务（如 Ollama / LM Studio）通常无需密钥。"""
    raw = url.strip()
    if not raw:
        return False
    try:
        host = urlsplit(raw).hostname
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def mask_secret(secret: str) -> str:
    cleaned = secret.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


class Settings(BaseSettings):
    """应用运行配置，从环境变量与 `.env` 读取。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    myrag_data_dir: Path = Path("./data")
    myrag_host: str = "127.0.0.1"
    myrag_port: int = 8000

    # 对话模型（OpenAI 兼容）
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    # Embedding 模型（留空则自动降级为 SQLite FTS5 纯关键词检索）
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""

    # 重排模型（留空模型名称则关闭重排）
    rerank_base_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = ""
    rerank_min_score: float = Field(default=0.35, ge=0.0, le=1.0)

    # 检索参数
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.25
    contextual_retrieval_enabled: bool = False

    @property
    def data_dir(self) -> Path:
        return self.myrag_data_dir.expanduser().resolve()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "myrag.db"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def llm_configured(self) -> bool:
        return bool(
            self.llm_base_url.strip()
            and self.llm_model.strip()
            and (self.llm_api_key.strip() or is_local_model_url(self.llm_base_url))
        )

    @property
    def effective_embedding_base_url(self) -> str:
        return (self.embedding_base_url or self.llm_base_url).strip().rstrip("/")

    @property
    def effective_embedding_api_key(self) -> str:
        return (self.embedding_api_key or self.llm_api_key).strip()

    @property
    def embedding_configured(self) -> bool:
        base_url = self.effective_embedding_base_url
        return bool(
            self.embedding_model.strip()
            and base_url
            and (self.effective_embedding_api_key or is_local_model_url(base_url))
        )

    @property
    def effective_rerank_base_url(self) -> str:
        return (self.rerank_base_url.strip() or self.llm_base_url.strip()).rstrip("/")

    @property
    def effective_rerank_api_key(self) -> str:
        return self.rerank_api_key.strip() or self.llm_api_key.strip()

    @property
    def rerank_configured(self) -> bool:
        base_url = self.effective_rerank_base_url
        return bool(
            self.rerank_model.strip()
            and base_url
            and (self.effective_rerank_api_key or is_local_model_url(base_url))
        )

    def apply_overrides(self, overrides: dict[str, str]) -> Settings:
        patch: dict[str, object] = {}
        for key, value in overrides.items():
            if key not in OVERRIDABLE_KEYS:
                continue
            if key == "retrieval_top_k":
                patch[key] = max(1, min(20, int(value)))
            elif key in {"retrieval_min_score", "rerank_min_score"}:
                patch[key] = max(0.0, min(1.0, float(value)))
            elif key == "contextual_retrieval_enabled":
                patch[key] = value.strip().lower() in {"true", "1", "yes", "on"}
            else:
                patch[key] = value
        return self.model_copy(update=patch)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
