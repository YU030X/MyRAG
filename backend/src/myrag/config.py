from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # 检索参数
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.25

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
            self.llm_api_key.strip() and self.llm_base_url.strip() and self.llm_model.strip()
        )

    @property
    def effective_embedding_base_url(self) -> str:
        return (self.embedding_base_url or self.llm_base_url).strip().rstrip("/")

    @property
    def effective_embedding_api_key(self) -> str:
        return (self.embedding_api_key or self.llm_api_key).strip()

    @property
    def embedding_configured(self) -> bool:
        return bool(
            self.embedding_model.strip()
            and self.effective_embedding_base_url
            and self.effective_embedding_api_key
        )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
