"""配置。

D8 的残余风险(API 版本下线)要求模型标识必须是配置项、不可硬编码(§11.1),
因此所有模型档位、base_url、代理都从 .env 读取,启动时即校验。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- 推理 ---
    dashscope_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    main_model: str = "qwen-plus"
    tool_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v3"

    # §7.4 生成参数。低于 0.8 明显刻板重复。
    temperature: float = 0.9
    max_tokens: int = 400
    # §5.2 超时:主对话 60s,工具调用 30s
    chat_timeout: float = 60.0
    tool_timeout: float = 30.0
    max_retries: int = 3

    # --- Telegram ---
    telegram_bot_token: str = ""
    owner_id: int = 0
    proxy_url: str = ""

    # --- 存储 ---
    # D7:塑造期与正式期是两个物理库,切换即改这里
    db_path: Path = Path("data/her_dev.db")
    chroma_path: Path = Path("data/chroma")
    # D9:checkpointer 只用于单次 run 容错,与记忆库物理分离
    checkpoint_path: Path = Path("data/checkpoints.db")
    llm_log_path: Path = Path("logs/llm_calls.jsonl")

    timezone: str = "Asia/Shanghai"

    persona_path: Path = Field(default=Path("app/persona.md"))

    @field_validator("owner_id", mode="before")
    @classmethod
    def _blank_to_zero(cls, v: object) -> object:
        """.env 里写 `OWNER_ID=` 表示"还没填",不应视为解析错误。"""
        return 0 if isinstance(v, str) and not v.strip() else v

    def resolve(self, p: Path) -> Path:
        """相对路径一律相对项目根,避免受 cwd 影响。"""
        return p if p.is_absolute() else ROOT / p

    def ensure_dirs(self) -> None:
        for p in (self.db_path, self.checkpoint_path, self.llm_log_path):
            self.resolve(p).parent.mkdir(parents=True, exist_ok=True)
        self.resolve(self.chroma_path).mkdir(parents=True, exist_ok=True)


settings = Settings()
