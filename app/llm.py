"""推理封装。

对应 §5.2 的四条要求:
  1. 重试 3 次、指数退避        -> 交给 openai SDK 的 max_retries(内置退避)
  2. 主对话 60s / 工具调用 30s   -> timeout 参数分开
  3. chat_structured 失败返回 None 而非抛出 -> 记忆提炼失败不得影响主链路
  4. 记录每次调用的 token 用量   -> JSONL 落 logs/,不进 her.db

额外记录 cached_tokens:§7.1 的分段顺序完全是为 prefix cache 设计的,
不记录就无法验证它是否真的命中,§11.4 的「开启 prefix cache 后约减半」也就无从核对。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import settings

T = TypeVar("T", bound=BaseModel)

Message = dict[str, str]


@dataclass(slots=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_ms: int


_client: AsyncOpenAI | None = None


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not settings.dashscope_api_key:
            raise RuntimeError("DASHSCOPE_API_KEY 未配置,请填写 .env")
        _client = AsyncOpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.llm_base_url,
            max_retries=settings.max_retries,
        )
    return _client


def _log(tag: str, result: LLMResult) -> None:
    path = settings.resolve(settings.llm_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": int(time.time()), "tag": tag, **asdict(result)}
    record.pop("text", None)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def chat(
    messages: list[Message],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    tag: str = "chat",
    extra_body: dict[str, Any] | None = None,
) -> LLMResult:
    """一次对话补全。失败时抛出——§6.2 规定 generate 节点重试后仍失败要返回明确错误,不伪造回复。"""
    started = time.perf_counter()
    resp = await client().chat.completions.create(
        model=model or settings.main_model,
        messages=messages,  # type: ignore[arg-type]
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=max_tokens or settings.max_tokens,
        timeout=timeout or settings.chat_timeout,
        stream=False,  # §7.4:Telegram 整条发送,无逐字显示需求
        extra_body=extra_body,
    )
    usage = resp.usage
    details = getattr(usage, "prompt_tokens_details", None)
    result = LLMResult(
        text=(resp.choices[0].message.content or "").strip(),
        model=resp.model,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cached_tokens=getattr(details, "cached_tokens", 0) or 0,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    _log(tag, result)
    return result


async def chat_structured(
    system: str,
    user: str,
    schema: type[T],
    *,
    model: str | None = None,
    tag: str = "structured",
) -> T | None:
    """结构化调用。任何环节失败一律返回 None(§5.2 第 3 条)。

    走 OpenAI 兼容的 response_format=json_object 而非 tool calling:
    D8 要求「不使用任何模型特有特性」,json_object 是兼容层里最保守的一档。
    """
    instruction = (
        f"{system}\n\n"
        "以 JSON 输出,不要包含任何解释文字或代码块标记。JSON schema 如下:\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )
    try:
        result = await chat(
            [{"role": "system", "content": instruction}, {"role": "user", "content": user}],
            model=model or settings.tool_model,
            temperature=0.2,
            max_tokens=2048,
            timeout=settings.tool_timeout,
            tag=tag,
            extra_body={"response_format": {"type": "json_object"}},
        )
        return schema.model_validate_json(result.text)
    except (ValidationError, json.JSONDecodeError) as e:
        print(f"[llm] 结构化解析失败({tag}): {e}")
        return None
    except Exception as e:  # 网络/限流/下线,重试已在 SDK 内耗尽
        print(f"[llm] 调用失败({tag}): {type(e).__name__}: {e}")
        return None


async def embed(texts: list[str]) -> list[list[float]] | None:
    """文本向量化。走百炼 text-embedding-v3(替代文档 §2.3 的本地 bge-m3)。

    失败返回 None,由调用方降级为纯 SQL 排序(§11.1「向量库不可用」同款处理)。
    """
    try:
        resp = await client().embeddings.create(
            model=settings.embedding_model,
            input=texts,
            timeout=settings.tool_timeout,
        )
        return [d.embedding for d in resp.data]
    except Exception as e:
        print(f"[llm] embedding 失败: {type(e).__name__}: {e}")
        return None
