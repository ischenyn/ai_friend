"""本地入口。`uv run python -m app.cli`

存在的理由不是"临时凑合"——§12.2 说 M1 阶段唯一的任务是反复迭代 persona.md。
在终端里改一行人设卡、`/reload`、回车看反应,比切到手机快一个数量级,
而且 `/prompt` 能直接看到投影出来的 system prompt(手机上看不到)。
Telegram 入口接的是同一个 graph,两者对等,不是主次关系。
"""

from __future__ import annotations

import asyncio
import sys

from app.config import settings
from app.graphs import chat
from app.prompt import builder
from app.store import sqlite as store

HELP = """\
/reload  重新读取 persona.md 与 constraints.md(改完人设卡不用重启)
/prompt  打印上一轮实际发出的 system prompt
/stats   库里现在有多少数据
/help    这些
/quit    退出
"""


def _banner() -> None:
    print(f"库 {builder.relative_path(settings.resolve(settings.db_path))} · 模型 {settings.main_model}")
    print(f"人设卡 {builder.relative_path(settings.resolve(settings.persona_path))} · /help 看命令\n")


async def main() -> int:
    settings.ensure_dirs()
    store.init_db()
    if not settings.dashscope_api_key:
        print("DASHSCOPE_API_KEY 未配置,请填 .env", file=sys.stderr)
        return 1

    _banner()
    last: chat.ChatState = {}

    while True:
        try:
            text = (await asyncio.to_thread(input, "你 > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/help":
            print(HELP)
            continue
        if text == "/reload":
            builder.load_persona.cache_clear()
            builder.load_constraints.cache_clear()
            print(f"已重载,人设卡 {len(builder.load_persona())} 字符\n")
            continue
        if text == "/prompt":
            print(last.get("system") or "(还没有对话)", end="\n\n")
            continue
        if text == "/stats":
            with store.tx() as conn:
                print(store.stats(conn), end="\n\n")
            continue

        last = await chat.reply_to(text)
        print(f"她 > {last.get('reply', '')}")
        m = last.get("meta") or {}
        if m:
            print(
                f"      {m['latency_ms']}ms · 输入 {m['prompt_tokens']}"
                f"(命中 {m['cached_tokens']}) · 输出 {m['completion_tokens']}\n"
            )
        else:
            print()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
