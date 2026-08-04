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
标注(§9,阶段二的命根子)
  /good          这句对。记一条 label=good
  /bad <改写>    这句不对,她该这么说。改写会覆盖历史里那句(§9.3)
  /bad           只记一笔踩,不改写。用于"说不上来哪不对"

其他
  /reload  重新读取 persona.md 与 constraints.md(改完人设卡不用重启)
  /prompt  打印上一轮实际发出的 system prompt
  /stats   库里现在有多少数据
  /help    这些
  /quit    退出

标注纪律(§9.4,不守数据会废)
  · 改写要写成【她该说的那句原话】,不是"太冷淡了"这类评语——
    元评价没法当训练数据,chosen 那一栏要的是能直接说出口的话
  · 凭第一反应,不推敲。琢磨十分钟改出来的往往是你的理想台词,不是她的
  · 情绪不佳时不标注
  · 每天 3-5 条就够(§9.5)。贪多第三天就废了
"""


def _annotate(last: chat.ChatState, label: str, chosen: str | None) -> str:
    """把上一轮写进 preferences;label=bad 且给了改写时,同时覆盖历史(§9.3)。

    一次事务:标注与回写必须同生共死。只写了 preferences 而历史没改,
    她下一轮会继续读到那句被否掉的话;只改了历史而标注没落,训练数据就少了一条。
    """
    gid = last.get("generation_id")
    if not gid:
        return "上一轮没有可标注的内容(还没说话,或者那轮生成失败了)"

    with store.tx() as conn:
        if store.is_annotated(conn, gid):
            return "这一轮标过了。想改判断的话,下一轮再说 —— 重复标注会让同一份 prompt 出现两次"
        store.save_preference(
            conn,
            generation_id=gid,
            label=label,
            chosen=chosen if label == "bad" else last.get("reply", ""),
        )
        if label == "bad" and chosen:
            store.revise_message(conn, last["message_id"], chosen)
        counts = store.label_counts(conn)

    total = sum(counts.values())
    bad_rate = counts.get("bad", 0) / total if total else 0
    tail = f"累计 {total} 条,踩率 {bad_rate:.0%}"  # §9.5:这个比例本身是指标
    if label == "good":
        return f"记下了。{tail}"
    if chosen:
        return f"记下了,历史里那句已替换成你写的。{tail}"
    return f"记下了(未改写)。{tail}"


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
                print(store.stats(conn) | {"标注": store.label_counts(conn)}, end="\n\n")
            continue
        if text == "/good":
            print(_annotate(last, "good", None), end="\n\n")
            continue
        if text == "/bad" or text.startswith("/bad "):
            print(_annotate(last, "bad", text[5:].strip() or None), end="\n\n")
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
