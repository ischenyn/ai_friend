"""链路 A:同步对话(§6.1 / §6.2)。

START -> load_context -> build_prompt -> generate -> persist -> END

三条硬约束:
  1. 全链路只允许一次 LLM 调用(§2.4)。任何"先判断意图再回复"的两段式
     都会把 4s 预算打穿,且第一段的判断结果无处存放。
  2. State 不用 add_messages reducer(D10)。history 是每轮从 messages 表
     重新投影出来的,不是线性追加;用 reducer 会和表形成两个真源。
  3. 不挂 checkpointer。D9 的容错场景针对多步 LLM(链路 B),
     本链只有一次调用,崩在调用前恢复等于白跑、崩在调用后回复已到手,
     每轮 checkpoint 是纯写放大。留 compile 参数给 M3 复用。

节点失败处理沿 §6.2 的表:load_context 失败降级为空记忆继续;
generate 重试耗尽后返回明确错误,绝不伪造回复;persist 失败只记日志,
不影响已经发出的回复。
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import datetime
from typing import Any, TypedDict
from zoneinfo import ZoneInfo

from langgraph.graph import END, START, StateGraph

from app import llm
from app.config import settings
from app.prompt import builder
from app.store import sqlite as store

WEEKDAYS = "一二三四五六日"

# §6.2:她那边"没信号"。不解释技术细节,不道歉,与人设卡一致。
FALLBACK_REPLY = "……信号好像不太好,你再说一遍"


class ChatState(TypedDict, total=False):
    """§6.1 的 ChatState。

    刻意不给 history 加 add_messages reducer(D10):它是投影结果而非累积量。
    """

    user_input: str
    session_id: int
    history: list[dict[str, str]]
    last_ts: int | None      # 上一条消息的时间,供 time_ctx 算"距上次对话"
    system: str
    prompt: list[dict[str, str]]
    reply: str
    error: str
    meta: dict[str, Any]
    # 标注入口(§9.2)靠这两个 id 定位"标哪一条"。generate 失败时不产出。
    message_id: int
    generation_id: int


def _humanize_gap(sec: int) -> str:
    if sec < 3600:
        return f"{sec // 60}分钟前"
    if sec < 86400:
        return f"{sec // 3600}小时前"
    return f"{sec // 86400}天前"


def time_ctx(now: datetime | None = None, last_ts: int | None = None) -> str:
    """§7.1 第 8 段:时间 / 距上次对话。

    她需要知道现在几点(深夜/工作日会改变她的反应),也需要知道隔了多久——
    沉默三天后开口和三分钟后接着说,是两种完全不同的场合。

    仅在跨越 SESSION_GAP_SEC 时输出第二行,复用 §6.2.2 的同一个常量:
    同一场对话内部报"距上次 2 分钟"既是噪音,也会破坏本段的逐轮稳定性。
    """
    now = now or datetime.now(ZoneInfo(settings.timezone))
    line = f"{now:%Y-%m-%d %H:%M} 周{WEEKDAYS[now.weekday()]}"
    if last_ts is not None:
        gap = int(now.timestamp()) - last_ts
        if gap >= store.SESSION_GAP_SEC:
            line += f"\n你们上次说话是{_humanize_gap(gap)}"
    return line


# --- 节点 -------------------------------------------------------------------


def _load_sync() -> tuple[int, list[dict[str, str]], int | None]:
    with store.tx() as conn:
        # 顺序要紧:last_message_ts 必须在 current_session 之前读没关系,
        # 但必须在本轮 add_message 之前——persist 才写库,这里是安全的。
        last = store.last_message_ts(conn)
        sid = store.current_session(conn)
        return sid, store.load_recent_messages(conn), last


async def load_context(state: ChatState) -> ChatState:
    """取会话与消息窗口。

    M1 只投影人设卡与消息原文,记忆各段一律留空——§12.2 要求本阶段不碰记忆逻辑。
    facts / episodes / summaries 的接入分别在 M3 / M4。
    """
    try:
        sid, history, last_ts = await asyncio.to_thread(_load_sync)
        return {"session_id": sid, "history": history, "last_ts": last_ts}
    except sqlite3.Error as e:
        # §6.2:降级为空记忆继续,不中断对话
        print(f"[chat] load_context 失败,降级为空历史: {e}")
        return {"session_id": 0, "history": [], "last_ts": None}


async def build_prompt(state: ChatState) -> ChatState:
    system = builder.build_system(time_ctx=time_ctx(last_ts=state.get("last_ts")))
    prompt = builder.build_messages(system, state.get("history", []), state["user_input"])
    return {"system": system, "prompt": prompt}


async def generate(state: ChatState) -> ChatState:
    """唯一一次 LLM 调用。重试由 openai SDK 内部完成(§5.2)。"""
    try:
        r = await llm.chat(state["prompt"], tag="chat")
    except Exception as e:  # 重试已耗尽
        print(f"[chat] generate 失败: {type(e).__name__}: {e}")
        return {"reply": FALLBACK_REPLY, "error": f"{type(e).__name__}: {e}"}
    return {
        "reply": r.text,
        "meta": {
            "model": r.model,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "cached_tokens": r.cached_tokens,
            "latency_ms": r.latency_ms,
        },
    }


def _persist_sync(state: ChatState) -> tuple[int, int] | None:
    """一次事务写完 messages×2 + generations×1(§6.2)。

    generate 失败时仍写用户那条消息:用户真说过的话丢掉,比历史里留一条
    没人回的消息糟得多——后者本身就是真实发生过的事。
    """
    now = int(time.time())
    with store.tx() as conn:
        sid = state.get("session_id") or store.current_session(conn, now)
        store.add_message(conn, sid, "user", state["user_input"], ts=now)
        if state.get("error"):
            return None
        reply = state.get("reply", "")
        mid = store.add_message(conn, sid, "assistant", reply, ts=now)
        # §9.1:prompt 含当时的记忆/关系/心情,事后无法重建,必须生成同刻落库
        gid = store.save_generation(
            conn,
            message_id=mid,
            prompt_messages=state["prompt"],
            reply=reply,
            model=(state.get("meta") or {}).get("model", settings.main_model),
            persona_version=store.sync_persona(conn, builder.load_persona()),
            ts=now,
        )
        return mid, gid


async def persist(state: ChatState) -> ChatState:
    """§6.2:落库失败只记日志。回复此刻已经在用户手里了,不能因为写库失败就撤回。"""
    try:
        ids = await asyncio.to_thread(_persist_sync, state)
    except sqlite3.Error as e:
        print(f"[chat] persist 失败(回复已发出,仅丢失记录): {e}")
        return {}
    if ids is None:  # generate 失败,没有可标注的东西
        return {}
    return {"message_id": ids[0], "generation_id": ids[1]}


# --- 组图 -------------------------------------------------------------------


def build_graph(checkpointer: Any | None = None):
    g = StateGraph(ChatState)
    g.add_node("load_context", load_context)
    g.add_node("build_prompt", build_prompt)
    g.add_node("generate", generate)
    g.add_node("persist", persist)

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "build_prompt")
    g.add_edge("build_prompt", "generate")
    g.add_edge("generate", "persist")
    g.add_edge("persist", END)
    return g.compile(checkpointer=checkpointer)


_graph = None


async def reply_to(user_input: str) -> ChatState:
    """入口层(CLI / Telegram)唯一需要调的东西。"""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return await _graph.ainvoke({"user_input": user_input})
