"""链路 A 回归。不打真实 API。

盯的是三件事后无法补救的事:落库原子性、prompt 快照逐字一致、失败时不丢用户消息。
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app import llm
from app.config import settings
from app.graphs import chat
from app.store import sqlite as store


@pytest.fixture
def db(tmp_path, monkeypatch):
    p = tmp_path / "t.db"
    monkeypatch.setattr(settings, "db_path", p)
    store.init_db(p)
    chat._graph = None  # 每个用例重新编译,避免跨用例串状态
    return p


def _fake_chat(text: str):
    async def _f(messages, **kw):
        return llm.LLMResult(
            text=text, model="qwen-plus", prompt_tokens=100,
            completion_tokens=10, cached_tokens=64, latency_ms=300,
        )
    return _f


async def test_一轮对话落库_消息与快照齐全(db, monkeypatch):
    monkeypatch.setattr(chat.llm, "chat", _fake_chat("嗯"))
    state = await chat.reply_to("在吗")
    assert state["reply"] == "嗯"

    with store.tx(db) as conn:
        rows = conn.execute("SELECT role, content FROM messages ORDER BY id").fetchall()
        assert [(r["role"], r["content"]) for r in rows] == [("user", "在吗"), ("assistant", "嗯")]
        assert store.stats(conn)["generations"] == 1


async def test_快照里的_prompt_与实际发出的逐字一致(db, monkeypatch):
    """§9.1:快照失真等于阶段二训练数据失真,而且事后完全看不出来。"""
    sent: list = []

    async def _spy(messages, **kw):
        sent.append(messages)
        return llm.LLMResult("嗯", "qwen-plus", 100, 10, 0, 300)

    monkeypatch.setattr(chat.llm, "chat", _spy)
    await chat.reply_to("在吗")

    with store.tx(db) as conn:
        row = conn.execute("SELECT prompt_json FROM generations").fetchone()
    assert json.loads(row["prompt_json"]) == sent[0]


async def test_生成失败时保住用户消息且不写快照(db, monkeypatch):
    async def _boom(messages, **kw):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(chat.llm, "chat", _boom)
    state = await chat.reply_to("在吗")
    assert state["reply"] == chat.FALLBACK_REPLY
    assert "RuntimeError" in state["error"]

    with store.tx(db) as conn:
        rows = conn.execute("SELECT role, content FROM messages").fetchall()
        assert [(r["role"], r["content"]) for r in rows] == [("user", "在吗")]
        assert store.stats(conn)["generations"] == 0, "兜底话术绝不能进训练数据"


async def test_多轮时历史进入_prompt(db, monkeypatch):
    sent: list = []

    async def _spy(messages, **kw):
        sent.append(messages)
        return llm.LLMResult("嗯", "qwen-plus", 100, 10, 0, 300)

    monkeypatch.setattr(chat.llm, "chat", _spy)
    await chat.reply_to("我今天加班")
    await chat.reply_to("到十点")

    assert [m["content"] for m in sent[1][1:]] == ["我今天加班", "嗯", "到十点"]
    assert sent[1][0]["role"] == "system"


async def test_两轮共用一个会话(db, monkeypatch):
    monkeypatch.setattr(chat.llm, "chat", _fake_chat("嗯"))
    await chat.reply_to("在吗")
    await chat.reply_to("在吗")
    with store.tx(db) as conn:
        assert store.stats(conn)["sessions"] == 1


async def test_人设卡未改则复用版本号(db, monkeypatch):
    monkeypatch.setattr(chat.llm, "chat", _fake_chat("嗯"))
    await chat.reply_to("一")
    await chat.reply_to("二")
    with store.tx(db) as conn:
        assert store.stats(conn)["persona_version"] == 1


def test_time_ctx_不含元词汇():
    """§7.2:她说出来的词大多来自 system prompt。"""
    s = chat.time_ctx()
    assert "周" in s and len(s) <= 50


def test_同一场对话内不报距上次对话():
    """§6.2.2 同一常量:间隔内属同一场对话,报"距上次 2 分钟"是噪音,
    且会破坏本段的逐轮稳定性。"""
    now = datetime.now(ZoneInfo(settings.timezone))
    s = chat.time_ctx(now, last_ts=int(now.timestamp()) - 120)
    assert "上次说话" not in s


def test_跨会话报出间隔且不超预算():
    now = datetime.now(ZoneInfo(settings.timezone))
    for gap, want in ((3 * 3600, "3小时前"), (2 * 86400, "2天前")):
        s = chat.time_ctx(now, last_ts=int(now.timestamp()) - gap)
        assert f"你们上次说话是{want}" in s
        assert len(s) <= 50, "§7.1 第 8 段上限"


async def test_首轮无历史时不出现上次对话(db, monkeypatch):
    sent: list = []

    async def _spy(messages, **kw):
        sent.append(messages)
        return llm.LLMResult("嗯", "qwen-plus", 100, 10, 0, 300)

    monkeypatch.setattr(chat.llm, "chat", _spy)
    await chat.reply_to("你好")
    assert "上次说话" not in sent[0][0]["content"], "空段整段省略(§7.1.1)"
