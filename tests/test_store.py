"""存储层回归。会话切分与人设卡版本一旦错,数据是不可再生的(§1.4)。"""

import time

import pytest

from app.store import sqlite as store


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.db"
    store.init_db(p)
    with store.tx(p) as conn:
        yield conn


def test_建表覆盖_4_1_全部九张表(db):
    names = {r["name"] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "messages", "sessions", "facts", "episodes", "relation",
        "her_day", "persona", "generations", "preferences",
    } <= names


def test_间隔内复用会话(db):
    now = int(time.time())
    s1 = store.current_session(db, now)
    store.add_message(db, s1, "user", "在", ts=now)
    s2 = store.current_session(db, now + store.SESSION_GAP_SEC - 1)
    assert s1 == s2


def test_超过间隔新建会话(db):
    now = int(time.time())
    s1 = store.current_session(db, now)
    store.add_message(db, s1, "user", "在", ts=now)
    s2 = store.current_session(db, now + store.SESSION_GAP_SEC + 1)
    assert s2 != s1


def test_以最后一条消息为准而非_start_ts(db):
    """未结算的会话不能因为 start_ts 久远就被切断——聊了两小时也还是同一场对话。"""
    t0 = int(time.time())
    s1 = store.current_session(db, t0)
    for i in range(5):
        store.add_message(db, s1, "user", f"m{i}", ts=t0 + i * 20 * 60)
    last = t0 + 4 * 20 * 60
    assert store.current_session(db, last + 60) == s1


def test_消息按时间正序返回且受行数上限(db):
    s = store.current_session(db)
    for i in range(10):
        store.add_message(db, s, "user" if i % 2 == 0 else "assistant", f"m{i}")
    msgs = store.load_recent_messages(db, limit=4)
    assert [m["content"] for m in msgs] == ["m6", "m7", "m8", "m9"]
    assert msgs[0]["role"] == "user"


def test_人设卡内容不变则复用版本号(db):
    v1 = store.sync_persona(db, "人格 A")
    v2 = store.sync_persona(db, "人格 A")
    assert v1 == v2


def test_人设卡内容变化则递增版本(db):
    v1 = store.sync_persona(db, "人格 A")
    v2 = store.sync_persona(db, "人格 B")
    assert v2 == v1 + 1
    assert store.sync_persona(db, "人格 A") == v2 + 1, "改回旧内容也应是新版本,时间线不可倒流"


def test_生成快照可原样还原_prompt(db):
    """§9.1 的核心保证:落库的 prompt 必须逐字可还原,否则阶段二训练数据是假的。"""
    import json

    s = store.current_session(db)
    mid = store.add_message(db, s, "assistant", "嗯")
    prompt = [{"role": "system", "content": "人格"}, {"role": "user", "content": "在吗"}]
    gid = store.save_generation(
        db, message_id=mid, prompt_messages=prompt, reply="嗯",
        model="qwen-plus", persona_version=1,
    )
    row = db.execute("SELECT prompt_json, model FROM generations WHERE id=?", (gid,)).fetchone()
    assert json.loads(row["prompt_json"]) == prompt
    assert row["model"] == "qwen-plus"


def test_stats_不炸(db):
    assert store.stats(db)["messages"] == 0
