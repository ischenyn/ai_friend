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


# --- 标注(§9)-----------------------------------------------------------


def _one_generation(db, reply="嗯"):
    s = store.current_session(db)
    mid = store.add_message(db, s, "assistant", reply)
    gid = store.save_generation(
        db, message_id=mid, prompt_messages=[{"role": "system", "content": "人格"}],
        reply=reply, model="qwen-plus", persona_version=1,
    )
    return mid, gid


def test_标注的_prompt_逐字来自快照而非重拼(db):
    """§9.1:标注可能发生在很久之后,那时人设卡与记忆都变了。
    prompt 必须是当时那一份,否则阶段二训练数据是假的。"""
    import json

    _, gid = _one_generation(db)
    pid = store.save_preference(db, generation_id=gid, label="good", chosen="嗯")
    gen = db.execute("SELECT prompt_json FROM generations WHERE id=?", (gid,)).fetchone()
    pref = db.execute("SELECT prompt_json, rejected FROM preferences WHERE id=?", (pid,)).fetchone()
    assert pref["prompt_json"] == gen["prompt_json"]
    assert pref["rejected"] == "嗯", "rejected 必须是原回复"


def test_改写覆盖历史并置_revised(db):
    """§9.3:她的上下文窗口里永远只有"被认可的她"。"""
    mid, gid = _one_generation(db, "嗯。")
    store.save_preference(db, generation_id=gid, label="bad", chosen="回来了？路上顺利吗")
    store.revise_message(db, mid, "回来了？路上顺利吗")
    row = db.execute("SELECT content, revised FROM messages WHERE id=?", (mid,)).fetchone()
    assert row["content"] == "回来了？路上顺利吗" and row["revised"] == 1
    assert store.load_recent_messages(db)[-1]["content"] == "回来了？路上顺利吗", "读取侧无需感知 revised"
    old = db.execute("SELECT rejected FROM preferences").fetchone()
    assert old["rejected"] == "嗯。", "原回复只留在 preferences"


def test_仅踩不改写时_chosen_为空(db):
    _, gid = _one_generation(db)
    store.save_preference(db, generation_id=gid, label="bad", chosen=None)
    assert db.execute("SELECT chosen FROM preferences").fetchone()["chosen"] is None


def test_已标注可判定(db):
    _, gid = _one_generation(db)
    assert not store.is_annotated(db, gid)
    store.save_preference(db, generation_id=gid, label="good", chosen="嗯")
    assert store.is_annotated(db, gid), "§4.1 的 7 天清理靠它判断哪条还没标"


def test_标注不存在的快照要报错(db):
    with pytest.raises(ValueError):
        store.save_preference(db, generation_id=999, label="good", chosen="x")


def test_踩赞比例可统计(db):
    for label in ("good", "good", "bad"):
        _, gid = _one_generation(db)
        store.save_preference(db, generation_id=gid, label=label, chosen="x")
    assert store.label_counts(db) == {"good": 2, "bad": 1}  # §9.5 的指标


def test_加列迁移幂等(db, tmp_path):
    """只允许 ADD COLUMN。重复 init 不得报错,也不得影响既有数据。"""
    _, gid = _one_generation(db)
    store.save_preference(db, generation_id=gid, label="good", chosen="嗯")
    db.commit()
    store.init_db(tmp_path / "t.db")
    store.init_db(tmp_path / "t.db")
    with store.tx(tmp_path / "t.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0] == 1


def test_老库升级路径(tmp_path):
    """新库测不出迁移问题——建表时列就在。只有老库会走 ALTER 分支,
    而索引若写在 schema.sql 里,老库跑到那句时列还不存在,直接报错。"""
    p = tmp_path / "old.db"
    with store.tx(p) as conn:  # 造一个 generation_id 之前的旧 preferences 表
        conn.execute(
            "CREATE TABLE preferences (id INTEGER PRIMARY KEY, prompt_json TEXT NOT NULL,"
            " rejected TEXT, chosen TEXT, label TEXT NOT NULL, ts INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO preferences (prompt_json, label, ts) VALUES ('[]','good',1)"
        )

    store.init_db(p)

    with store.tx(p) as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(preferences)")}
        assert "generation_id" in cols
        row = conn.execute("SELECT generation_id, label FROM preferences").fetchone()
        assert row["label"] == "good", "既有行必须原样保留"
        assert row["generation_id"] is None, "补出来的列对既有行为 NULL"
        idx = {r["name"] for r in conn.execute("PRAGMA index_list(preferences)")}
        assert "idx_pref_gen" in idx
