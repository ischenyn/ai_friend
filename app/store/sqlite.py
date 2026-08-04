"""结构化存储 DAO。§5.1:所有 SQL 都在这里,nodes 不含存储细节。

同步 sqlite3 + WAL。QPS 0.1(§1.4),异步驱动带来的全部是复杂度;
在 asyncio 里用 asyncio.to_thread 包一层即可。
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config import settings

SCHEMA = Path(__file__).parent / "schema.sql"

# 会话切分与结算触发必须共用这一个常量。
# 若切分用 30min 而 §6.3 结算用别的值,会出现"结算完又往该 session 塞消息"的
# 脏数据,且极难发现。
SESSION_GAP_SEC = 30 * 60


def connect(path: Path | None = None) -> sqlite3.Connection:
    p = settings.resolve(path or settings.db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def tx(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """一次事务。§6.2 的 persist 要求 messages×2 + generations×1 一并提交。"""
    conn = connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


# 建表后需要补的列。key 为表名,value 为 (列名, 类型定义)。
#
# 迁移原则:**只允许 ADD COLUMN,禁止任何会改写或删除既有行的迁移。**
# 真正会毁掉不可再生数据(§1.4)的是后者;ADD COLUMN 不碰既有行,新列一律 NULL。
# CREATE TABLE IF NOT EXISTS 对已存在的表是空操作,加列只能走这里。
_ADDED_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "preferences": [("generation_id", "INTEGER")],
}

# 建在补出来的列上的索引。**不能写进 schema.sql**——那个文件由 executescript
# 整体执行,而补列在其后,老库跑到 CREATE INDEX 时该列还不存在,直接报错。
# 新库不会暴露这个问题(建表时列就在),所以它只在升级路径上炸。
_ADDED_INDEXES: list[str] = [
    "CREATE INDEX IF NOT EXISTS idx_pref_gen ON preferences(generation_id)",
]


def _ensure_columns(conn: sqlite3.Connection) -> None:
    for table, cols in _ADDED_COLUMNS.items():
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in cols:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    for sql in _ADDED_INDEXES:
        conn.execute(sql)


def init_db(path: Path | None = None) -> None:
    with tx(path) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        _ensure_columns(conn)


# --- 会话 -------------------------------------------------------------------


def current_session(conn: sqlite3.Connection, now: int | None = None) -> int:
    """取当前会话,超过 SESSION_GAP_SEC 无消息则新建。

    以最后一条消息的时间为准而非 sessions.end_ts——end_ts 由链路 B 结算时才写,
    用它判断会导致未结算的会话永远续下去。
    """
    now = now or int(time.time())
    row = conn.execute(
        """
        SELECT s.id, COALESCE(MAX(m.ts), s.start_ts) AS last_ts
        FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
        GROUP BY s.id ORDER BY s.id DESC LIMIT 1
        """
    ).fetchone()
    if row and now - row["last_ts"] <= SESSION_GAP_SEC:
        return int(row["id"])
    cur = conn.execute("INSERT INTO sessions (start_ts) VALUES (?)", (now,))
    return int(cur.lastrowid)


# --- 消息 -------------------------------------------------------------------


def add_message(
    conn: sqlite3.Connection, session_id: int, role: str, content: str, ts: int | None = None
) -> int:
    cur = conn.execute(
        "INSERT INTO messages (session_id, role, content, ts) VALUES (?,?,?,?)",
        (session_id, role, content, ts or int(time.time())),
    )
    return int(cur.lastrowid)


def load_recent_messages(conn: sqlite3.Connection, limit: int = 400) -> list[dict[str, str]]:
    """取最近 limit 条,时间正序。

    偏离 §5.1 的 `load_recent_messages(budget)` 签名:字符预算归 prompt.builder 独有。
    两处都做截断意味着两个可能不一致的真源,而窗口大小直接决定她记得多少,
    这类不一致查起来极痛苦。这里只做行数上限以防表长大后全表扫描。
    limit 需大于填满 3000 字符所需的条数(实测约 350 条)。

    §9.3 的改写直接覆盖 content,因此读取侧无需关心 revised 标记。
    """
    rows = conn.execute(
        "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def last_message_ts(conn: sqlite3.Connection) -> int | None:
    """最后一条消息的时间,无消息返回 None。

    供 §7.1 第 8 段的"距上次对话"使用。不能并进 load_recent_messages——
    那个函数的返回值直接进 messages 数组,不能带 ts 字段。
    """
    row = conn.execute("SELECT MAX(ts) AS t FROM messages").fetchone()
    return int(row["t"]) if row and row["t"] is not None else None


# --- 人设卡版本 -------------------------------------------------------------


def sync_persona(conn: sqlite3.Connection, content: str) -> int:
    """persona.md 是唯一真源;内容变了就留一个新版本,否则复用当前版本号。

    generations.persona_version 靠它定位"这条回复是哪一版人格生成的",
    没有它,阶段二无法按人设卡版本分组清洗数据(§10)。
    """
    row = conn.execute("SELECT version, content FROM persona ORDER BY version DESC LIMIT 1").fetchone()
    if row and row["content"] == content:
        return int(row["version"])
    cur = conn.execute(
        "INSERT INTO persona (content, created_at) VALUES (?,?)", (content, int(time.time()))
    )
    return int(cur.lastrowid)


# --- 生成快照 ---------------------------------------------------------------


def save_generation(
    conn: sqlite3.Connection,
    *,
    message_id: int,
    prompt_messages: list[dict[str, str]],
    reply: str,
    model: str,
    persona_version: int | None,
    ts: int | None = None,
) -> int:
    """§9.1:prompt 含当时的记忆/关系/心情状态,事后无法重建,必须生成同刻落库。

    文档把本表排在 M2,这里提前到 M1——M1 到 M2 之间的对话否则会永久失去可标注性,
    而这正是 §12.2 要求「M2 前置于 M3」时担心的那件事。
    """
    cur = conn.execute(
        """
        INSERT INTO generations (message_id, prompt_json, reply, model, persona_version, ts)
        VALUES (?,?,?,?,?,?)
        """,
        (
            message_id,
            json.dumps(prompt_messages, ensure_ascii=False),
            reply,
            model,
            persona_version,
            ts or int(time.time()),
        ),
    )
    return int(cur.lastrowid)


# --- 标注(§9)-----------------------------------------------------------


def save_preference(
    conn: sqlite3.Connection,
    *,
    generation_id: int,
    label: str,
    chosen: str | None,
    ts: int | None = None,
) -> int:
    """写一条偏好标注。§9 是阶段二成立的前提,本表永久保留。

    **prompt_json 从 generations 逐字拷贝,调用方不得自行拼装。**
    标注时刻可能已经过了很久,人设卡改过、记忆变过,重新拼出来的 prompt
    和当时实际发出的不是同一个东西——而 §9.1 的全部意义就在那一刻的快照。
    把入参收窄到 generation_id,调用方就没有机会传错。

    label=good 时 chosen 传原回复(§9.2);仅踩不改写时 chosen 传 None。
    """
    row = conn.execute(
        "SELECT prompt_json, reply FROM generations WHERE id=?", (generation_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"generation {generation_id} 不存在,无法标注")
    cur = conn.execute(
        """
        INSERT INTO preferences (generation_id, prompt_json, rejected, chosen, label, ts)
        VALUES (?,?,?,?,?,?)
        """,
        (
            generation_id,
            row["prompt_json"],
            row["reply"],
            chosen,
            label,
            ts or int(time.time()),
        ),
    )
    return int(cur.lastrowid)


def revise_message(conn: sqlite3.Connection, message_id: int, content: str) -> None:
    """§9.3:改写直接覆盖 messages.content,原回复只留在 preferences。

    效果是她的上下文窗口里永远只有"被认可的她",下一轮读到的历史就是你要的版本。
    这是个正反馈,一个月内即可观察到生成质量改善,不必等阶段二。

    代价是历史与"实际发生过的对话"有出入。这是刻意的,不是数据损坏。
    """
    conn.execute(
        "UPDATE messages SET content=?, revised=1 WHERE id=?", (content, message_id)
    )


def is_annotated(conn: sqlite3.Connection, generation_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM preferences WHERE generation_id=? LIMIT 1", (generation_id,)
    ).fetchone()
    return row is not None


def label_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """§9.5:踩赞比例本身就是指标——持续下降至平台期即可进入阶段二。"""
    rows = conn.execute(
        "SELECT label, COUNT(*) n FROM preferences GROUP BY label"
    ).fetchall()
    return {r["label"]: int(r["n"]) for r in rows}


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    """给 /stats 之类的自检用。"""
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "sessions": q("SELECT COUNT(*) FROM sessions"),
        "messages": q("SELECT COUNT(*) FROM messages"),
        "generations": q("SELECT COUNT(*) FROM generations"),
        "preferences": q("SELECT COUNT(*) FROM preferences"),
        "persona_version": q("SELECT COALESCE(MAX(version), 0) FROM persona"),
    }
