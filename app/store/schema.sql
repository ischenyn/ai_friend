-- §4.1 表结构。一次建全,DAO 逐里程碑补充。
-- 记忆数据不可再生(§1.4),迁移脚本是这类项目最容易出事的地方,能不写就不写。

-- 消息原文
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL,
    role        TEXT    NOT NULL,       -- user | assistant
    content     TEXT    NOT NULL,
    revised     INTEGER DEFAULT 0,      -- 1 表示已被标注改写覆盖(§9.3)
    ts          INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);

-- 会话
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY,
    start_ts    INTEGER NOT NULL,
    end_ts      INTEGER,
    summary     TEXT,
    mood        TEXT,
    settled     INTEGER DEFAULT 0       -- 0 未结算 / 1 已结算
);

-- 事实(稳定属性)
CREATE TABLE IF NOT EXISTS facts (
    id              INTEGER PRIMARY KEY,
    subject         TEXT NOT NULL,      -- 统一为 "他"
    predicate       TEXT NOT NULL,      -- 取自 D3 枚举
    object          TEXT NOT NULL,
    ts              INTEGER NOT NULL,
    superseded_by   INTEGER             -- NULL = 当前有效(D4 软作废,不 DELETE 不 UPDATE)
);
CREATE INDEX IF NOT EXISTS idx_facts_live ON facts(superseded_by, predicate);

-- 事件(情节记忆)
CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY,
    text        TEXT    NOT NULL,
    ts          INTEGER NOT NULL,
    importance  INTEGER NOT NULL,       -- 1-10
    vector_id   TEXT                    -- Chroma 中的 id
);
CREATE INDEX IF NOT EXISTS idx_ep_score ON episodes(importance DESC, ts DESC);

-- 关系状态(单行)。D5 已去掉 intimacy 自评字段。
CREATE TABLE IF NOT EXISTS relation (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    current_mood    TEXT,
    open_threads    TEXT,               -- 换行分隔
    updated_at      INTEGER
);

-- 她的每日状态(D6 虚构侧,当日有效,不进 episodes)
CREATE TABLE IF NOT EXISTS her_day (
    date        TEXT PRIMARY KEY,       -- YYYY-MM-DD
    schedule    TEXT,
    mood        TEXT,
    events      TEXT
);

-- 人设卡版本。persona.md 是唯一真源,本表只做版本留痕,供 generations 引用。
CREATE TABLE IF NOT EXISTS persona (
    version     INTEGER PRIMARY KEY AUTOINCREMENT,
    content     TEXT    NOT NULL,
    created_at  INTEGER NOT NULL
);

-- 生成快照(阶段二依赖)。§9.1:prompt 事后无法重建,必须生成同刻落库。
CREATE TABLE IF NOT EXISTS generations (
    id              INTEGER PRIMARY KEY,
    message_id      INTEGER NOT NULL,
    prompt_json     TEXT    NOT NULL,   -- 完整 messages 数组序列化
    reply           TEXT    NOT NULL,
    model           TEXT    NOT NULL,   -- 含档位/adapter 版本,供 §10 分组评估
    persona_version INTEGER,
    ts              INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gen_msg ON generations(message_id);

-- 偏好标注(阶段二命根子)。永久保留,generations 7 天未标注即删。
CREATE TABLE IF NOT EXISTS preferences (
    id            INTEGER PRIMARY KEY,
    generation_id INTEGER,              -- 指回 generations。不加外键:
                                        -- generations 是 7 天临时表,引用悬空是预期行为
    prompt_json   TEXT NOT NULL,        -- 从 generations 逐字拷贝,不重新拼(§9.1)
    rejected      TEXT,                 -- 原回复
    chosen        TEXT,                 -- 用户改写;label=good 时等于原回复;仅踩不改写时为 NULL
    label         TEXT NOT NULL,        -- good | bad
    ts            INTEGER NOT NULL
);
-- 注意:generation_id 上的索引不在这里建。本文件由 executescript 整体执行,
-- 而补列发生在其后,老库跑到这句时该列还不存在。见 sqlite.py 的 _ADDED_INDEXES。
