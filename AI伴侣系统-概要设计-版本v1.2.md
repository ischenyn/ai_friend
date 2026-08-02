# 单用户 AI 伴侣系统 · 概要设计

版本 v1.2

> **v1.2 变更**:撤销 v1.1 的自部署路线,恢复 v1.0 的「阶段一调 API」结构。
> 唯一实质变更(相对 v1.0):主模型由 DeepSeek 改为 **Qwen 系列 API**,理由为数据一致性——阶段一产出的偏好数据将用于阶段二微调 Qwen,同系列可避免语感迁移损耗。
> 推理是否自部署,推迟至阶段二决定,不影响阶段一任何设计。
> 待定项 T1、T2、T4 已关闭,T3 保留。

---

## 1. 项目概述

### 1.1 目标

构建一个单用户、单人格的长期对话伴侣系统。核心诉求是**人格一致性**与**记忆连续性**——同一个"她"跨越数月至数年保持稳定,并持续积累与用户的共同经历。

### 1.2 范围

| 项 | 是否在范围内 |
|---|---|
| 文本对话 | 是 |
| 长期记忆(事实/事件/摘要) | 是 |
| 主动消息、独立生活时间线 | 是 |
| 偏好数据采集(为微调准备) | 是 |
| 模型微调(LoRA/DPO) | 阶段二 |
| 本地自部署推理 | 阶段二再评估,阶段一不涉及 |
| 语音(TTS/ASR) | 阶段三,本文档不含 |
| 形象生成 | 阶段三,本文档不含 |
| 多用户、多角色 | **明确排除** |
| 内容审核、账号体系 | **明确排除**(单用户自用,不适用公开服务监管要求) |

### 1.3 非目标

- 不追求通用能力。她不需要会写代码、做数学题。
- 不追求单轮回复的"精彩"。评价标准是**可预测性**——用户大致能预期她的反应。惊艳感与人格感冲突。

### 1.4 关键约束

- 单用户,QPS 上限约 0.1,数据量一年 < 100MB。**一切选型按最小复杂度做**。
- 记忆数据不可再生。丢失等价于项目归零。
- 模型可替换,人格数据与记忆数据必须与模型解耦。
- 阶段一零硬件投入,推理走云端 API。

---

## 2. 总体架构

### 2.1 核心命题

LLM 推理是**无状态**的:`f(context) -> text`,服务端不保留任何东西。

因此"她记得你"完全是投影产生的假象。系统的本质不是"调模型",而是:

> 维护一个状态库,每轮从中**投影**出一个受限的上下文窗口,推理后再将结果**回写**状态库。

模型是可替换的执行器。真正的系统是状态库 + 投影逻辑 + 回写逻辑。

### 2.2 分期

| 阶段 | 时长 | 推理方式 | 核心目标 |
|---|---|---|---|
| **阶段零** | 半天 | Qwen 系列内部选型评测 | 定下 `qwen-max` / `qwen-plus`,详见 §12.1 M0 |
| 阶段一 | 0–6 月 | **Qwen API**(阿里云百炼) | 跑通系统 + **产出偏好数据** |
| 阶段二 | 6 月后 | Qwen + LoRA;推理位置届时决定 | 消除助手味,固化人格 |
| 阶段三 | — | 同上 | 多模态 |

**为什么阶段一就选定 Qwen 系列**:阶段一产出的偏好数据,将在阶段二用于微调 Qwen。若阶段一用其他厂商模型生成,等于用 A 模型的输出去训练 B 模型,存在语感迁移损耗。而在本项目里语感就是人格本身,这个损耗代价很高。同系列可完全避免。

**推理放在哪儿是阶段二的问题**。应用层为 OpenAI 兼容接口,云端 API 与本地 vLLM 的切换仅为 `base_url` 变更,不影响阶段一任何设计,因此该决策应推迟到手上有数据、也有实测依据时再做。

阶段一若未产出可用的偏好数据集,阶段二不成立。这是分期设计的关键依赖,详见 §9。

### 2.3 技术栈

| 层 | 选型 | 理由 |
|---|---|---|
| 编排 | LangGraph | 需要多图、条件边、节点级容错 |
| 推理 | `ChatOpenAI` 兼容接口 | 换供应商或切自部署只改 `base_url` |
| 主模型 | **Qwen**(阿里云百炼,`qwen-max` / `qwen-plus`) | 与阶段二微调基座同系列,数据一致性;中文角色扮演稳定;支持 prefix cache |
| 工具模型 | `qwen-plus` 或更小档位 | 提炼/摘要不需要强模型,可与主模型不同档 |
| 结构化存储 | SQLite | 单用户,数据量小 |
| 向量库 | Chroma(本地 persist) | 无需 pgvector/Milvus |
| Embedding | bge-m3(本地) | 避免每次检索发网络请求 |
| 入口 | Telegram Bot(polling) | 免公网 IP/域名/证书,推送与多端同步免费 |
| 定时 | APScheduler | 与主进程同生命周期 |
| 部署 | 单机单进程 | 家用常开小主机即可,无 GPU 需求 |

### 2.4 三条链路

```
链路 A(同步,用户等待,目标 < 4s)
  Telegram 消息 → chat_graph → 回复 → 落库

链路 B(结算,会话超时触发)
  APScheduler 探测 → settle_graph → 提炼记忆/摘要/关系状态

链路 C(心跳,cron)
  每日 06:00 → daily_graph → 生成她当天状态
  每 30min  → daily_graph → 判断是否主动开口
```

**设计约束:链路 A 内只允许一次 LLM 调用。** 任何提炼、判重、总结类调用一律下沉到 B 或 C。

### 2.5 部署拓扑

单进程,三个协程/线程:

- Telegram polling 主循环
- APScheduler 调度器
- 异步任务队列(承载链路 A 的落库后置动作)

无 HTTP 服务端口,无反向代理,无容器编排需求,无 GPU 需求。

**若阶段二选择自部署**,拓扑变为同机双进程(应用 + vLLM server,后者仅监听 127.0.0.1),应用侧代码不变。届时再评估。

---

## 3. 关键设计决策

每条记录选项、结论、理由与代价。可逐条推翻。

### D1 记忆策略:分层压缩,而非全量长上下文

**选项**
- (a) 检索式,上下文压至 5K
- (b) 全量塞入超长上下文模型(Gemini 1M+)
- (c) 分层:近期原文全量 + 远期三级压缩

**结论:c**

**理由**
一年对话约 300–500 万 token,(b) 理论可行,且工程复杂度低一个数量级(无提炼、无冲突消解、无检索)。否决 (b) 的原因不是成本,是 **lost-in-the-middle**:超长上下文中段信息召回率显著下降,且**失败是隐蔽的**——模型不会说"想不起来",而会自信地说错。检索漏召回可从日志观察,长上下文的静默错误不可观察。

**代价**:会漏召回。通过 §8.3 的强制注入规则缓解。

### D2 提炼时机:会话末,而非每轮

**结论**:批量提炼,由链路 B 触发。

**理由**
- 单轮上下文不足,LLM 会将一次性情绪误判为稳定事实,噪声高
- 调用次数少一个数量级
- 当轮内容本轮不生效不构成问题——原文仍在上下文窗口内

**兜底**:极高重要性事件(重大生活变故)若因进程崩溃丢失代价大。链路 A 内挂一个**关键词/正则嗅探器**(不调 LLM),命中则立即落一条高 importance 事件。

### D3 事实冲突消解:枚举谓词 + SQL 唯一键

**选项**
- (a) 每插入一条事实调 LLM 判断是否与既有事实冲突
- (b) 谓词收敛为有限枚举,冲突退化为 `(subject, predicate)` 唯一键判断

**结论:b**

**理由**:(a) 的调用量为 O(新事实数 × 既有事实数),且判断不稳定。(b) 为纯 SQL,确定性。

**代价**:表达力受限。设 `misc` 类别兜底,`misc` 内部才需语义判重,批量在链路 B 内做一次。

**枚举定义**(可扩充):
`职业` `居住地` `家庭成员` `长期偏好` `厌恶` `习惯` `重要经历` `健康` `misc`

### D4 冲突事实软作废

`facts` 表用 `superseded_by` 指针标记失效,**不 DELETE、不 UPDATE**。

**理由**:保留"你以前很喜欢猫的"这类跨时间引用能力,这是人格深度的重要来源。

### D5 关系亲密度:去掉 LLM 自评字段

**选项**
- (a) 由 LLM 在结算时输出 `intimacy_delta`
- (b) 规则驱动(交互天数、频次)
- (c) 不设该字段

**结论:c**

**理由**:(a) 存在自我实现的正反馈——LLM 看到"亲密度 7"会朝 7 演,结算时又据此判定推高,数值单调跑飞。(b) 机械且无实际收益。亲密程度隐含在对话历史与事件中,无需显式建模。

**保留**:`current_mood`(她此刻情绪)与 `open_threads`(未聊完的事),这两项由 LLM 结算时更新,不存在正反馈。

### D6 虚构边界:物理隔离

她的**独立生活**(今天去了超市)是虚构的;**共同经历**必须真实。二者在同一 context 内,模型不区分,必须靠存储层隔离:

- 虚构内容写 `her_day`,**当日有效,不进 episodes,不长期持久化**
- 真实内容写 `episodes`,永久保留

不依赖 prompt 约束实现该边界。

**已知副作用**:她记不住自己上周做了什么,生活缺乏连续性。**该副作用已评估并接受**(v1.1,原 T1 关闭)。

### D7 塑造期与生活期隔离

人格收敛期会反复修改人设卡,但历史对话会通过上下文窗口把她拉回旧版本,产生**难以察觉的污染**——修改人设卡后表现未变,误判为人设卡没写对,继续改,越改越乱。

**方案**:两个独立库。

- 塑造期库:每次大改人设卡即清空,仅保留场景测试集
- 定型后新建正式库,从此开始积累

**切换点是单向门**,是本项目最重要的一次决策,应显式记录切换日期与当时的人设卡版本。

**切换判据**(v1.1 定稿,原 T2):任一命中即切换——标注踩率连续两周不再下降;或连续两次修改人设卡在 T3 测试集上无显著差异。**硬性上限 8 周**,到期强制切换。详见 §13.2。

**代价**:塑造期对话需舍弃。

### D8 模型选型:Qwen 系列 API,自部署推迟到阶段二

**选项**
- (a) 阶段一调 DeepSeek API,阶段二微调 Qwen
- (b) 阶段一调 **Qwen API**,阶段二微调 Qwen
- (c) 阶段一即自部署 Qwen 开源权重

**结论:b**

**理由**

否决 (a):阶段一产出的偏好数据将用于阶段二微调 Qwen。若用 DeepSeek 生成,等于用 A 模型的输出去训练 B 模型。在一般应用中这个损耗可以忽略,但本项目里**语感就是人格本身**,数据集与目标基座同系列是硬要求。

否决 (c):阶段一手上没有任何数据,自部署带来的收益(权重固定、隐私、零边际成本)全部是长期收益,而代价是立即的——24G 显存显卡、vLLM 运维、以及本地 32B 相对云端旗舰的语感差距。**在还不知道人设卡该怎么写的阶段,不应该先付硬件成本。**

选 (b):零硬件投入,月成本二三十元,数据集干净。

**推理位置是阶段二的决策**

应用层为 OpenAI 兼容接口,云端 API 与本地 vLLM 之间切换仅为 `base_url` 变更。因此该决策可以推迟,且推迟到阶段二时有两项现在没有的依据:实际的对话量与成本数据,以及微调后模型的真实表现。

**残余风险:API 版本退役**

闭源 API 的具体版本(非模型系列)存在下线风险,而人格有相当部分绑定于模型语感。**迁移成本随记忆积累单调上升**——第 3 个月切换与第 24 个月切换的损失量级不同。

缓解措施:
1. 人设卡、语气样本、偏好数据全部为纯文本,与模型无关
2. 记忆库为标准 SQLite,与模型无关
3. 应用层只依赖 OpenAI 兼容接口,不使用任何模型特有特性
4. **阶段二一旦完成微调,即拥有一份永久固定的权重**,退役风险自然消除

第 4 条是本方案与"永远调 API"的关键区别:退役风险不是被忽略,是被推迟到一个届时会自动解决的时点。

### D9 LangGraph Checkpointer 定位

`SqliteSaver` **仅用于单次 run 的容错**(节点失败后恢复),`thread_id = session_id`。

**不承担长期记忆**。理由:checkpointer schema 不可控,无法检索、无法导出训练数据、跨会话累积会膨胀。

长期状态一律由自建表管理。双层结构。

### D10 State 中不使用 `add_messages` reducer

历史消息**不是**线性追加进 state 的,而是每轮从库中投影得到(会截断、会因标注被覆盖)。使用 reducer 会导致 state 无限增长,并与 `messages` 表双写冲突。

---

## 4. 数据设计

### 4.1 SQLite 表结构

```sql
-- 消息原文
CREATE TABLE messages (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL,
    role        TEXT    NOT NULL,       -- user | assistant
    content     TEXT    NOT NULL,
    revised     INTEGER DEFAULT 0,      -- 1 表示已被标注改写覆盖
    ts          INTEGER NOT NULL
);
CREATE INDEX idx_msg_session ON messages(session_id, id);

-- 会话
CREATE TABLE sessions (
    id          INTEGER PRIMARY KEY,
    start_ts    INTEGER NOT NULL,
    end_ts      INTEGER,
    summary     TEXT,
    mood        TEXT,
    settled     INTEGER DEFAULT 0       -- 0 未结算 / 1 已结算
);

-- 事实(稳定属性)
CREATE TABLE facts (
    id              INTEGER PRIMARY KEY,
    subject         TEXT NOT NULL,      -- 统一为 "他"
    predicate       TEXT NOT NULL,      -- 取自 D3 枚举
    object          TEXT NOT NULL,
    ts              INTEGER NOT NULL,
    superseded_by   INTEGER             -- NULL = 当前有效
);
CREATE INDEX idx_facts_live ON facts(superseded_by, predicate);

-- 事件(情节记忆)
CREATE TABLE episodes (
    id          INTEGER PRIMARY KEY,
    text        TEXT    NOT NULL,
    ts          INTEGER NOT NULL,
    importance  INTEGER NOT NULL,       -- 1-10
    vector_id   TEXT                    -- Chroma 中的 id
);
CREATE INDEX idx_ep_score ON episodes(importance DESC, ts DESC);

-- 关系状态(单行)
CREATE TABLE relation (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    current_mood    TEXT,
    open_threads    TEXT,               -- 换行分隔
    updated_at      INTEGER
);

-- 她的每日状态(虚构,不长期持久化)
CREATE TABLE her_day (
    date        TEXT PRIMARY KEY,       -- YYYY-MM-DD
    schedule    TEXT,
    mood        TEXT,
    events      TEXT
);

-- 人设卡版本
CREATE TABLE persona (
    version     INTEGER PRIMARY KEY AUTOINCREMENT,
    content     TEXT    NOT NULL,
    created_at  INTEGER NOT NULL
);

-- 生成快照(阶段二依赖)
CREATE TABLE generations (
    id              INTEGER PRIMARY KEY,
    message_id      INTEGER NOT NULL,
    prompt_json     TEXT    NOT NULL,   -- 完整 messages 数组序列化
    reply           TEXT    NOT NULL,
    model           TEXT    NOT NULL,   -- 模型标识(含档位/adapter 版本),用于分组评估与数据清洗
    persona_version INTEGER,
    ts              INTEGER NOT NULL
);

-- 偏好标注(阶段二命根子)
CREATE TABLE preferences (
    id          INTEGER PRIMARY KEY,
    prompt_json TEXT NOT NULL,
    rejected    TEXT,                   -- 原回复
    chosen      TEXT,                   -- 用户改写;label=good 时等于原回复
    label       TEXT NOT NULL,          -- good | bad
    ts          INTEGER NOT NULL
);
```

**保留策略**:`generations` 7 天内未被标注即删除(单条约 10KB,不清理会膨胀)。`preferences` 永久保留。

### 4.2 向量库

Chroma,单 collection `episodes`。

- 文档:事件文本
- 元数据:`{episode_id, ts, importance}`
- Embedding:bge-m3,本地推理
- 写入时机:链路 B 的 `extract` 节点

### 4.3 关键数据分类

按变更频率划分,决定投影时的处理方式:

| 类别 | 变更频率 | 投影方式 |
|---|---|---|
| 人设卡 | 手工,极低 | 全量,固定置于最前(命中 prefix cache) |
| 硬约束 | 永不 | 全量 |
| 事实 | 会话级 | 全量取有效项,超预算按时间砍旧 |
| 事件 | 会话级 | **打分排序取 top-k** |
| 摘要 | 会话级 | 取最近 N 条 |
| 关系状态 | 会话级 | 全量 |
| 她当日状态 | 每日 | 全量 |
| 消息原文 | 每轮 | 滚动窗口,从新往旧填至预算 |

只有"事件"需要向量检索。

---

## 5. 模块设计

```
app/
├── graphs/
│   ├── chat.py          # 链路 A
│   ├── settle.py        # 链路 B
│   └── daily.py         # 链路 C
├── nodes/               # 各图的节点实现
├── store/
│   ├── sqlite.py        # 结构化存储 DAO
│   └── vector.py        # Chroma 封装
├── prompt/
│   ├── builder.py       # 投影 → system prompt
│   └── templates/       # 各类系统指令模板
├── llm.py               # ChatOpenAI 封装,含重试/限流
├── bot.py               # Telegram 入口 + 标注回调
├── scheduler.py         # APScheduler 注册
├── config.py
└── persona.md           # 人设卡(唯一真源)
```

### 5.1 模块职责与接口

| 模块 | 职责 | 对外接口(签名级) |
|---|---|---|
| `store.sqlite` | 所有结构化读写 | `load_facts()`, `load_recent_messages(budget)`, `load_summaries(n)`, `add_fact()`, `supersede_fact()`, `add_episode()`, `save_generation()`, `save_preference()` … |
| `store.vector` | 事件向量存取 | `add(text, meta) -> id`, `search(query, k) -> [(id, score)]` |
| `prompt.builder` | 状态 → system prompt | `build(state) -> str`,内部按 §7 分段与预算 |
| `llm` | 推理调用 | `chat(messages, model, **kw) -> str`, `chat_structured(sys, user, schema) -> dict \| None` |
| `bot` | 收发消息、标注交互 | Telegram handler |
| `scheduler` | 定时触发 B/C | 注册 cron 任务 |

**设计原则**:`nodes` 只做编排,不含存储细节与 prompt 字符串。所有 SQL 在 `store`,所有模板在 `prompt/templates`。

### 5.2 LLM 封装要求

- 重试:3 次,指数退避
- 超时:主对话 60s,工具调用 30s
- `chat_structured` 失败返回 `None` 而非抛出——记忆提炼失败不得影响主链路
- 记录每次调用的 token 用量,便于成本核算

---

## 6. 关键流程

### 6.1 State 定义

```python
class ChatState(TypedDict):
    # 输入
    user_input: str
    session_id: int

    # 投影产物
    persona: str
    facts: list[str]
    episodes: list[str]
    summaries: list[str]
    her_day: dict
    relation: dict
    time_ctx: str

    # 中间
    prompt_messages: list[dict]     # 完整快照,落库用

    # 输出
    reply: str
    generation_id: int
```

### 6.2 chat_graph(链路 A)

```
START → load_context → build_prompt → generate → persist → END
```

| 节点 | 输入 | 输出 | 副作用 | 失败处理 |
|---|---|---|---|---|
| `load_context` | session_id, user_input | 全部投影字段 | 读 SQLite + Chroma | 向量检索失败则降级为纯 SQL 排序 |
| `build_prompt` | 投影字段 | prompt_messages | 无 | — |
| `generate` | prompt_messages | reply | 一次 LLM 调用 | 重试后仍失败 → 返回明确错误,不伪造回复 |
| `persist` | reply, prompt_messages | generation_id | 写 messages×2、generations×1 | 事务提交 |

**后置动作**(不在图内,`persist` 后异步触发):
- Telegram 发送回复 + 挂载标注按钮
- 关键词嗅探器(D2 兜底)

**性能预算**:`load_context` < 200ms,`generate` 2–4s,`persist` < 50ms。

### 6.3 settle_graph(链路 B)

触发条件:`sessions` 中存在 `settled=0` 且最后一条消息距今 > 30min。

```
START → load_session → extract → resolve_conflicts → update_relation → END
```

| 节点 | 说明 |
|---|---|
| `load_session` | 取该 session 全部消息,拼成 transcript |
| `extract` | **单次 LLM 结构化调用**,同时产出:新事实列表、事件(含 importance)、会话摘要、mood、open_threads。不拆成多次调用 |
| `resolve_conflicts` | 按 D3 用 `(subject, predicate)` 判重;命中则 supersede 旧记录。`misc` 类批量语义判重 |
| `update_relation` | 写 `current_mood`、`open_threads` |

事件写入 SQLite 后同步写入 Chroma。

### 6.4 daily_graph(链路 C)

```
START → gen_her_day ─→ check_silence ─┬→ gen_proactive → push → END
                                       └→ END
```

- `gen_her_day`:每日 06:00 执行一次,幂等(当日已有记录则跳过)
- `check_silence`:条件边。判据 = 静默 ≥ 8h **且** 当前小时在允许窗口内(如 9 时 / 22 时)
- `gen_proactive`:生成必须**有具体理由**(她今天遇到的事、想起的事),禁止"在吗"类空消息
- `push`:发送并写入 `messages`(role=assistant),使其进入后续上下文

---

## 7. Prompt 设计

### 7.1 system 分段与预算

**排序原则:按变更频率从低到高**,最大化 prefix cache 命中。

| 序 | 段 | 上限(字符) | 变更频率 |
|---|---|---|---|
| 1 | 人设卡 | 800 | 手工 |
| 2 | 硬约束 | 200 | 永不 |
| 3 | 事实 | 400 | 会话级 |
| 4 | 事件 | 400 | 会话级 |
| 5 | 摘要 ×3 | 400 | 会话级 |
| 6 | 关系状态 | 150 | 会话级 |
| 7 | 她当日状态 | 150 | 每日 |
| 8 | 时间 / 距上次对话 | 50 | 每轮 |

合计上限 2550,后接消息原文 3000,总量约 5.5K。

**每段必须有硬上限并在超限时截断**。不设上限的话,数月后必然撞模型上下文上限而报错。

### 7.2 硬约束段(固定文本)

要点:
- 只能提及上文出现过的事实与经历,**禁止虚构共同回忆**
- 不确定则表示不确定或直接询问;记错优于编造
- 不得复述设定,不得出现"记忆""上下文""设定"等元词汇

### 7.3 消息数组结构

```
[
  {role: system,    content: <7.1 拼装结果>},
  {role: user,      content: ...},        ┐
  {role: assistant, content: ...},        │ 滚动窗口,从新往旧
  ...                                     │ 填至 3000 字符
  {role: user,      content: <本轮输入>}   ┘
]
```

被标注改写覆盖的消息(`revised=1`)取改写后内容,见 §9.3。

### 7.4 生成参数

| 参数 | 值 | 说明 |
|---|---|---|
| temperature | 0.85–1.0 | 低于 0.8 明显刻板重复 |
| max_tokens | 400 | 长度主要靠人设卡控制,此项仅为兜底 |
| stream | 关闭 | Telegram 整条发送,无逐字显示需求 |

---

## 8. 记忆机制

### 8.1 提炼指令要点

结构化输出,字段:`facts[]`(subject/predicate/object,predicate 取自 D3 枚举)、`episode`(text + importance 1-10)、`summary`、`mood`、`open_threads`。

importance 分档定义需写入指令:
- 1–3 琐事
- 4–6 一般
- 7–8 重要(情绪波动、关系变化、生活大事)
- 9–10 极重要(重大人生事件)

日常闲聊不产出 episode,返回 null。

### 8.2 事件检索打分

```
score = 0.5 · cosine(query, ep) + 0.3 · exp(-Δt / 30d) + 0.2 · (importance / 10)
```

取 top-5。

**冷启动**:事件数 < 300 时,相似度信号不可靠,权重切换为 `0 / 0.6 / 0.4`(纯时效+重要性,SQL 即可)。达到阈值后切回。

### 8.3 强制注入规则

`importance ≥ 8` 且 30 天内的事件**无条件注入**,不参与排序竞争。

理由:她应当主动记得用户上周失业,而非等到用户提起才被相似度召回。这是 D1 漏召回的主要缓解手段。

### 8.4 记忆合并(阶段一后期)

数月后 episodes 会碎片化。每周一次批量任务:将同类事件压缩为抽象记忆(如"他每到周三情绪都低"),原始条目 importance 降权归档。

本文档不展开,列为后续迭代项。

---

## 9. 标注与数据采集

**本节是阶段二成立的前提。**

### 9.1 为什么必须实时采集

DPO 样本形如 `(prompt, chosen, rejected)`,其中 `prompt` 是**该轮投影出的完整上下文**——包含当时的记忆状态、关系状态、她当天的心情。这些随时间变化,**事后无法重建**。

因此必须在生成的同一时刻快照落库(`generations` 表)。等到"以后整理"时,数据已失效。

### 9.2 交互设计

回复消息挂载 inline keyboard:

- 👍 → 一次点击,写 `preferences(label=good, chosen=rejected=原回复)`
- 👎 → bot 反问"她该怎么说" → 用户直接发送改写 → 写 `preferences(label=bad, rejected=原回复, chosen=改写)`

**硬性要求:两次点击内完成**。任何需要切换应用或复制粘贴的方案,实践中两周内必然废弃。

### 9.3 改写回写(重要)

改写内容**回写 `messages` 表覆盖原回复**,原回复仅保留在 `preferences` 中,并置 `revised=1`。

效果:她的上下文窗口内永远只有"被认可的她"。运行一个月后生成质量即有可观改善,**不必等到阶段二**。这是整套机制中回报最快的一环。

### 9.4 标注纪律(写入项目 README,供使用者遵守)

- 改写必须写成**她该说的那句原话**,不能写元评价("太谄媚了""应该更短")——元评价无法作为训练数据
- 凭第一反应,不推敲。读到瞬间的"不对"是最准的信号
- 情绪不佳时不标注

### 9.5 目标量级

每日标注 3–5 条,半年累计 500–900 条,达到 DPO 可训练量级。

**踩/赞比例本身是指标**:该比例持续下降至平台期,说明人设卡已到达上限,可进入阶段二。

---

## 10. 阶段二:微调

图结构、State、节点、prompt 拼装逻辑全部不变。

1. 导出 `preferences` → jsonl(`{prompt, chosen, rejected}`)
2. 基座 Qwen3-32B(与阶段一 API 同系列),LoRA + DPO,LLaMA-Factory 或 trl
3. 训练硬件:租用 A100 数小时,或本机 4bit 量化训练(QLoRA)
4. **推理位置届时决定**:
   - 继续调 API(部分平台支持挂载自定义 LoRA)
   - 或本地 vLLM 自部署,`base_url` 改一行,拓扑见 §2.5 备注
5. 人设卡大幅精简——语气已固化进权重,提示词仅保留事实性设定,释放出的预算给记忆(§7.1 各段上限相应调整)

**评估与回滚**:用 §13.1 T3 的场景测试集,base 与 base+LoRA 并排对比。adapter 是独立文件(几十 MB),不满意直接不挂载即可回滚,原始基座不受影响。

**数据分组**:`generations.model` 记录了当时的模型与 adapter 版本。第二轮及以后的训练,上一轮 adapter 生成的数据用于训练下一轮,存在自举效应,应按版本分组评估。

## 11. 非功能设计

### 11.1 容错

| 故障 | 处理 |
|---|---|
| API 超时 / 5xx | 3 次指数退避重试;仍失败则返回明确错误提示,**不伪造回复** |
| API 限流 | 令牌桶。单用户场景基本不触发,但结算与每日任务应错峰 |
| API 版本下线 | 见 D8 残余风险。应急:临时切同系列其他档位,`base_url`/模型名为配置项 |
| 提炼失败 | 记录日志,跳过。不影响主链路,下次会话正常 |
| 向量库不可用 | 降级为纯 SQL 排序(冷启动同款逻辑) |
| 进程崩溃 | LangGraph checkpointer 恢复当前 run;`sessions.settled=0` 保证结算不丢 |

**模型标识必须是配置项**,不可硬编码。API 版本下线时需要能立即切换。

### 11.2 并发

用户连发多条消息时,若并发触发多次 chat_graph,会导致回复乱序且各自看到不完整历史。

**方案:单用户串行队列**,一次处理一条。收到新消息时若队列非空,合并或排队。

### 11.3 备份

- 每日自动 `VACUUM INTO` 快照至 `data/backups/`
- **必须额外配置异地同步**(rsync / 网盘)。同盘备份不构成备份
- `persona.md` 纳入 git

记忆数据丢失等价于项目归零,此项优先级高于任何功能。

### 11.4 成本估算

按每日 100 轮、单轮输入 5K / 输出 300 计:

| 项 | 月成本 |
|---|---|
| 主对话(`qwen-plus`) | 20–35 元 |
| 主对话(`qwen-max`) | 显著更高,M0 需评估是否值得 |
| 开启 prefix cache 后 | 约减半(§7.1 的分段顺序为此设计) |
| 结算 + 每日任务(工具模型) | < 5 元 |
| 硬件 | 一次性 500–1000 元(常开小主机,无 GPU) |
| 阶段二训练 | 一次性 100–300 元(租卡数小时) |

**M0 的成本意义**:`qwen-max` 与 `qwen-plus` 差价不小,而本项目对语感极敏感。这个取舍需要实测,不能靠猜。

**监控**:`llm` 封装需记录每次调用的 token 用量(§5.2)。标注与回归测试的重跑会额外产生调用,需纳入核算。

### 11.5 安全

- Telegram handler 校验 `user_id == OWNER_ID`,其余一律静默丢弃
- API key 走环境变量,不入库不入 git
- **对话内容经第三方 API**。这是本方案的已知暴露面。若不可接受,唯一解是提前走自部署路线(D8 选项 c),代价见该条
- 磁盘加密建议开启——`her.db` 是全部对话原文的明文集合

## 12. 开发顺序

严格按此顺序,每一阶段可独立验证:

| 里程碑 | 内容 | 验收 |
|---|---|---|
| **M0** | Qwen 系列内部选型评测 | 定下主模型档位与工具模型档位 |
| M1 | Telegram + chat_graph 最小版(仅人设卡 + 消息原文窗口),无记忆 | 能连续对话,人格基本稳定 |
| M2 | 标注回路(`generations` / `preferences` / 改写回写) | 能标注,数据正确落库 |
| M3 | settle_graph:事实 + 摘要 + 关系状态 | 隔日对话能引用前次内容 |
| M4 | episodes + Chroma + 打分检索 | 能召回数周前的事件 |
| M5 | daily_graph:她的每日状态 + 主动消息 | 主动消息有具体理由 |
| M6 | 记忆合并、备份自动化 | — |

### 12.1 M0 · 选型评测(半天)

目的是定下主模型档位。`qwen-max` 与 `qwen-plus` 差价不小,而本项目对语感的敏感度远高于一般应用,这个取舍必须实测。

**方法**

1. 手工构造 5–10 条完整 context:人设卡草稿 + 模拟的事实/事件/摘要/关系状态,格式与 §7.3 一致
2. 各档位跑一遍,同一屏并排看
3. **每条 context 重复跑 3 次**

**判据**(按重要性排序,注意都不是"哪个回复更好看"):

| 判据 | 观察什么 |
|---|---|
| 一致性 | 同一 context 跑 3 次,人格是否稳定。这比单条质量重要得多(§1.3) |
| 约束遵守度 | 人设卡里的行为规则——"不迎合""短句""不无条件肯定"——哪个遵守得更好 |
| 助手味 | 是否出现"作为""我理解你的感受""希望这对你有帮助"这类腔调 |
| 长上下文保持 | 5K context 中段的信息会不会被无视(D1 关注的失败模式) |
| 延迟 | 5K 输入下的实际耗时,是否满足 4s 预算 |

**结论处理**

- `qwen-plus` 已够用 → 直接用,省下的预算给标注与回归测试的重跑
- 差距明显 → 主模型用 `qwen-max`,工具模型仍用 `qwen-plus`(提炼/摘要不需要强模型)

**注意**:M0 需要一份人设卡草稿。它不必是最终版,但必须包含具体的行为约束,否则测不出"约束遵守度"这一项——而那是本项目最关心的能力。

**顺带产出**:M0 用的这几条 context 可以直接成为 T3 场景测试集的前几条。

### 12.2 顺序约束

**M2 前置于 M3**。原因:M1 阶段产生的对话同样值得标注,晚一步就永久丢失。

**M1 期间不要碰记忆逻辑**。该阶段唯一任务是反复迭代 `persona.md`——绝大多数"不像人"的问题解在人设卡,不在代码。

**M1 期间同步构建 T3 场景测试集**。没有测试集,人设卡迭代就是凭感觉调。

---

## 13. 待定项

### 13.1 待定

**T3 · 人设卡的场景测试集**

需构建 10–20 条固定场景,每次修改人设卡后回归对比。**必须在 M1 期间完成**,否则人设卡迭代无衡量基准。

结构约定:每条只写「用户输入 + 当时的状态设定」,**不写期望输出**。原因是期望输出写不出来——只能在看到回复的瞬间判断对错,这正是 §9 标注机制存在的理由。

覆盖面按"关系中的典型时刻"取,建议至少包含:
- 用户情绪低但不明说
- 用户炫耀一件其实普通的事(测反迎合)
- 用户说错话
- 长时间未联系
- 用户问她今天做了什么(测 her_day)
- 用户问她不知道的事(测不编造)
- 深夜时段
- 用户提及一件她"应该记得"的旧事(**测记忆链路,勿漏**)

具体内容待定,由使用者撰写。

### 13.2 已关闭

**T1 · 她的生活是否需要连续性** —— 结论:**不需要**。
`her_day` 保持当日有效、不进 `episodes`、不长期持久化。D6 定稿。接受的代价:她记不住自己上周做了什么。换取的是「绝不虚构共同回忆」这条硬边界不被侵蚀。

**T2 · 塑造期何时切换正式库** —— 结论:**双判据取「或」,外加硬性上限**。

任一命中即切换:
1. 标注踩率连续两周不再下降(平台期)
2. 连续两次修改人设卡,在 T3 测试集上无显著差异

**兜底:塑造期最长 8 周,到期强制切换。**

兜底不可省。上述两条判据都可能永不触发——踩率会震荡,"显著差异"也未必判得准。没有硬期限,单向门会变成永远不走的门,项目将停在塑造期无限期不开始积累。

切换时须记录:日期、当时的 `persona.version`、T3 测试集的全部输出。这是日后回溯"她原本什么样"的唯一依据。

**T4 · 阶段一用哪个模型** —— 结论:**Qwen 系列 API**,档位由 M0 确定。
理由是数据一致性:阶段一产出的偏好数据将用于阶段二微调 Qwen,同系列避免语感迁移损耗。
**是否自部署不在阶段一决策范围内**,推迟至阶段二,届时有对话量、成本数据与微调后表现三项现在没有的依据。见 D8 与 §12.1。
