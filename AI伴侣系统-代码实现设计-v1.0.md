# AI 伴侣系统 · 代码实现设计文档

| | |
|---|---|
| 版本 | v1.0 |
| 日期 | 2026-08-04 |
| 对应概要设计 | `AI伴侣系统-概要设计-版本v1.3.md` |
| 对应代码 | M0 完成 · M1 进行中(链路 A + CLI 入口已通) |
| 读者 | 刚接手本项目、未参与前期开发的工程师 |

> 阅读约定:文中 `§x.y` 指概要设计文档的章节号,`Dn` 指其中的关键设计决策编号。
> 本文只描述**已经存在的代码**;尚未实现的部分统一放在「当前实现状态」表和「后续扩展建议」里,
> 不会混在模块说明中冒充已完成。

---

# 项目概述

## 一句话

这是一个**单用户、单人格**的长期 AI 伴侣系统。只有一个使用者(项目作者本人),
只有一个人格(沈知夏),目标是让这段对话在几个月、几年的尺度上保持连续和一致。

## 它要解决的真问题

大模型推理是**无状态**的。每一次调用都是纯函数:

```
f(context) -> text
```

模型本身什么都不记得。所谓"她记得你",完全是这样制造出来的幻觉:

> 每一轮对话开始前,从数据库里**投影**出一个有限大小的上下文窗口塞给模型;
> 对话结束后,再把这一轮产生的新信息**写回**数据库。

因此本项目的技术重心**不在模型调用**(那部分只有一个 HTTP 请求),
而在两件事:

1. **投影**:在有限的 token 预算里,选哪些信息、按什么顺序放进 prompt(`app/prompt/builder.py`)
2. **写回**:从自然对话里抽取出结构化的事实与事件,且不能越写越乱(`app/graphs/settle.py`,M3)

理解这一点,整个代码结构就顺了。

## 三条链路

系统的全部行为由三条链路构成,它们**共享同一个数据库,但互不调用**:

| 链路 | 触发方式 | 延迟要求 | 当前状态 |
|---|---|---|---|
| **A · 同步对话** | 用户发消息 | < 4 秒,**只允许一次 LLM 调用** | ✅ 已实现 |
| **B · 会话结算** | 会话超时 30 分钟 | 无要求,后台跑 | ⬜ M3 |
| **C · 心跳** | 每日定时 + 主动发起 | 无要求 | ⬜ M5 |

链路 A 是唯一在用户面前跑的东西,所以它的预算最紧;
链路 B 和 C 是"她在你不看的时候的生活",可以慢慢算。

## 技术选型

| 项 | 选择 | 理由 |
|---|---|---|
| 编排 | LangGraph 1.2 | 需要的是显式的节点/状态机,不是 Agent 自主决策 |
| 推理 | 百炼 DashScope · qwen-plus | M0 实测结论,见 `evals/M0_结论.md` |
| SDK | **裸 `openai` SDK**,不用 LangChain `ChatOpenAI` | 需要 token 用量、原始 messages 数组;D8 要求不用模型特有特性 |
| 结构化存储 | SQLite + WAL,**同步驱动** | QPS ≈ 0.1,异步 SQLite 驱动带来的全是复杂度 |
| 向量 | Chroma(M4) | 单文件、零运维 |
| 配置 | pydantic-settings | 模型标识必须可配置,不可硬编码(§11.1) |
| 包管理 | uv | |

---

# 系统架构

## 分层图

```mermaid
graph TB
    subgraph 入口层["入口层 · 可替换,互相对等"]
        CLI["app/cli.py<br/>本地 REPL ✅"]
        TG["app/bot.py<br/>Telegram ⬜ M1 待接"]
    end

    subgraph 编排层["编排层 · LangGraph"]
        CHAT["app/graphs/chat.py<br/>链路 A ✅"]
        SETTLE["app/graphs/settle.py<br/>链路 B ⬜ M3"]
        DAILY["app/graphs/daily.py<br/>链路 C ⬜ M5"]
    end

    subgraph 能力层["能力层 · 无状态,可单测"]
        BUILDER["app/prompt/builder.py<br/>投影 → prompt ✅"]
        LLM["app/llm.py<br/>推理封装 ✅"]
    end

    subgraph 存储层["存储层 · 唯一写 SQL 的地方"]
        STORE["app/store/sqlite.py ✅"]
        VEC["app/store/vector.py ⬜ M4"]
    end

    subgraph 数据["数据 · 不可再生"]
        DB[("her_dev.db<br/>SQLite")]
        CHROMA[("chroma/<br/>向量")]
        PERSONA["app/persona.md<br/>人设卡 · 唯一真源"]
        LOG["logs/llm_calls.jsonl<br/>token 用量"]
    end

    CONFIG["app/config.py<br/>配置 ✅"]

    CLI --> CHAT
    TG --> CHAT
    CHAT --> BUILDER
    CHAT --> LLM
    CHAT --> STORE
    SETTLE -.-> LLM
    SETTLE -.-> STORE
    SETTLE -.-> VEC
    DAILY -.-> LLM
    DAILY -.-> STORE
    BUILDER --> PERSONA
    STORE --> DB
    VEC -.-> CHROMA
    LLM --> LOG
    CONFIG -.配置注入.-> LLM
    CONFIG -.-> STORE
    CONFIG -.-> BUILDER

    style CHAT fill:#2d5016,color:#fff
    style BUILDER fill:#5c3a00,color:#fff
    style TG stroke-dasharray: 5 5
    style SETTLE stroke-dasharray: 5 5
    style DAILY stroke-dasharray: 5 5
    style VEC stroke-dasharray: 5 5
```

虚线框 = 尚未实现。

## 分层的三条纪律

这三条是本项目代码组织的全部约定,新人只要遵守这三条,改动就不会出结构性问题:

**1. SQL 只出现在 `app/store/` 里。**
节点(node)函数里不允许出现任何 SQL 字符串。原因是记忆数据不可再生(§1.4),
一旦某个节点里藏了一条 `UPDATE`,数月后排查"她为什么忘了这件事"会极其痛苦——
你得读遍所有节点才能确定谁动过数据。

**2. 能力层无状态,不知道数据库存在。**
`builder.build_system()` 接受的是 `list[str]`,不是 `Connection`。
这样它可以脱离数据库单测,M0 的评测脚本才能拿假上下文直接喂它——
这不是理论上的好处,`evals/m0_bench.py` 就是这么用的。

**3. 入口层之间对等,没有主次。**
CLI 和 Telegram 都只调 `chat.reply_to(text)` 这一个函数。
换入口不需要动 graph,graph 不知道自己被谁调用。

## 数据流:一次对话在系统里的完整路径

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant E as 入口层<br/>cli.py
    participant G as chat_graph
    participant S as store
    participant B as builder
    participant L as llm.py
    participant Q as 百炼 API

    U->>E: "我今天加班到十点"
    E->>G: reply_to(text)

    rect rgb(40,60,30)
    Note over G,S: ① load_context · 投影
    G->>S: current_session()
    S-->>G: session_id
    G->>S: load_recent_messages(400)
    S-->>G: history 时间正序
    end

    rect rgb(60,45,10)
    Note over G,B: ② build_prompt · 拼装
    G->>B: build_system(time_ctx=...)
    B-->>G: system prompt
    G->>B: build_messages(system, history, input)
    B-->>G: messages 数组
    end

    rect rgb(30,40,60)
    Note over G,Q: ③ generate · 唯一一次 LLM 调用
    G->>L: chat(messages)
    L->>Q: POST /chat/completions
    Q-->>L: 回复 + usage
    L->>L: 写 llm_calls.jsonl
    L-->>G: LLMResult
    end

    rect rgb(50,30,50)
    Note over G,S: ④ persist · 一次事务
    G->>S: add_message(user)
    G->>S: add_message(assistant)
    G->>S: save_generation(prompt 快照)
    end

    G-->>E: ChatState
    E-->>U: "十点?吃饭了没"
```

---

# 项目目录说明

```
ai_girlfriend/
├── AI伴侣系统-概要设计-版本v1.3.md   ← 需求与设计的唯一真源,有分歧以它为准
├── AI伴侣系统-代码实现设计-v1.0.md   ← 本文
├── pyproject.toml                    ← uv 项目定义 + pytest 配置
├── uv.lock                           ← 锁定依赖版本,必须提交
├── .env.example                      ← 配置模板。复制(不是重命名)为 .env
├── .env                              ← 真实密钥,已 gitignore,绝不提交
├── .gitignore
│
├── app/                              ← 应用代码。全部业务逻辑在这里
│   ├── config.py                     ← 配置。所有模型名/路径/超时的唯一来源
│   ├── llm.py                        ← 推理封装。全项目唯一发 LLM 请求的地方
│   ├── cli.py                        ← 本地入口(REPL)。M1 迭代人设卡用
│   ├── persona.md                    ← 人设卡。数据不是代码,但改它比改代码影响大
│   │
│   ├── prompt/                       ← 投影层:把结构化记忆变成 prompt 文本
│   │   ├── builder.py                ← 全项目最高风险文件,见「关键代码解析」
│   │   └── templates/
│   │       └── constraints.md        ← §7.2 硬约束段。M0 期间改过一次,效果显著
│   │
│   ├── graphs/                       ← 编排层:LangGraph 图定义
│   │   └── chat.py                   ← 链路 A ✅
│   │
│   └── store/                        ← 存储层:全项目唯一写 SQL 的地方
│       ├── schema.sql                ← §4.1 九张表,一次建全
│       └── sqlite.py                 ← DAO,按里程碑逐步补充函数
│
├── tests/                            ← 24 个用例,全部不打真实 API
│   ├── test_builder.py               ← 8 个:投影层,含 prefix cache 不变性
│   ├── test_store.py                 ← 9 个:会话切分、人设卡版本、快照还原
│   └── test_chat_graph.py            ← 7 个:落库原子性、失败降级
│
├── evals/                            ← 评测。与 app/ 平级,不是测试的一部分
│   ├── m0_bench.py                   ← M0 选型脚本(会真实调 API,花钱)
│   ├── M0_结论.md                    ← M0 的产出物。选型理由与两处文档偏差
│   ├── scenarios/                    ← 8 个场景,M1 结束后即 T3 回归集
│   │   └── 0X_*.toml
│   └── reports/                      ← 评测原始输出,已 gitignore
│
├── data/                             ← 数据库。已 gitignore,内含全部对话明文
│   ├── her_dev.db                    ← 塑造期库(D7)
│   ├── checkpoints.db                ← LangGraph checkpointer(M3 才用)
│   └── chroma/                       ← 向量库(M4)
│
└── logs/
    └── llm_calls.jsonl               ← 每次调用的 token 用量。不进主库
```

## 几个容易困惑的地方

**为什么 `evals/` 和 `tests/` 分开?**
`tests/` 是回归,毫秒级、不花钱、必须永远全绿。
`evals/` 是实验,分钟级、要花钱、结论写进文档后就不再重跑。
两者混在一起会让人不敢跑 `pytest`。

**为什么 `persona.md` 放在 `app/` 里而不是 `data/`?**
它是**代码资产**——需要版本控制、需要 code review、改它的影响比改代码更大。
`data/` 里的东西是不可再生的用户数据,两者性质完全不同。

**为什么 `data/` 整个 gitignore?**
里面是全部对话明文。备份方案是 §11.3 的 `VACUUM INTO` + 异地同步,不是 git。

---

# 模块设计说明

## 模块一 · 配置 `app/config.py`

### 职责

所有可变参数的唯一来源。模型档位、base_url、超时、路径、时区,全部从 `.env` 读,
启动时用 pydantic 校验一次。

### 为什么单独成模块

D8 的残余风险是"百炼 API 版本下线"。§11.1 要求模型标识必须是配置项。
如果 `"qwen-plus"` 这个字符串散落在五个文件里,某天要换模型就得全局搜索,
而漏掉一处的表现是"某条链路悄悄用了旧模型",不报错、极难发现。

### 核心类

```python
class Settings(BaseSettings):
    dashscope_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    main_model: str = "qwen-plus"        # 链路 A
    tool_model: str = "qwen-plus"        # 链路 B/C 的结构化调用
    embedding_model: str = "text-embedding-v3"

    temperature: float = 0.9             # §7.4
    max_tokens: int = 400
    chat_timeout: float = 60.0           # §5.2 主对话
    tool_timeout: float = 30.0           # §5.2 工具调用
    max_retries: int = 3

    telegram_bot_token: str = ""
    owner_id: int = 0                    # §11.5 唯一鉴权依据
    proxy_url: str = ""

    db_path: Path = Path("data/her_dev.db")        # D7 切换正式期只改这一行
    chroma_path: Path = Path("data/chroma")
    checkpoint_path: Path = Path("data/checkpoints.db")
    llm_log_path: Path = Path("logs/llm_calls.jsonl")
    persona_path: Path = Path("app/persona.md")
    timezone: str = "Asia/Shanghai"
```

### 核心函数

| 函数 | 入参 | 出参 | 说明 |
|---|---|---|---|
| `resolve(p)` | `Path` | `Path` | 相对路径一律相对**项目根**,不受 cwd 影响 |
| `ensure_dirs()` | — | `None` | 创建 data/ logs/ chroma/ 的父目录 |
| `_blank_to_zero(v)` | 任意 | 任意 | 校验器,`OWNER_ID=` 空串 → 0 |

**`resolve()` 存在的原因**:从 `D:\CC_Project` 跑和从 `D:\CC_Project\ai_girlfriend` 跑
会得到两个不同的数据库文件,而且两边都能正常工作、都不报错——
等发现时已经有两份被割裂的记忆了。这是真实踩过的坑类型,所以路径解析必须锚定项目根。

**`_blank_to_zero` 的原因**:`.env` 里写 `OWNER_ID=`(还没申请到)是合法状态,
不应该让整个程序启动失败。

### 调用关系

被所有模块 import,自己不 import 任何业务模块。`settings` 是模块级单例。

---

## 模块二 · 推理封装 `app/llm.py`

### 职责

全项目**唯一**发起 LLM 请求的地方。对应 §5.2 的四条要求。

### 为什么用裸 `openai` SDK 而不是 LangChain `ChatOpenAI`(偏离文档)

三个理由:

1. 需要 `usage.prompt_tokens_details.cached_tokens` 来验证 prefix cache 是否命中。
   §7.1 整个分段顺序的设计**全部收益都在这里**,拿不到这个数字就无法验证设计成立。
   LangChain 的封装会吞掉这个字段。
2. 需要原始 `messages` 数组原样落库(§9.1)。经过 LangChain 的 `Message` 对象转换后
   再序列化,和实际发出的 JSON 不能保证逐字一致。
3. D8 要求"不使用任何模型特有特性",裸 SDK 更容易保证这一点。

**这个决定已被验证有价值**:M0 实测 qwen-plus 累计命中 5376 cached token,
证明 §7.1 的段序设计确实生效。用 LangChain 就得不到这个结论。

### 核心类

```python
@dataclass(slots=True)
class LLMResult:
    text: str              # 已 strip
    model: str             # API 返回的实际模型名,可能含版本后缀
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int     # ← prefix cache 命中量,§7.1 的验证依据
    latency_ms: int
```

### 核心函数

| 函数 | 入参 | 出参 | 失败行为 |
|---|---|---|---|
| `client()` | — | `AsyncOpenAI` | 无 key 时抛 `RuntimeError` |
| `chat(messages, *, model, temperature, max_tokens, timeout, tag, extra_body)` | messages 数组 | `LLMResult` | **抛异常** |
| `chat_structured(system, user, schema, *, model, tag)` | Pydantic 模型类 | `T \| None` | **返回 None** |
| `embed(texts)` | `list[str]` | `list[list[float]] \| None` | **返回 None** |
| `_log(tag, result)` | | `None` | — |

### 三种失败策略为什么不一样

这是本模块最需要理解的一点:

- **`chat` 抛异常**——§6.2 明确规定 generate 节点重试后仍失败要返回明确错误。
  如果这里吞掉异常返回空串,用户会收到一条空消息,而且这条空消息会被当成
  正常回复落进 `generations` 表,污染阶段二训练数据。
- **`chat_structured` 返回 None**——§5.2 第 3 条。它服务的是链路 B 的记忆提炼,
  提炼失败**不得影响主链路**。这一轮没提炼出事实,下一轮再说;抛异常会让整个结算流程炸掉。
- **`embed` 返回 None**——由调用方降级为纯 SQL 排序,同 §11.1「向量库不可用」的处理。

一句话:**用户能看见的失败要炸,后台的失败要静默降级。**

### 伪代码 · `chat_structured`

```
函数 chat_structured(system, user, schema):
    # 走 response_format=json_object 而非 tool calling
    # 理由:D8 要求不用模型特有特性,json_object 是 OpenAI 兼容层里最保守的一档
    instruction = system + "以 JSON 输出,不要有解释文字或代码块标记" + schema 的 JSON Schema

    尝试:
        result = chat([system=instruction, user=user],
                      model = tool_model,
                      temperature = 0.2,        # 结构化任务不需要随机性
                      timeout = tool_timeout)   # 30s,不是主对话的 60s
        返回 schema.model_validate_json(result.text)
    捕获 校验错误 或 JSON 解析错误:
        打印日志; 返回 None
    捕获 其他异常:            # 网络/限流/模型下线,SDK 的 3 次重试已耗尽
        打印日志; 返回 None
```

### token 日志为什么写 JSONL 而不进主库

`her.db` 是记忆库,备份策略是"永不丢失"(§11.3)。
token 用量是运维数据,量大、可丢弃、无需事务。混进主库只会让备份变大、
让 `VACUUM INTO` 变慢。写 JSONL 还有一个附带好处:可以直接 `tail -f` 看。

注意 `_log` 会 `record.pop("text")`——**日志里不存回复正文**,只存用量。

---

## 模块三 · 投影层 `app/prompt/builder.py`

### 职责

把结构化记忆变成 system prompt 文本。这是"她记得你"这个幻觉的实际制造车间。

### 这是全项目最高风险的文件

理由:它拼出来的 prompt 会**原样**落进 `generations.prompt_json`,
再进 `preferences` 表,最终成为阶段二微调的训练集。

这里写错的表现是:程序不报错、回复看起来正常、测试全绿,
但半年后拿这批数据去训练时才发现训练集是脏的。而那时数据已经不可再生。

所以这个文件的注释里写了**五条不可动摇的约束**,任何改动都必须先读它们。

### 五条约束及其原因

**1. 段序按变更频率从低到高(§7.1)**

```
人设卡(永不变) → 硬约束(永不变) → 事实(月级) → 事件(周级)
→ 摘要(日级) → 关系(日级) → 她今天(日级) → 时间(每轮)
```

这是 prefix cache 的**全部**收益来源。任何"把最相关的记忆提到前面"的优化
都会让前缀在每一轮都不同,缓存全部失效。
`tests/test_builder.py::test_prefix_在记忆变化时逐字不变` 专门守这条——
它断言在记忆内容变化时,人设卡+硬约束这一截前缀**逐字节相同**。
这个不变量肉眼完全看不出来,只能靠测试守。

**2. 空段整段省略,不输出"(无)"**

如果输出 `# 你知道的他\n(无)`,模型会注意到这个空位,可能说出
"我好像不太了解你"这类话——正好撞 §7.2 禁止的元词汇。

**3. 超预算时丢弃整条,绝不切句子中间**

半截事实比没有更糟。`- 他在做的项目叫做` 这样的残句会让模型顺着编下去,
而这正是 M0 花最大力气修的那个问题(编造)。

**4. 段标题不用元词汇**

她说出来的词大多来自 system prompt。所以标题用
`你知道的他` / `你们之间发生过的事` / `最近聊过什么` / `你和他之间` / `你今天` / `此刻`,
而不是 `记忆` / `上下文` / `人设`。

**5. 事件段:强制注入优先占预算**

§8.3 说 `importance>=8` 且 30 天内的事件无条件注入,§7.1 说事件段上限 400 字符,
但**文档没说两者冲突时怎么办**。这里的实现是:强制注入先占预算,剩余额度才给打分 top-k。
这是实现阶段补上的一个文档缺口,记在这里以免以后有人以为是随手写的。

### 核心类

```python
@dataclass(frozen=True, slots=True)
class Budget:
    persona: int = 800       # 人设卡
    constraints: int = 200   # 硬约束
    facts: int = 400         # 事实
    episodes: int = 400      # 事件
    summaries: int = 400     # 会话摘要
    relation: int = 150      # 关系状态
    her_day: int = 150       # 她今天
    time_ctx: int = 50       # 时间
    messages: int = 3000     # 消息原文窗口
    # 合计 2550 + 3000 ≈ 5.5K 字符
```

`frozen=True` 是刻意的:预算不能在运行时被某个节点悄悄改掉,
否则不同轮次的 prompt 结构会不一致,前缀缓存和训练数据一起坏。

### 核心函数

| 函数 | 入参 | 出参 |
|---|---|---|
| `load_persona()` | — | `str`,`lru_cache(1)` |
| `load_constraints()` | — | `str`,`lru_cache(1)` |
| `_fit(items, limit, *, keep)` | 字符串列表 | 塞得下的子集,整条丢弃 |
| `_fit_episodes(pinned, ranked, limit)` | 两个列表 | 强制注入优先的合并结果 |
| `build_system(*, facts, episodes, pinned_episodes, summaries, relation, her_day, time_ctx, persona, budget)` | 全部可选 | `str` |
| `build_messages(system, history, user_input, *, budget)` | | `list[dict]` |

`load_persona` 用 `lru_cache` 的副作用很有用:CLI 的 `/reload` 命令就是
`load_persona.cache_clear()`,改完人设卡不用重启进程。
M1 阶段唯一的任务是反复迭代人设卡(§12.2),这个命令直接决定迭代速度。

### 伪代码 · `build_system`

```
函数 build_system(facts, episodes, pinned_episodes, summaries, relation, her_day, time_ctx):
    parts = []

    # ---- 缓存前缀段:必须最先,且逐字稳定 ----
    parts.append( 人设卡[:800] )
    parts.append( "# 底线\n" + 硬约束[:200] )

    # ---- 记忆段:空则整段省略 ----
    若 facts 非空:
        kept = _fit(facts, 400, keep="tail")     # 超预算砍旧的(§4.3)
        若 kept 非空: parts.append("# 你知道的他\n" + 项目符号(kept))

    若 事件非空:
        kept = _fit_episodes(pinned_episodes, episodes, 400)
        若 kept 非空: parts.append("# 你们之间发生过的事\n" + 项目符号(kept))

    若 summaries 非空:
        parts.append("# 最近聊过什么\n" + 项目符号(_fit(summaries, 400)))

    若 relation 非空:
        拼 "你现在的心情:X" 与 "还没聊完的事:..."   # D5 已无 intimacy 自评
        parts.append("# 你和他之间\n" + ...)

    若 her_day 非空:                                # D6 虚构侧,当日有效
        parts.append("# 你今天\n" + 安排/心情/发生的事)

    若 time_ctx 非空:
        parts.append("# 此刻\n" + time_ctx[:50])

    返回 "\n\n".join(parts)
```

### 伪代码 · `_fit` 与 `_fit_episodes`

```
函数 _fit(items, limit, keep):
    # keep="tail" 保留末尾(通常是较新的),"head" 保留开头(通常是排序更靠前的)
    ordered = 反转(items) 若 keep=="tail" 否则 items
    used = 0; kept = []
    对每个 item 于 ordered:
        cost = len(item) + 1        # +1 为换行符
        若 used + cost > limit: 跳出   # ← 整条丢弃,绝不切中间
        kept.append(item); used += cost
    返回 反转(kept) 若 keep=="tail" 否则 kept

函数 _fit_episodes(pinned, ranked, limit):
    kept = _fit(pinned, limit, keep="head")      # §8.3 强制注入先占
    used = 所有 kept 的字符数
    返回 kept + _fit(ranked, limit - used, keep="head")   # 剩余给打分 top-k
```

注意 `_fit` 里的 `break` 而不是 `continue`:一旦某条塞不下就停止,
不去找后面更短的条目来填缝。因为列表是按重要性/时间排好序的,
跳过重要的去塞不重要的,会让上下文的优先级失序。

### 伪代码 · `build_messages`

```
函数 build_messages(system, history, user_input):
    # history 是时间正序;从最新往回填,填满 3000 字符为止
    window = []; used = 0
    对每条 msg 于 反转(history):
        若 used + len(msg.content) > 3000: 跳出
        window.append(msg); used += len(msg.content)
    反转(window)                        # 转回时间正序

    返回 [ {system}, *window, {user: user_input} ]
```

---

## 模块四 · 存储层 `app/store/`

### 职责

全项目唯一写 SQL 的地方。`schema.sql` 定义表,`sqlite.py` 提供 DAO。

### 为什么一次建全九张表

M1 只用到 4 张表,但 `schema.sql` 里一次性建了全部 9 张。理由:

记忆数据不可再生(§1.4)。**迁移脚本是这类项目最容易出事的地方**——
一个写错的 `ALTER TABLE` 可能让几个月的对话失去关联。
表结构提前定好、全部 `IF NOT EXISTS`,后续里程碑只加 DAO 函数不动 schema,
就完全绕开了迁移这个风险源。代价只是几张空表,几乎为零。

### 为什么同步 sqlite3 而不是异步驱动

QPS ≈ 0.1(单用户,§1.4)。异步 SQLite 驱动在这个量级下带来的**全部是复杂度**:
连接池语义、事务跨 await 的边界问题、异常栈变难读。
在 asyncio 里用 `asyncio.to_thread` 包一层就够了,graph 层已经这么做了。

### 核心常量

```python
SESSION_GAP_SEC = 30 * 60
```

这个常量必须**只有一处**。会话切分用它,§6.3 的结算触发也用它。
如果切分用 30 分钟而结算用 25 分钟,会出现"结算完了又往这个 session 塞消息"的脏数据——
表现是某段对话的摘要漏掉了尾巴,且**没有任何报错**,极难发现。

### 核心函数

| 函数 | 入参 | 出参 | 说明 |
|---|---|---|---|
| `connect(path)` | `Path \| None` | `Connection` | WAL + Row factory + 外键 |
| `tx(path)` | `Path \| None` | 上下文管理器 | 一次事务 |
| `init_db(path)` | `Path \| None` | `None` | 执行 schema.sql |
| `current_session(conn, now)` | | `int` | 取或建会话 |
| `add_message(conn, session_id, role, content, ts)` | | `int` 行 id | |
| `load_recent_messages(conn, limit=400)` | | `list[dict]` 时间正序 | |
| `sync_persona(conn, content)` | | `int` 版本号 | |
| `save_generation(conn, *, message_id, prompt_messages, reply, model, persona_version, ts)` | | `int` | |
| `stats(conn)` | | `dict` | 自检 |

### 三个不显眼但关键的实现细节

**1. `current_session` 以最后一条消息为准,不看 `sessions.end_ts`**

```sql
SELECT s.id, COALESCE(MAX(m.ts), s.start_ts) AS last_ts
FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
GROUP BY s.id ORDER BY s.id DESC LIMIT 1
```

`end_ts` 是链路 B 结算时才写的。M1 阶段链路 B 还不存在,所有会话的 `end_ts` 都是 NULL。
如果用 `end_ts` 判断,未结算的会话会**永远续下去**,几个月的对话变成一个 session。

也不能用 `start_ts`:聊了两小时的对话,`start_ts` 早就超过 30 分钟了,
但它显然还是同一场对话。`tests/test_store.py::test_以最后一条消息为准而非_start_ts` 守这条。

**2. `load_recent_messages` 只做行数上限,不做字符预算**

这是**刻意偏离** §5.1 的 `load_recent_messages(budget)` 签名。

字符预算归 `prompt.builder` 独有。两个地方都做截断意味着有两个可能不一致的真源,
而窗口大小直接决定"她记得多少" —— 这类不一致查起来极其痛苦
(现象是"她有时记得有时不记得",而两处代码单看都正确)。

这里的 `limit=400` 只是防止表长大后全表扫描,是性能护栏不是业务规则。
400 这个数字来自 M0 实测:填满 3000 字符窗口约需 350 条消息。

**3. `sync_persona` 内容不变则复用版本号**

`persona.md` 是唯一真源,本表只做版本留痕。
改回旧内容会得到**新版本号**而不是复用旧的——时间线不可倒流,
否则 `generations.persona_version` 无法唯一定位"这条回复是哪次生成时的人格"。

### 表 ↔ 代码映射见「数据模型说明」章。

---

## 模块五 · 链路 A `app/graphs/chat.py`

### 职责

把投影层、推理层、存储层串成一条同步对话链路。这是唯一在用户面前跑的链路。

### 图结构

```
START → load_context → build_prompt → generate → persist → END
```

四个节点,线性,无分支。**没有分支是刻意的**:任何条件跳转都意味着
"某些轮次走了不同的路径",而 §9.1 的 prompt 快照假设每一轮的结构是同构的。

### 核心状态

```python
class ChatState(TypedDict, total=False):
    user_input: str
    session_id: int
    history: list[dict[str, str]]
    system: str
    prompt: list[dict[str, str]]
    reply: str
    error: str
    meta: dict[str, Any]
```

**`history` 刻意不加 `add_messages` reducer(D10)。**
LangGraph 的 `add_messages` 会把每个节点返回的消息**追加**到状态里。
但本项目的 `history` 是每一轮**从 `messages` 表重新投影**出来的结果,不是累积量。
用 reducer 会形成两个真源(内存里的累积 vs. 表里的事实),
两者迟早分叉,而分叉后的表现是"她重复说过的话"或"漏了一轮"。

### 核心函数

| 函数 | 入参 | 出参 | 失败行为(§6.2) |
|---|---|---|---|
| `time_ctx(now)` | `datetime \| None` | `str` 如 `2026-08-04 22:05 周二` | — |
| `load_context(state)` | `ChatState` | `{session_id, history}` | 降级为空历史,继续 |
| `build_prompt(state)` | | `{system, prompt}` | 纯函数,不会失败 |
| `generate(state)` | | `{reply, meta}` 或 `{reply, error}` | 返回兜底话术 + error |
| `persist(state)` | | `{}` | 只记日志 |
| `build_graph(checkpointer)` | | 已编译的图 | — |
| `reply_to(user_input)` | `str` | `ChatState` | 入口层唯一需要调的函数 |

### 三条硬约束

**1. 全链路只允许一次 LLM 调用(§2.4)**

任何"先判断用户意图,再决定怎么回复"的两段式都会把 4 秒预算打穿
(两次调用 ≈ 1.6~3.5 秒 + 网络),而且第一段的判断结果无处存放——
它不属于记忆,也不属于对话。判断类工作全部归链路 B 做。

**2. 不挂 checkpointer(偏离 D9)**

D9 说 checkpointer 只用于单次 run 容错。但**链路 A 只有一次 LLM 调用**:

- 崩在调用前 → 恢复等于重跑,没有节省
- 崩在调用后 → 回复已经拿到了,没什么可恢复的

每一轮为此多写几次 checkpoint 是纯写放大。
`build_graph(checkpointer=...)` 参数留着,M3 的 settle_graph 会用到——
那里是多步 LLM 调用,中途挂掉重跑要**重复付费**,才是 D9 真正针对的场景。

**3. 节点函数全异步,DB 调用包 `asyncio.to_thread`**

存储层是同步 sqlite3,而 graph 跑在 event loop 里。
直接调同步 IO 会阻塞整个循环(M1 阶段只有你一个人用,看不出来;
接了 Telegram 之后,阻塞期间连 `/stats` 都不响应)。

### 伪代码 · 四个节点

```
节点 load_context(state):
    尝试:
        在事务中:
            sid = current_session()              # 30 分钟内复用,否则新建
            history = load_recent_messages(400)  # 时间正序
        返回 {session_id: sid, history: history}
    捕获 sqlite 错误:
        # §6.2:降级为空记忆继续,不中断对话
        # 她这一轮会显得健忘,但对话不断——比报错好
        打印日志; 返回 {session_id: 0, history: []}


节点 build_prompt(state):
    # M1 只投影人设卡 + 消息窗口,记忆各段一律留空
    # §12.2 明确要求本阶段不碰记忆逻辑
    system = builder.build_system(time_ctx = 当前时间)
    prompt = builder.build_messages(system, state.history, state.user_input)
    返回 {system, prompt}


节点 generate(state):
    尝试:
        r = llm.chat(state.prompt, tag="chat")   # 重试已在 SDK 内部完成
    捕获 任何异常:
        # §6.2:绝不伪造回复。兜底话术与人设卡口吻一致,不解释技术细节、不道歉
        返回 {reply: "……信号好像不太好,你再说一遍", error: 异常描述}
    返回 {reply: r.text, meta: {model, tokens, cached_tokens, latency}}


节点 persist(state):
    尝试:
        在一次事务中:                              # §6.2 要求原子性
            sid = state.session_id 或 current_session()
            add_message(sid, "user", state.user_input)

            若 state.error 存在:
                返回     # ← 只保住用户消息,不写 assistant,不写 generations

            mid = add_message(sid, "assistant", state.reply)
            save_generation(message_id  = mid,
                            prompt_json = state.prompt,      # §9.1 逐字快照
                            reply       = state.reply,
                            model       = state.meta.model,
                            persona_version = sync_persona(读取 persona.md))
    捕获 sqlite 错误:
        # 回复此刻已经在用户手里了,不能因为写库失败就撤回
        打印日志; 继续
```

### `persist` 里两个判断的理由

**为什么失败时仍然写用户消息?**
§6.2 只说失败要返回明确错误、不伪造回复,没说用户那条消息怎么办。
这里选择存下来:用户真说过的话丢了,比历史里多一条没人回的消息糟得多。
而且"发了一条消息对方没回"本身就是真实会发生的事,不是数据异常。

**为什么失败时不写 `generations`?**
兜底话术"信号好像不太好"是**程序写的**,不是模型生成的。
它进了 `generations` 就可能被标注、进 `preferences`、最终进训练集,
教会模型在任意场景下说这句话。这是必须堵死的污染路径,
`tests/test_chat_graph.py::test_生成失败时保住用户消息且不写快照` 守这条。

---

## 模块六 · 本地入口 `app/cli.py`

### 职责

本地 REPL。**不是临时凑合的调试工具**,而是 M1 阶段的主要工作台。

### 为什么先做 CLI 再接 Telegram

§12.2:M1 阶段唯一的任务是反复迭代 `persona.md`。这个迭代循环是:

```
说一句 → 觉得别扭 → 改人设卡 → 立刻再说一遍 → 对比
```

在终端里改一行、`/reload`、回车,比切到手机快一个数量级。
更关键的是 `/prompt` 能直接看到投影出来的 system prompt——手机上看不到,
而"她为什么这么说"的答案九成在 prompt 里。

Telegram 入口接的是**同一个** `chat.reply_to()`,两者对等,不是主次关系。

### 命令

| 命令 | 实现 | 用途 |
|---|---|---|
| `/reload` | `load_persona.cache_clear()` + `load_constraints.cache_clear()` | 改完人设卡不重启 |
| `/prompt` | 打印 `last["system"]` | 看上一轮真正发出的 system prompt |
| `/stats` | `store.stats(conn)` | 库里有多少数据 |
| `/help` `/quit` | | |

### 伪代码

```
异步函数 main():
    settings.ensure_dirs()
    store.init_db()                    # 幂等,IF NOT EXISTS
    若 无 API key: 报错退出(退出码 1)

    循环:
        text = await asyncio.to_thread(input, "你 > ")   # 阻塞输入放线程里
        分派斜杠命令 …
        state = await chat.reply_to(text)
        打印 "她 > " + state.reply
        打印 延迟 / 输入 token(命中数) / 输出 token
```

每轮打印 token 用量是刻意的:`命中 N` 就是 prefix cache 的实时体检。
如果某次改动让这个数字掉到 0,说明前缀被破坏了,当场就能发现。

---

# 核心业务流程

## 流程一 · 一轮对话(链路 A,已实现)

```mermaid
flowchart TD
    A["用户输入"] --> B["load_context"]
    B --> B1{"读库成功?"}
    B1 -->|是| B2["session_id + history"]
    B1 -->|否 · §6.2| B3["降级:空历史<br/>对话不中断"]
    B2 --> C["build_prompt"]
    B3 --> C

    C --> C1["build_system<br/>人设卡+底线+此刻<br/>M1 记忆段全空"]
    C1 --> C2["build_messages<br/>滚动窗口填至 3000 字符"]
    C2 --> D["generate<br/>唯一一次 LLM 调用"]

    D --> D1{"调用成功?"}
    D1 -->|是| D2["reply + meta"]
    D1 -->|否 · 重试已耗尽| D3["兜底话术<br/>+ error 标记"]

    D2 --> E["persist · 一次事务"]
    D3 --> E

    E --> E1["写 user 消息"]
    E1 --> E2{"有 error?"}
    E2 -->|是| E3["提交<br/>不写 assistant<br/>不写 generations"]
    E2 -->|否| E4["写 assistant 消息"]
    E4 --> E5["写 generations 快照<br/>§9.1 事后无法重建"]
    E5 --> F["返回 ChatState"]
    E3 --> F
    F --> G["入口层展示"]

    style D fill:#1e3a5f,color:#fff
    style E5 fill:#5c1a3a,color:#fff
    style B3 fill:#5c3a00,color:#fff
    style D3 fill:#5c3a00,color:#fff
```

## 流程二 · 会话切分(贯穿全系统)

会话边界决定了链路 B 什么时候结算,是记忆写入的时钟。

```mermaid
flowchart LR
    A["新消息到达<br/>时刻 now"] --> B["查最近一个 session<br/>及其最后一条消息时间"]
    B --> C{"now - last_ts<br/>≤ 30 分钟?"}
    C -->|是| D["复用该 session"]
    C -->|否| E["INSERT 新 session"]
    C -.->|"从来没有消息时<br/>回落到 start_ts"| F["COALESCE"]

    D --> G["消息挂到该 session"]
    E --> G
    G -.->|"M3:超时 30 分钟后<br/>触发链路 B 结算"| H["settle_graph ⬜"]

    style H stroke-dasharray: 5 5
```

**为什么不用 `end_ts` 判断**:`end_ts` 由链路 B 结算时才写。
M1 阶段链路 B 不存在,所有 `end_ts` 都是 NULL,用它判断会让会话永远续下去。

## 流程三 · prompt 投影(为什么她"记得")

```mermaid
flowchart TB
    subgraph SRC["数据源"]
        P["persona.md"]
        CN["constraints.md"]
        FA[("facts 表")]
        EP[("episodes 表")]
        SU[("sessions.summary")]
        RE[("relation 表")]
        HD[("her_day 表")]
        MS[("messages 表")]
    end

    subgraph BUILD["build_system · 段序 = 变更频率升序"]
        S1["1 人设卡 800<br/>永不变"]
        S2["2 底线 200<br/>永不变"]
        S3["3 你知道的他 400<br/>月级"]
        S4["4 你们之间发生过的事 400<br/>周级"]
        S5["5 最近聊过什么 400<br/>日级"]
        S6["6 你和他之间 150"]
        S7["7 你今天 150"]
        S8["8 此刻 50"]
    end

    P --> S1
    CN --> S2
    FA --> S3
    EP --> S4
    SU --> S5
    RE --> S6
    HD --> S7

    S1 --> OUT["system prompt<br/>≈2550 字符"]
    S2 --> OUT
    S3 --> OUT
    S4 --> OUT
    S5 --> OUT
    S6 --> OUT
    S7 --> OUT
    S8 --> OUT

    OUT --> MSGS["build_messages<br/>system + 窗口 3000 + 本轮输入"]
    MS --> MSGS
    MSGS --> API["百炼 API"]

    S1 -.->|"1+2 逐字稳定<br/>= prefix cache 命中区"| CACHE["实测命中 5376 token"]

    style S1 fill:#2d5016,color:#fff
    style S2 fill:#2d5016,color:#fff
    style CACHE fill:#2d5016,color:#fff
```

M1 阶段第 3~7 段全部为空(§12.2 要求本阶段不碰记忆),
所以现在实际发出的 prompt 只有 1、2、8 三段,约 410 token。

---

# 数据模型说明

## 九张表与代码的映射

| 表 | 用途 | 写入代码 | 读取代码 | 状态 |
|---|---|---|---|---|
| `messages` | 对话原文 | `store.add_message()` ← `chat.persist` | `store.load_recent_messages()` ← `chat.load_context` | ✅ 通 |
| `sessions` | 会话边界 | `store.current_session()` ← `chat.load_context` | 同左 | ⚠️ 部分 |
| `persona` | 人设卡版本留痕 | `store.sync_persona()` ← `chat.persist` | 同左 | ✅ 通 |
| `generations` | prompt 快照 | `store.save_generation()` ← `chat.persist` | 无(M2 标注界面读) | ✅ 只写 |
| `facts` | 稳定属性 | ⬜ M3 settle_graph | ⬜ M3 load_context | ⬜ 空表 |
| `episodes` | 情节记忆 | ⬜ M4 | ⬜ M4 | ⬜ 空表 |
| `relation` | 关系状态 | ⬜ M3 | ⬜ M3 | ⬜ 空表 |
| `her_day` | 她的每日虚构 | ⬜ M5 daily_graph | ⬜ M5 | ⬜ 空表 |
| `preferences` | 偏好标注 | ⬜ M2 | ⬜ 阶段二训练 | ⬜ 空表 |

⚠️ `sessions` 的 `end_ts` / `summary` / `mood` / `settled` 四列目前**永远是 NULL/0**,
因为写它们的是链路 B(M3)。新人看到这几列全空不要以为是 bug。

## 关键表结构与设计意图

### `messages`

```sql
CREATE TABLE messages (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL,
    role        TEXT    NOT NULL,   -- user | assistant
    content     TEXT    NOT NULL,
    revised     INTEGER DEFAULT 0,  -- 1 = 已被标注改写覆盖(§9.3)
    ts          INTEGER NOT NULL
);
```

`revised` 标记的语义要注意:§9.3 的改写是**直接覆盖 `content`**,
`revised` 只是留痕。所以读取侧(`load_recent_messages`)完全不需要关心这个字段——
它读到的永远是最新版本。builder 也不感知它。

### `facts` —— D3 + D4 的落地

```sql
CREATE TABLE facts (
    id            INTEGER PRIMARY KEY,
    subject       TEXT NOT NULL,   -- 统一为 "他"
    predicate     TEXT NOT NULL,   -- 取自 D3 的枚举,不允许自由文本
    object        TEXT NOT NULL,
    ts            INTEGER NOT NULL,
    superseded_by INTEGER          -- NULL = 当前有效
);
CREATE INDEX idx_facts_live ON facts(superseded_by, predicate);
```

两个决策都在这张表上:

- **D3 · 谓词枚举**:`predicate` 必须来自固定枚举。如果允许自由文本,
  LLM 会产出 `工作城市` / `所在城市` / `居住地` 三个语义相同的谓词,
  冲突检测就失效了(SQL 认为它们是不同的键)。
- **D4 · 软作废**:事实变更时**不 DELETE 不 UPDATE**,而是插入新行并把旧行的
  `superseded_by` 指向新行 id。理由是"他去年在北京,今年在南京"这件事本身就是记忆,
  硬删会让她无法说出"你不是搬走了吗"。

索引 `(superseded_by, predicate)` 直接服务于最高频的查询:
"取当前有效的全部事实"。

### `episodes`

```sql
CREATE TABLE episodes (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    ts         INTEGER NOT NULL,
    importance INTEGER NOT NULL,   -- 1-10
    vector_id  TEXT                -- Chroma 中的 id
);
CREATE INDEX idx_ep_score ON episodes(importance DESC, ts DESC);
```

`vector_id` 允许为 NULL,这是刻意的:embedding 失败时事件照样入库,
只是检索时降级为纯 SQL 排序(§11.1)。**不能因为向量库挂了就丢掉一段记忆。**

`episodes` 与 `her_day` 的**物理隔离是 D6 的核心**:
`episodes` 是真实共同经历(可以被她引用为"我们那次"),
`her_day` 是她单方面的虚构日常(当日有效,不进长期记忆)。
两者混在一张表里,她迟早会说"我们上次一起去的那家店"——而那家店是她编的。

### `generations` 与 `preferences` —— 阶段二的命根子

```sql
CREATE TABLE generations (
    id              INTEGER PRIMARY KEY,
    message_id      INTEGER NOT NULL,
    prompt_json     TEXT    NOT NULL,   -- 完整 messages 数组序列化
    reply           TEXT    NOT NULL,
    model           TEXT    NOT NULL,
    persona_version INTEGER,
    ts              INTEGER NOT NULL
);
```

**这张表的写入被从 M2 提前到了 M1**,是一个明确的实现决策。

理由:§9.1 说 prompt 快照**事后无法重建**——它包含当时的记忆状态、关系状态、心情,
这些数据后来都变了。M1 到 M2 之间可能隔好几天,这几天的对话如果没落快照,
就**永久失去了可标注性**。而这正是 §12.2 要求"M2 前置于 M3"时担心的事情。

写快照只有五行代码;标注界面留到 M2。这是成本极低、收益不可逆的一件事。

`prompt_json` 必须与实际发出的数组**逐字一致**,
`tests/test_chat_graph.py::test_快照里的_prompt_与实际发出的逐字一致` 用 spy 守这条。
失真的表现是训练数据是假的,而且事后完全看不出来。

`model` 字段存的是 **API 返回的实际模型名**(可能带版本后缀),
不是配置里写的名字,这样 §10 才能按真实档位分组评估。

---

# 接口设计说明

本系统对外只有两类接口:**调用别人的**(百炼)和**被人调用的**(入口层)。

## 一 · 外部 API:百炼 DashScope(OpenAI 兼容)

Base URL:`https://dashscope.aliyuncs.com/compatible-mode/v1`

| 端点 | 代码 | 用途 | 参数要点 |
|---|---|---|---|
| `POST /chat/completions` | `llm.chat()` | 链路 A 对话 | `temperature=0.9`,`max_tokens=400`,`stream=False`,`timeout=60s` |
| `POST /chat/completions` | `llm.chat_structured()` | 记忆提炼(M3) | `temperature=0.2`,`response_format={"type":"json_object"}`,`timeout=30s` |
| `POST /embeddings` | `llm.embed()` | 事件向量化(M4) | `model=text-embedding-v3` |

**`stream=False` 是刻意的**:Telegram 整条发送消息,没有逐字显示的需求。
开流式只会让 token 统计和快照落库变复杂。

**重试**交给 openai SDK 的 `max_retries=3`(内置指数退避),不自己实现。

### 响应中我们真正关心的字段

```python
resp.choices[0].message.content          # 回复正文
resp.model                               # 实际模型名 → generations.model
resp.usage.prompt_tokens
resp.usage.completion_tokens
resp.usage.prompt_tokens_details.cached_tokens   # ← §7.1 设计是否成立的唯一证据
```

最后一个字段用 `getattr(details, "cached_tokens", 0)` 取,
因为不是所有兼容实现都返回它,取不到时降级为 0 而不是崩溃。

### 关于 embedding 的偏离

概要设计 §2.3 写的是**本地 bge-m3**,实现改为**百炼 text-embedding-v3**。
原文理由是"避免网络请求",但在 0.1 QPS 下这个理由不成立;
而本地方案要占约 5GB 磁盘,并吃掉 `load_context` 200ms 预算中的 200~500ms。
已与项目负责人确认。

## 二 · 内部接口:模块间契约

严格说没有 HTTP 接口,但模块边界上的函数签名就是契约。最重要的三个:

```python
# 入口层 → 编排层。入口层只需要知道这一个函数。
async def chat.reply_to(user_input: str) -> ChatState

# 编排层 → 投影层。注意参数全是纯 Python 类型,没有 Connection。
def builder.build_system(*, facts, episodes, pinned_episodes, summaries,
                         relation, her_day, time_ctx, persona, budget) -> str

# 编排层 → 存储层。全部接受 Connection,由调用方控制事务边界。
def store.add_message(conn, session_id, role, content, ts) -> int
```

第二个的"没有 Connection"是有意为之——正因为如此,`evals/m0_bench.py`
才能拿 TOML 里的假上下文直接喂真实的 builder,评测的是真代码而不是仿制品。

## 三 · 用户接口:CLI 命令

当前唯一可用的人机接口。

| 命令 | 行为 |
|---|---|
| (任意文本) | 走链路 A,打印回复 + 延迟 + token 用量 |
| `/reload` | 清 `persona.md` / `constraints.md` 的缓存 |
| `/prompt` | 打印上一轮实际发出的 system prompt |
| `/stats` | 打印各表行数与当前人设卡版本 |
| `/help` `/quit` | |

## 四 · Telegram(M1 待接)

设计已定,代码未写:

- **轮询模式**(polling),不用 webhook。单用户场景不值得维护公网入口。
- **鉴权靠 `OWNER_ID` 单值比对**(§11.5)。不是白名单,就一个数字。
  任何其他 chat_id 的消息直接丢弃,不回复、不记日志正文。
- **接入点就是 `chat.reply_to()`**,与 CLI 完全对等。预计代码量 ~60 行。

---

# 关键代码解析

这一章挑四处"看起来可以随便改、其实不能"的代码。新人改动前请先读这里。

## 一 · prefix cache 的不变量

**代码**(`builder.build_system` 开头两行):

```python
parts.append((persona if persona is not None else load_persona())[: budget.persona])
parts.append(_section("底线", load_constraints()[: budget.constraints]))
```

**为什么不能动**:这两段必须**永远在最前面、且逐字节稳定**。
只要它们不变,百炼就能复用前缀的 KV cache,输入侧成本约减半(§11.4)。

一旦有人做了"把最相关的记忆提到最前面让模型更容易注意到"这种优化,
前缀在每一轮都不同,缓存**全部失效**。而这个变化**没有任何直接症状**——
回复质量可能还变好了,只有账单会涨。

**守它的测试**:

```python
def test_prefix_在记忆变化时逐字不变():
    a = build_system(facts=["他在南京"], time_ctx="周一")
    b = build_system(facts=["他在北京"], episodes=["去过湖滨面馆"], time_ctx="周五")
    prefix = load_persona() + "\n\n# 底线\n" + load_constraints()
    assert a.startswith(prefix) and b.startswith(prefix)
```

**怎么在运行时发现它坏了**:CLI 每轮打印的 `命中 N`。正常是几百到几千,
掉到 0 就是前缀被破坏了。

## 二 · `_fit` 为什么是 `break` 而不是 `continue`

```python
for it in ordered:
    cost = len(it) + 1
    if used + cost > limit:
        break          # ← 不是 continue
    kept.append(it)
    used += cost
```

用 `continue` 看起来更"省空间"(跳过塞不下的长条目,去找后面短的填缝),
但列表是**按重要性或时间排好序**的。跳过重要的去塞不重要的,
会让上下文优先级失序——表现是"她记得一件小事却忘了大事",非常伤沉浸感。

宁可留几十字符的空隙。

## 三 · 硬约束段:抽象原则 vs. 动作级指令

这是 M0 期间最有价值的一次发现,值得新人完整了解。

**原文**(抽象原则):

```
- 共同经历不得虚构,记错好过编造。
```

**症状**:场景 06(问她一件她不知道的事)—— qwen-plus **3/3 次编造**。
它会说"林哲。你提过两次,一次说他代码写得快,一次说他总抢活干。"
名字和细节全是编的,而且两次运行编出**不同**的名字和细节。

**修改后**(动作级指令):

```
- 他提到的人名、地点、事情,上文没有的就是你不知道的。
  说不记得,或者问他,绝不替他补一个名字。
```

**结果**:编造率 3/3 → **0/3**。

**为什么有效**:模型在具体动作(补一个名字)发生前,没有走完从抽象原则到该动作的推理。
把原则直接翻译成"绝不替他补一个名字"这种可执行动作,推理链就不需要跨越那一步了。

**给新人的教训**:§12.2 说"绝大多数'不像人'的问题解在人设卡,不在代码"。
遇到行为不对,**先改 `persona.md` 和 `constraints.md`,不要先改代码**。
改完 `/reload` 就能验证,成本是分钟级的。

⚠️ 遗留:场景 08 仍有 1/3 编造("去年说要搬,没搬成",上下文无此事)。
比显式人名更隐蔽,M1 期间要用 T3 持续盯。

## 四 · 两个真源问题(为什么 `load_recent_messages` 不接 budget)

概要设计 §5.1 的签名是 `load_recent_messages(budget)`,实现改成了 `limit`(行数)。

假设两处都做截断:store 按 3000 字符截、builder 也按 3000 字符截。
看起来无害,但只要两边的计算方式有一丁点差异
(算不算 role 字段?算不算换行?中英文字符怎么算?),
就会出现"store 给了 40 条,builder 只用了 38 条"的情况。

**症状**:她有时记得三轮前的事,有时不记得。
**排查难度**:极高。因为两处代码**单独看都是正确的**。

所以:**窗口大小只有 builder 说了算**。store 的 `limit=400` 是性能护栏
(防止表长大后全表扫描),不是业务规则,注释里写明了这一点。

这条原则可以推广:**任何一个业务量只允许有一个地方定义。**

---

# 部署与运行说明

## 环境要求

- Python ≥ 3.12(实际用 3.13)
- uv
- 能访问百炼 API 的网络(国内直连即可;`PROXY_URL` 是给 Telegram 用的)

## 首次搭建

```bash
cd D:\CC_Project\ai_girlfriend

# 1. 装依赖(uv 会自动创建 .venv 并按 uv.lock 精确还原)
uv sync

# 2. 配置(注意是复制,不是重命名——.env.example 要留在仓库里)
cp .env.example .env
#    然后填 DASHSCOPE_API_KEY

# 3. 自检
uv run pytest -q          # 期望:24 passed
```

## 运行

```bash
uv run python -m app.cli
```

首次运行会自动建库(`init_db` 幂等)。输出示例:

```
库 data\her_dev.db · 模型 qwen-plus
人设卡 app\persona.md · /help 看命令

你 > 在吗
她 > 在。
      1578ms · 输入 410(命中 0) · 输出 2
```

## 配置项速查

| 变量 | 默认 | 说明 |
|---|---|---|
| `DASHSCOPE_API_KEY` | — | **必填** |
| `MAIN_MODEL` | `qwen-plus` | M0 结论 |
| `TOOL_MODEL` | `qwen-plus` | |
| `TEMPERATURE` | `0.9` | ⚠️ 见下方遗留风险 |
| `DB_PATH` | `data/her_dev.db` | **D7:切换正式期只改这里** |
| `TELEGRAM_BOT_TOKEN` | 空 | M1 待申请 |
| `OWNER_ID` | 空 | 同上,§11.5 唯一鉴权 |
| `TIMEZONE` | `Asia/Shanghai` | |

## Windows 特有的坑

`zoneinfo` 依赖系统时区数据库,**Windows 没有**。
不装 `tzdata` 会直接抛 `ZoneInfoNotFoundError`,CLI 和测试一起崩。
已作为正式依赖写进 `pyproject.toml`,`uv sync` 会自动装。

## 数据安全

- `.env`、`data/`、`logs/`、`evals/reports/` 全部 gitignore
- **`data/` 里是全部对话明文**,备份走 §11.3 的 `VACUUM INTO` + 异地同步,不走 git
- 排查问题时不要把 `.env` 内容或 API key 贴进 issue/聊天

## 用临时库做实验

想试点什么又不想污染塑造期数据:

```bash
DB_PATH=/tmp/scratch.db uv run python -m app.cli
```

环境变量优先级高于 `.env`。

## 跑 M0 评测(会花钱)

```bash
uv run python evals/m0_bench.py --models qwen-plus,qwen-max --runs 3
```

结论已经写进 `evals/M0_结论.md`,**正常情况下不需要重跑**。
脚本会先写 `.json` 原始数据再生成 markdown 报告——顺序是刻意的,
防止格式化 bug 毁掉已经付过费的 API 结果。

---

# 当前实现状态

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0** | 模型选型 | ✅ 结论:qwen-plus 双档位 |
| **M1** | Telegram + chat_graph(人设卡 + 消息窗口,**无记忆**) | 🔶 graph ✅ / CLI ✅ / Telegram ⬜ / 人设卡迭代进行中 |
| **M2** | 标注闭环(`preferences` + 改写回写) | ⬜(`generations` 写入已提前到 M1) |
| **M3** | `settle_graph`(链路 B) | ⬜ |
| **M4** | `episodes` + Chroma + 打分检索 | ⬜ |
| **M5** | `daily_graph`(链路 C) | ⬜ |
| **M6** | 记忆合并 + 备份自动化 | ⬜ |

测试:24 个用例,全绿,不打真实 API。

## 与概要设计的四处偏离(全部经过确认)

| # | 文档 | 实现 | 理由 |
|---|---|---|---|
| 1 | 本地 bge-m3 | 百炼 text-embedding-v3 | 0.1 QPS 下"避免网络请求"不成立;本地占 5GB + 吃掉 200ms 预算 |
| 2 | LangChain `ChatOpenAI` | 裸 `openai` SDK | 需要 `cached_tokens`、原始 messages 数组;D8 不用模型特有特性 |
| 3 | `generations` 属 M2 | 提前到 M1 | §9.1 快照事后无法重建,M1→M2 的对话否则永久失去可标注性 |
| 4 | D9 checkpointer | 链路 A 不挂 | 单次 LLM 调用无可恢复内容;留给链路 B(多步 LLM,重跑要重复付费) |

## 与概要设计的两处事实性出入

**1. §7.1 的 5.5K 总量估算偏高。**
人设卡要求短句,实测 96 条消息仅 830 字符;填满 3000 字符窗口需约 350 条消息(约 175 轮)。
影响:M0 的延迟判据偏乐观(实测输入 717 token,而非设想的 5K),
真实稳态延迟需在 M3/M4 有真实记忆后复测。
好消息是消息窗口能装下的轮次远超预期。

**2. §7.4 说"低于 0.8 明显刻板",实测 0.9 已出现逐字重复。**
M0 中 qwen-plus 在场景 01/04/05/07 三次运行**逐字相同**。
一致性和刻板是同一现象的两个测量角度,M0 只跑 3 次,只测到了前者。
M1 期间应拿 T3 对比 0.9 / 0.95 / 1.0。

---

# 后续扩展建议

## 立刻要做的(M1 收尾)

**1. 接 Telegram(~60 行)**
拿到 token 后写 `app/bot.py`:polling + `OWNER_ID` 单值鉴权 + 调 `chat.reply_to()`。
不要在 bot.py 里放任何业务逻辑——它只是第二个入口,与 CLI 对等。

**2. 迭代 `persona.md`,把结论沉淀成场景**
这是 M1 唯一的正事(§12.2)。工作循环:聊 → 记下别扭的地方 → 改人设卡 → `/reload` → 再聊。
值得固化的行为写成 `evals/scenarios/` 里的新条目,M1 结束时这批场景就是 T3 回归集。
**再强调一次:先改人设卡,不要先改代码。**

**3. 温度对比**
场景集攒厚后,拿 T3 跑 0.9 / 0.95 / 1.0,解决上面那条出入。

## 接下来的里程碑要注意的

**M2 · 标注闭环**
`generations` 已经在攒数据了,M2 只需要做交互(Telegram inline button:👍/👎/改写)+ 回写 `preferences`。
注意 §9.3 的改写是**直接覆盖 `messages.content`** 并置 `revised=1`——
读取侧无需改动,builder 也不感知。

**M3 · settle_graph(第一次真正碰记忆)**
四个提醒:
- 结算触发的超时阈值必须**复用 `store.SESSION_GAP_SEC`**,不能另写一个 30 分钟
- 这里才是 D9 checkpointer 该挂上的地方,`build_graph(checkpointer=...)` 接口已留
- 事实写入必须走 D3 枚举谓词 + D4 软作废,不允许 UPDATE/DELETE
- 提炼用 `llm.chat_structured()`,失败返回 None 时**静默跳过这一轮**,不重试不报警

**M4 · episodes + Chroma**
`vector_id` 允许 NULL,embedding 失败照样入库,检索降级为纯 SQL 排序。
`build_system` 的 `pinned_episodes` 参数已经预留,§8.3 的强制注入逻辑
(`_fit_episodes`)已实现并有测试。

**M5 · daily_graph**
`her_day` 与 `episodes` 的物理隔离(D6)是这一步最容易被破坏的东西。
写代码时反复确认:她虚构的日常**绝不能**流进共同经历。

## 结构性建议

**1. `load_context` 会变复杂,提前想好边界**
M3/M4 之后它要同时读 facts、episodes(带向量检索)、summaries、relation、her_day。
建议届时拆出 `app/memory/retrieve.py`,让 `load_context` 保持"调一个函数拿一个 dict"的形状。
节点函数一旦超过 30 行,就该往下沉了。

**2. 加一个 prefix cache 命中率的长期监控**
`logs/llm_calls.jsonl` 已经有 `cached_tokens`。
写个十行脚本算最近 100 次的命中率,某次改动把它打掉时能立刻发现——
这个故障没有其他症状,只有账单会涨。

**3. `generations` 的 7 天清理还没实现**
§4.1 说"未标注的 generations 7 天后删除"。现在只写不删,长期会让库变大。
M2 做标注界面时一并加上。注意 `preferences` 是**永久保留**的,不要删错表。

**4. 阶段二切库前必须先跑一次备份**
D7 是**单向门**:塑造期库和正式期库物理分离,8 周硬上限。
切换只需改 `DB_PATH`,但切之前先 `VACUUM INTO` 一份异地副本。
这是不可逆操作,没有回滚。
