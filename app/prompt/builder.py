"""投影 → system prompt(§7)。

这是全项目唯一一处写错会静默污染下游数据的地方:拼出的 prompt 会原样落进
generations.prompt_json,再进 preferences,最终成为阶段二的训练集。

五条不可动摇的约束:
  1. 段序按变更频率从低到高(§7.1),这是 prefix cache 的全部收益来源,
     任何"把相关记忆提前"的优化都会让缓存全失效。
  2. 空段整段省略,不输出"(无)"——否则模型会注意到空位并可能提及,
     正好撞 §7.2 禁止的元词汇。
  3. 超预算时丢弃整条,不切句子中间。半截事实比没有更糟,模型会顺着编。
  4. 段标题不用元词汇(记忆/上下文/设定)。她说出来的词大多来自 system prompt。
  5. 事件段:§8.3 的强制注入优先占预算,剩余额度才轮到打分 top-k。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import ROOT, settings

TEMPLATES = Path(__file__).parent / "templates"


@dataclass(frozen=True, slots=True)
class Budget:
    """§7.1 各段字符上限。合计 2550 + 消息原文 3000。

    每段必须有硬上限并在超限时截断,否则数月后必然撞模型上下文上限而报错。
    """

    persona: int = 800
    constraints: int = 200
    facts: int = 400
    episodes: int = 400
    summaries: int = 400
    relation: int = 150
    her_day: int = 150
    time_ctx: int = 50
    messages: int = 3000


BUDGET = Budget()


@lru_cache(maxsize=1)
def load_persona() -> str:
    return settings.resolve(settings.persona_path).read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def load_constraints() -> str:
    return (TEMPLATES / "constraints.md").read_text(encoding="utf-8").strip()


def _fit(items: list[str], limit: int, *, keep: str = "tail") -> list[str]:
    """按整条丢弃,填至 limit 字符为止。

    keep="tail" 保留列表末尾(通常是较新的);"head" 保留开头(通常是排序更靠前的)。
    绝不做字符串中段截断——见模块注释第 3 条。
    """
    ordered = list(reversed(items)) if keep == "tail" else list(items)
    used, kept = 0, []
    for it in ordered:
        cost = len(it) + 1  # +1 为换行
        if used + cost > limit:
            break
        kept.append(it)
        used += cost
    return list(reversed(kept)) if keep == "tail" else kept


def _section(title: str, body: str) -> str:
    return f"# {title}\n{body}"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {it}" for it in items)


def _fit_episodes(
    pinned: list[str], ranked: list[str], limit: int
) -> list[str]:
    """§8.3:importance>=8 且 30 天内的事件无条件注入,不参与排序竞争。

    强制注入先占预算(自身超限时按传入顺序保留靠前的),剩余额度才给打分 top-k。
    """
    kept = _fit(pinned, limit, keep="head")
    used = sum(len(x) + 1 for x in kept)
    return kept + _fit(ranked, limit - used, keep="head")


def build_system(
    *,
    facts: list[str] | None = None,
    episodes: list[str] | None = None,
    pinned_episodes: list[str] | None = None,
    summaries: list[str] | None = None,
    relation: dict[str, Any] | None = None,
    her_day: dict[str, Any] | None = None,
    time_ctx: str = "",
    persona: str | None = None,
    budget: Budget = BUDGET,
) -> str:
    """按 §7.1 的段序拼装 system prompt。空段整段省略。"""
    parts: list[str] = []

    # 1-2 段变更频率为「手工 / 永不」,是 prefix cache 命中的那一截,必须最先且逐字稳定
    parts.append((persona if persona is not None else load_persona())[: budget.persona])
    parts.append(_section("底线", load_constraints()[: budget.constraints]))

    # 3 事实:全量取有效项,超预算按时间砍旧(§4.3)
    if kept := _fit(facts or [], budget.facts, keep="tail"):
        parts.append(_section("你知道的他", _bullets(kept)))

    # 4 事件:强制注入优先(§8.3),剩余给打分 top-k
    if kept := _fit_episodes(pinned_episodes or [], episodes or [], budget.episodes):
        parts.append(_section("你们之间发生过的事", _bullets(kept)))

    # 5 摘要:取最近 N 条(调用方已限 3 条,这里只兜字符预算)
    if kept := _fit(summaries or [], budget.summaries, keep="tail"):
        parts.append(_section("最近聊过什么", _bullets(kept)))

    # 6 关系状态:current_mood + open_threads(D5 已去掉 intimacy 自评字段)
    if relation:
        lines = []
        if mood := (relation.get("current_mood") or "").strip():
            lines.append(f"你现在的心情:{mood}")
        if threads := (relation.get("open_threads") or "").strip():
            lines.append("还没聊完的事:")
            lines += [f"- {t.strip()}" for t in threads.splitlines() if t.strip()]
        if lines:
            parts.append(_section("你和他之间", "\n".join(lines)[: budget.relation]))

    # 7 她当日状态:虚构内容,当日有效(D6)
    if her_day:
        lines = [
            f"{label}:{v.strip()}"
            for label, key in (("安排", "schedule"), ("心情", "mood"), ("发生的事", "events"))
            if (v := (her_day.get(key) or ""))
        ]
        if lines:
            parts.append(_section("你今天", "\n".join(lines)[: budget.her_day]))

    # 8 时间
    if time_ctx:
        parts.append(_section("此刻", time_ctx[: budget.time_ctx]))

    return "\n\n".join(parts)


def build_messages(
    system: str,
    history: list[dict[str, str]],
    user_input: str,
    *,
    budget: Budget = BUDGET,
) -> list[dict[str, str]]:
    """§7.3 消息数组。history 为时间正序,滚动窗口从新往旧填至预算。

    history 中被标注改写覆盖的消息应由 store 层取改写后内容(§9.3),
    builder 不感知 revised 标记。
    """
    window: list[dict[str, str]] = []
    used = 0
    for msg in reversed(history):
        cost = len(msg["content"])
        if used + cost > budget.messages:
            break
        window.append(msg)
        used += cost
    window.reverse()

    return [
        {"role": "system", "content": system},
        *window,
        {"role": "user", "content": user_input},
    ]


def relative_path(p: Path) -> str:
    """日志/报告里显示相对项目根的路径。"""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
