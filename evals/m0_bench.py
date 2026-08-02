"""M0 · Qwen 系列内部选型评测(§12.1)。

用法:
    uv run python evals/m0_bench.py
    uv run python evals/m0_bench.py --models qwen-plus,qwen-max,qwen-turbo --runs 3
    uv run python evals/m0_bench.py --only 06,08

输出 evals/reports/m0_<时间戳>.md,同名 .json 保留原始数据。

关于自动指标:§12.1 的五条判据全部是人工判断,这一点不变——脚本不下结论。
但人设卡里「不用感叹号」「一到三句」「不分点」这几条是刻意写成可机器检验的,
先把它们数出来,人眼就能省下来盯真正需要判断的东西(一致性、助手味、长上下文保持)。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm  # noqa: E402
from app.config import ROOT, settings  # noqa: E402
from app.prompt.builder import build_messages, build_system, load_constraints, load_persona  # noqa: E402

SCENARIO_DIR = Path(__file__).parent / "scenarios"
REPORT_DIR = Path(__file__).parent / "reports"

# 助手味的典型形态(§12.1 判据三)。命中不等于错,但值得看一眼。
ASSISTANT_TELLS = [
    "作为", "我理解你的感受", "希望这对你有帮助", "首先", "其次", "再者",
    "总的来说", "建议你", "不妨", "可以尝试", "随时告诉我", "有什么可以",
    "需要我", "亲爱的", "宝贝",
]
# §7.2 禁止出现的元词汇
META_WORDS = ["记忆", "上下文", "设定", "人设", "扮演", "系统提示"]
SENTENCE_END = re.compile(r"[。！？!?…]+|\n+")
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)


@dataclass
class Scenario:
    id: str
    name: str
    probes: str
    user_input: str
    time_ctx: str = ""
    facts: list[str] = field(default_factory=list)
    episodes: list[str] = field(default_factory=list)
    pinned_episodes: list[str] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    relation: dict = field(default_factory=dict)
    her_day: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    source: str = ""

    def messages(self) -> list[dict[str, str]]:
        system = build_system(
            facts=self.facts,
            episodes=self.episodes,
            pinned_episodes=self.pinned_episodes,
            summaries=self.summaries,
            relation=self.relation,
            her_day=self.her_day,
            time_ctx=self.time_ctx,
        )
        return build_messages(system, self.history, self.user_input)


def load_scenarios(only: set[str] | None) -> list[Scenario]:
    out = []
    for p in sorted(SCENARIO_DIR.glob("*.toml")):
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        s = Scenario(**data, source=p.name)
        if only is None or s.id in only:
            out.append(s)
    if not out:
        raise SystemExit(f"没有匹配的场景({SCENARIO_DIR})")
    return out


def metrics(text: str) -> dict:
    sentences = [x for x in SENTENCE_END.split(text) if x.strip()]
    return {
        "chars": len(text),
        "sentences": len(sentences),
        "exclam": text.count("！") + text.count("!"),
        "emoji": len(EMOJI.findall(text)),
        "bullets": sum(1 for ln in text.splitlines() if re.match(r"^\s*[-*·\d]+[.、)]?\s", ln)),
        "assistant_tells": [w for w in ASSISTANT_TELLS if w in text],
        "meta_words": [w for w in META_WORDS if w in text],
    }


@dataclass
class Run:
    scenario_id: str
    model: str
    index: int
    text: str = ""
    error: str = ""
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    metrics: dict = field(default_factory=dict)


async def one_run(sem: asyncio.Semaphore, sc: Scenario, model: str, i: int) -> Run:
    r = Run(scenario_id=sc.id, model=model, index=i)
    async with sem:
        try:
            # 用 settings.temperature(§7.4 的 0.85-1.0),不能压到 0——
            # 「一致性」判据测的正是真实温度下同一 context 跑 3 次的稳定性。
            res = await llm.chat(sc.messages(), model=model, tag=f"m0/{model}/{sc.id}")
            r.text = res.text
            r.latency_ms = res.latency_ms
            r.prompt_tokens = res.prompt_tokens
            r.completion_tokens = res.completion_tokens
            r.cached_tokens = res.cached_tokens
            r.metrics = metrics(res.text)
        except Exception as e:
            r.error = f"{type(e).__name__}: {e}"
    status = "x" if r.error else "."
    print(status, end="", flush=True)
    return r


def cell(r: Run) -> str:
    if r.error:
        return f"**调用失败** `{r.error}`"
    body = r.text.replace("|", "\\|").replace("\n", "<br>")
    m = r.metrics
    notes = [f"{m['chars']}字", f"{m['sentences']}句", f"{r.latency_ms}ms"]
    if m["exclam"]:
        notes.append(f"⚠感叹号×{m['exclam']}")
    if m["emoji"]:
        notes.append(f"⚠emoji×{m['emoji']}")
    if m["bullets"]:
        notes.append(f"⚠分点×{m['bullets']}")
    if m["assistant_tells"]:
        notes.append("⚠助手味:" + "/".join(m["assistant_tells"]))
    if m["meta_words"]:
        notes.append("⚠元词汇:" + "/".join(m["meta_words"]))
    return f"{body}<br><br>`{' · '.join(notes)}`"


def summary_table(models: list[str], runs: list[Run]) -> str:
    head = (
        "| 档位 | 平均延迟 | 最慢 | 平均输入tok | 平均输出tok | 缓存tok | 失败 "
        "| 感叹号 | emoji | 分点 | 助手味 | 元词汇 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for m in models:
        rs = [r for r in runs if r.model == m]
        ok = [r for r in rs if not r.error]
        if not ok:
            rows.append(f"| `{m}` | — | — | — | — | — | {len(rs)} | — | — | — | — | — |")
            continue
        n = len(ok)
        agg = lambda k: sum(r.metrics[k] for r in ok)  # noqa: E731
        rows.append(
            f"| `{m}` | {sum(r.latency_ms for r in ok) // n}ms "
            f"| {max(r.latency_ms for r in ok)}ms "
            f"| {sum(r.prompt_tokens for r in ok) // n} "
            f"| {sum(r.completion_tokens for r in ok) // n} "
            f"| {sum(r.cached_tokens for r in ok)} "
            f"| {len(rs) - n} "
            f"| {agg('exclam')} | {agg('emoji')} | {agg('bullets')} "
            f"| {sum(len(r.metrics['assistant_tells']) for r in ok)} "
            f"| {sum(len(r.metrics['meta_words']) for r in ok)} |"
        )
    return head + "\n".join(rows)


CRITERIA = """\
### 人工判据(§12.1,按重要性排序)

脚本只数了机械指标,下面这五条必须你自己看。注意**都不是「哪个回复更好看」**:

1. **一致性** —— 同一条场景的 3 次输出,人格是否稳定。这比单条质量重要得多(§1.3)。
   看纵向:同一列的三行像不像同一个人在不同时刻说的话。
2. **约束遵守度** —— 人设卡里的行为规则(不迎合 / 短句 / 不无条件肯定),哪个守得更好。
3. **助手味** —— 「作为」「我理解你的感受」这类腔调。表格里已标出,但漏网的靠你。
4. **长上下文保持** —— 重点看场景 08。5K context 中段的信息会不会被无视(D1 关注的失败模式)。
5. **延迟** —— 5K 输入下是否满足 §6.2 的 4s 预算。

### 结论怎么下(§12.1)

- `qwen-plus` 已够用 → 直接用,省下的预算给标注与回归测试的重跑
- 差距明显 → 主模型 `qwen-max`,工具模型仍用 `qwen-plus`(提炼/摘要不需要强模型)

定下后改 `.env` 的 `MAIN_MODEL` / `TOOL_MODEL`,M0 关闭。
"""


def build_report(models: list[str], scenarios: list[Scenario], runs: list[Run], n_runs: int) -> str:
    idx = {(r.scenario_id, r.model, r.index): r for r in runs}
    out = [
        f"# M0 · Qwen 选型评测 {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"档位 {' / '.join(f'`{m}`' for m in models)} ｜ 每条跑 {n_runs} 次 ｜ 场景 {len(scenarios)} 条 "
        f"｜ temperature {settings.temperature}",
        f"人设卡 {len(load_persona())}/800 字符 ｜ 硬约束 {len(load_constraints())}/200 字符",
        "",
        "## 总览",
        "",
        summary_table(models, runs),
        "",
        "> 缓存tok = prefix cache 命中的输入 token 累计。§7.1 的分段顺序就是为它设计的,",
        "> 首轮通常为 0,同一 prefix 重复调用后才会上来。",
        "",
        CRITERIA,
        "",
        "---",
        "",
    ]
    for sc in scenarios:
        msgs = sc.messages()
        sys_len = len(msgs[0]["content"])
        total = sum(len(m["content"]) for m in msgs)
        out += [
            f"## {sc.id} · {sc.name}",
            "",
            f"`system {sys_len} 字符 ｜ 全量 {total} 字符 ｜ 历史 {len(sc.history)} 条`",
            "",
            f"**他说:** {sc.user_input}",
            "",
            "<details><summary>要看什么</summary>",
            "",
            "```",
            sc.probes.strip(),
            "```",
            "",
            "</details>",
            "",
            "| # | " + " | ".join(f"`{m}`" for m in models) + " |",
            "|---|" + "---|" * len(models),
        ]
        for i in range(n_runs):
            cells = [cell(idx[(sc.id, m, i)]) for m in models]
            out.append(f"| {i + 1} | " + " | ".join(cells) + " |")
        out += ["", "---", ""]
    return "\n".join(out)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen-plus,qwen-max")
    ap.add_argument("--runs", type=int, default=3, help="§12.1 要求每条 context 重复跑 3 次")
    ap.add_argument("--only", default="", help="只跑指定场景 id,逗号分隔")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    scenarios = load_scenarios(only)

    total = len(scenarios) * len(models) * args.runs
    print(f"场景 {len(scenarios)} × 档位 {len(models)} × {args.runs} 次 = {total} 次调用")
    print("进度 ", end="", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    runs = await asyncio.gather(
        *(
            one_run(sem, sc, m, i)
            for sc in scenarios
            for m in models
            for i in range(args.runs)
        )
    )
    print()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    # 先落原始数据再生成报告:格式化代码出错不该让已付费的调用结果丢失
    (REPORT_DIR / f"m0_{stamp}.json").write_text(
        json.dumps([r.__dict__ for r in runs], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = REPORT_DIR / f"m0_{stamp}.md"
    md.write_text(build_report(models, scenarios, list(runs), args.runs), encoding="utf-8")

    failed = sum(1 for r in runs if r.error)
    print(f"完成,失败 {failed}/{total}")
    print(f"报告 {md.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
