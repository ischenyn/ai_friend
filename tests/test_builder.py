"""builder 的约束回归。这些约束退化时肉眼看不出来,只能靠测试钉住。"""

from app.prompt import builder
from app.prompt.builder import Budget, build_messages, build_system


def test_空段整段省略():
    """M1 阶段没有任何记忆。不能输出"你知道的他:(无)"——见模块注释第 2 条。"""
    s = build_system(persona="P")
    assert "你知道的他" not in s
    assert "你们之间发生过的事" not in s
    assert "最近聊过什么" not in s
    assert "你和他之间" not in s
    assert "你今天" not in s


def test_段序按变更频率从低到高():
    """§7.1 的顺序是 prefix cache 的全部收益来源,不能被重排。"""
    s = build_system(
        persona="P",
        facts=["职业: 后端"],
        episodes=["上周去了海边"],
        summaries=["聊了换工作"],
        relation={"current_mood": "还行", "open_threads": "换工作没聊完"},
        her_day={"schedule": "交稿", "mood": "累"},
        time_ctx="周三 23:40",
    )
    titles = ["# 底线", "# 你知道的他", "# 你们之间发生过的事", "# 最近聊过什么", "# 你和他之间", "# 你今天", "# 此刻"]
    positions = [s.index(t) for t in titles]
    assert positions == sorted(positions)
    assert s.startswith("P")


def test_prefix_在记忆变化时逐字不变():
    """人设卡 + 底线这一截必须与记忆状态无关,否则 prefix cache 每轮都 miss。"""
    kw = dict(persona="P")
    a = build_system(**kw)
    b = build_system(**kw, facts=["职业: 后端"], time_ctx="周四 09:00")
    head = a.split("# 你知道的他")[0]
    assert b.startswith(head)


def test_超预算丢弃整条而非截断句子():
    """半截事实比没有更糟,模型会顺着编——见模块注释第 3 条。"""
    facts = [f"事实{i}" * 10 for i in range(20)]  # 每条 40 字符
    s = build_system(persona="P", facts=facts, budget=Budget(facts=100))
    body = s.split("# 你知道的他\n")[1]
    kept = [ln[2:] for ln in body.splitlines() if ln.startswith("- ")]
    assert kept, "预算内至少应保留一条"
    assert all(f in facts for f in kept), "保留的必须是完整原条目"
    assert kept == facts[-len(kept):], "按时间砍旧,保留最新的(§4.3)"


def test_强制注入优先占预算():
    """§8.3:importance>=8 的事件不参与排序竞争,先占预算。"""
    pinned = ["他上周失业了"]
    ranked = [f"普通事件{i}" * 8 for i in range(10)]
    s = build_system(
        persona="P", pinned_episodes=pinned, episodes=ranked, budget=Budget(episodes=60)
    )
    body = s.split("# 你们之间发生过的事\n")[1]
    assert "他上周失业了" in body


def test_强制注入自身超限时不溢出预算():
    pinned = [f"重大事件{i}" * 10 for i in range(10)]
    s = build_system(persona="P", pinned_episodes=pinned, budget=Budget(episodes=100))
    body = s.split("# 你们之间发生过的事\n")[1]
    assert len(body) <= 100 + 2 * 3  # 每条多算 "- " 的 2 字符


def test_消息窗口从新往旧填并保持正序():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}" * 30} for i in range(20)]
    msgs = build_messages("SYS", history, "本轮输入", budget=Budget(messages=300))
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[-1] == {"role": "user", "content": "本轮输入"}
    window = msgs[1:-1]
    assert window == history[-len(window):], "必须是最新的一段且保持时间正序"
    assert sum(len(m["content"]) for m in window) <= 300


def test_人设卡与底线模板可加载且在预算内():
    """§7.1:人设卡 800 / 硬约束 200。超了会被静默截断,这里提前暴露。"""
    assert len(builder.load_persona()) <= Budget().persona
    assert len(builder.load_constraints()) <= Budget().constraints
