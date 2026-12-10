"""Worked traces of the reference implementation on three illustrative
production-style scenarios (inputs are illustrative; outputs are real).

Run: python3 examples/scenarios.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cem import ChronoEpistemicMemory  # noqa: E402


def banner(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def personal_assistant():
    banner("S1  Personal assistant: silent staleness + update-vs-revision + derived plan")
    m = ChronoEpistemicMemory(rates={"home_city": 1 / 900, "employer": 1 / 1100, "travel_location": 1 / 6})
    m.reliability.fix("user_direct", 0.97)
    m.reliability.fix("email_parser", 0.80)
    o1 = m.observe("user", "home_city", "Seattle", "user_direct", 0, text="I live in Seattle")
    o2 = m.observe("user", "employer", "Contoso", "user_direct", 0)
    m.derive("badge", "Ship the new office badge to the Seattle address",
             [([("user", "home_city", "Seattle"), ("user", "employer", "Contoso")], [o1.obs_id, o2.obs_id], 0.95)])
    m.observe("user", "travel_location", "Denver", "email_parser", 10, text="flight confirmation")
    for day in (1, 11, 30, 400):
        v, p = m.belief("user", "travel_location", day) if day >= 10 else (None, 0)
        print(f"day {day:>3}: home={m.belief('user','home_city',day)}, travel={v}@{p:.2f}, "
              f"P(badge plan valid)={m.derived('badge', day):.2f}")
    # an unreliable contradicting report shortly after a confident one is treated as noise ...
    m.observe("user", "home_city", "Portland", "email_parser", 20, text="newsletter address field")
    print("day  20 after low-reliability 'Portland':", m.belief("user", "home_city", 20))
    # ... the same report long after is treated as a probable move (Theorem 2)
    m2 = ChronoEpistemicMemory(rates={"home_city": 1 / 900})
    m2.reliability.fix("user_direct", 0.97); m2.reliability.fix("email_parser", 0.80)
    m2.observe("user", "home_city", "Seattle", "user_direct", 0)
    m2.observe("user", "home_city", "Portland", "email_parser", 1500)
    print("day 1500 same report, other timeline  :", m2.belief("user", "home_city", 1500))
    print("re-verify horizon for home_city (C_err=20 mis-shipment, C_v=1 ask):",
          f"{m.horizon('home_city', 20, 1):.0f} days")
    print("\nPrompt rendering at day 31:\n" + m.render_context(31))


def coding_agent():
    banner("S2  Coding agent: repository memory after a toolchain migration (derived-belief cascade)")
    m = ChronoEpistemicMemory(rates={"test_runner": 1 / 365, "node_version": 1 / 200})
    m.reliability.fix("repo_scan", 0.99)
    m.reliability.fix("agent_inference", 0.75)
    a = m.observe("repo", "test_runner", "jest", "repo_scan", 0, text="package.json: \"test\": \"jest\"")
    b = m.observe("repo", "node_version", "18", "repo_scan", 0)
    m.derive("cmd", "Run `npx jest --ci` before committing",
             [([("repo", "test_runner", "jest")], [a.obs_id], 0.98)])
    m.derive("ci_hint", "CI failures on Node 18 are usually jest ESM config issues",
             [([("repo", "test_runner", "jest"), ("repo", "node_version", "18")], [a.obs_id, b.obs_id], 0.7)])
    print("day 30 :", {k: round(m.derived(k, 30), 2) for k in ("cmd", "ci_hint")})
    m.observe("repo", "test_runner", "vitest", "repo_scan", 31, text="package.json: \"test\": \"vitest run\"")
    print("day 31 after migration commit:", {k: round(m.derived(k, 31), 2) for k in ("cmd", "ci_hint")},
          "| test_runner:", m.belief("repo", "test_runner", 31))
    print("history kept for 'what did we use before?':", [(o.t_event, o.value) for o in m.history("repo", "test_runner")])


def governed_erasure():
    banner("S3  Governed erasure: 'forget what I told you about my diagnosis'")
    m = ChronoEpistemicMemory(rates={"condition": 1 / 2000, "diet": 1 / 300, "city": 1 / 900})
    m.reliability.fix("user_direct", 0.97)
    c = m.observe("user", "condition", "type-2 diabetes", "user_direct", 0)
    d = m.observe("user", "diet", "low-carb", "user_direct", 0)
    k = m.observe("user", "city", "Austin", "user_direct", 0)
    m.derive("menu", "Suggest low-sugar restaurants",
             [([("user", "condition", "type-2 diabetes")], [c.obs_id], 0.9),
              ([("user", "diet", "low-carb")], [d.obs_id], 0.8)])           # independent support
    m.derive("clinic", "Remind about endocrinologist visits near Austin",
             [([("user", "condition", "type-2 diabetes"), ("user", "city", "Austin")], [c.obs_id, k.obs_id], 0.9)])
    gone = m.erase(c.obs_id, 5, reason="user_request:art17")
    print("erased:", [g if not g.startswith("prop:") else "prop:(condition value)" for g in gone.erased])
    print("withheld until re-materialised:", gone.withheld)
    print("surviving derived:", [n for n in m.graph.nodes if n.startswith("der:")],
          "| menu now justified only by diet:", round(m.derived("menu", 5), 2))
    m.rematerialise("menu", "Suggest low-carb restaurants")
    print("re-materialised from the surviving premise", m.premises("menu"), "->", m.statement("menu"))
    print("condition belief after erasure:", m.belief("user", "condition", 5), "| tombstones:", list(m.ledger.tombstones))


if __name__ == "__main__":
    personal_assistant()
    coding_agent()
    governed_erasure()
