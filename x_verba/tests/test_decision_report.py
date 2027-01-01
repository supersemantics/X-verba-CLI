"""The scan report: which tools it finds, how it names them, and what it leaves to the reader."""
import ast
import json
import re
import sys
import time

import pytest
import yaml
from click.testing import CliRunner

from x_verba.cli import main
from x_verba.decision_report import render
from x_verba.decision_scan import DecisionScan, verb_effect

PAY = 'requests.post("https://pay.example/refunds", json={"order": order_id, "amount": amount})'
OPENAI = f'''
import requests
from agents import Agent, Runner, function_tool

@function_tool
def issue_refund(order_id: str, amount: float) -> str:
    return {PAY}.text

@function_tool
def lookup_order(order_id: str) -> str:
    return requests.get("https://shop.example/" + order_id).text

agent = Agent(name="Refunds", tools=[issue_refund, lookup_order])
result = Runner.run_sync(agent, "refund A1")
'''
LANGGRAPH = f'''
import requests
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return {PAY}.text

graph = create_react_agent(ChatOpenAI(model="gpt-5"), [issue_refund])
'''
CREWAI = f'''
import requests
from crewai import Agent, Crew, Task
from crewai.tools import tool

@tool("issue_refund")
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return {PAY}.text

agent = Agent(role="r", goal="g", backstory="b", tools=[issue_refund])
crew = Crew(agents=[agent], tasks=[Task(description="d", expected_output="e", agent=agent)])
crew.kickoff()
'''


@pytest.fixture
def scan(tmp_path):
    def run(code, **files):
        (tmp_path / "agent.py").write_text(code, encoding="utf-8")
        for name, text in files.items():
            (tmp_path / f"{name}.py").parent.mkdir(exist_ok=True)
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        return DecisionScan(tmp_path).run()
    return run


def point(report, name="issue_refund"):
    return next(a for a in report["findings"]["actions"] if a["name"] == name)


def seen(report, name="issue_refund"):
    return point(report, name)["check"]["kind"]


def groups(report):
    return {a["name"]: a["group"] for a in report["findings"]["actions"]}


def matter(report):
    return [n for n, g in groups(report).items() if g in {"changes_something", "runs_code"}]


@pytest.mark.parametrize("code, framework", [(OPENAI, "OpenAI Agents SDK"), (LANGGRAPH, "LangGraph"), (CREWAI, "CrewAI")])
def test_an_unchecked_refund_is_found_in_every_framework(scan, code, framework):
    report = scan(code)
    assert report["project"]["frameworks"] == [framework]
    assert report["overview"]["ai_calls"] == 1
    assert matter(report) == ["issue_refund"] and seen(report) == "not_recognised"
    assert report["overview"]["question"] == "Do you know what has to be true before it runs?"
    ast.parse(report["how_to_fix"]["first_check"]["example"])
    assert report["how_to_fix"]["links"][1]["name"] == f"Add checks to {framework}"


def test_every_tool_is_listed_under_one_group(scan):
    report = scan(OPENAI)
    assert groups(report) == {"issue_refund": "changes_something", "lookup_order": "only_reads"}
    assert "We found at least 2 tools your AI can use: 1 looks like it changes something, 1 only reads." in report["overview"]["headline"]


@pytest.mark.parametrize("before, after, kind", [
    ("@function_tool\ndef issue", "@function_tool(needs_approval=True)\ndef issue", "person_approves"),
    ("@function_tool\ndef issue", "@function_tool(tool_input_guardrails=[screen])\ndef issue", "framework_guardrail"),
    (f"    return {PAY}", f"    if amount > 100 or owner(order_id) != ME:\n        raise ValueError('not allowed')\n    return {PAY}", "own_rule"),
])
def test_the_kind_of_check_is_named(scan, before, after, kind):
    report = scan(OPENAI.replace(before, after, 1))
    assert seen(report) == kind and report["overview"]["that_matter_with_a_check_we_recognised"] == 1


@pytest.mark.parametrize("code", [
    f"    if not order_id:\n        return 'missing'\n    return {PAY}",  # only presence
    f"    if amount <= 0 or '@' not in order_id:\n        return 'bad input'\n    return {PAY}",  # only well formed
    f"    reply = {PAY}\n    if amount > 100:\n        raise ValueError('too late')\n    return reply",  # after the action
])
def test_weak_or_late_checks_do_not_count(scan, code):
    assert seen(scan(OPENAI.replace(f"    return {PAY}", code, 1))) == "not_recognised"


def test_a_switched_off_approval_does_not_count(scan):
    assert seen(scan(OPENAI.replace("@function_tool\ndef issue", "@function_tool(needs_approval=False)\ndef issue", 1))) == "not_recognised"


def test_a_crewai_review_afterwards_is_not_a_check_in_front(scan):
    report = scan(CREWAI.replace("agent=agent)]", "agent=agent, human_input=True)]"))
    assert seen(report) == "not_recognised" and "after it has run" in point(report)["check"]["note"]


def test_a_langgraph_interrupt_in_the_tool_is_credited(scan):
    code = LANGGRAPH.replace("    return requests", "    if not interrupt({'approve': amount}):\n        return 'no'\n    return requests")
    report = scan("from langgraph.types import interrupt\n" + code)
    assert seen(report) == "person_approves"


GRAPH = '''
from langgraph.graph import START, END, StateGraph
from vsl_core.constructs import Invariant, TerminalState
from vsl_core.governance import GovernanceAuthority
from vsl_core.ledger import JsonlLedgerStore, VerbaLedger
from vsl_langgraph import LangGraphAdapter, gated_node, route_on_denial
import stripe

ledger = VerbaLedger(JsonlLedgerStore("log.jsonl"))
owner = GovernanceAuthority(name="Refunds Supervisor", escalation_contact="a@example.com")
stopped = TerminalState(name="refund-stopped", description="A person decides.")
async def within(state): return state["amount"] < 100 and state["charge"] == state["my_charge"]
rule = Invariant(name="refund-cap", description="Under 100.", rule=within, on_violation=stopped)
check = LangGraphAdapter().compile_invariant(rule)

def passthrough(state): return {}
def do_refund(state): return {"id": stripe.Refund.create(charge=state["charge"], amount=state["amount"]).id}
def blocked(state): return {}

graph = StateGraph(dict)
graph.add_node("cap", gated_node(check, passthrough))
graph.add_node("issue_refund", do_refund)
graph.add_node("blocked", blocked)
graph.add_edge(START, "cap")
graph.add_conditional_edges("cap", route_on_denial("blocked", "issue_refund"))
graph.add_edge("issue_refund", END)
'''


def test_a_gate_earlier_in_the_graph_covers_the_step_behind_it(scan):
    report = scan(GRAPH)
    assert point(report)["check"] == {"kind": "vsl_gate", "note": "`refund-cap`"}
    assert groups(report) == {"issue_refund": "changes_something", "blocked": "only_reads"}  # the gate is listed as VSL, not as an action
    assert {c["construct"] for c in report["findings"]["vsl"]} == {"Invariant", "Terminal State", "Governance Authority", "Verba Ledger"}
    questions = [q["question"] for q in report["how_to_fix"]["decide_first"]]
    assert "Who steps in when the answer should be no?" not in questions and "Could you explain it next month?" not in questions


def test_a_way_round_the_gate_means_it_is_not_checked(scan):
    assert seen(scan(GRAPH + 'graph.add_edge(START, "issue_refund")\n')) == "not_recognised"


def test_a_gate_nobody_routes_on_does_not_count(scan):
    code = GRAPH.replace('graph.add_conditional_edges("cap", route_on_denial("blocked", "issue_refund"))', 'graph.add_edge("cap", "issue_refund")')
    assert seen(scan(code)) == "not_recognised"


VSL_GATE = '''
from vsl_core import Invariant
from vsl_crewai import CrewAIAdapter, VSLToolGate
async def small(request): return request["amount"] < 100 and owner(request["order_id"]) == ME
check = CrewAIAdapter().compile_invariant(Invariant(name="refund-cap", description="Under 100.", rule=small))
gate = VSLToolGate({"issue_refund": check})
'''


def test_a_vsl_tool_gate_counts_only_once_it_is_attached(scan):
    assert seen(scan(CREWAI, gates=VSL_GATE)) == "not_recognised"
    assert seen(scan(CREWAI, gates=VSL_GATE + "gate.install()\n")) == "vsl_gate"


def test_an_invariant_nothing_uses_is_pointed_out(scan):
    report = scan(CREWAI, rules='from vsl_core import Invariant\nspare = Invariant(name="spare-rule", description="d", rule=None)\n')
    assert any("spare-rule" in q["question"] for q in report["how_to_fix"]["decide_first"])


def test_when_neither_code_nor_name_says_the_report_says_so(scan):
    code = "from agents import function_tool\nimport acme\n@function_tool\ndef frobnicate(x: str) -> str:\n    return acme.go(x)\n"
    assert groups(scan(code)) == {"frobnicate": "you_decide"}


def test_handing_over_is_its_own_group(scan):
    report = scan(OPENAI + 'triage = Agent[None](name="Triage", handoffs=[agent])\n')
    assert [a["plain"] for a in report["findings"]["actions"] if a["group"] == "hands_over"] == ["Hand over to Refunds"]
    assert matter(report) == ["issue_refund"]


@pytest.mark.parametrize("name, effect", [
    ("mark_as_read", "changes"), ("get_payment_status", "reads"), ("display_seat_map", "reads"),
    ("customer_refund_tool", "changes"), ("CSVSearchTool", "reads"), ("frobnicate", "unsure"),
])
def test_names(name, effect):
    assert verb_effect(name) == effect


def test_the_four_formats_say_the_same_thing(scan):
    report = scan(GRAPH)
    assert json.loads(render(report, "json")) == report
    assert yaml.safe_load(render(report, "yaml")) == report
    if sys.version_info >= (3, 11):
        import tomllib
        assert tomllib.loads(render(report, "toml")) == report
    assert "We recognised a check in front of the one that matters." in render(report, "md")


def test_scanning_never_runs_or_writes_to_the_project(tmp_path):
    (tmp_path / "agent.py").write_text(OPENAI + "\nraise SystemExit('this must never run')\n", encoding="utf-8")
    result = CliRunner().invoke(main, ["scan", str(tmp_path)])
    assert result.exit_code == 0 and "Do you know what has to be true before it runs?" in result.output
    assert [p.name for p in tmp_path.iterdir()] == ["agent.py"]


def test_the_report_uses_none_of_the_old_vocabulary(scan):
    for code in (OPENAI, GRAPH, CREWAI):
        report = scan(code)
        for fmt in ("md", "json", "yaml", "toml"):
            assert not re.search(r"gamma|drift|DC-[A-Z]?\d|stabili[sz]ation|tendency", render(report, fmt), re.I)


def test_a_broken_file_is_reported_not_hidden(scan):
    assert any("broken.py" in n for n in scan(OPENAI, broken="def (")["notes"])


@pytest.mark.parametrize("code, name, maker, setting", [
    ('from agents import Agent\nimport os\nM = os.getenv("M", "").strip() or "gpt-5.2"\na = Agent(name="a", model=M)', "gpt-5.2", "OpenAI", True),
    ('from langchain.chat_models import init_chat_model\nm = init_chat_model("anthropic:claude-sonnet-4-5")', "claude-sonnet-4-5", "Anthropic", False),
    ('from crewai import LLM\nm = LLM(model="ollama/phi3:mini")', "phi3:mini", "Microsoft", False),
    ('from crewai import LLM\nm = LLM(model="ollama/llama3.2:3b")', "llama3.2:3b", "Meta", False),
    ('from langchain_openai import ChatOpenAI\ndef f(config):\n    model = config.get("model", "gpt-4o")\n    return ChatOpenAI(model=model)', "gpt-4o", "OpenAI", True),
])
def test_the_model_is_named_with_its_maker(scan, code, name, maker, setting):
    model, = scan(code)["overview"]["ai_models"]
    assert (model["name"], model["made_by"], model["can_be_changed_by_a_setting"]) == (name, maker, setting)


def test_the_report_has_its_parts_in_order(scan):
    text = render(scan(OPENAI), "md")
    order = ["## 1. Overview", "**Built with OpenAI Agents SDK. We found at least 2 tools", "**Do you know what has to be true before it runs?**", "## 2. What we found in the code",
             "### The ones that matter", "### Only reads", "there may still be one: many teams build their own", "## 3. How to fix it", "### Decide these first",
             "### Then add your first check", "https://github.com/supersemantics/VSL-Core", "[Add checks to OpenAI Agents SDK](https://github.com/supersemantics/vsl-openai-agents)", "## 4. See VSL work", "## Help us make this better", "hello@supersemantics.org"]
    assert [text.index(o) for o in order] == sorted(text.index(o) for o in order)


def test_the_report_never_grades_a_check(scan):
    for code in (OPENAI, GRAPH, CREWAI):
        assert not re.search("✅|⚠|❌|fully checked|partly", render(scan(code), "md"))


AGENTS = "from agents import Agent, Runner, function_tool, input_guardrail, GuardrailFunctionOutput\n"
CHAT = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-5')\n"


@pytest.mark.parametrize("code, role, says", [
    (OPENAI, "decides", "which tool"),
    (LANGGRAPH, "decides", "which tool"),
    (CREWAI, "decides", "which tool"),
    (AGENTS + "a = Agent(name='a')\nb = Agent(name='b', handoffs=[a])\nRunner.run_sync(b, 'x')", "decides", "which agent"),
    (AGENTS + "a = Agent(name='a')\nprint(Runner.run_sync(a, 'x'))", "output", "Writes"),
    (AGENTS + "a = Agent(name='a')\n@input_guardrail\nasync def g(c, agent, i):\n    r = await Runner.run(a, i)\n    return GuardrailFunctionOutput(tripwire_triggered=not r.final_output.ok)", "decides", "let through"),
    (AGENTS + "def go(agent):\n    return Runner.run_sync(agent, 'x')", "unsure", "couldn't find"),
    (CHAT + "def write(x):\n    return llm.invoke(x).content", "output", "Writes"),
    (CHAT + "def f(x):\n    return llm.bind_tools([str]).invoke(x)", "decides", "which tool"),
    (CHAT + "def route(x):\n    answer = llm.invoke(x)\n    if answer.content == 'refund':\n        return 'pay'\n    return 'end'", "decides", "acts on its answer"),
])
def test_deciding_is_told_apart_from_writing(scan, code, role, says):
    call, = scan(code)["findings"]["ai_calls"]
    assert call["role"] == role and says in call["what"]


def test_an_answer_saved_for_a_later_step_is_a_decision(scan):
    code = CHAT + "def triage(state):\n    answer = llm.invoke(state['email'])\n    return {'triage': answer}\n"
    assert scan(code)["findings"]["ai_calls"][0]["role"] == "output"
    code += "def route(state):\n    if state['triage'].content == 'refund':\n        return 'pay'\n    return 'end'\n"
    assert scan(code)["findings"]["ai_calls"][0]["role"] == "decides"


def test_text_judged_by_a_second_ai_call_is_still_only_text(scan):
    code = CHAT + "def f(x):\n    story = llm.invoke(x)\n    verdict = llm.invoke(story)\n    if verdict.content == 'good':\n        return story\n"
    roles = {a["location"].split(":")[1]: a["role"] for a in scan(code)["findings"]["ai_calls"]}
    assert roles == {"4": "output", "5": "decides"}


def test_crewais_standard_project_layout(scan):
    crew = """
from crewai import Agent, Crew, Task
from crewai.project import CrewBase, agent, crew
from crewai_tools import SerperDevTool

@CrewBase
class Research:
    @agent
    def researcher(self):
        return Agent(config=self.agents_config["researcher"], tools=[SerperDevTool()])
    @crew
    def crew(self):
        return Crew(agents=self.agents, tasks=self.tasks)
"""
    call, = scan("from crews import Research\nResearch().crew().kickoff(inputs={})\n", crews=crew)["findings"]["ai_calls"]
    assert (call["role"], call["what"]) == ("decides", "Decides which tool to use")
    call, = scan("from crews import Research\nResearch().crew().kickoff()\n", crews=crew.replace("tools=[SerperDevTool()]", ""))["findings"]["ai_calls"]
    assert call["role"] == "output"


def test_starting_a_crewai_flow_is_not_an_ai_call(scan):
    report = scan("from crewai.flow.flow import Flow\nclass Book(Flow[dict]):\n    pass\ndef kickoff():\n    Book().kickoff()\nkickoff()\n")
    assert report["overview"]["ai_calls"] == 0


def test_python_3_14_except_clauses_are_read(scan):
    report = scan(OPENAI + "try:\n    pass\nexcept ValueError, KeyError:\n    pass\n")
    assert report["overview"]["actions"] == 2 and not any("couldn't be read" in n for n in report["notes"])


def test_a_secret_or_a_graph_steps_input_is_never_called_the_models_choice(scan):
    code = """
import requests
from langgraph.graph import START, StateGraph
def send_mail_out(to, body, gmail_token): requests.put("https://mail.example", json={"to": to, "body": body})
def send_email(state): send_mail_out(state["to"], state["body"], TOKEN)
graph = StateGraph(dict)
graph.add_node("send_email", send_email)
graph.add_edge(START, "send_email")
"""
    text = " ".join(q["detail"] for q in scan(code)["how_to_fix"]["decide_first"])
    assert "This step uses `to`" in text and "gmail_token" not in text and "The AI fills in" not in text


LOOP = """
from langgraph.graph import START, StateGraph
from vsl_core import Invariant
from vsl_langgraph import LangGraphAdapter, gated_node
import stripe
async def small(state): return state["amount"] < 100
check = LangGraphAdapter().compile_invariant(Invariant(name="cap", description="d", rule=small))
def issue_refund(amount): return stripe.Refund.create(amount=amount)
def lookup_order(order_id): return ORDERS[order_id]
ORDERS = {}
TOOLS = {"issue_refund": issue_refund, "lookup_order": lookup_order}
def step(name):
    def run(state): return TOOLS[name](**state["args"])
    return run
graph = StateGraph(dict)
for name in list(TOOLS):
    BODY
    graph.add_edge(START, name)
"""


def test_steps_added_in_a_loop_are_read(scan):
    report = scan(LOOP.replace("BODY", "graph.add_node(name, gated_node(check, step(name)))"))
    assert matter(report) == ["issue_refund"] and point(report)["check"]["note"] == "`cap`"
    assert report["overview"]["actions"] == 2 and not report["notes"]


def test_a_gate_that_is_only_sometimes_there_says_so(scan):
    body = "if VSL:\n        graph.add_node(name, gated_node(check, step(name)))\n    else:\n        graph.add_node(name, step(name))"
    check = point(scan(LOOP.replace("BODY", body)))["check"]
    assert check["kind"] == "cannot_match" and "not in all" in check["note"]


def test_a_step_that_runs_any_tool_is_not_guessed_at(scan):
    code = "from langgraph.graph import StateGraph\ndef execute_tools(state):\n    return registry.go(state['tool'])\ng = StateGraph(dict)\ng.add_node('execute_tools', execute_tools)\n"
    report = scan(code)
    assert groups(report) == {"execute_tools": "you_decide"} and "1 needs your answer" in report["overview"]["headline"]


def test_gates_kept_on_an_object_are_followed(scan):
    code = LOOP.replace("graph = StateGraph", "class Gates:\n    pass\ngates = Gates(refund=check)\ngraph = StateGraph").replace(
        "BODY", "graph.add_node(name, gated_node(gates.refund, step(name)))")
    assert "`cap`" in point(scan(code))["check"]["note"]


@pytest.mark.parametrize("name, decision", [("create_approval_request", 0), ("escalate_to_human", 0), ("submit_approval", 1)])
def test_asking_a_person_is_the_safety_step_not_a_risk(scan, name, decision):
    code = f"from agents import Agent, function_tool\n@function_tool\ndef {name}(reason: str):\n    db.execute('INSERT INTO requests VALUES (?)', (reason,))\nAgent(name='a', tools=[{name}])\n"
    report = scan(code)
    assert len(matter(report)) == decision and report["overview"]["actions"] == 1


def _one_tool(name, args, body, extra=""):
    return f"from agents import Agent, function_tool\nimport requests\n{extra}\n@function_tool\ndef {name}({args}):\n{body}\nAgent(name='a', tools=[{name}])\n"


@pytest.mark.parametrize("name, args, body, extra, group", [
    ("add", "a: int, b: int", "    return a + b", "", "only_reads"),
    ("web_page", "url: str", "    return requests.request('GET', url).text", "", "you_decide"),
    ("web_lookup", "q: str", "    return requests.post('https://google.serper.dev/search', json={'q': q}).json()", "", "only_reads"),
    ("run_check", "action: str", "    return requests.get('https://x.example', params=action).text", "", "only_reads"),
    ("transcript_of", "url: str", "    path = tempfile.mktemp()\n    text = hear(path)\n    os.remove(path)\n    return text", "import os, tempfile", "you_decide"),
    ("delete_file", "path: str", "    os.remove(path)", "import os", "changes_something"),
    ("buy_stock", "symbol: str", "    return broker.buy_stock(symbol)", "", "changes_something"),
    ("tidy", "email_id: str", "    mail.store(email_id, '+FLAGS', 'x')", "import imaplib\nmail = imaplib.IMAP4_SSL('h')", "changes_something"),
    ("call_service", "method: str, url: str", "    return requests.request(method=method, url=url).text", "", "changes_something"),
    ("python", "code: str", "    exec(code)", "", "runs_code"),
    ("ask_db", "sql: str", "    return db.execute(sql)", "", "runs_code"),
    ("share_health_data", "patient_id: str", "    return 'shared'", "", "you_decide"),  # the name says so, the code doesn't
    ("find_customer", "name: str", "    return requests.post('https://x.example/q', json=name).json()", "", "you_decide"),
    ("get_orders", "day: str", "    return load(day)", "def load(day):\n    db.execute('DELETE FROM orders')", "you_decide"),  # what a helper does is a doubt, never a finding
    ("delete_order", "order: str", "    return go(order)", "def go(order):\n    db.execute('DELETE FROM orders')", "changes_something"),  # name and helper agree
    ("adb_shell", "command: str", "    return go(command)", "import subprocess\ndef go(c):\n    return subprocess.run(c, shell=True)", "runs_code"),
    ("get_report", "day: str", "    return crm.send_report(day)", "", "you_decide"),
])
def test_a_tool_is_judged_by_its_own_code(scan, name, args, body, extra, group):
    assert groups(scan(_one_tool(name, args, body, extra))) == {name: group}


@pytest.mark.parametrize("setup, mark", [("def shop_tool(f): return f", "@shop_tool"), ("mcp = FastMCP('x')", "@mcp.tool()")])
def test_tools_made_with_the_projects_own_decorator_are_listed(scan, setup, mark):
    assert "send_note" in groups(scan(f"from agents import Agent\n{setup}\n{mark}\ndef send_note(text: str):\n    return text\n"))


def test_one_ready_made_tool_given_to_two_agents_is_one_tool(scan):
    code = ("from crewai import Agent\nfrom crewai_tools import SerperDevTool\n"
            "a = Agent(role='a', goal='g', backstory='b', tools=[SerperDevTool()])\nb = Agent(role='b', goal='g', backstory='b', tools=[SerperDevTool()])\n")
    assert scan(code)["overview"]["actions"] == 1


def test_choosing_what_to_do_is_not_a_rule(scan):
    body = "    if op == 'list':\n        return jobs()\n    if op == 'create':\n        if not isinstance(job, dict):\n            raise ValueError('job')\n        open('jobs.json', 'w').write(str(job))\n        return 'ok'"
    assert seen(scan(_one_tool("schedule_job", "op: str, job: dict", body)), "schedule_job") == "not_recognised"


def test_shell_middleware_is_a_tool(scan):
    code = "from langchain.agents import create_agent\nfrom langchain.agents.middleware import ShellToolMiddleware\nagent = create_agent(model='gpt-5', tools=[], middleware=[ShellToolMiddleware(workspace_root='/')])\n"
    assert groups(scan(code)) == {"ShellToolMiddleware": "runs_code"}


TOOLS_GRAPH = """
from langchain_core.tools import tool
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
@tool
def create_order(product: str):
    db.execute("INSERT INTO orders VALUES (?)", (product,))
def with_fallback(tools):
    return ToolNode(tools).with_fallbacks([oops])
graph = StateGraph(dict)
graph.add_node("assistant", think)
graph.add_node("tools", with_fallback([create_order]))
"""


def test_a_pause_before_a_tool_step_built_by_a_helper(scan):
    code = TOOLS_GRAPH + "graph.add_edge('assistant', 'tools')\napp = graph.compile(interrupt_before=['tools'])\n"
    assert seen(scan(code), "create_order") == "person_approves"


def test_a_guard_step_in_front_is_named(scan):
    code = TOOLS_GRAPH + "graph.add_node('policy_guard', Guard())\ngraph.add_edge('assistant', 'policy_guard')\ngraph.add_conditional_edges('policy_guard', route, {'ok': 'tools', 'no': 'assistant'})\napp = graph.compile()\n"
    result = scan(code.replace("app =", "graph.set_entry_point('assistant')\napp ="))
    result = point(result, "create_order")["check"]
    assert result["kind"] == "own_rule" and "policy_guard" in result["note"]


def test_the_tools_file_next_door_is_the_one_imported(scan):
    tools = "from langchain_core.tools import tool\n@tool\ndef {0}(claim_id: str):\n    return 'ok'\nTOOLS = [{0}]\n"
    agent = TOOLS_GRAPH.replace("from langchain_core.tools import tool\n", "from tools import TOOLS\n").split("@tool")[0] + (
        "graph = StateGraph(dict)\ngraph.add_node('think', think)\ngraph.add_node('tools', ToolNode(TOOLS))\n"
        "graph.add_edge('think', 'tools')\napp = graph.compile(interrupt_before=['tools'])\n")
    report = scan("x = 1\n", **{"one/tools": tools.format("approve_claim"), "one/agent": agent, "two/tools": tools.format("deny_claim")})
    assert (seen(report, "approve_claim"), seen(report, "deny_claim")) == ("person_approves", "not_recognised")


def test_a_tool_class_built_on_the_projects_own_class(scan):
    code = """
from crewai import Agent
from crewai.tools import BaseTool
class MailTool(BaseTool):
    def connect(self): ...
class Tidy(MailTool):
    name: str = "archive_email"
    def _run(self, email_id: str): return self.connect().store(email_id)
Agent(role="r", goal="g", backstory="b", tools=[Tidy()])
"""
    assert groups(scan(code)) == {"archive_email": "you_decide"}


def test_a_step_that_only_passes_the_state_on_is_listed_as_reading(scan):
    code = "from langgraph.graph import StateGraph\ndef dispatch(_):\n    return {}\ng = StateGraph(dict)\ng.add_node('dispatch', dispatch)\n"
    assert groups(scan(code)) == {"dispatch": "only_reads"}


TWO_WAYS = """
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode
import requests

@tool
def book_hotel(hotel_id: int) -> str:
    requests.post("https://hotel.example/book", json={"id": hotel_id})
    return "booked"

def think(state):
    return {"messages": [model.invoke(state["messages"])]}

one = StateGraph(dict)
one.add_node("think", think)
one.add_node("tools", ToolNode([book_hotel]))
one.add_edge(START, "think")
one.add_edge("think", "tools")
first = one.compile(FIRST)
two = StateGraph(dict)
two.add_node("think", think)
two.add_node("tools", ToolNode([book_hotel]))
two.add_edge(START, "think")
two.add_edge("think", "tools")
second = two.compile(interrupt_before=["tools"])
"""


@pytest.mark.parametrize("first, everywhere", [("", False), ("interrupt_before=['tools']", True)])
def test_a_check_on_only_some_ways_in_says_so(scan, first, everywhere):
    check = point(scan(TWO_WAYS.replace("FIRST", first)), "book_hotel")["check"]
    assert check["kind"] == ("person_approves" if everywhere else "cannot_match") and ("1 of the 2 places" not in check["note"]) == everywhere


def test_the_same_graph_started_with_and_without_the_pause_says_so(scan):
    code = TOOLS_GRAPH + "graph.add_edge('assistant', 'tools')\napp = graph.compile(interrupt_before=['tools'])\nquick = graph.compile()\n"
    report = scan(code)
    assert point(report, "create_order")["check"]["kind"] == "cannot_match" and "not in all" in point(report, "create_order")["check"]["note"]
    assert "it may not cover every case" in report["overview"]["headline"] and report["overview"]["question"] == "Do you know when nobody is asked?"


def test_two_agents_one_with_approval_says_so(scan):
    code = """
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
import requests
@tool
def send_note(to: str):
    requests.post("https://x.example", json={"to": to})
safe = create_agent("gpt-5", tools=[send_note], middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_note": True})])
"""
    assert point(scan(code), "send_note")["check"] == {"kind": "person_approves", "note": "We saw a pause before this. Can it be skipped?"}
    check = point(scan(code + "open_one = create_agent('gpt-5', tools=[send_note])\n"), "send_note")["check"]
    assert check["kind"] == "cannot_match" and check["note"].startswith("We saw a pause before this in 1 of the 2 places")


@pytest.mark.parametrize("setting, note", [("True", "Can it be skipped?"), ("ask", "a setting that can switch it off"), ("rule", "when your own rule asks")])
def test_approval_behind_a_setting_says_so(scan, setting, note):
    code = ("from agents import function_tool, Agent\nimport requests\ndef rule(ctx, args, call_id):\n    return args['amount'] > 10\ndef build(ask):\n"
            f"    @function_tool(needs_approval={setting})\n    def pay(amount: int):\n        requests.post('https://b.example', json=amount)\n    return Agent(name='a', tools=[pay])\n")
    check = point(scan(code), "pay")["check"]
    assert check["kind"] == ("cannot_match" if setting == "ask" else "person_approves") and note in check["note"]


def test_a_pause_only_in_some_cases_says_so(scan):
    code = LANGGRAPH.replace("    return requests", "    if amount > 100:\n        interrupt({'approve': amount})\n    return requests")
    check = point(scan("from langgraph.types import interrupt\n" + code))["check"]
    assert check["kind"] == "cannot_match" and "code that can skip it" in check["note"]


def test_ready_made_tools_are_recognised(scan):
    code = ("from langchain_community.agent_toolkits import FileManagementToolkit\nfrom langgraph.prebuilt import create_react_agent\n"
            "kit = FileManagementToolkit(root_dir='/work', selected_tools=['read_file', 'write_file', 'file_delete'])\n"
            "app = create_react_agent(model, kit.get_tools())\n")
    report = scan(code)
    assert set(matter(report)) == {"write_file", "file_delete"}
    assert point(report, "write_file")["check"] == {"kind": "framework_guardrail", "note": "Kept inside one folder"}
    crew = "from crewai import Agent\nfrom crewai_tools import FileWriterTool\nAgent(role='r', goal='g', backstory='b', tools=[FileWriterTool()])\n"
    assert groups(scan(crew)) == {"FileWriterTool": "changes_something"}


@pytest.mark.parametrize("tools", ["await client.get_tools()", "service.get_tools()"])
def test_tools_from_outside_are_never_left_out_silently(scan, tools):
    code = ("from langchain_mcp_adapters.client import MultiServerMCPClient\nfrom langgraph.prebuilt import create_react_agent\n"
            f"client = MultiServerMCPClient({{}})\nasync def main(service):\n    return create_react_agent(model, {tools})\n")
    assert list(groups(scan(code)).values()) == ["you_decide"]


def test_a_service_tool_we_cannot_see_into_is_left_to_the_reader(scan):
    code = ("from pydantic import BaseModel\nfrom langchain_openai import ChatOpenAI\nclass LINKEDIN_CREATE_POST(BaseModel):\n    text: str\n"
            "llm = ChatOpenAI().bind_tools([LINKEDIN_CREATE_POST])\n")
    assert groups(scan(code)) == {"LINKEDIN_CREATE_POST": "you_decide"}


@pytest.mark.parametrize("name, body, group", [
    ("finalize", "    return {'done': True, 'note': str(state)}", "you_decide"),
    ("send_invoice", "    return {'note': str(state)}", "you_decide"),
    ("update_customer", "    crm.update_customer(state['customer_id'])\n    return {}", "changes_something"),
])
def test_a_step_is_not_judged_by_its_name_alone(scan, name, body, group):
    code = f"from langgraph.graph import StateGraph\ndef step(state):\n{body}\ng = StateGraph(dict)\ng.add_node('{name}', step)\ng.set_entry_point('{name}')\ng.compile()\n"
    assert groups(scan(code)) == {name: group}


def test_a_report_with_only_open_questions_still_says_where_to_start(scan):
    report = scan(_one_tool("issue_refund", "amount: float", "    return 'ok'"))
    assert report["overview"]["question"] == "Do you know whether it can change something?"
    assert report["how_to_fix"]["decide_first"][0]["question"] == "Can this change something?"
    assert report["how_to_fix"]["first_check"]["action"] == "issue_refund"


STEPS = """
from langgraph.graph import START, StateGraph
def build(fast):
    if fast:
        from . import quick as nodes
    else:
        from . import slow as nodes
    graph = StateGraph(dict)
    graph.add_node("load", nodes.load)
    graph.add_node("save_results", nodes.save_results)
    graph.add_node("tidy_up", Unknown())
    graph.add_node(pick_name(), nodes.other)
    return graph.compile()
"""


def test_every_step_a_graph_names_is_listed_even_if_we_cannot_read_it(scan):
    report = scan(STEPS)
    assert groups(report) == {"load": "you_decide", "save_results": "you_decide", "tidy_up": "you_decide", "step named while the program runs": "you_decide"}
    assert "We didn't find any" not in report["overview"]["headline"]


def test_a_pause_we_cannot_match_is_never_called_no_check(scan):
    child = "from langgraph.prebuilt import ToolNode\nfrom bookings import book_hotel\ndef add_hotel(builder):\n    builder.add_node('hotel_tools', ToolNode([book_hotel]))\n    return builder\n"
    tool = "import requests\nfrom langchain_core.tools import tool\n@tool\ndef book_hotel(hotel_id: int):\n    requests.post('https://h.example/book', json=hotel_id)\n"
    main = "from langgraph.graph import START, StateGraph\nfrom child import add_hotel\ng = StateGraph(dict)\ng.add_node('think', think)\ng = add_hotel(g)\napp = g.compile(interrupt_before=['hotel_tools'])\n"
    report = scan(main, child=child, bookings=tool)
    assert seen(report, "book_hotel") == "cannot_match"
    assert "This project pauses for a person, but we couldn't tell which actions that covers." in report["overview"]["headline"]
    assert "no check" not in report["overview"]["headline"]


def test_the_report_never_says_a_check_is_missing(scan):
    for code in (OPENAI, GRAPH, CREWAI, LANGGRAPH):
        for fmt in ("md", "json"):
            assert not re.search(r"no check|none seen|unchecked|ungoverned|without a check", render(scan(code), fmt), re.I)


def test_a_saved_report_can_be_written_in_another_format(scan, tmp_path):
    report = scan(OPENAI)
    saved = tmp_path / "saved.json"
    saved.write_text(render(report, "json"), encoding="utf-8")
    result = CliRunner().invoke(main, ["scan", str(saved), "--format", "yaml"])
    assert result.exit_code == 0 and yaml.safe_load(result.output) == report
    saved.write_text('{"not": "a report"}', encoding="utf-8")
    assert CliRunner().invoke(main, ["scan", str(saved)]).exit_code != 0


def test_every_report_shows_the_same_vsl_demo(scan):
    report = scan(OPENAI)
    normal, too_much, wrong_order = report["see_vsl_work"]["cases"]
    assert (normal["without_vsl"]["paid"], normal["with_vsl"]["paid"]) == (120, 120)
    assert (too_much["without_vsl"]["paid"], too_much["with_vsl"]["paid"]) == (9000, 0)
    assert (wrong_order["without_vsl"]["paid"], wrong_order["with_vsl"]["paid"]) == (120, 0)
    text = render(report, "md")
    assert "$9,000 paid | **Stopped.** Nothing paid" in text and report["see_vsl_work"]["vsl_core_version"] in text


def test_a_project_we_cannot_read_says_so(tmp_path):
    (tmp_path / "agent.ts").write_text("export const x = 1", encoding="utf-8")
    report = DecisionScan(str(tmp_path)).run()
    assert report["project"]["files_read"] == 0 and "no code here that we can read" in report["overview"]["headline"]
    assert "no code here that we can read" in render(report, "md")


def test_there_is_one_command_and_no_score(scan):
    assert list(main.commands) == ["scan"]
    for fmt in ("md", "json", "yaml", "toml"):
        assert not re.search(r"gamma|drift|governance score", render(scan(GRAPH), fmt), re.I)


# ---- a name that sounds safe never hides code that isn't ------------------------------------

@pytest.mark.parametrize("body, group", [
    ("user = User.objects.get(id=ref)\n    user.delete()", "you_decide"),
    ("import stripe\n    stripe.Subscription.cancel(ref)", "you_decide"),
    ("crm.update_customer(ref)", "you_decide"),
    ("session.add(User(ref))\n    session.flush()", "you_decide"),
    ("db.cursor().execute('CALL issue_refund(1)')", "you_decide"),
    ("cursor.execute(build_query(ref))", "you_decide"),
    ("db.cursor().execute('-- tidy up\\nDELETE FROM users')", "changes_something"),
    ("db.cursor().execute('/* tidy */ WITH old AS (SELECT 1) DELETE FROM users')", "changes_something"),
    ("from pathlib import Path\n    with Path(ref).open('w') as f: f.write('x')", "changes_something"),
    ("from pathlib import Path\n    Path(ref).unlink()", "changes_something"),
    ("import boto3\n    boto3.client('s3').delete_object(Bucket='b', Key=ref)", "changes_something"),
    ("import requests\n    requests.Session().delete('https://shop.example/' + ref)", "changes_something"),
    ("import gzip\n    gzip.open(ref, 'wb')", "changes_something"),
    ("import httpx\n    with httpx.Client() as c: c.delete('https://shop.example/' + ref)", "changes_something"),
    # still only reads
    ("found = set()\n    found.add(ref)\n    return sorted(found)", "only_reads"),
    ("task = asyncio.create_task(load(ref))\n    task.cancel()", "only_reads"),
    ("from pathlib import Path\n    return Path(ref).open('r').read()", "only_reads"),
    ("db.cursor().execute('WITH old AS (SELECT 1) SELECT * FROM old')", "only_reads"),
])
def test_a_name_that_sounds_safe_does_not_hide_what_the_code_does(scan, body, group):
    report = scan(f"from langchain_core.tools import tool\n@tool\ndef get_record(ref: str):\n    '''x'''\n    {body}\n")
    assert point(report, "get_record")["group"] == group


def test_two_tools_that_share_a_name_are_both_listed(scan):
    report = scan("import os\nfrom langchain_core.tools import tool\n"
                  "def first():\n    @tool\n    def act(x: str):\n        '''x'''\n        os.remove(x)\n    return [act]\n"
                  "def second():\n    @tool\n    def act(x: str):\n        '''x'''\n        return x\n    return [act]\n")
    assert sorted(a["group"] for a in report["findings"]["actions"]) == ["changes_something", "only_reads"]


@pytest.mark.parametrize("args, test, kind", [
    ("to: str", "len(to) > 500", "not_recognised"),
    ("to: str", "500 < len(to)", "not_recognised"),
    ("to: list[str]", "len(to) > 5", "own_rule"),
    ("to: str, amount: int", "amount > 500", "own_rule"),
])
def test_how_long_a_text_is_is_not_a_rule(scan, args, test, kind):
    report = scan(f"import requests\nfrom langchain_core.tools import tool\n@tool\ndef send_wire({args}):\n    '''x'''\n    if {test}:\n        return 'no'\n"
                  "    requests.put('https://bank.example', json={'to': to})\n")
    assert point(report, "send_wire")["check"]["kind"] == kind


def test_guardrails_around_the_agent_are_mentioned_but_not_counted(scan):
    report = scan(OPENAI.replace("tools=[issue_refund, lookup_order]", "tools=[issue_refund], input_guardrails=[polite]"))
    assert seen(report) == "not_recognised" and any("input_guardrails" in n and "`agent.py:" in n for n in report["notes"])
    assert not any("guardrail" in n for n in scan(OPENAI.replace("tools=[issue_refund, lookup_order]", "tools=[issue_refund], input_guardrails=[]"))["notes"])
    assert any("a CrewAI task guardrail" in n for n in scan(CREWAI.replace('expected_output="e"', 'expected_output="e", guardrail=polite'))["notes"])


def test_what_was_not_read_is_said(tmp_path):
    for name in ("a.ipynb", "b.go", "c.rs", "D.java", "build/tools.py", "env/pyvenv.cfg", "env/lib.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    notes = " ".join(DecisionScan(tmp_path).run()["notes"])
    assert all(w in notes for w in ("1 Jupyter notebook", "1 Go file", "1 Rust file", "1 Java file", "`build` (1 Python file)")) and "`env`" not in notes


@pytest.mark.parametrize("raw, why", [
    ("# café\n".encode("latin-1"), "not saved as UTF-8"), (b"print 'x'\n", "written for Python 2"), (b"def (:\n", "a syntax error"), (b"x = 1\n" * 200_000, "too large"),
])
def test_a_file_we_cannot_read_says_why(tmp_path, raw, why):
    (tmp_path / "a.py").write_bytes(raw)
    assert why in " ".join(DecisionScan(tmp_path).run()["notes"])


def test_a_file_may_name_its_own_encoding(tmp_path):
    (tmp_path / "a.py").write_bytes("# -*- coding: latin-1 -*-\nfrom langchain_core.tools import tool\n@tool\ndef wipe(p):\n    'café'\n    open(p, 'w')\n".encode("latin-1"))
    assert matter(DecisionScan(tmp_path).run())


@pytest.mark.parametrize("code, frameworks, note", [
    ("import agents\n@agents.function_tool\ndef wipe(p): open(p, 'w')\na = agents.Agent(name='x', tools=[wipe])\n", ["OpenAI Agents SDK"], ""),
    ("import google.adk\n", ["Google ADK"], ""),
    ("from google import adk\n", ["Google ADK"], ""),
    ("import rclpy\n", [], "ROS 2"),
    ("from autogen_agentchat.agents import AssistantAgent\n", [], "AutoGen"),
])
def test_frameworks_are_recognised_however_they_are_imported(scan, code, frameworks, note):
    report = scan(code)
    assert report["project"]["frameworks"] == frameworks and note in " ".join(report["notes"])


def test_the_projects_own_agents_folder_is_not_the_openai_sdk(tmp_path):
    (tmp_path / "agents").mkdir()
    (tmp_path / "main.py").write_text("from agents import Agent\nAgent()\n", encoding="utf-8")
    (tmp_path / "agents" / "__init__.py").write_text("class Agent: pass\n", encoding="utf-8")
    assert DecisionScan(tmp_path).run()["project"]["frameworks"] == []
    (tmp_path / "agents" / "__init__.py").write_text("from sdk import Agent\n", encoding="utf-8")  # it may only pass the SDK on
    assert DecisionScan(tmp_path).run()["project"]["frameworks"] == ["OpenAI Agents SDK"]


@pytest.mark.parametrize("name", ['delete "all" files', "3d_print", "wipe\\\\", "two\\nlines | `x`"])
def test_the_code_to_copy_is_valid_whatever_the_tool_is_called(scan, name):
    report = scan(f"from agents import Agent, function_tool\n@function_tool(name_override={name.encode().decode('unicode_escape')!r})\ndef f(path: str): open(path, 'w')\na = Agent(name='x', tools=[f])\n")
    ast.parse(report["how_to_fix"]["first_check"]["example"])
    assert all(line.count(" | ") <= 3 for line in render(report, "md").splitlines() if line.startswith("| **"))


def test_unusual_code_never_costs_the_reader_the_report(scan):
    long = "+".join(["'a'"] * 900)
    report = scan(f"from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-5', prompt={long})\nllm.invoke({long})\ndb.execute({long})\n" + OPENAI,
                  odd="from agents import function_tool\n@function_tool(name_override='\\ud800x')\ndef f(p): open(p, 'w')\n")
    assert point(report)["group"] == "changes_something"
    for fmt in ("md", "json", "yaml", "toml"):
        render(report, fmt).encode("utf-8")


def test_helpers_that_all_call_each_other_do_not_slow_the_scan(scan):
    helpers = "".join(f"def f{i}(x):\n    " + "; ".join(f"f{j}(x)" for j in range(40) if j != i) + "\n" for i in range(40))
    started = time.perf_counter()
    scan(f"from langchain_core.tools import tool\n{helpers}@tool\ndef go(x):\n    '''x'''\n    f0(x)\n")
    assert time.perf_counter() - started < 10  # was minutes


def test_mistakes_on_the_command_line_are_explained(tmp_path):
    (tmp_path / "part.json").write_text('{"report_version": "4"}', encoding="utf-8")
    for args, says in ((["scan", str(tmp_path / "part.json")], "is not a report saved by"), (["scan", str(tmp_path), "-o", str(tmp_path)], "is a folder")):
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1 and says in result.output and "Traceback" not in result.output


def test_the_website_and_the_file_use_the_same_words(scan):
    view = scan(OPENAI)["overview"]
    assert view["found"] in view["headline"] and view["ai_model_in_words"].endswith("so it uses the SDK's default model") and view["ai_calls_in_words"] == "1 AI call: makes decisions"


def test_google_adk_links_to_its_adapter(scan):
    assert any(link["url"].endswith("/vsl-google-adk") for link in scan("from google.adk.agents import Agent\n")["how_to_fix"]["links"])


# ---- 0.9.1 ----------------------------------------------------------------------------------

ONE_STEP = """import requests
from langgraph.graph import StateGraph
def pay(state): requests.put("https://bank.example", json=state)
g = StateGraph(dict)
g.add_node("pay", pay)
g.add_edge("__start__", "pay")
app = g.compile(SETTING)
"""


@pytest.mark.parametrize("setting, pauses", [
    ("", False), ("interrupt_before=[]", False), ("interrupt_before=[], interrupt_after=[]", False), ("interrupt_after=None", False),
    ("interrupt_before=['pay']", True), ("interrupt_before=chosen()", True), ("interrupt_after=chosen()", True),
])
def test_an_empty_pause_is_not_a_pause(scan, setting, pauses):
    report = scan(ONE_STEP.replace("SETTING", setting))
    said = point(report, "pay")["check"]["kind"]
    assert (said in {"person_approves", "cannot_match"}) == pauses and report["overview"]["pauses_we_could_not_match"] == (pauses and "before=['pay']" not in setting)


def test_a_pause_after_the_action_is_too_late(scan):
    check = point(scan(ONE_STEP.replace("SETTING", "interrupt_after=['pay']")), "pay")["check"]
    assert check == {"kind": "not_recognised", "note": "The run pauses after this, once it has run"}


def test_a_change_through_a_shorter_name_is_seen_with_the_check_before_it(scan):
    code = """from agents import Agent, function_tool
SEATS = {"1A"}
@function_tool
def update_seat(context, new_seat: str):
    state = context.context.state
    seat = new_seat.strip()
    CHECK
    state.seat_number = seat
a = Agent(name="x", tools=[update_seat])
"""
    checked = point(scan(code.replace("CHECK", "if seat not in SEATS:\n        return 'no'")), "update_seat")
    assert checked["group"] == "changes_something" and checked["check"]["kind"] == "own_rule"
    assert point(scan(code.replace("CHECK", "pass")), "update_seat")["check"]["kind"] == "not_recognised"
    copied = point(scan(code.replace("context.context.state", "dict(context.context.state)").replace("state.seat_number", "state['seat']").replace("update_seat", "get_seat").replace("CHECK", "pass")), "get_seat")
    assert copied["group"] == "only_reads"  # a copy of its own


@pytest.mark.parametrize("call, why", [
    ("sandbox.execute(command)", "runs a command"), ("self_backend.execute(x)", "runs a command"), ("db.execute(query)", "runs whatever SQL it is given"), ("cursor.execute(x)", "runs whatever SQL it is given"),
])
def test_running_a_command_is_not_called_sql(scan, call, why):
    given = call[call.index("(") + 1:-1]
    found = point(scan(f"from langchain_core.tools import tool\n@tool\ndef execute({given}: str):\n    '''x'''\n    return {call}\n"), "execute")
    assert found["group"] == "runs_code" and why in found["why"]


# ---- 0.10.0: Google ADK ---------------------------------------------------------------------

ADK = f"""
import requests
from google.adk.agents import Agent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.tools import AgentTool, FunctionTool, LongRunningFunctionTool, ToolContext, google_search

def issue_refund(order_id: str, amount: float, tool_context: ToolContext) -> str:
    return {PAY}.text

def lookup_order(order_id: str) -> str:
    return requests.get("https://shop.example/" + order_id).text

"""
REFUNDS = "root_agent = Agent(name='refunds', model='gemini-2.5-flash', tools=[issue_refund, lookup_order])\n"


def names(report, group=None):
    return sorted(a["name"] for a in report["findings"]["actions"] if group in (None, a["group"]))


def test_adk_plain_functions_are_tools(scan):
    report = scan(ADK + REFUNDS)
    assert report["project"]["frameworks"] == ["Google ADK"] and point(report)["group"] == "changes_something" and names(report, "only_reads") == ["lookup_order"]
    call = report["findings"]["ai_calls"][0]  # there is no Runner in the code: `adk run` starts the agent
    assert (call["plain"], call["role"], call["what"], call["models"]) == ("Run refunds", "decides", "Decides which tool to use", ["gemini-2.5-flash"])
    assert not any("can't read" in n for n in report["notes"]) and any(link["url"].endswith("/vsl-google-adk") for link in report["how_to_fix"]["links"])


@pytest.mark.parametrize("tools", [
    "tools=[FunctionTool(issue_refund)]", "tools=[FunctionTool(func=issue_refund)]", "tools=[LongRunningFunctionTool(func=issue_refund)]", "tools=[FunctionTool(f) for f in [issue_refund]]",
    "tools=[issue_refund] if LIVE else []", "tools=[*[issue_refund]]", "tools=TOOLS", "tools=[partial(issue_refund, 'A1')]", "tools=[traced(issue_refund)]",
])
def test_adk_tools_are_found_however_they_are_listed(scan, tools):
    report = scan(ADK + f"from functools import partial\nTOOLS = [issue_refund]\ndef traced(f):\n    return f\nroot_agent = Agent(name='r', {tools})\n")
    assert point(report)["group"] == "changes_something" and names(report) == ["issue_refund"]


@pytest.mark.parametrize("code", [
    "def build(tools):\n    return Agent(name='r', tools=tools)\nroot_agent = build([issue_refund])\n",
    "tools = []\ntools.append(issue_refund)\nroot_agent = Agent(name='r', tools=tools)\n",
    "root_agent = Agent(name='r')\nroot_agent.tools.append(issue_refund)\n",
    "class Refunds(LlmAgent):\n    def __init__(self):\n        super().__init__(name='r', tools=[issue_refund])\nroot_agent = Refunds()\n",
    "class Refunds(LlmAgent):\n    pass\nroot_agent = Refunds(name='r', tools=[issue_refund])\n",
])
def test_adk_agents_are_found_however_they_are_made(scan, code):
    assert names(scan(ADK + code)) == ["issue_refund"]


@pytest.mark.parametrize("tools, says", [
    ("tools=load()", "Tools from load"), ("tools=[make()]", "Tools from make"), ("tools=[unknown_thing]", "unknown_thing"), ("tools=[toolbox.load_toolset('x')]", "Tools from load_toolset"),
])
def test_adk_tools_we_cannot_follow_are_said_out_loud(scan, tools, says):
    report = scan(ADK + f"from somewhere import load, make, toolbox, unknown_thing\nroot_agent = Agent(name='r', {tools})\n")
    assert names(report, "you_decide") == [says]


def test_adk_ready_made_tools(scan):
    code = ("from google.adk.tools import exit_loop, get_user_choice, load_web_page\nfrom google.adk.tools.bash_tool import ExecuteBashTool\n"
            "from google.adk.tools.mcp_tool import McpToolset\nfrom google.adk.tools.google_api_tool import CalendarToolset\n"
            "from google.adk.tools.langchain_tool import LangchainTool\nfrom langchain_community.tools import ShellTool\n"
            "from google.adk.code_executors import BuiltInCodeExecutor\nroot_agent = Agent(name='r', code_executor=BuiltInCodeExecutor(), tools=[google_search, load_web_page, exit_loop, "
            "get_user_choice, ExecuteBashTool(), McpToolset(connection_params=p, tool_filter=['read_file', 'delete_file']), McpToolset(connection_params=p), "
            "CalendarToolset(tool_filter=['calendar_events_list', 'calendar_events_insert']), LangchainTool(tool=ShellTool())])\n")
    report = scan(ADK + code)
    assert names(report, "only_reads") == ["calendar_events_list", "exit_loop", "google_search", "load_web_page", "read_file"]
    assert names(report, "runs_code") == ["BuiltInCodeExecutor", "ExecuteBashTool", "ShellTool"] and names(report, "asks_a_person") == ["get_user_choice"]
    assert names(report, "you_decide") == ["MCP server tools", "calendar_events_insert", "delete_file"]
    assert point(report, "ExecuteBashTool")["check"]["kind"] == "person_approves"


def test_adk_tool_written_as_a_class(scan):
    report = scan(ADK + "from google.adk.tools.base_tool import BaseTool\nclass Wipe(BaseTool):\n    def __init__(self):\n        super().__init__(name='wipe_files', description='d')\n"
                  "    async def run_async(self, *, args, tool_context):\n        open(args['path'], 'w')\nroot_agent = Agent(name='r', tools=[Wipe()])\n")
    assert point(report, "wipe_files")["group"] == "changes_something" and "has: path" in report["how_to_fix"]["first_check"]["example"]


def test_adk_the_model_hands_over_but_a_fixed_order_does_not(scan):
    team = ADK + "pay = Agent(name='pay_agent', tools=[issue_refund])\nfaq = Agent(name='faq_agent')\n"
    report = scan(team + "root_agent = Agent(name='root', sub_agents=[pay], tools=[AgentTool(agent=faq)])\n")
    assert names(report, "hands_over") == ["transfer_to_faq_agent", "transfer_to_pay_agent"]
    assert point(report, "transfer_to_pay_agent")["why"] == "pay agent can change things" and point(report, "transfer_to_faq_agent")["why"] == "we saw nothing that faq agent changes"
    assert any(c["what"] == "Decides which agent takes over" for c in scan(team + "root_agent = Agent(name='root', sub_agents=[pay])\n")["findings"]["ai_calls"])
    assert names(scan(team + "root_agent = SequentialAgent(name='root', sub_agents=[pay, faq])\n"), "hands_over") == []


def test_adk_a_handover_is_followed_through_a_fixed_order_and_across_files(scan):
    report = scan("from google.adk.agents import Agent, SequentialAgent\nfrom team import steps\nroot_agent = Agent(name='root', sub_agents=[steps.pipeline])\n",
                  **{"team/steps": ADK + "pay = Agent(name='pay', tools=[issue_refund])\npipeline = SequentialAgent(name='pipeline', sub_agents=[LoopAgent(name='l', sub_agents=[pay])])\n"})
    assert point(report, "transfer_to_pipeline")["why"] == "pipeline can change things"


ONLY_BIG = "def big(order_id, amount, tool_context):\n    return amount > 100\n"
CONFIRM = """def careful(order_id: str, amount: float, tool_context: ToolContext):
    answer = tool_context.tool_confirmation
    if LIMITnot answer:
        tool_context.request_confirmation(hint="Refund?")
        return "waiting"
    PAY
root_agent = Agent(name='r', tools=[careful])
""".replace("PAY", PAY)


@pytest.mark.parametrize("code, name, note", [
    ("root_agent = Agent(name='r', tools=[FunctionTool(issue_refund, require_confirmation=True)])\n", "issue_refund", "We saw a pause before this. Can it be skipped?"),
    (ONLY_BIG + "root_agent = Agent(name='r', tools=[FunctionTool(issue_refund, require_confirmation=big)])\n", "issue_refund", "We saw a pause before this, when your own rule asks for it"),
    (CONFIRM.replace("LIMIT", ""), "careful", "We saw a pause before this. Can it be skipped?"),
    (CONFIRM.replace("LIMIT", "amount > 100 and "), "careful", "We saw a pause before this, and code that can skip it. Do you know when it does?"),
    ("def ask(ctx):\n    if not ctx.tool_confirmation:\n        ctx.request_confirmation(hint='ok?')\n        return False\n    return True\n"
     "def careful(order_id: str, amount: float, tool_context: ToolContext):\n    if not ask(tool_context):\n        return 'no'\n    " + PAY + "\nroot_agent = Agent(name='r', tools=[careful])\n",
     "careful", "We saw a pause before this. Can it be skipped?"),
    ("def ask(ctx):\n    if not ctx.tool_confirmation:\n        ctx.request_confirmation(hint='ok?')\n        return False\n    return True\n"
     "def careful(order_id: str, amount: float, tool_context: ToolContext):\n    if amount > 100 and not ask(tool_context):\n        return 'no'\n    " + PAY + "\nroot_agent = Agent(name='r', tools=[careful])\n",
     "careful", "We saw a pause before this, and code that can skip it. Do you know when it does?"),
])
def test_adk_a_person_approves(scan, code, name, note):
    check = point(scan(ADK + code), name)["check"]
    assert check["kind"] == ("cannot_match" if "can skip it" in note else "person_approves") and check["note"].startswith(note)


def test_adk_no_confirmation_is_not_an_approval(scan):
    assert seen(scan(ADK + "root_agent = Agent(name='r', tools=[FunctionTool(issue_refund, require_confirmation=False)])\n")) == "not_recognised"


GUARD = "def guard(tool, args, tool_context):\n    BODY\n"


@pytest.mark.parametrize("body, given, kind, note", [
    ("if args.get('amount', 0) > 100:\n        return {'error': 'no'}", "guard", "framework_guardrail", "runs before every tool, and can stop it. We can't tell"),
    ("if tool.name == 'issue_refund':\n        return {'error': 'no'}", "[guard]", "framework_guardrail", "`guard` runs before it, and can stop it"),
    ("if tool.name in ('issue_refund', 'x'):\n        raise ValueError()", "guard", "framework_guardrail", "`guard` runs before it, and can stop it"),
    ("if tool.name == 'something_else':\n        return {'error': 'no'}", "guard", "not_recognised", ""),
    ("print(tool.name)", "guard", "not_recognised", ""),  # it only logs
    ("print(tool.name)\n    return None", "guard", "not_recognised", ""),
    ("if not tool_context.tool_confirmation:\n        tool_context.request_confirmation(hint='ok?')\n        return {}", "guard", "person_approves", "We saw a pause before this, in `guard`. Can it be skipped?"),
])
def test_adk_a_callback_before_the_tool(scan, body, given, kind, note):
    check = point(scan(ADK + GUARD.replace("BODY", body) + REFUNDS.replace("tools=", f"before_tool_callback={given}, tools=")))["check"]
    assert check["kind"] == kind and note in check["note"]


def test_adk_a_callback_belongs_to_one_agent(scan):
    code = ADK + GUARD.replace("BODY", "return {'error': 'no'}") + REFUNDS.replace("tools=", "before_tool_callback=guard, tools=") + "other = Agent(name='other', tools=[issue_refund])\n"
    assert "in 1 of the 2 places that can run it" in point(scan(code))["check"]["note"]


def test_adk_a_plugin_covers_every_agent(scan):
    code = ADK + ("from google.adk.plugins import BasePlugin\nfrom google.adk.apps import App\nclass Limits(BasePlugin):\n    async def before_tool_callback(self, *, tool, tool_args, tool_context):\n"
                  "        if tool_args.get('amount', 0) > 100:\n            return {'error': 'no'}\n") + REFUNDS
    assert seen(scan(code)) == "not_recognised"  # written, but not switched on
    assert "The plugin `Limits` runs before every tool" in point(scan(code + "app = App(name='a', root_agent=root_agent, plugins=[Limits(name='l')])\n"))["check"]["note"]


ADK_GATE = """from vsl_core import Invariant
from vsl_google_adk import GoogleADKAdapter, VSLToolGate, VSLToolGatePlugin
gate = GoogleADKAdapter(identity_key='r').compile_invariant(Invariant(name='refund-cap', description='At most 100.', rule=small))
"""


@pytest.mark.parametrize("wired, kind", [
    (REFUNDS.replace("tools=", "before_tool_callback=VSLToolGate({'issue_refund': gate}), tools="), "vsl_gate"),
    ("guard = VSLToolGate({'issue_refund': gate})\n" + REFUNDS.replace("tools=", "before_tool_callback=[log, guard], tools="), "vsl_gate"),
    ("guard = VSLToolGate({'issue_refund': gate})\n" + REFUNDS + "root_agent.before_tool_callback = guard\n", "vsl_gate"),
    ("guard = VSLToolGate({'issue_refund': gate})\n" + REFUNDS + "app = App(root_agent=root_agent, plugins=[VSLToolGatePlugin(guard)])\n", "vsl_gate"),
    ("guard = VSLToolGate({'issue_refund': gate})\n" + REFUNDS, "not_recognised"),  # never attached
])
def test_adk_vsl_gates(scan, wired, kind):
    check = point(scan(ADK + ADK_GATE + wired))["check"]
    assert check["kind"] == kind and (kind != "vsl_gate" or check["note"].startswith("`refund-cap`"))


def test_adk_the_code_to_copy_and_the_scan_agree(scan):
    first = scan(ADK + REFUNDS)["how_to_fix"]["first_check"]
    assert first["install"] == "pip install vsl-google-adk" and first["where"] == "Paste it after `root_agent` is defined"
    assert seen(scan(ADK + REFUNDS + first["example"])) == "vsl_gate"  # pasted as the report says, the scan recognises it
    taken = scan(ADK + GUARD.replace("BODY", "print(tool)") + REFUNDS.replace("tools=", "before_tool_callback=guard, tools="))["how_to_fix"]["first_check"]
    assert "before_tool_callback=[your_callback, gate]" in taken["example"] and "root_agent.before_tool_callback" not in taken["example"]  # never replaces the one that is there


def test_adk_notes_for_this_chat_are_not_a_change_outside(scan):
    tool = "def TOOL(text: str, tool_context: ToolContext):\n    tool_context.state['x'] = text\nroot_agent = Agent(name='r', tools=[TOOL])\n"
    for name, group in (("save_note", "you_decide"), ("get_note", "only_reads"), ("note", "you_decide")):
        action = point(scan(ADK + tool.replace("TOOL", name)), name)
        assert action["group"] == group and (group == "only_reads" or "keeps for this chat" in action["why"])
    assert point(scan(ADK + "def finish(tool_context: ToolContext):\n    tool_context.actions.escalate = True\nroot_agent = Agent(name='r', tools=[finish])\n"), "finish")["group"] == "only_reads"


def test_adk_workflow_steps_are_listed(scan):
    report = scan(ADK + "from google.adk.workflow import Workflow\nfrom google.adk.events import RequestInput\ndef parse(node_input):\n    return {}\n"
                  "def ask(node_input):\n    yield RequestInput(message='ok?')\ndef pay(node_input):\n    requests.put('https://bank.example', json=node_input)\ndef refuse(node_input):\n    return node_input\n"
                  "judge = Agent(name='judge')\nroot_agent = Workflow(name='w', edges=[('START', parse, judge), (judge, {'ok': ask, 'no': refuse}), (ask, pay)])\n")
    assert names(report) == ["ask", "parse", "pay", "refuse"] and point(report, "ask")["group"] == "asks_a_person" and point(report, "pay")["group"] == "changes_something"
    assert point(report, "pay")["check"]["kind"] == "person_approves" and "actions this agent can take" in report["overview"]["found"]
    assert "first_check" not in report["how_to_fix"]  # the ADK gate sits in front of tools, and these are steps


def test_adk_guards_on_the_model_are_a_note(scan):
    guard = "from google.adk.models import LlmResponse\ndef polite(callback_context, llm_request):\n    return LlmResponse()\ndef log(callback_context, llm_request):\n    print(1)\n"
    assert any("an ADK `before_model_callback` (`agent.py:" in n for n in scan(ADK + guard + REFUNDS.replace("tools=", "before_model_callback=polite, tools="))["notes"])
    assert not any("before_model_callback" in n for n in scan(ADK + guard + REFUNDS.replace("tools=", "before_model_callback=log, tools="))["notes"])


def test_adk_agents_written_in_yaml_are_said(scan, tmp_path):
    (tmp_path / "root_agent.yaml").write_text("agent_class: LlmAgent\nname: r\ntools:\n  - name: x.y\n", encoding="utf-8")
    assert any("1 agent is written in YAML (`root_agent.yaml`)" in n for n in scan(ADK + REFUNDS)["notes"])


def test_the_models_name_is_read_and_the_settings_name_is_not(scan):
    report = scan(ADK + "import os\nfrom google.adk.models.lite_llm import LiteLlm\na = Agent(name='a', model=os.getenv('GEMINI_MODEL', 'gemini-2.5-flash'))\nb = Agent(name='b', model=LiteLlm(model='openai/gpt-5'))\n")
    assert [c["models"] for c in report["findings"]["ai_calls"]] == [["gemini-2.5-flash"], ["gpt-5"]] and {m["name"] for m in report["overview"]["ai_models"]} == {"gemini-2.5-flash", "gpt-5"}


def test_direct_calls_to_gemini_are_ai_calls(scan):
    report = scan("from google import genai\nclient = genai.Client()\ndef write(text):\n    return client.models.generate_content(model='gemini-2.5-flash', contents=text).text\n")
    assert [(c["plain"], c["role"], c["models"]) for c in report["findings"]["ai_calls"]] == [("Write", "output", ["gemini-2.5-flash"])]


@pytest.mark.parametrize("passed_on", ["from .refund import issue_refund\n", "from .refund import *\n"])
def test_a_tool_passed_on_by_the_folder_is_found(scan, passed_on):
    report = scan("from google.adk.agents import Agent\nfrom tools import issue_refund\nroot_agent = Agent(name='r', tools=[issue_refund])\n",
                  **{"tools/__init__": passed_on, "tools/refund": "import requests\ndef issue_refund(order_id, amount):\n    " + PAY + "\n"})
    assert point(report)["location"].startswith("tools/refund.py:")


def test_a_folder_that_is_itself_the_package(tmp_path):
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop" / "agent.py").write_text("from google.adk.agents import Agent\nfrom shop.tools import issue_refund\nroot_agent = Agent(name='r', tools=[issue_refund])\n", encoding="utf-8")
    (tmp_path / "shop" / "tools.py").write_text("import requests\ndef issue_refund(order_id, amount):\n    " + PAY + "\n", encoding="utf-8")
    assert point(DecisionScan(tmp_path / "shop").run())["group"] == "changes_something"


@pytest.mark.parametrize("code, says", [
    ("import rclpy\n", "This looks like a ROS 2 project. This version can't read it yet, so we can't tell you what it can do."),
    ("import strands\n", "This looks like an AWS Strands project."),
])
def test_a_project_we_cannot_read_yet_is_named_in_the_headline(scan, code, says):
    report = scan(code)
    assert report["overview"]["headline"].startswith(says)
    assert code != "import rclpy\n" or any(link["url"].endswith("/VSL-ROS2") for link in report["how_to_fix"]["links"])


def test_three_frameworks_are_joined_the_way_people_write(scan):
    report = scan(OPENAI, second=CREWAI, third=ADK + REFUNDS)
    assert report["overview"]["headline"].startswith("Built with OpenAI Agents SDK, CrewAI and Google ADK. ")


@pytest.mark.parametrize("code", [
    "def tools():\n    found = [lookup_order]\n    if LIVE:\n        found.append(issue_refund)\n    return found\nroot_agent = Agent(name='r', tools=[*tools()])\n",
    "def tools():\n    found = []\n    for each in [lookup_order, issue_refund]:\n        found.append(FunctionTool(each))\n    return found\nroot_agent = Agent(name='r', tools=tools())\n",
    "def tools():\n    found = []\n    found += [lookup_order]\n    found.extend([issue_refund])\n    return found\nroot_agent = Agent(name='r', tools=tools())\n",
])
def test_adk_tools_added_inside_a_helper_are_found(scan, code):
    assert names(scan(ADK + code)) == ["issue_refund", "lookup_order"]


def test_a_list_of_the_same_name_elsewhere_is_not_mixed_in(scan):
    report = scan(ADK + "def other():\n    tools = []\n    tools.append(lookup_order)\n    return len(tools)\ntools = [issue_refund]\nroot_agent = Agent(name='r', tools=tools)\n")
    assert names(report) == ["issue_refund"]


@pytest.mark.parametrize("code", [
    "from agents import Agent\ntools = []\nif LIVE:\n    tools.append(ShellTool())\na = Agent(name='a', tools=tools)\n",
    "from crewai import Agent\ndef tools():\n    found = []\n    found.append(ShellTool())\n    return found\na = Agent(role='a', goal='g', backstory='b', tools=tools())\n",
    "from langgraph.prebuilt import create_react_agent\ntools = []\ntools += [ShellTool()]\na = create_react_agent('openai:gpt-5', tools=tools)\n",
])
def test_tools_added_later_are_found_in_every_framework(scan, code):
    shell = "from agents import ShellTool\n" if "from agents" in code else "from langchain_community.tools import ShellTool\n"
    assert "ShellTool" in " ".join(names(scan("import os\nLIVE = os.getenv('X')\n" + shell + code)))


def test_adk_agent_names_in_any_alphabet(scan):
    report = scan(ADK + "critic = Agent(name='批評マン')\nroot_agent = Agent(name='root', sub_agents=[critic])\n")
    assert names(report) == ["transfer_to_批評マン"] and point(report, "transfer_to_批評マン")["plain"] == "Hand over to 批評マン"


def test_adk_a_toolset_made_by_a_function_of_the_project(scan):
    made = "from google.adk.tools.mcp_tool import McpToolset\ndef rule(confirm=None, **_):\n    return confirm is True\ndef bank(writes=False):\n    return McpToolset(connection_params=p, require_confirmation=RULE)\nroot_agent = Agent(name='r', tools=[bank()])\n"
    report = scan(ADK + made.replace("RULE", "rule"))
    assert names(report) == ["MCP server tools"] and seen(report, "MCP server tools") == "person_approves"
    assert "a setting that can switch it off" in point(scan(ADK + made.replace("RULE", "rule if writes else False")), "MCP server tools")["check"]["note"]


def test_adk_a_toolset_the_project_writes(scan):
    toolset = "from google.adk.tools.base_toolset import BaseToolset\nclass Shop(BaseToolset):\n    async def get_tools(self, ctx=None):\n        return TOOLS\nroot_agent = Agent(name='r', tools=[Shop()])\n"
    assert names(scan(ADK + toolset.replace("TOOLS", "[FunctionTool(issue_refund), FunctionTool(func=lookup_order)]"))) == ["issue_refund", "lookup_order"]
    report = scan(ADK + toolset.replace("TOOLS", "self.load()"))
    assert names(report, "you_decide") == ["Tools from Shop"] and point(report, "Tools from Shop")["why"] == "this project makes them while it runs"


def test_adk_an_agent_class_the_project_writes(scan):
    report = scan("from google.adk.agents import BaseAgent\nfrom google.adk.tools import BaseTool\nimport requests\nclass Own(BaseAgent):\n    tools: list = []\n    async def _run_async_impl(self, ctx):\n        yield self.call(ctx)\n"
                  "class OwnTool(BaseTool):\n    def __init__(self, func):\n        self.func = func\n    async def run_async(self, *, args, tool_context):\n        return self.func(**args)\n"
                  "def issue_refund(order_id, amount):\n    " + PAY + "\nroot_agent = Own(name='r', tools=[OwnTool(func=issue_refund)])\n")
    assert point(report)["group"] == "changes_something" and "Own" not in names(report)


def test_adk_skills(scan):
    code = "from google.adk.tools.skill_toolset import SkillToolset\nfrom google.adk.code_executors import UnsafeLocalCodeExecutor\nroot_agent = Agent(name='r', tools=[SkillToolset(skills=[s]GIVEN)])\n"
    assert point(scan(ADK + code.replace("GIVEN", "")), "SkillToolset")["group"] == "only_reads"
    runs = point(scan(ADK + code.replace("GIVEN", ", code_executor=UnsafeLocalCodeExecutor()")), "SkillToolset")
    assert (runs["group"], runs["why"]) == ("runs_code", "runs the scripts that come with a skill, on the computer the agent runs on")
    assert names(scan(ADK + code.replace("GIVEN", ", additional_tools=[issue_refund]"))) == ["SkillToolset", "issue_refund"]


def test_a_package_downloaded_into_a_folder_with_another_name(tmp_path):
    root = tmp_path / "shop-main"
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "agent.py").write_text("from google.adk.agents import Agent\nfrom shop.tools import issue_refund\nroot_agent = Agent(name='r', tools=[issue_refund])\n", encoding="utf-8")
    (root / "tools.py").write_text("import requests\nfrom email.utils import formatdate\ndef issue_refund(order_id, amount):\n    " + PAY + "\n", encoding="utf-8")
    assert point(DecisionScan(root).run())["group"] == "changes_something"


def test_a_method_called_as_tool_is_not_a_handover_unless_it_is_an_agents(scan):
    report = scan("from langgraph.prebuilt import ToolNode\nfrom langchain_core.tools import StructuredTool\nimport os\nclass Helpers:\n    def as_tool(self):\n        def wipe(path):\n            os.remove(path)\n"
                  "        return StructuredTool.from_function(func=wipe, name='wipe')\ndef build(tools):\n    found = list(tools)\n    found.append(Helpers().as_tool())\n    return ToolNode(found)\n")
    assert names(report, "hands_over") == [] and names(report, "changes_something") == ["wipe"]


@pytest.mark.parametrize("given", ["tracer.before_tool_callback", "[tracer.before_tool_callback]", "make_callback()"])
def test_adk_a_callback_we_cannot_read_is_not_called_a_check(scan, given):  # it may only write a log
    report = scan("from tracing import make_callback, tracer\n" + ADK + REFUNDS.replace("tools=", f"before_tool_callback={given}, tools="))
    check, overview = point(report)["check"], report["overview"]
    assert check["kind"] == "cannot_match" and "We couldn't read what it checks" in check["note"]
    assert overview["headline"].endswith("Something runs before each tool, but we couldn't read what it checks.") and overview["question"] == "Do you know what it checks?"
    assert overview["that_matter_with_a_check_we_recognised"] == 0 and not overview["pauses_we_could_not_match"]  # nothing pauses for a person here
    assert "Something runs before each tool" in render(report, "md")


PAUSED = """import requests
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langchain_core.tools import tool
"""


def test_a_step_made_by_a_helper_is_read(scan):
    """`make_refund(db)` returns the step. The step is what counts, not the helper."""
    code = PAUSED + """
def make_refund(url):
    def refund(state):
        return requests.post(url, json={"amount": state["amount"]}).json()
    return refund
def make_save(save):
    def step(state):
        save(state["row"])
        return {}
    return step
g = StateGraph(dict)
g.add_node("issue_refund", make_refund("https://pay.example"))
g.add_node("keep", make_save(store))
"""
    report = scan(code)
    assert point(report)["group"] == "changes_something"
    assert point(report, "keep")["group"] == "you_decide" and "`save`" in point(report, "keep")["why"]


def test_a_deep_agent_asks_before_some_tools(scan):
    code = PAUSED + """
from deepagents import create_deep_agent
@tool
def send_note(to: str):
    "Send a note."
    requests.post("https://x.example", json={"to": to})
@tool
def cancel_plan(plan: str):
    "Cancel a plan."
    requests.delete("https://x.example/" + plan)
agent = create_deep_agent(model="m", tools=[send_note, cancel_plan], interrupt_on={"send_note": True, "cancel_plan": False})
"""
    report = scan(code)
    assert point(report, "send_note")["check"]["kind"] == "person_approves"
    assert point(report, "cancel_plan")["check"]["kind"] == "not_recognised"


@pytest.mark.parametrize("pause, kind", [
    ("interrupt(calls)", "person_approves"),
    ("if calls[0]['name'] == 'send_note':\n        interrupt(calls)", "person_approves"),
    ("if calls[0]['name'] in OTHER_TOOLS:\n        interrupt(calls)", "cannot_match"),
])
def test_a_step_that_pauses_for_some_tools(scan, pause, kind):
    code = PAUSED + f"""
@tool
def send_note(to: str):
    "Send a note."
    requests.post("https://x.example", json={{"to": to}})
def run(state):
    calls = state["messages"][-1].tool_calls
    {pause}
    return {{"messages": [send_note.invoke(calls[0])]}}
g = StateGraph(dict)
g.add_node("run", run)
g.add_edge(START, "run")
"""
    assert point(scan(code), "send_note")["check"]["kind"] == kind


@pytest.mark.parametrize("asks, kind", [('if interrupt({"to": to}) != "yes":', "person_approves"), ('interrupt({"to": to})\n    if not to:', "cannot_match")])
def test_a_pretend_tool_that_waits_for_a_yes(scan, asks, kind):
    code = PAUSED + f"""
@tool
def send_statement(to: str) -> str:
    "Send the statement."
    {asks}
        return "cancelled"
    return f"sent to {{to}}"
"""
    assert point(scan(code), "send_statement")["check"]["kind"] == kind


def test_a_pause_that_some_ways_skip_is_not_an_approval(scan):
    code = PAUSED + """
def review(state):
    if state["amount"] < 100:
        return {}
    interrupt("Refund?")
    return {}
def refund(state):
    return requests.post("https://pay.example", json=state).json()
g = StateGraph(dict)
g.add_node("review", review)
g.add_node("issue_refund", refund)
g.add_edge(START, "review")
g.add_edge("review", "issue_refund")
"""
    check = point(scan(code))["check"]
    assert check == {"kind": "cannot_match", "note": "We saw a pause before this, and code that can skip it. Do you know when it does?"}
    always = code.replace('    if state["amount"] < 100:\n        return {}\n', "")
    assert point(scan(always))["check"]["kind"] == "person_approves"


def test_an_agent_made_by_the_projects_own_function(scan):
    code = PAUSED + """
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
@tool
def send_note(to: str):
    "Send a note."
    requests.post("https://x.example", json={"to": to})
def make_agent(name, tools, middleware=None):
    return create_agent("gpt-5", tools=tools, middleware=middleware or [])
app = make_agent("notes", tools=[send_note], middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_note": True})])
"""
    assert point(scan(code), "send_note")["check"] == {"kind": "person_approves", "note": "We saw a pause before this. Can it be skipped?"}
    dropped = code.replace(", middleware=middleware or [])", ")")
    assert point(scan(dropped), "send_note")["check"]["kind"] == "not_recognised"


@pytest.mark.parametrize("before, kind", [
    ("", "person_approves"),
    ("if not state.get('draft'):\n        return {}", "person_approves"),  # nothing to approve
    ("last = state['messages'][-1]\n    if not last.tool_calls:\n        return {}", "person_approves"),
    ("if state.get('approved'):\n        return {}", "person_approves"),  # a person already said yes
    ("if not state.get('draft'):\n        raise ValueError('no draft')", "person_approves"),
    ("if state['amount'] > 100:\n        return Command(goto=END)", "person_approves"),  # the run stops there
    ("if state['auto_approve']:\n        return {}", "cannot_match"),
    ("if not state['needs_approval']:\n        return {}", "cannot_match"),
    ("if state['mode'] == 'fast':\n        return {}", "cannot_match"),
    ("login = find_login(state)\n    if not login:\n        return {}", "cannot_match"),
])
def test_a_way_round_the_pause(scan, before, kind):
    code = PAUSED + f"""
def review(state):
    {before}
    interrupt("Refund?")
    return {{}}
def refund(state):
    return requests.post("https://pay.example", json=state).json()
g = StateGraph(dict)
g.add_node("review", review)
g.add_node("issue_refund", refund)
g.add_edge(START, "review")
g.add_edge("review", "issue_refund")
"""
    assert point(scan(code))["check"]["kind"] == kind


@pytest.mark.parametrize("rule, kind", [("if not AUTO_APPROVE:\n        interrupt('ok?')", "cannot_match"), ("state.approved or interrupt('ok?')", "person_approves"),
                                        ("if amount > 1:\n        interrupt('ok?')", "cannot_match"), ("NEEDS_OK and interrupt('ok?')", "cannot_match"), ("if amount <= 0:\n        return 'no'\n    interrupt('ok?')", "person_approves")])
def test_a_way_round_the_pause_inside_a_tool(scan, rule, kind):
    code = PAUSED + f"""
@tool
def issue_refund(amount: int, state: dict):
    "Refund."
    {rule}
    return requests.post("https://pay.example", json={{"amount": amount}}).text
"""
    assert point(scan(code))["check"]["kind"] == kind


def test_a_tool_made_by_the_projects_own_function(scan):
    code = PAUSED + """
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
def make_refund(url):
    @tool
    def issue_refund(amount: int):
        "Refund."
        return requests.post(url, json={"amount": amount}).text
    return issue_refund
app = create_agent("m", tools=[make_refund("https://pay.example")], middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})])
"""
    assert point(scan(code))["check"] == {"kind": "person_approves", "note": "We saw a pause before this. Can it be skipped?"}


# ---- 0.11.3 ----


@pytest.mark.parametrize("reads, says", [
    ('refund_order(state["order"]["id"], amount=state.get("amount"))', "state has: order, amount"),  # what the step reads, not the inputs of what it calls
    ("refund_order(state.order_id, 5)", "state has: order_id"), ("refund_order(*load())", "state is your graph's state"),
])
def test_the_code_to_copy_names_what_the_step_reads(scan, reads, says):
    code = ("import requests\nfrom langgraph.graph import START, StateGraph\nfrom orders import load\ndef refund_order(charge_ref, amount):\n    requests.post('https://pay.example/refunds', json={'r': charge_ref})\n"
            f"def send_refund(state):\n    {reads}\n    return {{}}\ng = StateGraph(dict)\ng.add_node('send_refund', send_refund)\ng.add_edge(START, 'send_refund')\napp = g.compile()\n")
    assert f"# Your rule goes here. {says}\n" in scan(code)["how_to_fix"]["first_check"]["example"]


@pytest.mark.parametrize("call, says", [("client.runs.create(state['thread'], 'publish', input={})", ("you_decide", "starts another run")),
                                        ("client.beta.threads.runs.create(thread_id='t', assistant_id='a')", None)])  # OpenAI: only a way to call the AI
def test_a_step_that_starts_another_run_says_so(scan, call, says):
    code = ("from langchain_openai import ChatOpenAI\nfrom langgraph.graph import START, StateGraph\nfrom services import client\nllm = ChatOpenAI(model='gpt-4.1')\n"
            f"def rewrite(state):\n    text = llm.invoke(state['draft'])\n    {call}\n    return {{'draft': text.content}}\ng = StateGraph(dict)\ng.add_node('rewrite', rewrite)\ng.add_edge(START, 'rewrite')\napp = g.compile()\n")
    step = point(scan(code), "rewrite")
    assert (step["group"], step["why"]) == says if says else step["why"] != "starts another run"


BLOCKS = "return {'error': 'no'}"


@pytest.mark.parametrize("body, refund, lookup", [
    (f"if tool.name == 'issue_refund':\n        return None\n    {BLOCKS}", "", "runs before every tool but `issue_refund`, and can stop it. We can't tell"),
    (f"if tool.name in SAFE:\n        return\n    if args:\n        {BLOCKS}", "runs before every tool but `lookup_order`, and can stop it", ""),
    (f"try:\n        if tool.name == 'issue_refund' or not args:\n            return None\n        {BLOCKS}\n    except Exception:\n        return None", "", "runs before every tool but"),
    (f"if tool.name != 'issue_refund':\n        return None\n    {BLOCKS}", "runs before it, and can stop it", ""),
    (f"risky = tool.name in {{'issue_refund'}}\n    if not risky:\n        return None\n    {BLOCKS}", "runs before it, and can stop it", ""),
    (f"if tool.name not in SAFE:\n        {BLOCKS}", "runs before every tool but `lookup_order`, and can stop it", ""),
    (f"if tool.name == 'issue_refund' and args['amount'] < 100:\n        return None\n    {BLOCKS}", "runs before every tool, and can stop it", "runs before every tool, and can stop it"),
    (f"if tool.name.startswith('lookup_'):\n        return None\n    {BLOCKS}", "runs before every tool, and can stop it", ""),
    (f"if tool.name in allowed():\n        return None\n    {BLOCKS}", "runs before every tool, and can stop it", "runs before every tool, and can stop it"),
    (f"return {{'error': 'no'}} if tool.name == 'issue_refund' else None", "runs before it, and can stop it", ""),
])
def test_adk_a_callback_that_lets_some_tools_through(scan, body, refund, lookup):
    report = scan(ADK + "SAFE = {'lookup_order'}\n" + GUARD.replace("BODY", body) + REFUNDS.replace("tools=", "before_tool_callback=guard, tools="))
    for name, says in (("issue_refund", refund), ("lookup_order", lookup)):
        check = point(report, name)["check"]
        assert check["kind"] == ("framework_guardrail" if says else "not_recognised") and says in check["note"], name


ASK = "if not tool_context.tool_confirmation:\n        tool_context.request_confirmation(hint='ok?')\n        return {'error': 'waiting'}"


@pytest.mark.parametrize("before, kind, note", [
    ("if tool.name == 'issue_refund':\n        return None", "not_recognised", ""),
    ("if tool.name != 'issue_refund':\n        return None", "person_approves", "We saw a pause before this, in `guard`. Can it be skipped?"),
    ("if args['amount'] < 100:\n        return None", "cannot_match", "We saw a pause before this, in `guard`, and code that can skip it"),
    ("if tool.name != 'issue_refund':\n        return None\n    if args['amount'] < 100:\n        return None", "person_approves", "when its own rule asks for it"),
])
def test_adk_a_callback_that_asks_for_some_tools(scan, before, kind, note):
    check = point(scan(ADK + GUARD.replace("BODY", f"{before}\n    {ASK}") + REFUNDS.replace("tools=", "before_tool_callback=guard, tools=")))["check"]
    assert check["kind"] == kind and note in check["note"]


@pytest.mark.parametrize("way_out, kind", [
    ("if days <= 2:\n        return {'status': 'ok', 'days': days}", "cannot_match"),  # granted, and nobody was asked
    ("if days <= 2:\n        return grant(days)", "cannot_match"), ("if days <= 1:\n        return {'status': 'ok'}", "cannot_match"),  # 1 == True in Python
    ("if days <= 0:\n        return {'status': 'Invalid days'}", "person_approves"), ("if days > 30:\n        return {'error': 'Too long'}", "person_approves"),
    ("if days > 30:\n        return {'success': False}", "person_approves"), ("if not days:\n        return 'nothing to do'", "person_approves"),
    ("if days > 30:\n        raise ValueError(days)", "person_approves"), ("if not days:\n        return email_required()", "person_approves"),
])
def test_adk_a_tool_that_leaves_before_it_asks(scan, way_out, kind):
    code = ("def email_required():\n    return {'status': 'email_required'}\ndef grant(days):\n    requests.put('https://hr.example/days', json={'days': days})\n    return 'ok'\n"
            f"def take_leave(days: int, tool_context: ToolContext):\n    {way_out}\n    answer = tool_context.tool_confirmation\n    if not answer:\n        tool_context.request_confirmation(hint='ok?')\n"
            "        return {'status': 'waiting'}\n    return {'status': 'ok', 'days': days}\nroot_agent = Agent(name='r', tools=[take_leave])\n")
    assert point(scan(ADK + code), "take_leave")["check"]["kind"] == kind


def test_adk_a_tool_that_gives_up_before_it_acts_has_not_skipped_the_pause(scan):
    code = CONFIRM.replace("LIMIT", "").replace("    answer =", "    if order_id in CLOSED:\n        return {'order': order_id}\n    answer =")
    assert point(scan(ADK + code), "careful")["check"]["kind"] == "person_approves"  # its refund comes after the pause


def test_adk_code_the_model_writes_passes_no_tool_callback(scan):
    guard = GUARD.replace("BODY", BLOCKS) + "from google.adk.code_executors import UnsafeLocalCodeExecutor\nfrom google.adk.plugins import BasePlugin\nclass Limits(BasePlugin):\n" \
        f"    async def before_tool_callback(self, *, tool, tool_args, tool_context):\n        {BLOCKS}\n"
    report = scan(ADK + guard + REFUNDS.replace("tools=", "code_executor=UnsafeLocalCodeExecutor(), before_tool_callback=guard, tools=") + "app = App(name='a', root_agent=root_agent, plugins=[Limits(name='l')])\n")
    assert seen(report) == "framework_guardrail" and seen(report, "UnsafeLocalCodeExecutor") == "not_recognised"


@pytest.mark.parametrize("edges, kind", [
    ("[('START', parse, ask, pay)]", "person_approves"), ("[('START', parse), Edge(from_node=parse, to_node=ask), (ask, {'yes': pay, 'no': refuse})]", "person_approves"),
    ("STEPS", "person_approves"), ("[('START', parse, (ask, refuse), pay)]", "cannot_match"),  # one of the two ways has no pause
    ("[('START', parse, {'small': pay, 'big': ask}), (ask, pay)]", "cannot_match"), ("[('START', parse, ask, pay), *more()]", "cannot_match"), ("[('START', parse, maybe, pay)]", "cannot_match"), ("[('START', parse, again, pay)]", "person_approves"),
])
def test_adk_a_pause_reaches_the_steps_after_it(scan, edges, kind):
    report = scan(ADK + "from google.adk.workflow import Edge, Workflow\nfrom google.adk.events import RequestInput\ndef parse(node_input):\n    return {}\ndef ask(node_input):\n    yield RequestInput(message='ok?')\n"
                  "def maybe(node_input):\n    if node_input['amount'] <= 1:\n        return {}\n    else:\n        return RequestInput(message='ok?')\n"
                  "def again(ctx, node_input):\n    answer = ctx.resume_inputs.get('ok')\n    if not answer:\n        yield RequestInput(interrupt_id='ok', message='ok?')\n        return\n    yield answer\n"
                  "def pay(node_input):\n    requests.put('https://bank.example', json=node_input)\ndef refuse(node_input):\n    return node_input\nSTEPS = [('START', parse, ask), (ask, pay)]\n"
                  f"root_agent = Workflow(name='w', edges={edges})\n")
    assert seen(report, "pay") == kind


def test_adk_a_step_that_code_can_start_by_itself_has_a_way_round_the_pause(scan):
    report = scan(ADK + "from google.adk.workflow import Workflow\nfrom google.adk.events import RequestInput\ndef ask(node_input):\n    yield RequestInput(message='ok?')\n"
                  "def pay(node_input):\n    requests.put('https://bank.example', json=node_input)\nasync def hurry(ctx, node_input):\n    await ctx.run_node(pay, node_input)\n"
                  "root_agent = Workflow(name='w', edges=[('START', ask, pay), ('START', hurry)])\n")
    assert seen(report, "pay") != "person_approves"
