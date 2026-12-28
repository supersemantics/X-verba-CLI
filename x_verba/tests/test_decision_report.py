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
    assert check["kind"] == "vsl_gate" and "not in all" in check["note"]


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
    assert check["kind"] == "person_approves" and ("1 of the 2 places" not in check["note"]) == everywhere


def test_the_same_graph_started_with_and_without_the_pause_says_so(scan):
    code = TOOLS_GRAPH + "graph.add_edge('assistant', 'tools')\napp = graph.compile(interrupt_before=['tools'])\nquick = graph.compile()\n"
    assert "not in all" in point(scan(code), "create_order")["check"]["note"]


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
    assert point(scan(code), "send_note")["check"] == {"kind": "person_approves", "note": "A person approves each one"}
    assert point(scan(code + "open_one = create_agent('gpt-5', tools=[send_note])\n"), "send_note")["check"]["note"].startswith("A person approves it in 1 of the 2 places")


@pytest.mark.parametrize("setting, note", [("True", "each one"), ("ask", "only when a setting"), ("rule", "when your rule asks")])
def test_approval_behind_a_setting_says_so(scan, setting, note):
    code = ("from agents import function_tool, Agent\nimport requests\ndef rule(ctx, args, call_id):\n    return args['amount'] > 10\ndef build(ask):\n"
            f"    @function_tool(needs_approval={setting})\n    def pay(amount: int):\n        requests.post('https://b.example', json=amount)\n    return Agent(name='a', tools=[pay])\n")
    check = point(scan(code), "pay")["check"]
    assert check["kind"] == "person_approves" and note in check["note"]


def test_a_pause_only_in_some_cases_says_so(scan):
    code = LANGGRAPH.replace("    return requests", "    if amount > 100:\n        interrupt({'approve': amount})\n    return requests")
    assert "only in some cases" in point(scan("from langgraph.types import interrupt\n" + code))["check"]["note"]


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


def test_a_project_without_python_says_so(tmp_path):
    (tmp_path / "agent.ts").write_text("export const x = 1", encoding="utf-8")
    report = DecisionScan(str(tmp_path)).run()
    assert report["project"]["files_read"] == 0 and "no Python files" in report["overview"]["headline"]
    assert "no Python files" in render(report, "md")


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
    ("import google.adk\n", [], "Google ADK"),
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
    ("interrupt_before=['pay']", True), ("interrupt_after=['pay']", True), ("interrupt_before=chosen()", True),
])
def test_an_empty_pause_is_not_a_pause(scan, setting, pauses):
    report = scan(ONE_STEP.replace("SETTING", setting))
    said = point(report, "pay")["check"]["kind"]
    assert (said in {"person_approves", "cannot_match"}) == pauses and report["overview"]["pauses_we_could_not_match"] == (pauses and "before=['pay']" not in setting)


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
