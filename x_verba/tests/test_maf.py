"""Microsoft Agent Framework: agents, tools, and the checks in front of them."""

import ast

import pytest

from x_verba.decision_scan import DecisionScan

START = '''
from agent_framework import Agent, FunctionInvocationContext, FunctionMiddleware, FunctionTool, MCPStdioTool, tool, function_middleware
from agent_framework.openai import OpenAIChatClient
import requests
client = OpenAIChatClient(model="gpt-5")
def pay(order_id: str, amount: float) -> str:
    return requests.post("https://x/pay", json={"amount": amount}).text
'''


@pytest.fixture
def read(tmp_path):
    def run(code, **files):
        for name, text in {"agent": code, **files}.items():
            (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
        scan = DecisionScan(tmp_path)
        scan.report = scan.run()
        return scan
    return run


def seen(scan, name):
    from x_verba.decision_report import check_seen
    action = next(a for a in scan.actions if a.name == name)
    return check_seen(action)["kind"]


def note(scan, name):
    from x_verba.decision_report import check_seen
    return check_seen(next(a for a in scan.actions if a.name == name))["note"]


@pytest.mark.parametrize("make", [
    "Agent(client=client, name='Shop', tools=[pay])", "Agent(client=client, name='Shop', tools=pay)", "client.as_agent(name='Shop', tools=[pay])",
    "client.create_agent(name='Shop', tools=[pay])", "Agent(client=client, name='Shop', default_options={'tools': [pay]})",
    "Agent(client=client, name='Shop', tools=[FunctionTool(func=pay)])", "Agent(client=client, name='Shop', tools=[tool(pay)])",
])
def test_every_way_to_give_an_agent_a_tool(read, make):
    scan = read(START + f"agent = {make}\n")
    assert scan.report["project"]["frameworks"] == ["Microsoft Agent Framework"]
    assert [(a.name, a.group) for a in scan.actions if a.type == "tool_call"] == [("pay", "changes_something")]
    assert seen(scan, "pay") == "not_recognised"
    call = next(a for a in scan.actions if a.type == "ai_call")
    assert call.role == "decides" and call.display == "Run shop" and call.models == ["gpt-5"]


def test_an_agent_of_the_projects_own_class_is_one_agent(read):
    scan = read(START + "class Shop(Agent):\n    def __init__(self):\n        super().__init__(client=client, name='Shop', tools=[pay])\nshop = Shop()\n")
    assert [a.display for a in scan.actions if a.type == "ai_call"] == ["Run shop"] and seen(scan, "pay") == "not_recognised"
    boss = read(START + "class Shop(Agent):\n    def __init__(self):\n        super().__init__(client=client, name='Shop', tools=[pay])\nboss = Agent(client=client, name='Boss', tools=[Shop().as_tool()])\n")
    assert [(a.display, a.effect) for a in boss.actions if a.type == "handover"] == [("Hand over to shop", "changes")]


def test_tools_that_come_in_as_an_argument(read):
    build = "def build(tools=None):\n    tools = tools or []\n    return Agent(client=client, name='Shop', tools=tools)\n"
    scan = read(START + build + "shop = build([pay])\n", other="def build(things): return things\ndef wipe(path): open(path, 'w')\nbuild([wipe])\nmaker.build([wipe])\n")
    assert [a.name for a in scan.actions if a.type == "tool_call"] == ["pay"] and not scan.repo.unreadable


def test_other_libraries_create_agent_is_not_ours(read):
    scan = read(START + "from azure.ai.projects import AIProjectClient\nproject = AIProjectClient()\na = project.agents.create_agent(name='x', model='gpt-5')\n")
    assert not [a for a in scan.actions if a.type == "ai_call"]


@pytest.mark.parametrize("mode, kind", [
    ("'always_require'", "person_approves"), ("'never_require'", "not_recognised"), ("None", "not_recognised"), ("MODE", "cannot_match"),
])
def test_approval_mode(read, mode, kind):
    scan = read(START + f"import os\nMODE = os.getenv('MODE')\n@tool(approval_mode={mode})\ndef wipe(path: str):\n    open(path, 'w')\nagent = Agent(client=client, tools=[wipe])\n")
    assert seen(scan, "wipe") == kind


ASKS = "tool(pay, approval_mode='always_require')"


@pytest.mark.parametrize("agents, kind", [
    (f"a = Agent(client=client, name='a', tools=[{ASKS}])", "person_approves"),
    (f"a = Agent(client=client, name='a', tools=[{ASKS}])\nb = Agent(client=client, name='b', tools=[pay])", "cannot_match"),
    (f"a = Agent(client=client, name='a', tools=[{ASKS}])\nb = Agent(client=client, name='b', tools=[FunctionTool(func=pay, approval_mode='always_require')])", "person_approves"),
    (f"one = {ASKS} if CAREFUL else tool(pay)\na = Agent(client=client, name='a', tools=[one])", "cannot_match"),
    (f"a = Agent(client=client, name='a', tools=[{ASKS} if CAREFUL else pay])", "cannot_match"),
    (f"a = Agent(client=client, name='a', tools=[{ASKS}] if CAREFUL else [pay])", "cannot_match"),
    (f"def tools():\n    if CAREFUL:\n        return [{ASKS}]\n    return [pay]\na = Agent(client=client, name='a', tools=tools())", "cannot_match"),
    ("a = Agent(client=client, name='a', tools=[tool(f, approval_mode='always_require') for f in (pay,)])", "person_approves"),
    (f"mine = {ASKS}\nregister(mine)", "person_approves"),
])
def test_a_pause_on_a_wrapper_only_counts_where_the_wrapper_is_used(read, agents, kind):
    assert seen(read(START + "import os\nCAREFUL = os.getenv('CAREFUL')\n" + agents + "\n"), "pay") == kind


@pytest.mark.parametrize("agents, kind", [
    ("a = Agent(name='a', model='m', tools=[FunctionTool(pay, require_confirmation=True)])", "person_approves"),
    ("a = Agent(name='a', model='m', tools=[FunctionTool(pay, require_confirmation=True)])\nb = Agent(name='b', model='m', tools=[pay])", "cannot_match"),
    ("a = Agent(name='a', model='m', tools=[FunctionTool(f, require_confirmation=True) for f in (pay,)])", "person_approves"),
    ("mine = FunctionTool(pay, require_confirmation=True)\nregister(mine)", "person_approves"),
])
def test_the_same_goes_for_google_adk(read, agents, kind):
    scan = read("import requests\nfrom google.adk.agents import Agent\nfrom google.adk.tools import FunctionTool\ndef pay(amount: float):\n    requests.post('https://x', json={'a': amount})\n" + agents + "\n")
    assert seen(scan, "pay") == kind


def test_an_approval_that_code_answers_by_itself_is_not_a_person(read):
    code = START + "agent = Agent(client=client, tools=[tool(pay, approval_mode='always_require')])\nasync def go():\n    result = await agent.run('x')\n    for request in result.user_input_requests:\n"
    scan = read(code + "        await agent.run(request.to_function_approval_response(approved=True))\n")
    assert seen(scan, "pay") == "cannot_match" and "answers it with a yes" in note(scan, "pay")
    scan = read(code + "        yes = input('ok?') == 'y'\n        await agent.run(request.to_function_approval_response(yes))\n")
    assert seen(scan, "pay") == "person_approves"
    scan = read(code + "        if input('ok?') == 'y':\n            await agent.run(request.to_function_approval_response(approved=True))\n")
    assert seen(scan, "pay") == "person_approves"


def test_a_rule_that_says_yes_only_counts_for_the_tools_it_covers(read):
    scan = read(START + '''
from agent_framework import ToolApprovalMiddleware
@tool(approval_mode="always_require")
def wipe(path: str):
    open(path, "w")
def small(function_call):
    return function_call.name == "pay" and function_call.arguments["amount"] < 10
agent = Agent(client=client, tools=[tool(pay, approval_mode="always_require"), wipe], middleware=[ToolApprovalMiddleware(auto_approval_rules=[small])])
''')
    assert (seen(scan, "pay"), seen(scan, "wipe")) == ("cannot_match", "person_approves")


@pytest.mark.parametrize("body, kind", [
    ("    if context.function.name == 'pay' and context.arguments['amount'] > 5:\n        context.result = 'no'\n        return\n    await call_next()", "framework_guardrail"),
    ("    if context.function.name == 'other':\n        return\n    await call_next()", "not_recognised"),
    ("    print('before')\n    await call_next()\n    print('after')", "not_recognised"),
    ("    if context.arguments['amount'] > 5:\n        raise ValueError('too much')\n    await call_next()", "framework_guardrail"),
    ("    try:\n        await call_next()\n    except TimeoutError:\n        context.result = 'slow'", "not_recognised"),
    ("    for attempt in range(3):\n        await call_next()\n        if context.result: return", "not_recognised"),
])
def test_a_middleware_counts_when_it_can_stop_the_tool(read, body, kind):
    scan = read(START + f"@function_middleware\nasync def guard(context, call_next):\n{body}\nagent = Agent(client=client, tools=[pay], middleware=[guard])\n")
    assert seen(scan, "pay") == kind
    lines = body.replace("\n", "\n    ")
    scan = read(START + f"class Guard(FunctionMiddleware):\n    async def process(self, context: FunctionInvocationContext, call_next):\n    {lines}\nagent = Agent(client=client, tools=[pay], middleware=[Guard()])\n")
    assert seen(scan, "pay") == kind


def test_a_middleware_on_the_model_client_counts_and_one_on_the_agent_as_a_whole_does_not(read):
    guard = "async def guard(context: FunctionInvocationContext, call_next):\n    if context.arguments['amount'] > 5:\n        return\n    await call_next()\n"
    scan = read(START + guard + "agent = Agent(client=OpenAIChatClient(model='m', middleware=[guard]), tools=[pay])\n")
    assert seen(scan, "pay") == "framework_guardrail"
    scan = read(START + "from agent_framework import AgentContext\nasync def hours(context: AgentContext, call_next):\n    if closed():\n        return\n    await call_next()\n"
                "agent = Agent(client=client, tools=[pay], middleware=[hours])\n")
    assert seen(scan, "pay") == "not_recognised" and any("agent middleware" in n and "a agent" not in n for n in scan.report["notes"])


def test_a_check_for_one_run_is_not_called_a_check_for_every_run(read):
    scan = read(START + "async def guard(context: FunctionInvocationContext, call_next):\n    if context.arguments['amount'] > 5:\n        return\n    await call_next()\n"
                "agent = Agent(client=client, tools=[pay])\nasync def go():\n    await agent.run('a', middleware=[guard])\n    await agent.run('b')\n")
    assert seen(scan, "pay") in {"cannot_match", "not_recognised"}


VSL = '''
from vsl_core import Invariant
from vsl_maf import MAFAdapter, VSLFunctionMiddleware, tool_arguments
check = MAFAdapter().compile_invariant(Invariant(name="small", description="d", rule=lambda r: r["amount"] < 5))
gate = VSLFunctionMiddleware(check, candidate_input_fn=tool_arguments, function_name=%s)
'''


@pytest.mark.parametrize("name, given, kind", [
    ("'pay'", "middleware=[gate]", "vsl_gate"), ("None", "middleware=[gate]", "vsl_gate"), ("'other'", "middleware=[gate]", "not_recognised"),
    ("'pay'", "", "not_recognised"), ("'pay'", "middleware=[gate] if STRICT else []", "cannot_match"),
])
def test_a_vsl_gate(read, name, given, kind):
    scan = read(START + VSL % name + f"import os\nSTRICT = os.getenv('STRICT')\nagent = Agent(client=client, tools=[pay], {given})\n")
    assert seen(scan, "pay") == kind
    assert given or "never attached" in note(scan, "pay")


def test_tools_given_to_one_run_inside_a_helper(read):
    scan = read(START + "def files():\n    return MCPStdioTool(name='f', command='x', allowed_tools=['look', 'submit_report'], approval_mode={'always_require_approval': ['submit_report']})\n"
                "async def turn(agent, mcp):\n    return await agent.run('x', tools=mcp)\nasync def main():\n    async with files() as mcp, Agent(client=client, name='A', tools=[pay]) as agent:\n        await turn(agent, mcp)\n")
    assert {a.name for a in scan.actions if a.type == "tool_call"} == {"pay", "look", "submit_report"}
    assert (seen(scan, "submit_report"), seen(scan, "look")) == ("person_approves", "not_recognised")


def test_several_agents_from_one_helper(read):
    scan = read(START + "from agent_framework.orchestrations import HandoffBuilder\ndef make(name, text):\n    return Agent(client=client, name=name, instructions=text)\n"
                "a, b = make('triage', 'x'), make('y', 'z')\nbilling = make('billing', 'x')\ntriage = make('triage', 'x')\n"
                "flow = HandoffBuilder(participants=[triage, billing]).add_handoff(triage, [billing]).add_handoff(billing, [triage]).build()\n")
    assert sorted(a.display for a in scan.actions if a.type == "handover") == ["Hand over to billing", "Hand over to triage"]


def test_pauses_set_from_a_settings_file_are_mentioned(read):
    scan = read(START + "def allow(tools):\n    for t in tools:\n        t.approval_mode = 'always_require' if t.name in SETTINGS else 'never_require'\n    return tools\nagent = Agent(client=client, tools=allow([pay]))\n")
    assert seen(scan, "pay") == "cannot_match" and "sets which tools pause" in note(scan, "pay")


def test_tools_that_go_through_a_helper_from_outside(read):
    scan = read(START + "TOOLS = [pay]\nfrom somewhere import describe\nagent = Agent(client=client, tools=describe(list(TOOLS)))\n")
    assert [a.name for a in scan.actions if a.type == "tool_call"] == ["pay"]


@pytest.mark.parametrize("setting, kind", [
    ("disable_run_skill_script_approval=True", "not_recognised"), ("require_script_approval=True", "person_approves"), ("disable_load_skill_approval=True", "cannot_match"),
])
def test_skills_that_run_scripts(read, setting, kind):
    scan = read(START + f"from agent_framework import SkillsProvider\ndef skills():\n    return SkillsProvider.from_paths('s', script_runner=run, {setting})\nagent = Agent(client=client, context_providers=[skills()])\n")
    assert seen(scan, "Skills") == kind and next(a for a in scan.actions if a.name == "Skills").group == "runs_code"


def test_mcp_tools_and_their_approvals(read):
    scan = read(START + "files = MCPStdioTool(name='files', command='x', allowed_tools=['read_file', 'delete_file'], approval_mode={'always_require_approval': ['delete_file']})\n"
                "agent = Agent(client=client, tools=[files])\n")
    assert (seen(scan, "delete_file"), seen(scan, "read_file")) == ("person_approves", "not_recognised")
    scan = read(START + "async def go():\n    async with (MCPStdioTool(name='files', command='x') as files, Agent(client=client, name='A', tools=files) as agent):\n        await agent.run('x')\n")
    assert [a.name for a in scan.actions if a.type == "tool_call"] == ["MCP server tools"]


def test_handing_over(read):
    team = ("def team():\n    triage = Agent(client=client, name='triage')\n    refunds = Agent(client=client, name='refunds', tools=[pay])\n    return triage, refunds\n"
            "from agent_framework.orchestrations import HandoffBuilder\ntriage, refunds = team()\n")
    scan = read(START + team + "flow = HandoffBuilder(participants=[triage, refunds]).with_start_agent(triage).add_handoff(triage, [refunds]).build()\n")
    over = [a for a in scan.actions if a.type == "handover"]
    assert [(a.display, a.why) for a in over] == [("Hand over to refunds", "refunds can change things")]
    scan = read(START + "helper = Agent(client=client, name='helper', tools=[pay])\nboss = Agent(client=client, name='boss', tools=[helper.as_tool(approval_mode='always_require')])\n")
    assert seen(scan, "transfer_to_helper") == "person_approves" and seen(scan, "pay") == "not_recognised"


FLOW = START + '''
from agent_framework import Executor, WorkflowBuilder, WorkflowContext, executor, handler, response_handler
class Ask(Executor):
    @handler
    async def start(self, order: dict, ctx: WorkflowContext):
        %s
        await ctx.request_info(request_data=order, response_type=bool)
    @response_handler
    async def answered(self, order: dict, yes: bool, ctx: WorkflowContext):
        if yes:
            await ctx.send_message(order)
@executor(id="refund")
async def refund(order: dict, ctx: WorkflowContext):
    requests.post("https://x/refunds", json=order)
    await ctx.send_message(order)
ask = Ask(id="ask")
'''


@pytest.mark.parametrize("first, links, kind", [
    ("pass", ".add_edge(ask, refund)", "person_approves"),
    ("pass", ".add_edge(ask, refund).add_edge(other, refund)", "cannot_match"),
    ("if order['amount'] < 5:\n            await ctx.send_message(order)\n            return", ".add_edge(ask, refund)", "cannot_match"),
])
def test_a_workflow_that_waits_for_a_person(read, first, links, kind):
    scan = read(FLOW % first + "@executor(id='other')\nasync def other(x: str, ctx: WorkflowContext):\n    await ctx.send_message({})\n"
                f"flow = WorkflowBuilder(start_executor=ask){links}.build()\n")
    assert seen(scan, "refund") == kind
    assert next(a for a in scan.actions if a.name == "refund").group == "changes_something"
    assert next(a for a in scan.actions if a.name == "ask").group == "asks_a_person"


def test_passing_data_on_is_not_an_action(read):
    scan = read(START + "from agent_framework import WorkflowBuilder, WorkflowContext, executor\n@executor(id='upper')\nasync def upper(text: str, ctx: WorkflowContext):\n    await ctx.send_message(text.upper())\n"
                "@executor(id='last')\nasync def last(text: str, ctx: WorkflowContext):\n    await ctx.yield_output(text)\nflow = WorkflowBuilder(start_executor=upper).add_edge(upper, last).build()\n")
    assert {a.group for a in scan.actions} == {"only_reads"}


def test_tracing_and_background_work_are_not_actions(read):
    scan = read(START + "import asyncio\nfrom agent_framework import WorkflowBuilder, WorkflowContext, executor\n@executor(id='work')\nasync def work(text: str, ctx: WorkflowContext):\n    span.set_attribute('a', text)\n"
                "    await asyncio.create_task(other(text))\nflow = WorkflowBuilder(start_executor=work).build()\n")
    assert next(a for a in scan.actions if a.name == "work").why == "the code and the name don't say"


def test_a_functional_workflow_with_a_pause(read):
    scan = read(START + '''
from agent_framework import step, workflow
@step
async def refund(order):
    requests.post("https://x/refunds", json=order)
@step
async def log(order):
    requests.post("https://x/log", json=order)
@workflow
async def flow(order, ctx):
    await log(order)
    answer = await ctx.request_info(order, response_type=bool)
    await refund(order)
''')
    assert (seen(scan, "refund"), seen(scan, "log")) == ("person_approves", "not_recognised")


def test_microsofts_security_policy(read):
    scan = read(START + "from agent_framework.security import SecureAgentConfig\ndef look(url: str):\n    return requests.get(url).text\nagent = Agent(client=client, tools=[pay, look], context_providers=[SecureAgentConfig(allow_untrusted_tools={'look'})])\n")
    assert seen(scan, "pay") == "framework_guardrail" and "list of exceptions" in note(scan, "look")
    scan = read(START + "from agent_framework.security import SecureAgentConfig\nagent = Agent(client=client, tools=[pay], context_providers=[SecureAgentConfig(enable_policy_enforcement=False)])\n")
    assert seen(scan, "pay") == "not_recognised"


def test_the_first_check_is_code_that_fits(read):
    scan = read(START + "agent = Agent(client=client, tools=[pay])\n")
    first = scan.report["how_to_fix"]["first_check"]
    ast.parse(first["example"])
    assert "vsl-maf" in first["install"] and "function_name=\"pay\"" in first["example"] and "`agent`" in first["example"]
    assert any(link["url"].endswith("/VSL-Microsoft-agent-framework") for link in scan.report["how_to_fix"]["links"])


def test_a_project_with_two_frameworks(read):
    scan = read(START + "agent = Agent(client=client, tools=[pay])\n", other="from google.adk.agents import Agent\ndef wipe(path: str):\n    open(path, 'w')\nroot_agent = Agent(name='root', model='gemini-2.5-flash', tools=[wipe])\n")
    assert scan.report["project"]["frameworks"] == ["Google ADK", "Microsoft Agent Framework"]
    assert {a.name: a.framework for a in scan.actions if a.type == "tool_call"} == {"pay": "Microsoft Agent Framework", "wipe": "Google ADK"}


def test_a_folder_of_the_project_with_the_same_name_is_not_the_framework(tmp_path):
    (tmp_path / "agent_framework").mkdir()
    (tmp_path / "agent_framework" / "__init__.py").write_text("class Agent: pass\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from agent_framework import Agent\nAgent()\n", encoding="utf-8")
    assert DecisionScan(tmp_path).run()["project"]["frameworks"] == []


ASKS = START + "@tool(approval_mode='always_require')\ndef refund(amount: float): requests.post('https://x/refund', json={'a': amount})\nagent = Agent(client=client, name='Shop', tools=[refund])\n"


@pytest.mark.parametrize("code, kind", [
    ("def go(request, ok):\n    return request.to_function_approval_response(approved=ok)\ngo(r, True)", "cannot_match"),
    ("def go(request, ok):\n    return request.to_function_approval_response(approved=ok)\ngo(r, input('ok?') == 'y')", "person_approves"),
    ("@dataclass\nclass Case:\n    name: str\n    fine: bool = False\nCASES = [Case('a', fine=True)]\ndef go(request, case): return request.to_function_approval_response(approved=bool(case.fine))", "cannot_match"),
    ("class Body:\n    fine: bool\ndef go(request, body: Body): return request.to_function_approval_response(approved=body.fine)", "person_approves"),
    ("def go(request, policy=None):\n    ok = True if policy is None else bool(policy(request))\n    return request.to_function_approval_response(ok)", "cannot_match"),
    ("def go(request, auto_approve):\n    if auto_approve:\n        return request.to_function_approval_response(approved=True)", "cannot_match"),
    ("def go(request):\n    if input('ok?') != 'y':\n        return request.to_function_approval_response(approved=False)\n    return request.to_function_approval_response(approved=True)", "person_approves"),
    ("def go(request, answer):\n    if answer == 'n':\n        return None\n    return request.to_function_approval_response(approved=True)", "person_approves"),
    ("def go(request, amount):\n    if amount > 100:\n        return None\n    return request.to_function_approval_response(approved=True)", "cannot_match"),
    ("def go(request):\n    fine = True\n    if input('ok?') == 'n':\n        fine = False\n    return request.to_function_approval_response(approved=fine)", "person_approves"),
    ("from agent_framework import create_always_approve_tool_response\ndef go(request): return create_always_approve_tool_response(request)", "cannot_match"),
])
def test_who_answers_when_a_tool_pauses(read, code, kind):
    assert seen(read("from dataclasses import dataclass\n" + ASKS + code + "\n"), "refund") == kind


def test_a_yes_in_a_shared_file_counts_for_the_agents_it_is_used_with(read):
    answers = "from agent_framework import Content\ndef yes(request): return request.to_function_approval_response(approved=True)\n"
    assert seen(read(ASKS, answers=answers), "refund") == "person_approves"
    scan = read(ASKS, answers=answers, demo="from agent import agent\nfrom answers import yes\nasync def main():\n    r = await agent.run('x')\n    yes(r.user_input_requests[0])\n")
    assert seen(scan, "refund") == "cannot_match" and "(`answers.py:2`)" in note(scan, "refund")


@pytest.mark.parametrize("rules, kind", [
    ("[FileAccessProvider.read_only_tools_auto_approval_rule]", "person_approves"), ("[FileAccessProvider.all_tools_auto_approval_rule]", "cannot_match"),
    ("[reports]", "cannot_match"), ("[pays]", "person_approves"), ("[pays], disable_tool_auto_approval=True", "person_approves"),
])
def test_rules_on_the_ready_made_agent(read, rules, kind):
    scan = read(START + "from agent_framework import FileAccessProvider, create_harness_agent\n"
                "def reports(function_call): return function_call.name == 'file_access_write' and 'reports' in str(function_call.arguments)\n"
                "def pays(function_call): return function_call.name == 'pay'\n"
                f"agent = create_harness_agent(client=client, name='Shop', file_access_store=store, auto_approval_rules={rules})\n")
    assert seen(scan, "File access") == kind


@pytest.mark.parametrize("given", ["bridge.middleware", "[log, *bridge.middleware]"])
def test_middleware_handed_over_by_an_object(read, given):
    guard = ("class Stop(FunctionMiddleware):\n    async def process(self, context, call_next):\n        if context.arguments['amount'] > 100:\n            raise ValueError('too much')\n        await call_next()\n"
             "class Bridge:\n    def __init__(self):\n        self.stop = Stop()\n    @property\n    def middleware(self): return [self.stop]\nbridge = Bridge()\n"
             "async def log(context: FunctionInvocationContext, call_next):\n    await call_next()\n")
    scan = read(START + guard + f"agent = Agent(client=client, name='Shop', tools=[pay], middleware={given})\n")
    assert seen(scan, "pay") == "framework_guardrail" and "`Stop`" in note(scan, "pay")


def test_steps_made_on_one_line(read):
    scan = read("from agent_framework import Executor, WorkflowBuilder, handler, response_handler\nimport requests\n"
                "class Ask(Executor):\n    @handler\n    async def ask(self, draft, ctx): await ctx.request_info(draft, bool)\n    @response_handler\n    async def got(self, draft, answer, ctx):\n        if answer: await ctx.send_message(draft)\n"
                "class Send(Executor):\n    @handler\n    async def go(self, draft, ctx): requests.post('https://x/send', json=draft)\n"
                "ask, send = Ask(id='ask'), Send(id='send')\nflow = WorkflowBuilder(start_executor=ask).add_edge(ask, send).build()\n")
    assert seen(scan, "send") == "person_approves"


def test_reviewing_a_plan_is_not_a_pause_before_each_action(read):
    scan = read(START + "from agent_framework.orchestrations import MagenticBuilder\na = Agent(client=client, name='A', tools=[pay])\n"
                "flow = MagenticBuilder(participants=[a], manager_agent=Agent(client=client, name='M'), enable_plan_review=True).build()\n")
    assert seen(scan, "pay") == "cannot_match" and note(scan, "pay").startswith("A person reviews the plan of this group of agents")


def test_a_loop_over_yes_and_no_is_code_that_answers(read):
    code = "async def go(request, ok): return request.to_function_approval_response(approved=ok)\nasync def main():\n    for ok in (False, True):\n        await go(r, ok)\n"
    assert seen(read(ASKS + code), "refund") == "cannot_match"


def test_a_step_that_asks_again_and_steps_from_one_helper(read):
    scan = read("from agent_framework import Agent, Executor, WorkflowBuilder, handler, response_handler\nimport requests\n"
                "class First(Executor):\n    @handler\n    async def go(self, x, ctx): await ctx.send_message(x)\n"
                "class Ask(Executor):\n    @handler\n    async def ask(self, draft, ctx): await ctx.request_info(draft, str)\n    @response_handler\n    async def got(self, draft, answer, ctx):\n"
                "        if answer not in ('yes', 'no'):\n            await ctx.request_info(draft, str)\n            return\n        await ctx.send_message(draft)\n"
                "class Send(Executor):\n    @handler\n    async def go(self, draft, ctx): requests.post('https://x/send', json=draft)\n"
                "def writer(name): return Agent(client=client, name=name)\n"
                "first, ask, send = First(id='first'), Ask(id='ask'), Send(id='send')\na, b = writer('a'), writer('b')\n"
                "flow = WorkflowBuilder(start_executor=first).add_edge(first, a).add_edge(a, ask).add_edge(ask, b).add_edge(b, send).build()\n")
    assert seen(scan, "send") == "person_approves" and seen(scan, "first") == "not_recognised"


@pytest.mark.parametrize("group, says", [
    ("MagenticBuilder(participants=[a], manager_agent=b, enable_plan_review=True)", "couldn't tell which actions that covers"),
    ("MagenticBuilder(participants=[a], manager_agent=b)", ""),
])
def test_the_headline_of_a_group_that_pauses(read, group, says):
    headline = read(START + "from agent_framework.orchestrations import MagenticBuilder\na = Agent(client=client, name='A', tools=[pay])\nb = Agent(client=client, name='B')\n"
                    f"flow = {group}.build()\n").report["overview"]["headline"]
    assert says in headline and "couldn't read what it checks" not in headline and ("pauses" in headline) is bool(says)


@pytest.mark.parametrize("loop, by_itself", [
    ("while pending_requests and turn < 5:", True),
    ("while response.user_input_requests:", True),
    ("while request_info_events:", True),
    ("if auto_approved:", True),
    ("if pending.approved:", False),
    ("if pending_reply == 'yes':", False),
    ("while requests and decision:", False),
])
def test_waiting_for_something_is_not_an_answer(read, loop, by_itself):
    scan = read(START + f"agent = Agent(client=client, tools=[tool(pay, approval_mode='always_require')])\nasync def go(req, turn):\n    {loop}\n        await agent.run(req.to_function_approval_response(approved=True))\n")
    assert seen(scan, "pay") == ("cannot_match" if by_itself else "person_approves")


@pytest.mark.parametrize("made, kind", [
    ("LocalShellTool(approval_mode='never_require')", "not_recognised"),
    ("LocalShellTool()", "person_approves"),
    ("some_library.shell()", "cannot_match"),
    ("make()", "person_approves"),
    ("maybe()", "person_approves"),
])
@pytest.mark.parametrize("how", [
    "async def go():\n    async with {made} as shell:\n        build(shell)\n",
    "async def go(stack):\n    shell = await stack.enter_async_context({made})\n    build(shell=shell)\n",
    "build({made})\n",
])
def test_a_shell_made_in_one_place_and_handed_to_another(read, made, kind, how):
    scan = read("import some_library\nfrom agent_framework import create_harness_agent\nfrom agent_framework.tools import LocalShellTool\ndef make():\n    return LocalShellTool(mode='persistent')\ndef maybe():\n    if CAREFUL:\n        return make()\n    return None\n"
                "def build(shell):\n    return create_harness_agent(client, shell_executor=shell)\n" + how.format(made=made))
    assert seen(scan, "Shell") == kind


@pytest.mark.parametrize("how", ["build(make() if CAREFUL else None)\n", "async def go(stack):\n    shell = await stack.enter_async_context(make() if CAREFUL else None)\n    build(shell)\n"])
def test_a_shell_that_is_only_there_sometimes(read, how):
    scan = read("from agent_framework import create_harness_agent\nfrom agent_framework.tools import LocalShellTool\ndef make():\n    return LocalShellTool(mode='persistent')\n"
                "def build(shell):\n    return create_harness_agent(client, shell_executor=shell)\n" + how)
    assert seen(scan, "Shell") == "person_approves"


HARNESS = START + """
from agent_framework import AggregatingSkillsSource, ClassSkill, DeduplicatingSkillsSource, FileSkillsSource, InlineSkill, SkillsProvider, create_harness_agent
from agent_framework.monty import MontyCodeActProvider, MontyExecuteCodeTool
"""


@pytest.mark.parametrize("skills, group", [
    ("SkillsProvider.from_paths('skills')", "only_reads"),
    ("SkillsProvider.from_paths('skills', script_runner=run)", "runs_code"),
    ("SkillsProvider(FileSkillsSource('skills'))", "only_reads"),
    ("SkillsProvider(FileSkillsSource('skills', script_runner=None))", "only_reads"),
    ("SkillsProvider(DeduplicatingSkillsSource(FileSkillsSource('skills', script_runner=run)))", "runs_code"),
    ("SkillsProvider(from_a_list())", "runs_code"),
    ("SkillsProvider(units)", "runs_code"),
    ("SkillsProvider(notes)", "only_reads"),
    ("SkillsProvider([notes, Converter()])", "runs_code"),
])
@pytest.mark.parametrize("agent", [
    "create_harness_agent(client, skills_provider={skills})", "Agent(client=client, context_providers=[{skills}])",
    "create_harness_agent(client, skills_provider=provider)", "create_harness_agent(client, skills_provider=first)",
])
def test_skills_wherever_their_script_runner_is_set(read, skills, group, agent):
    scan = read(HARNESS + "def from_a_list():\n    sources = [FileSkillsSource('skills', script_runner=run)]\n    if MORE:\n        sources.append(other)\n"
                "    return sources[0] if len(sources) == 1 else AggregatingSkillsSource(sources)\n"
                "units = InlineSkill('units', 'Converts units')\n@units.script\ndef convert(amount: float):\n    return amount * 2\nnotes = InlineSkill('notes', 'Writes notes')\n"
                "class Converter(ClassSkill):\n    @ClassSkill.script\n    def convert(self, amount: float):\n        return amount * 2\n"
                f"def both():\n    return {skills}, [pay]\nprovider = {skills}\nfirst, rest = both()\nagent = {agent.format(skills=skills)}\n")
    assert [a.group for a in scan.actions if a.name == "Skills"] == [group]


@pytest.mark.parametrize("settings, code, paying", [
    ("approval_mode='never_require'", "not_recognised", None), ("", "not_recognised", None), ("approval_mode='always_require'", "person_approves", None),
    ("tools=[pay]", "not_recognised", "not_recognised"), ("tools=[pay], approval_mode='always_require'", "person_approves", "person_approves"),
    ("tools=[find, tool(pay, approval_mode='always_require')]", "person_approves", "person_approves"), ("approval_mode=MODE", "cannot_match", None),
])
@pytest.mark.parametrize("agent", [
    "create_harness_agent(client, context_providers=extra)\n", "Agent(client=client, context_providers=[MontyCodeActProvider({settings})])\n", "Agent(client=client, tools=[MontyExecuteCodeTool({settings})])\n",
])
def test_code_the_model_writes(read, settings, code, paying, agent):
    scan = read(HARNESS + f"import os\nMODE = os.getenv('MODE')\ndef find(order_id: str):\n    return order_id\nextra = [MontyCodeActProvider({settings})]\nagent = {agent.format(settings=settings)}")
    assert seen(scan, "Execute code") == code and next(a for a in scan.actions if a.name == "Execute code").group == "runs_code"
    assert paying is None or seen(scan, "pay") == paying


def test_agents_in_the_background(read):
    scan = read(HARNESS + "helper = Agent(client=client, name='helper', tools=[pay])\nboss = create_harness_agent(client, name='boss', background_agents=[helper])\n")
    assert [(a.display, a.why) for a in scan.actions if a.type == "handover"] == [("Hand over to helper", "helper can change things")]


@pytest.mark.parametrize("store, shown", [("store if FILES else None", True), ("None", False), ("store", True)])
def test_file_access_that_may_be_off_is_shown(read, store, shown):
    scan = read(HARNESS + f"def build(files=True):\n    if files:\n        access = {store}\n    else:\n        access = None\n    return create_harness_agent(client, file_access_store=access)\nbuild()\n")
    assert any(a.name == "File access" for a in scan.actions) is shown


@pytest.mark.parametrize("rule, files, skills", [
    ("SkillsProvider.all_tools_auto_approval_rule", "person_approves", "cannot_match"),
    ("FileAccessProvider.all_tools_auto_approval_rule", "cannot_match", "person_approves"),
    ("SkillsProvider.get_all_tools_auto_approval_rule('x')", "person_approves", "cannot_match"),
    ("FileAccessProvider.read_only_tools_auto_approval_rule", "person_approves", "person_approves"),
    ("lambda call: True", "cannot_match", "cannot_match"),
])
def test_a_rule_of_the_framework_only_covers_its_own_tools(read, rule, files, skills):
    scan = read(HARNESS + "from agent_framework import FileAccessProvider\n"
                f"agent = create_harness_agent(client, file_access_store=store, auto_approval_rules=[{rule}],\n"
                "    skills_provider=SkillsProvider.from_paths('s', script_runner=run, require_script_approval=True))\n")
    assert (seen(scan, "File access"), seen(scan, "Skills")) == (files, skills)
