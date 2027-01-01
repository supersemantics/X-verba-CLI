"""A VSL gate counts for the agents it is given to, in Python and in TypeScript."""

import pytest

from x_verba.decision_scan import DecisionScan

TYPESCRIPT = '''import { createAgent, tool, createMiddleware } from "langchain";
import { z } from "zod";
import { Invariant } from "@supersemantics/vsl-core";
import { LangChainAdapter, vslToolMiddleware } from "@supersemantics/vsl-langchain";
export const issueRefund = tool(async ({ orderId, amount }) => { await stripe.refunds.create({ charge: orderId, amount }); return "ok"; }, { name: "issue_refund", schema: z.object({ orderId: z.string(), amount: z.number() }) });
const cap = new LangChainAdapter().compileInvariant(new Invariant({ name: "refund-cap", description: "At most $500", rule: async (i) => i.amount <= 500 }));
'''
PYTHON = '''from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from vsl_core import Invariant
from vsl_langchain import LangChainAdapter, VSLToolMiddleware
@tool
def issue_refund(order_id: str, amount: int):
    "Refund"
    stripe.Refund.create(charge=order_id, amount=amount)
cap = LangChainAdapter().compile_invariant(Invariant(name="refund-cap", description="At most $500", rule=rule))
'''
GATED = ("vsl_gate", "`refund-cap`")
SETTING = ("cannot_match", "We saw a VSL gate before this, and a setting that can switch it off. Is it on?")
HELPER = ("cannot_match", "There is a VSL gate on the main agent. Its built-in helper agent has the same tools, and we saw no gate there")
ONE_OF_TWO = ("cannot_match", "It is checked in 1 of the 2 places that can run it. Not in ")
NOWHERE = ("not_recognised", "A VSL gate is declared but never attached")
NONE = ("not_recognised", "")
CASES = [
    ("in the list", TYPESCRIPT, GATED, 'createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });'),
    ("in the list", PYTHON, GATED, 'create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])'),
    ("in a variable", TYPESCRIPT, GATED, '''const gate = vslToolMiddleware({ issue_refund: cap });
export const agent = createAgent({ model, tools: [issueRefund], middleware: [gate] });'''),
    ("in a variable", PYTHON, GATED, '''gate = VSLToolMiddleware({"issue_refund": cap})
agent = create_agent(model, tools=[issue_refund], middleware=[gate])'''),
    ("list in a variable", TYPESCRIPT, GATED, '''const middleware = [log, vslToolMiddleware({ issue_refund: [cap, other] })];
createAgent({ model, tools: [issueRefund], middleware });'''),
    ("list in a variable", PYTHON, GATED, '''middleware = [log, VSLToolMiddleware({"issue_refund": [cap, other]})]
create_agent(model, tools=[issue_refund], middleware=middleware)'''),
    ("table in a variable, with options", TYPESCRIPT, GATED, '''const gates = { issue_refund: cap };
createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware(gates, { onDenial: "returnToModel" })] });'''),
    ("table in a variable, with options", PYTHON, GATED, '''gates = {"issue_refund": cap}
create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware(gates)])'''),
    ("named by the tool", TYPESCRIPT, GATED, 'createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ [issueRefund.name]: cap })] });'),
    ("named by the tool", PYTHON, GATED, 'create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({issue_refund.name: cap})])'),
    ("made by a helper", TYPESCRIPT, GATED, '''const guard = () => [vslToolMiddleware({ issue_refund: cap })];
createAgent({ model, tools: [issueRefund], middleware: guard() });'''),
    ("made by a helper", PYTHON, GATED, '''def guard():
    return [VSLToolMiddleware({"issue_refund": cap})]
create_agent(model, tools=[issue_refund], middleware=guard())'''),
    ("added later", TYPESCRIPT, GATED, '''const middleware = [];
middleware.push(vslToolMiddleware({ issue_refund: cap }));
createAgent({ model, tools: [issueRefund], middleware });'''),
    ("added later", PYTHON, GATED, '''middleware = []
middleware.append(VSLToolMiddleware({"issue_refund": cap}))
create_agent(model, tools=[issue_refund], middleware=middleware)'''),
    ("wrong tool name", TYPESCRIPT, NONE, 'createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issueRefund: cap })] });'),
    ("wrong tool name", PYTHON, NONE, 'create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"refund": cap})])'),
    ("never given to the agent", TYPESCRIPT, NOWHERE, '''const gate = vslToolMiddleware({ issue_refund: cap });
createAgent({ model, tools: [issueRefund] });'''),
    ("never given to the agent", PYTHON, NOWHERE, '''gate = VSLToolMiddleware({"issue_refund": cap})
create_agent(model, tools=[issue_refund])'''),
    ("a setting switches it off", TYPESCRIPT, SETTING, 'createAgent({ model, tools: [issueRefund], middleware: process.env.VSL ? [vslToolMiddleware({ issue_refund: cap })] : [] });'),
    ("a setting switches it off", PYTHON, SETTING, 'create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})] if VSL else [])'),
    ("a setting adds it", TYPESCRIPT, SETTING, '''const middleware = [];
if (process.env.VSL) middleware.push(vslToolMiddleware({ issue_refund: cap }));
createAgent({ model, tools: [issueRefund], middleware });'''),
    ("a setting adds it", PYTHON, SETTING, '''middleware = []
if VSL:
    middleware.append(VSLToolMiddleware({"issue_refund": cap}))
create_agent(model, tools=[issue_refund], middleware=middleware)'''),
    ("one agent of two", TYPESCRIPT, ONE_OF_TWO, '''createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });
createAgent({ model, tools: [issueRefund] });'''),
    ("one agent of two", PYTHON, ONE_OF_TWO, '''create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])
create_agent(model, tools=[issue_refund])'''),
    ("both agents, a gate each", TYPESCRIPT, GATED, '''createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });
createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });'''),
    ("both agents, a gate each", PYTHON, GATED, '''create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])
create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])'''),
    ("given to another agent", TYPESCRIPT, NONE, '''const other = tool(async () => "x", { name: "other", schema: z.object({}) });
const gate = vslToolMiddleware({ issue_refund: cap });
createAgent({ model, tools: [other], middleware: [gate] });
createAgent({ model, tools: [issueRefund] });'''),
    ("given to another agent", PYTHON, NONE, '''@tool
def other():
    "x"
    return 1
gate = VSLToolMiddleware({"issue_refund": cap})
create_agent(model, tools=[other], middleware=[gate])
create_agent(model, tools=[issue_refund])'''),
    ("the project's own builder", TYPESCRIPT, GATED, '''function makeAgent({ tools }) { return createAgent({ model, tools, middleware: [vslToolMiddleware({ issue_refund: cap })] }); }
makeAgent({ tools: [issueRefund] });'''),
    ("the project's own builder", PYTHON, GATED, '''def make_agent(tools):
    return create_agent(model, tools=tools, middleware=[VSLToolMiddleware({"issue_refund": cap})])
make_agent(tools=[issue_refund])'''),
    ("agent as a step of a graph", TYPESCRIPT, GATED, '''import { StateGraph, START } from "@langchain/langgraph";
const agent = createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });
new StateGraph(S).addNode("refunds", agent).addEdge(START, "refunds").compile();'''),
    ("agent as a step of a graph", PYTHON, GATED, '''from langgraph.graph import StateGraph, START
agent = create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])
g = StateGraph(S)
g.add_node("refunds", agent)
g.add_edge(START, "refunds")
g.compile()'''),
    ("deep agent, main only", TYPESCRIPT, HELPER, '''import { createDeepAgent } from "deepagents";
createDeepAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });'''),
    ("deep agent, main only", PYTHON, HELPER, '''from deepagents import create_deep_agent
create_deep_agent(model=model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})])'''),
    ("deep agent and its helper", TYPESCRIPT, GATED, '''import { createDeepAgent } from "deepagents";
const gate = vslToolMiddleware({ issue_refund: cap });
createDeepAgent({ model, tools: [issueRefund], middleware: [gate], subagents: [{ name: "general-purpose", description: "d", systemPrompt: "p", middleware: [gate] }] });'''),
    ("deep agent and its helper", PYTHON, GATED, '''from deepagents import create_deep_agent
gate = VSLToolMiddleware({"issue_refund": cap})
create_deep_agent(model=model, tools=[issue_refund], middleware=[gate], subagents=[{"name": "general-purpose", "description": "d", "system_prompt": "p", "middleware": [gate]}])'''),
    ("deep agent, a named helper with the tool and its own gate", TYPESCRIPT, GATED, '''import { createDeepAgent } from "deepagents";
createDeepAgent({ model, tools: [], subagents: [{ name: "payer", description: "d", systemPrompt: "p", tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] }] });'''),
    ("deep agent, a named helper with the tool and its own gate", PYTHON, GATED, '''from deepagents import create_deep_agent
create_deep_agent(model=model, tools=[], subagents=[{"name": "payer", "description": "d", "system_prompt": "p", "tools": [issue_refund], "middleware": [VSLToolMiddleware({"issue_refund": cap})]}])'''),
    ("deep agent, a named helper with the tool and no gate", TYPESCRIPT, NONE, '''import { createDeepAgent } from "deepagents";
createDeepAgent({ model, tools: [], middleware: [vslToolMiddleware({ issue_refund: cap })], subagents: [{ name: "payer", description: "d", systemPrompt: "p", tools: [issueRefund] }] });'''),
    ("deep agent, a named helper with the tool and no gate", PYTHON, NONE, '''from deepagents import create_deep_agent
create_deep_agent(model=model, tools=[], middleware=[VSLToolMiddleware({"issue_refund": cap})], subagents=[{"name": "payer", "description": "d", "system_prompt": "p", "tools": [issue_refund]}])'''),
    ("ToolNode", PYTHON, GATED, '''gate = VSLToolMiddleware({"issue_refund": cap})
node = ToolNode([issue_refund], wrap_tool_call=gate.wrap_tool_call, awrap_tool_call=gate.awrap_tool_call)'''),
    ("renamed import", TYPESCRIPT, GATED, '''import { vslToolMiddleware as guard } from "@supersemantics/vsl-langchain";
createAgent({ model, tools: [issueRefund], middleware: [guard({ issue_refund: cap })] });'''),
    ("whole package import", TYPESCRIPT, GATED, '''import * as vsl from "@supersemantics/vsl-langchain";
createAgent({ model, tools: [issueRefund], middleware: [vsl.vslToolMiddleware({ issue_refund: cap })] });'''),
    ("require", TYPESCRIPT, GATED, '''const { vslToolMiddleware: guard2 } = require("@supersemantics/vsl-langchain");
createAgent({ model, tools: [issueRefund], middleware: [guard2({ issue_refund: cap })] });'''),
    ("options in a variable", TYPESCRIPT, GATED, '''const options = { model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] };
createAgent(options);'''),
]


@pytest.fixture
def scan(tmp_path):
    def run(head, code):
        (tmp_path / ("agent.ts" if head is TYPESCRIPT else "agent.py")).write_text(head + code, encoding="utf-8")
        return DecisionScan(tmp_path).run()
    return run


def refund(report):
    return next(a["check"] for a in report["findings"]["actions"] if a["name"] == "issue_refund")


@pytest.mark.parametrize("head, says, code", [c[1:] for c in CASES], ids=[f"{c[0]}, {'TypeScript' if c[1] is TYPESCRIPT else 'Python'}" for c in CASES])
def test_a_gate_counts_where_it_was_given(scan, head, says, code):
    check = refund(scan(head, code))
    assert check["kind"] == says[0]
    assert check["note"].startswith(says[1]) and (says[1] or not check["note"])


def test_a_helper_that_shares_the_tools_needs_the_gate_too(scan):
    code = '''import { createDeepAgent, GENERAL_PURPOSE_SUBAGENT } from "deepagents";
const gate = vslToolMiddleware({ issue_refund: cap });
createDeepAgent({ model, tools: [issueRefund], middleware: [gate], subagents: [{ ...GENERAL_PURPOSE_SUBAGENT, middleware: [gate] }, { name: "payer", description: "d", systemPrompt: "p" }] });'''
    assert refund(scan(TYPESCRIPT, code)) == {"kind": "cannot_match", "note": "There is a VSL gate on the main agent. Its helper agent `payer` has the same tools, and we saw no gate there"}


@pytest.mark.parametrize("head, code", [
    (TYPESCRIPT, 'import { createDeepAgent } from "deepagents";\ncreateDeepAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap })] });'),
    (PYTHON, 'create_agent(model, tools=[issue_refund], middleware=[VSLToolMiddleware({"issue_refund": cap})] if CHECKS else [])'),
], ids=["a helper without the gate", "a setting"])
def test_a_gate_with_a_way_round_it_is_not_counted(scan, head, code):
    view = scan(head, code)["overview"]
    assert view["that_matter"] == 1 and view["that_matter_with_a_check_we_recognised"] == 0 and not view["pauses_we_could_not_match"]
    assert view["headline"].endswith("We saw a VSL gate before it, and a way round it.") and view["question"] == "Do you know when it is skipped?"


def test_only_the_gates_that_are_always_there_are_named(scan):
    code = 'createAgent({ model, tools: [issueRefund], middleware: [vslToolMiddleware({ issue_refund: cap }), ...(process.env.DAILY ? [vslToolMiddleware({ issue_refund: daily })] : [])] });'
    daily = 'const daily = new LangChainAdapter().compileInvariant(new Invariant({ name: "daily-cap", description: "d", rule }));\n'
    assert refund(scan(TYPESCRIPT, daily + code))["note"] == "`refund-cap`"
    either = 'createAgent({ model, tools: [issueRefund], middleware: process.env.DAILY ? [vslToolMiddleware({ issue_refund: daily })] : [vslToolMiddleware({ issue_refund: cap })] });'
    assert refund(scan(TYPESCRIPT, daily + either)) == {"kind": "vsl_gate", "note": "`daily-cap` or `refund-cap`"}


# ---- the check we suggest: paste it in, and the next scan must find it ----


@pytest.mark.parametrize("head, agent, pasted, uses, guide", [
    (TYPESCRIPT, "createAgent({ model, tools: [issueRefund] });", "createAgent({ model, tools: [issueRefund], middleware: [gate] });",
     ["vslToolMiddleware", "npm install @supersemantics/vsl-core @supersemantics/vsl-langchain", "input has: orderId, amount"], "VSL-LangChainjs"),
    (PYTHON, "from deepagents import create_deep_agent\ncreate_deep_agent(model=model, tools=[issue_refund])",
     "from deepagents import create_deep_agent\ncreate_deep_agent(model=model, tools=[issue_refund], middleware=[gate], subagents=[helper])",
     ["GENERAL_PURPOSE_SUBAGENT", "pip install vsl-langchain", "subagents=[helper]"], "VSL-LangChain"),
], ids=["createAgent", "create_deep_agent"])
def test_the_suggested_check_is_found_once_it_is_pasted(scan, head, agent, pasted, uses, guide):
    report = scan(head, agent)
    first = report["how_to_fix"]["first_check"]
    for text in uses:
        assert text in first["example"] + first["install"]
    assert guide in [link["url"].rpartition("/")[2] for link in report["how_to_fix"]["links"]]
    assert refund(scan(head, first["example"] + "\n" + pasted)) == {"kind": "vsl_gate", "note": "`issue-refund-allowed`"}


def test_a_deep_agent_in_typescript_gets_a_check_inside_the_tool(scan):
    """Its helpers don't get its middleware, so the check goes where every way in passes it."""
    first = scan(TYPESCRIPT, 'import { createDeepAgent } from "deepagents";\ncreateDeepAgent({ model, tools: [issueRefund] });')["how_to_fix"]["first_check"]
    assert "await check(input);" in first["example"] and "vslToolMiddleware" not in first["example"]
