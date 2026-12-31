"""A setting that can switch a pause off is never shown as a pause every time. The common ways to write one, in TypeScript and Python."""

import pytest

from x_verba.decision_scan import DecisionScan

G = """import { StateGraph, START } from "@langchain/langgraph";
const pay = async (s) => mailer.sendMail({ to: s.to });
%s
const g = new StateGraph(S).addNode("pay", pay).addEdge(START, "pay");
export const app = g.compile(%s);"""
H = """import { createAgent, tool, humanInTheLoopMiddleware } from "langchain";
const send = tool(async (i) => mailer.sendMail(i), { name: "send_mail", schema: X });
const hitl = humanInTheLoopMiddleware({ interruptOn: { send_mail: true } });
%s
export const a = createAgent({ model, tools: [send], %s });"""
PG = """from langgraph.graph import StateGraph, START
import requests
def pay(state):
    return requests.post("https://pay.example", json=state).json()
%s
g = StateGraph(dict)
g.add_node("pay", pay)
g.add_edge(START, "pay")
app = g.compile(%s)
"""
PH = """from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
import requests
@tool
def send_mail(to: str):
    "Send."
    return requests.post("https://mail.example", json={"to": to}).text
hitl = HumanInTheLoopMiddleware(interrupt_on={"send_mail": True})
%s
a = create_agent("m", tools=[send_mail], %s)
"""
OFF, ON = False, True  # can the run get past the pause?
CASES = [
 ("g always", "a.ts", G % ("", '{ interruptBefore: ["pay"] }'), ON), ("g list then push", "a.ts", G % ('const b = [];\nb.push("pay");', "{ interruptBefore: b }"), ON),
 ("g const list", "a.ts", G % ('const b = ["pay"];', "{ interruptBefore: b }"), ON), ("g options object", "a.ts", G % ('const o = { interruptBefore: ["pay"] };', "o"), ON),
 ("g push under if", "a.ts", G % ('const b = [];\nif (full) { b.push("pay"); }', "{ interruptBefore: b }"), OFF),
 ("g push(...nodes) under if", "a.ts", G % ('const b = [];\nif (mode === "a") { const n = ["x"]; b.push(...n); } else if (mode === "b") { const n = ["pay"]; b.push(...n); }', "{ interruptBefore: b }"), OFF),
 ("g ternary empty", "a.ts", G % ("", '{ interruptBefore: auto ? [] : ["pay"] }'), OFF), ("g ternary undefined", "a.ts", G % ("", '{ interruptBefore: ask ? ["pay"] : undefined }'), OFF),
 ("g ternary const", "a.ts", G % ('const b = ask ? ["pay"] : [];', "{ interruptBefore: b }"), OFF),
 ("g spread ternary", "a.ts", G % ("", '{ checkpointer, ...(ask ? { interruptBefore: ["pay"] } : {}) }'), OFF), ("g spread and", "a.ts", G % ("", '{ checkpointer, ...(ask && { interruptBefore: ["pay"] }) }'), OFF),
 ("g whole ternary", "a.ts", G % ("", 'auto ? {} : { interruptBefore: ["pay"] }'), OFF), ("g set later under if", "a.ts", G % ('let b = [];\nif (ask) { b = ["pay"]; }', "{ interruptBefore: b }"), OFF),
 ("g cleared under if", "a.ts", G % ('let b = ["pay"];\nif (auto) { b = []; }', "{ interruptBefore: b }"), OFF),
 ("g list part ternary", "a.ts", G % ("", '{ interruptBefore: ["x", ...(ask ? ["pay"] : [])] }'), OFF), ("g from function", "a.ts", G % ('function b(auto) { if (auto) return []; return ["pay"]; }', "{ interruptBefore: b(cfg) }"), OFF),
 ("g sure function", "a.ts", G % ('function b() { return ["pay"]; }', "{ interruptBefore: b() }"), ON),
 ("g ternary both", "a.ts", G % ("", '{ interruptBefore: big ? ["pay", "x"] : ["pay"] }'), ON),
 ("g after the step before", "a.ts", (G % ("", '{ interruptAfter: ["check"] }')).replace('.addEdge(START, "pay")', '.addNode("check", async (s) => ({})).addEdge(START, "check").addEdge("check", "pay")'), ON),
 ("g after, under a setting", "a.ts", (G % ("", '{ interruptAfter: ask ? ["check"] : [] }')).replace('.addEdge(START, "pay")', '.addNode("check", async (s) => ({})).addEdge(START, "check").addEdge("check", "pay")'), OFF),
 ("g after the step itself", "a.ts", G % ("", '{ interruptAfter: ["pay"] }'), OFF),
 ("h always", "a.ts", H % ("", "middleware: [hitl]"), ON), ("h config object", "a.ts", H % ("const cfg = { interruptOn: { send_mail: { allowedDecisions: ['approve'] } } };", "middleware: [humanInTheLoopMiddleware(cfg)]"), ON),
 ("h table const", "a.ts", H % ("const interruptOn = { send_mail: true };", "middleware: [humanInTheLoopMiddleware({ interruptOn })]"), ON),
 ("h push", "a.ts", H % ("const m = [];\nm.push(hitl);", "middleware: m"), ON),
 ("h middleware ternary", "a.ts", H % ("", "middleware: auto ? [] : [hitl]"), OFF), ("h spread ternary", "a.ts", H % ("", "middleware: [other, ...(ask ? [hitl] : [])]"), OFF),
 ("h const ternary undefined", "a.ts", H % ("const m = ask ? [hitl] : undefined;", "middleware: m"), OFF), ("h push under if", "a.ts", H % ("const m = [];\nif (ask) m.push(hitl);", "middleware: m"), OFF),
 ("h spread option", "a.ts", H % ("", "...(ask ? { middleware: [hitl] } : {})"), OFF), ("h item or undefined", "a.ts", H % ("const maybe = ask ? hitl : undefined;", "middleware: [other, maybe]"), OFF),
 ("h table ternary", "a.ts", H % ("", "middleware: [humanInTheLoopMiddleware({ interruptOn: auto ? {} : { send_mail: true } })]"), OFF),
 ("h table spread", "a.ts", H % ("", "middleware: [humanInTheLoopMiddleware({ interruptOn: { ...(ask ? { send_mail: true } : {}) } })]"), OFF),
 ("h value variable", "a.ts", H % ("", "middleware: [humanInTheLoopMiddleware({ interruptOn: { send_mail: cfg.ask } })]"), OFF), ("h value not auto", "a.ts", H % ("", "middleware: [humanInTheLoopMiddleware({ interruptOn: { send_mail: !auto } })]"), OFF),
 ("h table function", "a.ts", H % ("function on(auto) { if (auto) return {}; return { send_mail: true }; }", "middleware: [humanInTheLoopMiddleware({ interruptOn: on(cfg.auto) })]"), OFF),
 ("h table filled under if", "a.ts", H % ("const t = {};\nif (ask) { t.send_mail = true; }", "middleware: [humanInTheLoopMiddleware({ interruptOn: t })]"), OFF),
 ("pg always", "a.py", PG % ("", 'interrupt_before=["pay"]'), ON), ("pg append", "a.py", PG % ('b = []\nb.append("pay")', "interrupt_before=b"), ON),
 ("pg append under if", "a.py", PG % ('b = []\nif FULL:\n    b.append("pay")', "interrupt_before=b"), OFF), ("pg ternary", "a.py", PG % ("", 'interrupt_before=["pay"] if ASK else []'), OFF),
 ("pg ternary const", "a.py", PG % ('b = ["pay"] if ASK else None', "interrupt_before=b"), OFF), ("pg set under if", "a.py", PG % ('b = []\nif ASK:\n    b = ["pay"]', "interrupt_before=b"), OFF),
 ("pg cleared under if", "a.py", PG % ('b = ["pay"]\nif AUTO:\n    b = []', "interrupt_before=b"), OFF), ("pg function", "a.py", PG % ('def b(auto):\n    if auto:\n        return []\n    return ["pay"]', "interrupt_before=b(X)"), OFF),
 ("pg kwargs", "a.py", PG % ('o = {"interrupt_before": ["pay"]}', "**o"), ON), ("pg kwargs under if", "a.py", PG % ('o = {}\nif ASK:\n    o["interrupt_before"] = ["pay"]', "**o"), OFF),
 ("ph always", "a.py", PH % ("", "middleware=[hitl]"), ON), ("ph ternary", "a.py", PH % ("", "middleware=[hitl] if ASK else []"), OFF), ("ph star ternary", "a.py", PH % ("", "middleware=[*([hitl] if ASK else [])]"), OFF),
 ("ph append under if", "a.py", PH % ("m = []\nif ASK:\n    m.append(hitl)", "middleware=m"), OFF), ("ph plus ternary", "a.py", PH % ("", "middleware=[x] + ([hitl] if ASK else [])"), OFF),
 ("ph table ternary", "a.py", PH % ("", 'middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_mail": True} if ASK else {})]'), OFF), ("ph value variable", "a.py", PH % ("", 'middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_mail": ASK})]'), OFF),
 ("ph table under if", "a.py", PH % ('t = {}\nif ASK:\n    t["send_mail"] = True', "middleware=[HumanInTheLoopMiddleware(interrupt_on=t)]"), OFF), ("ph table built", "a.py", PH % ('t = {}\nt["send_mail"] = True', "middleware=[HumanInTheLoopMiddleware(interrupt_on=t)]"), ON),
 ("ph made outside", "a.py", (PH % ("", "middleware=m)")).split("hitl =")[0] + 'def build(ask):\n    m = [HumanInTheLoopMiddleware(interrupt_on={"send_mail": True})]\n    def agent():\n        return create_agent("m", tools=[send_mail], middleware=m)\n    return agent\n', ON),
 ("ph made outside, under if", "a.py", (PH % ("", "middleware=m)")).split("hitl =")[0] + 'def build(ask):\n    m = []\n    if ask:\n        m = [HumanInTheLoopMiddleware(interrupt_on={"send_mail": True})]\n    def agent():\n        return create_agent("m", tools=[send_mail], middleware=m)\n    return agent\n', OFF),
 ("ph config kwargs", "a.py", PH % ('c = {"interrupt_on": {"send_mail": True}}', "middleware=[HumanInTheLoopMiddleware(**c)]"), ON),
]


def check(tmp_path, file, code, name):
    (tmp_path / file).write_text(code, encoding="utf-8")
    actions = DecisionScan(tmp_path).run()["findings"]["actions"]
    return next(a["check"] for a in actions if a["name"] == name)


@pytest.mark.parametrize("label, file, code, always", CASES, ids=[c[0] for c in CASES])
def test_a_setting_that_can_switch_the_pause_off(tmp_path, label, file, code, always):
    seen = check(tmp_path, file, code, "pay" if label.split()[0] in {"g", "pg"} else "send_mail")
    assert (seen["kind"] == "person_approves") == always, seen
    assert ("Can it be skipped?" in seen["note"]) == always


ROUTE = """import { StateGraph, START, Send, interrupt } from "@langchain/langgraph";
const ask = async (s) => ({ picked: interrupt("Which ones?") });
const pay = async (s) => mailer.sendMail({ to: s.to });
const g = new StateGraph(S).addNode("ask", ask).addNode("pay", pay).addNode("skip", async (s) => ({})).addEdge(START, "ask")
  .addConditionalEdges("ask", %s);
export const app = g.compile();"""


@pytest.mark.parametrize("route", [
    '(s) => { const sends = []; if (s.picked.pay) sends.push(new Send("pay", s)); if (!sends.length) sends.push(new Send("skip", s)); return sends; }',
    '(s) => { let next = "skip"; if (s.picked.pay) { next = "pay"; } return next; }',
    '(s) => s.items.map((i) => new Send("pay", i))',
    '(s) => s.picked.pay ? "pay" : "skip"',
])
def test_the_pause_before_a_route(tmp_path, route):
    assert check(tmp_path, "a.ts", ROUTE % route, "pay")["kind"] == "person_approves"
    direct = (ROUTE % route).replace('.addEdge(START, "ask")', '.addEdge(START, "ask").addEdge(START, "pay")')
    assert check(tmp_path, "a.ts", direct, "pay")["kind"] != "person_approves"  # another way in, with no pause


def test_the_pause_before_a_route_in_python(tmp_path):
    code = """from langgraph.graph import StateGraph, START
from langgraph.types import Send, interrupt
import requests
def ask(state):
    return {"picked": interrupt("Which ones?")}
def pay(state):
    return requests.post("https://pay.example", json=state).json()
def route(state):
    sends = []
    for item in state["picked"]:
        sends.append(Send("pay", item))
    return sends
g = StateGraph(dict)
g.add_node("ask", ask)
g.add_node("pay", pay)
g.add_edge(START, "ask")
g.add_conditional_edges("ask", route)
app = g.compile()
"""
    assert check(tmp_path, "a.py", code, "pay")["kind"] == "person_approves"


@pytest.mark.parametrize("first, kind", [("if (!s.confirmed) throw new NodeInterrupt('Please confirm');", "person_approves"),
                                         ("if (!cfg.autoBuy) throw new NodeInterrupt('Please confirm');", "cannot_match")])
def test_a_step_that_stops_itself_first(tmp_path, first, kind):
    code = """import { StateGraph, START, NodeInterrupt } from "@langchain/langgraph";
const executePurchase = async (s) => { %s return { messages: [`Bought ${s.quantity}`] }; };
export const app = new StateGraph(S).addNode("execute_purchase", executePurchase).addEdge(START, "execute_purchase").compile();""" % first
    assert check(tmp_path, "a.ts", code, "execute_purchase")["kind"] == kind


@pytest.mark.parametrize("file, code, name", [
    ("a.ts", """import { StateGraph, START } from "@langchain/langgraph";
const pay = async (s) => mailer.sendMail({ to: s.to });
export class Flow {
  constructor() { this.stops = []; }
  careful() { this.stops.push("pay"); }
  build() { const g = new StateGraph(S).addNode("pay", pay).addEdge(START, "pay"); return g.compile({ interruptBefore: this.stops }); }
}""", "pay"),
    ("a.py", PG % ("b = []\ndef careful():\n    b.append('pay')", "interrupt_before=b"), "pay"),
])
def test_a_list_filled_by_other_code_still_gets_a_note(tmp_path, file, code, name):
    seen = check(tmp_path, file, code, name)
    assert seen["kind"] == "cannot_match" and "pause" in seen["note"]


def test_more_ways_than_we_follow_is_never_sure(tmp_path):
    many = "stops = ['pay']\n" + "".join(f"if FLAG{n}:\n    stops = ['pay', 'step{n}']\n" for n in range(40))
    assert check(tmp_path, "a.py", PG % (many, "interrupt_before=stops"), "pay")["kind"] == "cannot_match"


# The steps are added in one place, and the graph is compiled in another. A pause given there counts just the same.
TOP = """import { StateGraph, START } from "@langchain/langgraph";
const pay = async (s) => mailer.sendMail({ to: s.to });
const builder = new StateGraph(S).addNode("pay", pay).addEdge(START, "pay");
"""
PTOP = (PG % ("", "")).split("app =")[0]
STOP, PSTOP = '{ checkpointer, interruptBefore: ["pay"] }', 'interrupt_before=["pay"]'


@pytest.mark.parametrize("file, code, kind", [
    ("a.ts", TOP + f"let app = null;\nexport async function getApp() {{ if (!app) {{ app = builder.compile({STOP}); }} return app; }}", "person_approves"),
    ("a.ts", TOP + "export const getApp = () => builder.compile({ checkpointer });", "not_recognised"),
    ("a.ts", TOP + f"export const app = builder.compile();\nexport const careful = () => builder.compile({STOP});", "cannot_match"),  # started both ways
    ("a.ts", TOP.replace("const builder = ", "const make = () => ") + f"export const app = make().compile({STOP});", "person_approves"),
    ("a.ts", TOP + 'export const app = builder.compile();\nawait app.stream(input, { configurable, interruptBefore: ["pay"] });', "cannot_match"),  # for this one run
    ("a.py", PTOP + f"def make(saver):\n    return g.compile(checkpointer=saver, {PSTOP})\n", "person_approves"),
    ("a.py", PTOP + f"app = g.compile()\ndef careful(saver):\n    return g.compile(checkpointer=saver, {PSTOP})\n", "cannot_match"),
    ("a.py", PTOP + f"app = g.compile()\napp.invoke(question, {PSTOP})\n", "cannot_match"),
    ("a.py", PG.split("%s")[0] + "class Flow:\n    def __init__(self):\n        self.flow = StateGraph(dict)\n        self.flow.add_node('pay', pay)\n        self.flow.add_edge(START, 'pay')\n"
             f"    def start(self, saver):\n        return self.flow.compile(checkpointer=saver, {PSTOP})\n", "person_approves"),
])
def test_a_graph_compiled_away_from_its_steps(tmp_path, file, code, kind):
    assert check(tmp_path, file, code, "pay")["kind"] == kind


def test_a_graph_compiled_in_another_file(tmp_path):
    (tmp_path / "graph.ts").write_text(TOP.replace("const builder", "export const builder"), encoding="utf-8")
    assert check(tmp_path, "app.ts", f'import {{ builder }} from "./graph";\nexport const app = builder.compile({STOP});', "pay")["kind"] == "person_approves"
    (tmp_path / "test-run.ts").write_text('import { builder } from "./graph";\nexport const quick = builder.compile();', encoding="utf-8")
    assert check(tmp_path, "app.ts", f'import {{ builder }} from "./graph";\nexport const app = builder.compile({STOP});', "pay")["kind"] == "cannot_match"
