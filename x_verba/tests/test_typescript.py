"""Agents written in TypeScript or JavaScript, with LangGraph and LangChain."""

import re

import pytest

from x_verba.decision_report import render
from x_verba.decision_scan import DecisionScan

TOOL = 'import { tool } from "@langchain/core/tools";\nimport { z } from "zod";\n'
PRISMA = 'import { PrismaClient } from "@prisma/client";\nconst prisma = new PrismaClient();\n'


@pytest.fixture
def scan(tmp_path):
    def run(code="", files=()):
        for name, text in {"agent.ts": code, **dict(files)}.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return DecisionScan(tmp_path).run()
    return run


def point(report, name):
    return next(a for a in report["findings"]["actions"] if a["name"] == name)


def a_tool(body, fields="path: z.string()", name="do_it", before=""):
    given = ", ".join(re.findall(r"(\w+):", fields))
    return f'{TOOL}{before}\nexport const it = tool(async ({{ {given} }}) => {{\n{body}\n}}, {{ name: "{name}", schema: z.object({{ {fields} }}) }});\n'


GRAPH = """
import { StateGraph, MessagesAnnotation, START, END, interrupt } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { refund, lookup } from "./tools/index.js";
const llm = new ChatOpenAI({ model: "gpt-4.1" }).bindTools([refund, lookup]);
async function callModel(state) { return { messages: [await llm.invoke(state.messages)] }; }
const approve = async (state) => { interrupt({ question: "OK?" }); return {}; };
const route = (state) => (state.messages.at(-1).tool_calls?.length ? "approve" : END);
export const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("approve", approve)
  .addNode("tools", new ToolNode([refund, lookup]))
  .addEdge(START, "agent")
  .addConditionalEdges("agent", route, ["approve", END])
  .addEdge("approve", "tools")
  .addEdge("tools", "agent")
  .compile();
"""
TOOLS = {
    "tools/index.ts": 'export { default as refund } from "./refund.js";\nexport * from "./lookup";\n',
    "tools/refund.ts": f"""{TOOL}import Stripe from "stripe";
const stripe = new Stripe(process.env.KEY!);
const refundTool = tool(async ({{ orderId, amount }}) => (await stripe.refunds.create({{ charge: orderId, amount }})).id,
  {{ name: "issue_refund", schema: z.object({{ orderId: z.string(), amount: z.number().describe("in cents") }}) }});
export default refundTool;
""",
    "tools/lookup.ts": f'{TOOL}export const lookup = tool(async ({{ id }}) => db.order.findUnique({{ where: {{ id }} }}), {{ name: "lookup_order", schema: z.object({{ id: z.string() }}) }});\n',
}


def test_a_graph_across_files(scan):
    report = scan(GRAPH, TOOLS)
    assert report["project"]["frameworks"] == ["LangGraph"] and report["project"]["language"] == "TypeScript"
    refund = point(report, "issue_refund")
    assert refund["group"] == "changes_something" and refund["why"] == "moves money" and refund["location"] == "tools/refund.ts:5"
    assert refund["check"]["kind"] == "person_approves"
    assert point(report, "lookup_order")["group"] == "only_reads"
    assert point(report, "approve")["group"] == "asks_a_person" and point(report, "agent")["group"] == "only_calls_ai"
    call, = report["findings"]["ai_calls"]
    assert call["role"] == "decides" and call["models"] == ["gpt-4.1"]


def test_the_same_graph_without_the_pause_asks_about_the_refund(scan):
    report = scan(GRAPH.replace('["approve", END]', '["tools", END]').replace("interrupt({ question: \"OK?\" });", ""), TOOLS)
    assert point(report, "issue_refund")["check"]["kind"] == "not_recognised"
    assert "Whose order is it?" in render(report, "md") and "How much is too much?" in render(report, "md")
    first = report["how_to_fix"]["first_check"]
    assert first["language"] == "typescript" and first["install"].startswith("npm install @supersemantics/vsl-core")
    assert "await check(input);" in first["example"] and "input has: orderId, amount" in first["example"]
    assert "```typescript" in render(report, "md") and "pip install" not in render(report, "md")
    links = [link["url"].rpartition("/")[2] for link in report["how_to_fix"]["links"]]
    assert links == ["VSL-Core", "VSL-Corejs", "VSL-Langgraphjs"]


def test_a_graph_written_one_line_at_a_time(scan):
    report = scan("""
import { StateGraph, START } from "@langchain/langgraph";
import axios from "axios";
class Flow {
  build() {
    const workflow = new StateGraph(State);
    workflow.addNode("ship", this.ship.bind(this));
    workflow.addNode("check", async (state) => ({ ok: true }), { ends: ["ship"] });
    workflow.addEdge(START, "check");
    return workflow.compile({ interruptBefore: ["ship"] });
  }
  private async ship({ orderId }: State) { await axios.delete(`${API}/hold/${orderId}`); return {}; }
}
""")
    ship = point(report, "ship")
    assert ship["why"] == "HTTP DELETE" and ship["check"]["kind"] == "person_approves"


def test_create_agent_with_human_in_the_loop(scan):
    report = scan("""
import { createAgent, tool, humanInTheLoopMiddleware } from "langchain";
import fs from "node:fs/promises";
import { exec } from "child_process";
import { promisify } from "util";
import * as z from "zod";
const run = promisify(exec);
const wipe = tool(async ({ path }) => { await fs.rm(path); return "gone"; }, { name: "delete_file", schema: z.object({ path: z.string() }) });
const shell = tool(async ({ command }) => (await run(command)).stdout, { name: "run_command", schema: z.object({ command: z.string() }) });
export const agent = createAgent({ model: "openai:gpt-5", tools: [wipe, shell],
  middleware: [humanInTheLoopMiddleware({ interruptOn: { delete_file: true, run_command: false } })] });
""")
    assert report["project"]["frameworks"] == ["LangChain"]
    assert point(report, "delete_file")["check"]["kind"] == "person_approves"
    shell = point(report, "run_command")
    assert shell["group"] == "runs_code" and shell["check"]["kind"] == "not_recognised"
    assert report["overview"]["ai_models"][0]["name"] == "gpt-5"
    assert not any("Add checks" in link["name"] for link in report["how_to_fix"]["links"])  # there is no LangChain guide for TypeScript yet


@pytest.mark.parametrize("before, body, why", [
    ("", 'await fetch(`${URL}/orders/${path}`, { method: "DELETE" });', "HTTP DELETE"),
    ('import axios from "axios";', "await axios.put(`/orders/${path}`, {});", "HTTP PUT"),
    ('import axios from "axios";\nconst api = axios.create({ baseURL: "x" });', 'await api.patch("/orders", { path });', "HTTP PATCH"),
    ('import { writeFileSync } from "fs";', 'writeFileSync(path, "x");', "writes a file"),
    ('import * as fs from "fs";', "fs.promises.unlink(path);", "deletes a file"),
    ('import { spawn } from "node:child_process";', "spawn(path);", "runs a command"),
    ("", "return eval(path);", "`eval` runs code"),
    ("", "return new Function(path)();", "`Function` runs code"),
    (PRISMA, "await prisma.order.update({ where: { path }, data: {} });", "database `update`"),
    ('import { db } from "@/db";', "await db.insert(orders).values({ path });", "database `insert`"),
    ("", 'await supabase.from("orders").delete().eq("id", path);', "database `delete`"),
    ("", "await Order.findByIdAndUpdate(path, {});", "`findByIdAndUpdate`"),
    ('import { Pool } from "pg";\nconst pool = new Pool();', 'await pool.query("UPDATE orders SET x = $1", [path]);', "SQL UPDATE"),
    ("", "await sql`DELETE FROM orders WHERE id = ${path}`;", "SQL DELETE"),
    ('import nodemailer from "nodemailer";', "await transporter.sendMail({ to: path });", "sends a message"),
    ('import { S3Client, DeleteObjectCommand } from "@aws-sdk/client-s3";', "await s3.send(new DeleteObjectCommand({ Key: path }));", "AWS `DeleteObject`"),
    ('import { google } from "googleapis";', "await calendar.events.insert({ requestBody: { path } });", "Google `events.insert`"),
    (PRISMA, "await prisma.$transaction(async (tx) => { await tx.order.delete({ where: { path } }); });", "database `delete`"),
    (PRISMA, "await Promise.all(path.map(async (id) => { await prisma.order.delete({ where: { id } }); }));", "database `delete`"),
])
def test_what_a_tool_changes(scan, before, body, why):
    found = point(scan(a_tool(body, before=before)), "do_it")
    assert found["group"] in {"changes_something", "runs_code"} and found["why"] == why


@pytest.mark.parametrize("body", [
    "return JSON.stringify(await (await fetch(`https://x.y/${path}`)).json());",
    'const rows = await prisma.order.findMany({ where: { path } }); return rows.map((r) => r.id).join(", ");',
    'const found = new Map(); found.set(path, 1); const list = []; list.push(path); return list.sort().reverse().join();',
    'const { rows } = await pool.query("SELECT * FROM orders WHERE id = $1", [path]); return rows;',
    'await fetch(`${URL}/search`, { method: "POST", body: path });',
    "setTimeout(() => {}, 5); const model = createModel(); setState(path); return text.replaceAll('a', 'b');",
    "/* fs.rm(path) */ return 'fs.rm(path)';",
])
def test_reading_is_not_a_change(scan, body):
    assert point(scan(a_tool(body, name="find_orders")), "find_orders")["group"] == "only_reads"


@pytest.mark.parametrize("rule, kind", [
    ('if (amount > 500) throw new Error("ask a person");', "own_rule"),
    ('if (!ALLOWED.includes(id)) return "not allowed";', "own_rule"),
    ("await assertCanRefund(id);", "own_rule"),
    ('if (typeof amount !== "number") throw new Error("not a number");', "not_recognised"),
    ('if (!id) return "missing";', "not_recognised"),
    ('if (id.length > 40) return "too long";', "not_recognised"),
    ("if (!(id instanceof Order)) return;", "not_recognised"),
    ('try { x(); } catch (e) { return "no"; }', "not_recognised"),
])
def test_only_a_real_rule_counts_as_a_check(scan, rule, kind):
    body = rule + "\nawait stripe.refunds.create({ charge: id, amount });"
    assert point(scan(a_tool(body, "id: z.string(), amount: z.number()")), "do_it")["check"]["kind"] == kind


def test_choosing_what_to_do_is_not_a_check(scan):
    code = TOOL + """import fs from "fs";
export const files = tool(async (input) => {
  if (input.action === "read") { return fs.readFileSync(input.path); }
  if (input.action === "list") { return fs.readdirSync(input.path); }
  fs.unlinkSync(input.path);
}, { name: "files", schema: z.object({ action: z.enum(["read", "list", "delete"]), path: z.string() }) });"""
    assert point(scan(code), "files")["check"]["kind"] == "not_recognised"


def test_vsl_gates_are_recognised(scan):
    report = scan("""
import fs from "fs";
import { Invariant } from "@supersemantics/vsl-core";
import { LangGraphAdapter, gatedNode, routeOnDenial } from "@supersemantics/vsl-langgraph";
import { StateGraph, START, END } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
const cap = new Invariant({ name: "refund-cap", description: "At most $500", rule: async (s) => s.amount <= 500 });
const check = new LangGraphAdapter().compileInvariant(cap);
async function refund(state) { await stripe.refunds.create({ amount: state.amount }); return {}; }
export const wipe = tool(async (input) => { await check(input); await fs.promises.rm(input.path); }, { name: "wipe", schema: z.object({ path: z.string() }) });
new StateGraph(S).addNode("refund", gatedNode(check, refund)).addEdge(START, "refund").compile();
""")
    for name in ("refund", "wipe"):
        assert point(report, name)["check"] == {"kind": "vsl_gate", "note": "`refund-cap`"}
    assert report["findings"]["vsl"][0]["does"] == "At most $500"


def test_node_interrupt_is_a_pause(scan):
    report = scan(TOOL + """import { StateGraph, NodeInterrupt, START } from "@langchain/langgraph";
const buy = tool(async ({ id }) => { await fetch("/buy", { method: "PUT" }); }, { name: "buy", schema: z.object({ id: z.string() }) });
const act = async (state) => {
  if (!state.confirmed) { throw new NodeInterrupt("Please confirm"); }
  return { messages: await buy.invoke(state.call) };
};
new StateGraph(S).addNode("act", act).addEdge(START, "act").compile();""")
    assert point(report, "buy")["check"]["kind"] == "person_approves"


def test_ways_of_making_and_listing_tools(scan):
    report = scan("""
import { DynamicStructuredTool, DynamicTool, StructuredTool, tool } from "@langchain/core/tools";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
class SendTool extends StructuredTool { name = "send_mail"; schema = z.object({ to: z.string() }); async _call({ to }) { await mailer.sendMail({ to }); return "ok"; } }
const makeTools = (user) => [
  new DynamicStructuredTool({ name: "add_note", schema: z.object({ text: z.string() }), func: async ({ text }) => { await db.insert(notes).values({ text }); } }),
  new DynamicTool({ name: "drop_note", func: async (id) => { await db.delete(notes).where(eq(notes.id, id)); } }),
];
const handlers = { cancel: async ({ id }) => { await fetch(`/orders/${id}`, { method: "DELETE" }); } };
const byName = { cancel: tool(handlers.cancel, { name: "cancel_order", schema: z.object({ id: z.string() }) }) };
const goTo = tool({ name: "go_to_page", schema: z.object({ page: z.number() }) });
const mcp = new MultiServerMCPClient({});
const tools = [new SendTool(), ...makeTools(user), ...Object.values(byName), ...(flag ? [new TavilySearch()] : []), goTo];
tools.push(...(await mcp.getTools()));
export const agent = createReactAgent({ llm, tools: tools.filter(Boolean), interruptBefore: ["tools"] });
""")
    for name in ("send_mail", "add_note", "drop_note", "cancel_order"):
        assert (point(report, name)["group"], point(report, name)["check"]["kind"]) == ("changes_something", "person_approves"), name
    assert point(report, "TavilySearch")["group"] == "only_reads"
    assert point(report, "go_to_page")["group"] == point(report, "MCP server tools")["group"] == "you_decide"


def test_a_step_that_picks_its_tool_while_it_runs(scan):
    report = scan(TOOL + """import { StateGraph, interrupt, START } from "@langchain/langgraph";
import { getModel } from "./model";
const send = tool(async ({ to }) => { await mailer.sendMail({ to }); }, { name: "send", schema: z.object({ to: z.string() }) });
const find = tool(async ({ q }) => q, { name: "find", schema: z.object({ q: z.string() }) });
const toolsByName = Object.fromEntries([send, find].map((t) => [t.name, t]));
const runTools = async (state) => {
  const results = [];
  for (const call of state.messages.at(-1).tool_calls ?? []) {
    interrupt({ call });
    results.push(await toolsByName[call.name].invoke(call));
  }
  return { messages: results };
};
const agent = async (state) => ({ messages: [await (await getModel()).bindTools([send, find]).invoke(state.messages)] });
new StateGraph(S).addNode("agent", agent).addNode("tools", runTools).addEdge(START, "agent").addEdge("agent", "tools").compile();""", {
        "model.ts": 'export async function getModel() { const { ChatOllama } = await import("@langchain/ollama"); return new ChatOllama({ model: "qwen3" }); }'})
    assert point(report, "send")["check"]["kind"] == "person_approves"
    assert point(report, "agent")["group"] == "only_calls_ai" and report["findings"]["ai_calls"][0]["role"] == "decides"
    assert report["overview"]["ai_models"][0]["runs"] == "locally"


def test_a_supervisor_that_picks_the_next_step_decides(scan):
    for route in ("(state) => state.next", "async (x) => { return x.next; }"):
        report = scan("""import { StateGraph, START } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";
const llm = new ChatOpenAI({ model: "gpt-5" }).withStructuredOutput(schema);
const boss = async (state) => { const answer = await llm.invoke(state.messages); return { next: answer.next }; };
new StateGraph(S).addNode("boss", boss).addNode("work", async () => ({})).addEdge(START, "boss").addConditionalEdges("boss", %s, { work: "work" }).compile();""" % route)
        assert report["findings"]["ai_calls"][0]["role"] == "decides"


def test_a_step_that_is_another_graph_or_agent(scan):
    report = scan("""import { StateGraph, START } from "@langchain/langgraph";
import { createAgent } from "langchain";
import { inner } from "./inner";
new StateGraph(S).addNode("sub", inner).addNode("helper", createAgent({ model: "openai:gpt-5", tools: [] })).addEdge(START, "sub").addEdge("sub", "helper").compile();""", {
        "inner.ts": """import { StateGraph, START } from "@langchain/langgraph";
export const inner = new StateGraph(S).addNode("save", async (s) => { await db.insert(rows).values(s); return {}; }).addEdge(START, "save").compile();"""})
    assert point(report, "sub")["why"].startswith("runs another graph") and point(report, "helper")["why"].startswith("runs another agent")
    assert point(report, "save")


def test_a_tool_whose_code_is_wrapped_in_a_helper(scan):
    report = scan(TOOL + """import fs from "fs/promises";
import { safely, requireApproval } from "./helpers";
export function fileTools(policy) {
  return [
    tool(safely(async ({ path }) => { await fs.unlink(path); return "gone"; }), { name: "delete_file", schema: z.object({ path: z.string() }) }),
    tool(requireApproval(async ({ path }) => { await fs.unlink(path); return "gone"; }), { name: "wipe_file", schema: z.object({ path: z.string() }) }),
  ];
}""")
    assert point(report, "delete_file")["group"] == "changes_something" and point(report, "delete_file")["check"]["kind"] == "not_recognised"
    assert point(report, "wipe_file")["group"] == "changes_something" and point(report, "wipe_file")["check"]["kind"] != "not_recognised"


def test_a_tool_whose_name_is_handed_in(scan):
    report = scan(TOOL + """import { RefundTool } from "./refund";
class Agent {
  tools = [];
  addTool(input) { this.tools.push(tool(input.run, { name: input.name, schema: input.schema })); }
}
const agent = new Agent();
const refund = new RefundTool();
agent.addTool(refund.getInstance());
agent.addTool({ name: "look_up_order", run: async ({ id }) => id, schema: z.object({ id: z.string() }) });""", {
        "refund.ts": """import Stripe from "stripe";
const stripe = new Stripe(process.env.KEY);
export class RefundTool {
  getInstance() { return { run: this.execute.bind(this), name: "devolver-dinheiro", schema: null }; }
  async execute(input) { return stripe.refunds.create({ charge: input.charge }); }
}"""})
    assert point(report, "devolver-dinheiro")["group"] == "changes_something"
    assert point(report, "look_up_order")["group"] == "only_reads"


def test_work_on_data_is_not_an_action(scan):
    report = scan("""import { StateGraph, START } from "@langchain/langgraph";
const merge = async (state) => ({ answer: await mergeHierarchy(state.parts) });
const pay = async (state) => ({ answer: await gateway.processPayment(state.id) });
new StateGraph(S).addNode("merge", merge).addNode("settle", pay).addEdge(START, "merge").addEdge("merge", "settle").compile();""")
    assert "calls" not in point(report, "merge")["why"] and point(report, "settle")["why"] == "calls `processPayment`"


def test_running_the_ais_own_code_is_never_only_reading(scan):
    report = scan(TOOL + """import { executeInSandbox } from "sandbox-kit";
export const compute = tool(async ({ code }) => executeInSandbox(code), { name: "js_compute", schema: z.object({ code: z.string() }) });""")
    assert point(report, "js_compute")["group"] == "you_decide" and "`code`" in point(report, "js_compute")["why"]


def test_tools_written_as_plain_data(scan):
    report = scan("""import { ChatOpenAI } from "@langchain/openai";
const llm = new ChatOpenAI({ model: "gpt-5" }).bindTools([{ name: "delete_user", schema }, { type: "function", function: { name: "get_user", parameters: {} } }]);
await llm.invoke("hi");""")
    assert point(report, "delete_user")["group"] == "you_decide" and point(report, "get_user")["group"] == "only_reads"
    assert point(report, "delete_user")["why"] == "we couldn't read its code"


def test_the_code_beside_a_tool_written_as_plain_data(scan):
    report = scan("""import { ChatOpenAI } from "@langchain/openai";
import { removeFile } from "./rm";
const look = { name: "look", execute: async ({ q }) => q.trim() };
const tools = [removeFile, look];
await new ChatOpenAI({ model: "gpt-5" }).bindTools(tools).invoke("hi");""", {
        "rm.ts": 'import fs from "fs/promises";\nexport const removeFile = { name: "rm", execute: async (args) => { await fs.unlink(args.path); } };'})
    assert point(report, "rm")["group"] == "changes_something" and point(report, "look")["group"] != "changes_something"


def test_plain_javascript_and_require(scan):
    report = scan("", {"index.js": """
const { tool } = require("@langchain/core/tools");
const { unlink } = require("fs/promises");
const { audit } = require("./log");
exports.wipe = tool(async ({ path }) => { audit(path); await unlink(path); }, { name: "wipe", schema: s });
""", "log.js": 'const fs = require("fs");\nmodule.exports = { audit: (p) => fs.appendFileSync("log.txt", p) };'})
    assert report["project"]["language"] == "JavaScript" and point(report, "wipe")["why"] == "deletes a file"


def test_a_website_next_to_a_python_agent_is_only_counted(scan):
    report = scan("", {
        "app.py": "from langchain_core.tools import tool\n@tool\ndef wipe(p):\n    open(p, 'w')\n",
        "web/package.json": "{}", "web/page.tsx": 'import { useStream } from "@langchain/langgraph-sdk/react";\nexport default () => <b>hi</b>;',
        "web/chat.ts": 'import { streamText } from "ai";'})
    assert report["project"]["language"] == "Python" and report["project"]["files_read"] == 1
    assert "Only Python files were read. Not read: 3 TypeScript files." in report["notes"]
    assert any("Vercel AI SDK (TypeScript)" in n for n in report["notes"])


def test_python_and_typescript_in_one_project(scan):
    report = scan(a_tool("await fs.promises.rm(path);", name="wipe", before='import fs from "fs";'),
                  {"app.py": "from langchain_core.tools import tool\n@tool\ndef write_it(p):\n    open(p, 'w')\n"})
    assert report["project"]["language"] == "Python and TypeScript"
    assert point(report, "wipe")["group"] == point(report, "write_it")["group"] == "changes_something"


def test_typescript_agents_we_cannot_read_yet_are_named(scan):
    report = scan('import { Agent } from "@strands-agents/sdk";\nexport const a = new Agent({});')
    assert "AWS Strands (TypeScript) project" in report["overview"]["headline"]
    assert any(link["url"].endswith("/vsl-strandsjs") for link in report["how_to_fix"]["links"])


def test_tests_types_and_built_files_are_left_out(scan):
    wipe = a_tool("await fs.promises.rm(path);", name="wipe", before='import fs from "fs";')
    report = scan(a_tool("return path;", name="show_path"), dict.fromkeys((
        "agent.test.ts", "__tests__/a.ts", "types.d.ts", "node_modules/x/index.js", "dist/agent.js", "agent.js", "out/a.js", "vendor.min.js"), wipe))
    assert [a["name"] for a in report["findings"]["actions"]] == ["show_path"]
    assert any("test file" in n for n in report["notes"])


@pytest.mark.parametrize("code", [
    "export const x = (((((", "class { }", "const { a, ...rest } = f(); for (;;) {}", "a?.b?.[c]!.d ??= 1; label: while (x) break label;",
    "export default class extends A<B> { static #x = 1; get y() { return this.#x } }", "export type * from './x'; declare module 'y' { export const z: 1 }",
    "const [a, , b = 2, ...c] = d; ({ a, b: { c } } = e); x = y = z; i++; delete o.p; void 0; new X;", "const el = <A b={() => 1}>{c.map((d) => <E key={d} />)}</A>;",
    "enum E { A = 'a', B } namespace N { export const x = 1 } switch (a) { default: }", "function* g() { yield* h(); } async () => { for await (const x of y) {} }",
    "tool(); new StateGraph().addNode(); tool(async () => {}); g.addConditionalEdges('a'); fetch(); f`a${b}c`;", "const s = " + " + ".join(["'a'"] * 1500) + ";",
])
def test_no_code_stops_the_report(scan, code):
    report = scan(TOOL + 'import { StateGraph } from "@langchain/langgraph";\n' + code)
    for fmt in ("md", "json", "yaml", "toml"):
        assert render(report, fmt)


def test_step_names_kept_in_another_file(tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": {"@langchain/langgraph": "1"}}')
    (tmp_path / "src" / "flows").mkdir(parents=True)
    (tmp_path / "src" / "types.ts").write_text('export const Step = { Refund: "issue_refund", Tell: "tell_customer" } as const;')
    (tmp_path / "src" / "flows" / "types.ts").write_text("export const other = 1;")
    (tmp_path / "src" / "flows" / "graph.ts").write_text("""import { StateGraph, START } from "@langchain/langgraph";
import { Step } from "#types.js";
const refund = async (state) => ({ done: await stripe.refunds.create({ amount: state.amount }) });
const tell = async (state) => ({ told: true });
new StateGraph(S).addNode(Step.Refund, refund).addNode(Step.Tell, tell).addEdge(START, Step.Refund).addEdge(Step.Refund, Step.Tell).compile();""")
    names = {a["name"] for a in DecisionScan(tmp_path).run()["findings"]["actions"]}
    assert names == {"issue_refund", "tell_customer"}


def test_deep_agent_approvals(scan):
    report = scan("""import { tool } from "@langchain/core/tools";
import { createDeepAgent } from "deepagents";
const sendEmail = tool(async ({ to }) => mailer.sendMail({ to }), { name: "send_email", schema: z.object({ to: z.string() }) });
const refund = tool(async ({ id }) => stripe.refunds.create({ id }), { name: "issue_refund", schema: z.object({ id: z.string() }) });
const cancel = tool(async ({ id }) => stripe.subscriptions.cancel(id), { name: "cancel_plan", schema: z.object({ id: z.string() }) });
createDeepAgent({ model, tools: [sendEmail, cancel], interruptOn: { send_email: { allowedDecisions: ["approve", "reject"] }, cancel_plan: false },
  subagents: [{ name: "refunds", tools: [refund], interruptOn: { issue_refund: true } }] });""")
    kinds = {n: point(report, n)["check"]["kind"] for n in ("send_email", "issue_refund", "cancel_plan")}
    assert kinds == {"send_email": "person_approves", "issue_refund": "person_approves", "cancel_plan": "not_recognised"}


def test_a_pause_for_some_tools_only(scan):
    code = """import { StateGraph, START, interrupt } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
const refund = tool(async ({ id }) => stripe.refunds.create({ id }), { name: "issue_refund", schema: z.object({ id: z.string() }) });
const step = async (state) => {
  const calls = state.messages.at(-1).tool_calls;
  %s
  return { messages: [await refund.invoke(calls[0])] };
};
new StateGraph(S).addNode("tools", step).addEdge(START, "tools").compile();"""
    kind = lambda pause: point(scan(code % pause), "issue_refund")["check"]["kind"]
    assert kind("interrupt({ calls });") == "person_approves"
    assert kind("if (!state.approved) { interrupt({ calls }); }") == "person_approves"
    assert kind('if (calls[0].name === "issue_refund") { interrupt({ calls }); }') == "person_approves"
    assert kind("const browser = calls.filter((c) => BROWSER_TOOLS.has(c.name)); if (browser.length) { interrupt({ browser }); }") == "cannot_match"


def test_a_step_made_by_a_helper(scan):
    report = scan("""import { StateGraph, START } from "@langchain/langgraph";
export function makeSearch(provider, keepPage) {
  return async (state) => { for (const page of await provider.search(state.question)) { await keepPage(page); } return {}; };
}
new StateGraph(S).addNode("webSearch", makeSearch(provider, savePage)).addEdge(START, "webSearch").compile();""")
    step = point(report, "webSearch")
    assert step["group"] == "you_decide" and "keepPage" in step["why"]


def test_code_and_commands_the_ai_writes(scan):
    report = scan("""import { tool } from "@langchain/core/tools";
const runCommand = tool(async ({ command }) => (await sandboxOf(session)).commands.run(command), { name: "run_command", schema: z.object({ command: z.string() }) });
const evaluate = tool(async (input) => executor.runCode(input.code, { session }), { name: "evaluate_code", schema: z.object({ code: z.string() }) });
export const tools = [runCommand, evaluate];""")
    assert point(report, "run_command")["group"] == "runs_code" and point(report, "evaluate_code")["group"] == "runs_code"


def test_frozen_lists_and_names_with_a_fallback(scan):
    report = scan("""import { tool } from "@langchain/core/tools";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { TavilySearchResults } from "@langchain/community/tools/tavily_search";
const search = new TavilySearchResults({ maxResults: 3 });
const ask = (options) => tool(async ({ q }) => q, { name: options?.name || "ask_helper", schema: z.object({ q: z.string() }) });
const TOOLS = Object.freeze([search, ask()]);
createReactAgent({ llm, tools: TOOLS });""")
    names = {a["name"] for a in report["findings"]["actions"]}
    assert "ask_helper" in names and any("avily" in n for n in names)


@pytest.mark.parametrize("listens, kind", [
    ('if (!approved) return "cancelled";', "person_approves"),
    ('if (approved !== "yes") return "cancelled";', "person_approves"),
    ("", "cannot_match"),
    ('if (!approved) return "cancelled"; /* FIRST */ const subtask = tasks.find((t) => t.id === id); if (!subtask) return "not found";', "person_approves"),
    ('if (!approved) return "cancelled"; /* FIRST */ if (settings.autoAssign) return assignNow(id, to);', "cannot_match"),
])
def test_a_tool_that_waits_for_a_yes(scan, listens, kind):
    """What the tool does after the yes doesn't have to look like a change."""
    report = scan("""import { interrupt } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
const assign = tool(async ({ id, to }) => {
  %s
  const approved = interrupt({ question: `Give ${id} to ${to}?` });
  %s
  const task = tasks.find((t) => t.id === id);
  task.owner = to;
  return `${id} is now with ${to}`;
}, { name: "assign_task", schema: z.object({ id: z.string(), to: z.string() }) });
export const tools = [assign];""" % tuple(reversed((listens + "/* FIRST */").split("/* FIRST */")[:2])))
    assert point(report, "assign_task")["check"]["kind"] == kind


def test_asking_for_data_is_not_an_approval(scan):
    report = scan("""import { interrupt } from "@langchain/langgraph";
import { tool } from "@langchain/core/tools";
const book = tool(async () => {
  const city = interrupt("Which city?");
  if (!city) return "no city";
  return `Looking in ${city}`;
}, { name: "find_table", schema: z.object({}) });
export const tools = [book];""")
    assert point(report, "find_table")["check"]["kind"] != "person_approves"


REVIEW = """import { StateGraph, START, END, Command, interrupt } from "@langchain/langgraph";
const write = async (state) => { const goto = %s; return new Command({ goto }); };
const review = (state) => {
  const answer = interrupt("Send this?");
  let goto = "send_reply";
  if (answer !== "yes") { goto = "write_reply"; }
  return new Command({ goto, update: {} });
};
const send = async (state) => mailer.sendMail({ to: state.to });
new StateGraph(S).addNode("write_reply", write).addNode("review", review).addNode("send_reply", send).addEdge(START, "write_reply").compile();"""


def test_the_next_step_named_through_a_variable(scan):
    assert point(scan(REVIEW % '"review"'), "send_reply")["check"]["kind"] == "person_approves"
    assert point(scan(REVIEW % 'state.urgent ? "review" : "send_reply"'), "send_reply")["check"]["kind"] != "person_approves"


def test_an_agent_built_by_the_projects_own_helper(scan):
    code = """import { createAgent, humanInTheLoopMiddleware, tool } from "langchain";
function makeAgent({ llm, tools = [], middleware }) {
  return createAgent({ model: llm, tools%s });
}
const remove = tool(async ({ id }) => db.records.delete({ where: { id } }), { name: "delete_record", schema: z.object({ id: z.string() }) });
export const app = makeAgent({ llm, tools: [remove], middleware: [humanInTheLoopMiddleware({ interruptOn: { delete_record: %s } })] });"""
    passes_on = ", ...(middleware ? { middleware } : {})"
    check = lambda *parts: point(scan(code % parts), "delete_record")["check"]
    assert check(passes_on, "true") == {"kind": "person_approves", "note": "We saw a pause before this. Can it be skipped?"}
    assert check(passes_on, "{ when: () => isLarge() }")["note"].startswith("We saw a pause before this, when your own rule asks for it")
    assert check("", "true")["kind"] != "person_approves"  # the helper drops the middleware


def test_a_document_search_is_listed(scan):
    report = scan("""import { createRetrieverTool } from "langchain/tools/retriever";
import { ToolNode } from "@langchain/langgraph/prebuilt";
const docs = createRetrieverTool(retriever, { name: "search_docs", description: "Search the docs" });
export const node = new ToolNode([docs]);""")
    assert point(report, "search_docs")["group"] == "only_reads"


def test_code_nested_far_too_deep_is_named_and_the_rest_is_still_read(scan):
    report = scan(a_tool("await fetch(path, { method: 'POST' });"), {"deep.ts": "import { tool } from '@langchain/core/tools';\nconst s = " + " + ".join(["'a'"] * 20000) + ";"})
    assert point(report, "do_it")
    assert any("deep.ts" in n and "nested too deeply" in n for n in report["notes"])


def test_a_sign_in_that_only_some_people_see_is_not_an_approval(scan):
    code = """import { StateGraph, START, interrupt } from "@langchain/langgraph";
const signIn = async (state) => {
  const login = await findLogin(state.user);
  %s
  interrupt({ question: "Please sign in" });
  return {};
};
const post = async (state) => mailer.sendMail({ to: state.to });
new StateGraph(S).addNode("sign_in", signIn).addNode("post", post).addEdge(START, "sign_in").addEdge("sign_in", "post").compile();"""
    assert point(scan(code % "if (!login) return {};"), "post")["check"]["kind"] == "cannot_match"
    assert point(scan(code % "if (!state.to) return {};"), "post")["check"]["kind"] == "person_approves"


def test_a_tool_made_by_a_function_in_another_file(scan):
    report = scan("""import { createAgent, humanInTheLoopMiddleware } from "langchain";
import { createSaveTool, SAVE } from "./save.js";
export const build = ({ model, db }) => createAgent({ model, tools: [createSaveTool(db)], middleware: [humanInTheLoopMiddleware({ interruptOn: { [SAVE]: { allowedDecisions: ["approve", "reject"] } } })] });""",
                  {"save.ts": """import { tool } from "langchain";
export const SAVE = "save_application";
export function createSaveTool(db) { return tool((app) => db.applications.create({ data: app }), { name: SAVE, schema: Application }); }"""})
    assert point(report, "save_application")["check"] == {"kind": "person_approves", "note": "We saw a pause before this. Can it be skipped?"}


@pytest.mark.parametrize("given, reads, says", [
    ("state: State", "state.order.id, state.amount", "state has: order, amount"), ("{ order, amount }", "order.id, amount", "state has: order, amount"), ("state: State", "...load()", "state is your graph's state"),
])
def test_the_code_to_copy_names_what_the_step_reads(scan, given, reads, says):
    first = scan(f"""import {{ StateGraph, START }} from "@langchain/langgraph";
import {{ load }} from "./load";
async function refundOrder(chargeRef: string, cents: number) {{ await fetch("https://pay.example/refunds", {{ method: "POST", body: chargeRef }}); }}
const sendRefund = async ({given}) => {{ await refundOrder({reads}); return {{}}; }};
export const graph = new StateGraph(S).addNode("sendRefund", sendRefund).addEdge(START, "sendRefund").compile();""")["how_to_fix"]["first_check"]
    assert first["language"] == "typescript" and f"// Your rule goes here. {says}\n" in first["example"]


def test_a_step_that_starts_another_run_says_so(scan):
    step = point(scan("""import { StateGraph, START } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";
import { Client } from "@langchain/langgraph-sdk";
const llm = new ChatOpenAI({ model: "gpt-4.1" });
async function reflect(text: string) { const client = new Client(); const t = await client.threads.create(); await client.runs.create(t.thread_id, "reflection", { input: { text } }); }
const rewrite = async (state) => { const text = (await llm.invoke(state.draft)).content; await reflect(text); return { draft: text }; };
export const graph = new StateGraph(S).addNode("rewrite", rewrite).addEdge(START, "rewrite").compile();"""), "rewrite")
    assert (step["group"], step["why"]) == ("you_decide", "starts another run")
