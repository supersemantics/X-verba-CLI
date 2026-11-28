"""
x-verba 0.8.0: every VSL package is recognised, and the scorecard reports a
Provisional Gamma (every checkpoint the scan can see) and a Structural Gamma
(declared VSL gates only).

Each test writes a small agent repo shaped like the official starters and
scans it with the real engine. Where a gate is credited, a test also checks
that the tool it does not name stays ungoverned.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from x_verba.engine import ScanEngine


def _write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(text).lstrip(), encoding="utf-8")
    return root


def _scan(root: Path, **kw) -> dict:
    return ScanEngine(all_frameworks=True, **kw).scan(str(root))


def _summary(results: dict) -> dict:
    return results["summary"]


def _breakdown(results: dict) -> dict:
    return {i["name"]: i["governed"] for i in results["gamma_breakdown"]}


# ── Python: vsl-langgraph's gate-node pattern ──────────────────────────────────

GATE_NODE_GRAPH = '''
    from langgraph.graph import END, START, StateGraph
    from vsl_core.constructs import Invariant
    from vsl_langgraph import LangGraphAdapter, gated_node, route_on_denial

    async def within_cap(state):
        return state["amount"] <= 500

    cap = Invariant(name="refund-cap", description="d", rule=within_cap)
    cap_gate = LangGraphAdapter().compile_invariant(cap)

    def passthrough(state):
        return {}

    def do_refund(state):
        return {"refund": state["amount"]}

    def blocked(state):
        return {}

    def build():
        graph = StateGraph(dict)
        graph.add_node("cap_gate", gated_node(cap_gate, passthrough))
        graph.add_node("issue_refund", do_refund)
        graph.add_node("blocked", blocked)
        graph.add_edge(START, "cap_gate")
        graph.add_conditional_edges("cap_gate", route_on_denial("blocked", "issue_refund"))
        graph.add_edge("issue_refund", END)
        return graph.compile()
'''


def test_gate_node_pattern_governs_the_node_after_the_gate(tmp_path):
    results = _scan(_write(tmp_path, {"app/graph.py": GATE_NODE_GRAPH}))
    assert _breakdown(results) == {"graph node issue_refund": True}
    assert _summary(results)["structural_gamma"] == 1.0


# ── Python: vsl-maf ────────────────────────────────────────────────────────────────

MAF_TOOLS = '''
    from agent_framework import tool

    @tool
    def issue_refund(order_id: str, amount: float) -> str:
        return "ok"

    @tool
    def delete_account(user_id: str) -> str:
        return "deleted"
'''

MAF_AGENT = '''
    from agent_framework import Agent
    from vsl_core.constructs import Invariant
    from vsl_maf import MAFAdapter, VSLFunctionMiddleware, tool_arguments
    from app.tools import issue_refund, delete_account

    async def within_cap(args):
        return args["amount"] <= 500

    cap_gate = MAFAdapter().compile_invariant(Invariant(name="refund-cap", description="d", rule=within_cap))

    def build(client):
        return Agent(client=client, tools=[issue_refund, delete_account], middleware=[
            VSLFunctionMiddleware(cap_gate, candidate_input_fn=tool_arguments, function_name="issue_refund"),
        ])
'''


def test_vsl_maf_middleware_governs_the_tool_it_names_only(tmp_path):
    results = _scan(_write(tmp_path, {"app/__init__.py": "", "app/tools.py": MAF_TOOLS, "app/agent.py": MAF_AGENT}))
    breakdown = _breakdown(results)
    assert breakdown["issue_refund"] is True
    assert breakdown["delete_account"] is False


# ── Python: vsl-agt ────────────────────────────────────────────────────────────────

AGT_AGENT = '''
    from vsl_core.constructs import Invariant
    from vsl_core.ledger import VerbaLedger
    from vsl_agt import VSLInterceptor, VSLToolCallInterceptor

    async def within_cap(args):
        return args["amount"] <= 500

    cap = Invariant(name="refund-cap", description="d", rule=within_cap)

    def issue_refund(amount):
        return f"refunded {amount}"

    ledger = VerbaLedger()
    vsl = VSLInterceptor({"issue_refund": [cap]}, ledger=ledger, identity_key="refund-agent")
    native = VSLToolCallInterceptor(vsl)
    issue_refund = native.track(issue_refund)
'''


def test_vsl_agt_interceptor_governs_its_tools_and_records_actions(tmp_path):
    results = _scan(_write(tmp_path, {"app/agent.py": AGT_AGENT}))
    assert _breakdown(results) == {"tool issue_refund": True}
    vsl = results["vsl"]
    assert vsl["records_actions"] is True
    assert vsl["gates_by_kind"] == {"Invariant": 1}


# ── Python: vsl-ros2 ───────────────────────────────────────────────────────────────

ROS2_NODE = '''
    from vsl_core.constructs import Invariant
    from vsl_ros2 import ROS2Adapter, gated_service_callback

    async def healthy(_):
        return True

    health_gate = ROS2Adapter().compile_invariant(Invariant(name="diagnostics-ok", description="d", rule=healthy))

    class Arm:
        def move(self, request, response):
            response.ok = True
            return response

        def start(self, node):
            node.create_service(object, "move", gated_service_callback(self.move, [health_gate]))
'''


def test_vsl_ros2_gated_callback_is_a_governed_action(tmp_path):
    results = _scan(_write(tmp_path, {"robot/arm.py": ROS2_NODE}), context_profile="general")
    assert _breakdown(results).get("ROS 2 callback move") is True


# ── TypeScript: vsl-corejs and vsl-langgraphjs ───────────────────────────────────

TS_GOVERNANCE = '''
    import { Invariant } from "@supersemantics/vsl-core";
    import { LangGraphAdapter } from "@supersemantics/vsl-langgraph";

    async function withinCap(input: any): Promise<boolean> {
      return input.amount <= 500;
    }

    export const refundCap = new Invariant({
      name: "refund-cap",
      description: "d",
      rule: withinCap,
    });
    export const capGate = new LangGraphAdapter().compileInvariant(refundCap);
'''

TS_AGENT = '''
    import { StateGraph, START, END } from "@langchain/langgraph";
    import { gatedNode, routeOnDenial } from "@supersemantics/vsl-langgraph";
    import { writeAction } from "./ledger";
    import { capGate } from "./governance";

    const passthrough = async () => ({});

    async function doRefund(state: any) {
      await writeAction("refund-agent", "issueRefund", { decisionId: state.id });
      return { refunded: true };
    }

    async function blocked() {
      return {};
    }

    export function buildGraph() {
      return new StateGraph({})
        .addNode("capGate", gatedNode(capGate, passthrough))
        .addNode("issueRefund", doRefund)
        .addNode("blocked", blocked)
        .addEdge(START, "capGate")
        .addConditionalEdges("capGate", routeOnDenial("blocked", "issueRefund"))
        .addEdge("issueRefund", END)
        .compile();
    }
'''


def test_typescript_gates_and_gate_node_pattern(tmp_path):
    results = _scan(_write(tmp_path, {"src/governance.ts": TS_GOVERNANCE, "src/agent.ts": TS_AGENT}))
    vsl = results["vsl"]
    assert vsl["detected"] is True
    assert vsl["gates"] == [{"kind": "Invariant", "name": "refund-cap", "location": "src/governance.ts:8"}]
    assert vsl["records_actions"] is True
    assert _breakdown(results)["graph node issueRefund"] is True
    assert _summary(results)["gamma_variants"]["structural"]["governed"] >= 1


# ── C#: VSL-Core.NET and the .NET Agent Framework adapter ─────────────────────────

CS_GOVERNANCE = '''
    using SuperSemantics.Vsl;
    using SuperSemantics.Vsl.AgentFramework;

    public static class Governance
    {
        public const string RefundCap = "refund-cap";

        public static readonly Invariant WithinCap = new(
            RefundCap,
            "Refunds of $500 or less.",
            candidate => Task.FromResult(true));
    }
'''

CS_FACTORY = '''
    using Microsoft.Agents.AI;
    using Microsoft.Extensions.AI;
    using SuperSemantics.Vsl;
    using SuperSemantics.Vsl.AgentFramework;

    public static class RefundAgentFactory
    {
        private static readonly MafAdapter Adapter = new("refund-agent");
        private static readonly CompiledGate CapGate = Adapter.CompileInvariant(Governance.WithinCap);

        public static AIAgent Build(IChatClient model)
        {
            var issueRefund = AIFunctionFactory.Create(Tools.IssueRefund, "issue_refund");
            var deleteAccount = AIFunctionFactory.Create(Tools.DeleteAccount, "delete_account");
            return new ChatClientAgent(model, tools: [issueRefund, deleteAccount])
                .AsBuilder()
                .UseVslGates([CapGate], functionName: "issue_refund")
                .Build();
        }
    }
'''

CS_TOOLS = '''
    using System.ComponentModel;

    public static class Tools
    {
        [Description("Refund a customer.")]
        public static string IssueRefund([Description("Order id")] string orderId, double amount)
        {
            return $"refunded {amount}";
        }

        [Description("Delete an account.")]
        public static string DeleteAccount([Description("User id")] string userId)
        {
            return "deleted";
        }
    }
'''


def test_csharp_use_vsl_gates_governs_the_named_tool(tmp_path):
    results = _scan(_write(tmp_path, {
        "src/Governance.cs": CS_GOVERNANCE, "src/RefundAgentFactory.cs": CS_FACTORY, "src/Tools.cs": CS_TOOLS,
    }))
    vsl = results["vsl"]
    assert vsl["gates"][0]["name"] == "refund-cap"  # read through the const string
    assert vsl["gated_tools"] == ["issue_refund"]
    breakdown = _breakdown(results)
    assert breakdown["issue_refund"] is True
    # 0.8.1: a tool no gate names is still a tool the model can call.
    assert breakdown["delete_account"] is False
    assert "tool issue_refund" not in breakdown  # counted once, under its own name


# ── Provisional and Structural Gamma ──────────────────────────────────────────────

INFERRED_GUARD_ONLY = '''
    from langchain_core.tools import tool

    @tool
    def issue_refund(order_id: str, amount: float, user) -> str:
        """Issue a refund."""
        if not user.has_permission("refunds"):
            raise PermissionError("not allowed")
        return "ok"
'''


def test_inferred_guards_count_toward_provisional_only(tmp_path):
    summary = _summary(_scan(_write(tmp_path, {"app/tools.py": INFERRED_GUARD_ONLY})))
    assert summary["structural_gamma"] is None
    assert summary["gamma_variants"]["structural"] is None
    assert isinstance(summary["provisional_gamma"], float)


def test_nothing_to_score_is_not_a_failing_score(tmp_path):
    summary = _summary(_scan(_write(tmp_path, {"app/util.py": "def add(a, b):\n    return a + b\n"})))
    overall = summary["gamma_variants"]["overall"]
    assert overall["total"] == 0
    assert overall["status"] == "NO_CONSEQUENTIAL_ACTIONS"


def test_summary_carries_both_gammas_and_no_f1_f2_wording(tmp_path):
    results = _scan(_write(tmp_path, {"app/graph.py": GATE_NODE_GRAPH}))
    assert results["summary"]["provisional_gamma"] == 1.0
    assert results["summary"]["structural_gamma_status"] == "ABOVE_THRESHOLD"
    assert "F1/F2" not in results["vsl"]["note"]
