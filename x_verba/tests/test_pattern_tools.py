"""
x-verba 0.8.1: tools the model can call in TypeScript/JavaScript and C# count
as agent actions, governed or not, as @tool functions do in Python.

Before 0.8.1 only a tool a VSL gate named was counted in these languages, so
an ungated .NET or TypeScript agent looked emptier than it was.
"""

from pathlib import Path
from textwrap import dedent

from x_verba.engine import ScanEngine
from x_verba.tool_patterns import find_tools


def _write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(text).lstrip(), encoding="utf-8")
    return root


def _scan(root: Path) -> dict:
    return ScanEngine().scan(str(root))


def _tools(results: dict) -> dict:
    return {i["name"]: i["governed"] for i in results["gamma_breakdown"] if i["kind"] == "agent_tool"}


def _found(tmp_path: Path, files: dict) -> dict:
    root = _write(tmp_path, files)
    parsed = [
        {"path": p, "extension": p.suffix, "content": p.read_text(encoding="utf-8")}
        for p in root.rglob("*") if p.is_file()
    ]
    return {t["name"]: t for t in find_tools(parsed, root)}


# ── TypeScript / JavaScript ──────────────────────────────────────────────────

LANGCHAIN_JS = '''
    import { tool } from "@langchain/core/tools";
    import { DynamicStructuredTool, StructuredTool } from "@langchain/core/tools";
    import { z } from "zod";

    export const issueRefund = tool(
      async ({ orderId, amount }) => {
        return `refunded ${amount} on ${orderId}`;
      },
      { name: "issue_refund", description: "Refund an order", schema: z.object({ orderId: z.string() }) },
    );

    export const lookup = new DynamicStructuredTool({
      name: "lookup_order",
      description: "Look an order up",
      schema: z.object({ id: z.string() }),
      func: async ({ id }) => JSON.stringify({ id, name: "not a tool name" }),
    });

    export class DeleteAccount extends StructuredTool {
      name = "delete_account";
      description = "Delete a customer account";
      schema = z.object({ userId: z.string() });
      async _call({ userId }) {
        return "deleted";
      }
    }
'''


def test_langchain_js_tools_are_agent_actions(tmp_path):
    results = _scan(_write(tmp_path, {"src/tools.ts": LANGCHAIN_JS}))
    assert _tools(results) == {"issue_refund": False, "lookup_order": False, "delete_account": False}
    assert results["summary"]["agent_actions"]["tools"] == {"governed": 0, "total": 3}


OPENAI_AGENTS_JS = '''
    import { Agent, tool } from "@openai/agents";
    import { z } from "zod";

    const sendEmail = tool({
      name: "send_email",
      description: "Email the customer",
      parameters: z.object({ to: z.string() }),
      execute: async ({ to }) => `sent to ${to}`,
    });

    export const agent = new Agent({ name: "Support", tools: [sendEmail] });
'''

VERCEL_AI_TS = '''
    import { generateText, tool } from "ai";
    import { z } from "zod";

    export async function answer(prompt: string) {
      return generateText({
        model,
        prompt,
        tools: {
          getWeather: tool({
            description: "Weather for a city",
            inputSchema: z.object({ city: z.string() }),
            execute: async ({ city }) => ({ city, temperature: 21 }),
          }),
        },
      });
    }
'''

MASTRA_TS = '''
    import { createTool } from "@mastra/core/tools";
    import { z } from "zod";

    export const transferFunds = createTool({
      id: "transfer-funds",
      description: "Move money between accounts",
      inputSchema: z.object({ amount: z.number() }),
      execute: async ({ context }) => ({ ok: true }),
    });
'''

MCP_TS = '''
    import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
    import { z } from "zod";

    const server = new McpServer({ name: "files", version: "1.0.0" });

    server.tool("delete_file", { path: z.string() }, async ({ path }) => {
      return { content: [{ type: "text", text: `deleted ${path}` }] };
    });

    server.registerTool("write_file", { description: "Write a file" }, async ({ path }) => ({ content: [] }));
'''


def test_openai_agents_vercel_mastra_and_mcp_tools(tmp_path):
    found = _found(tmp_path, {
        "a/agents.ts": OPENAI_AGENTS_JS, "b/vercel.ts": VERCEL_AI_TS,
        "c/mastra.ts": MASTRA_TS, "d/mcp.ts": MCP_TS,
    })
    assert {name: t["framework"] for name, t in found.items()} == {
        "send_email": "openai_agents_sdk",
        "getWeather": "vercel_ai",
        "transfer-funds": "mastra",
        "delete_file": "mcp",
        "write_file": "mcp",
    }
    assert found["send_email"]["file"] == "a/agents.ts"
    assert found["send_email"]["line"] == 4


def test_names_from_a_factory_or_a_const(tmp_path):
    found = _found(tmp_path, {
        # Vercel AI chatbot style: a tool built per request by a factory.
        "lib/create-document.ts": '''
            import { tool } from "ai";
            export const createDocument = ({ session, dataStream }: Props) =>
              tool({
                description: "Create a document",
                inputSchema: z.object({ title: z.string() }),
                execute: async ({ title }) => ({ title }),
              });
        ''',
        # MCP SDK v2 package, tool name held in a const.
        "src/echo.ts": '''
            import { McpServer } from "@modelcontextprotocol/server";
            const name = "echo";
            export const registerEcho = (server: McpServer) => {
              server.registerTool(name, { description: "Echo" }, async (args) => ({ content: [] }));
            };
        ''',
    })
    assert found["createDocument"]["framework"] == "vercel_ai"
    assert found["echo"]["framework"] == "mcp"


def test_create_on_a_variable_without_a_name_is_library_plumbing(tmp_path):
    # MCP C# SDK internals: building an AIFunction from a MethodInfo.
    found = _found(tmp_path, {"src/Server/Tool.cs": '''
        public sealed class AIFunctionTool
        {
            public static AIFunctionTool Create(MethodInfo method, object target, Options options)
            {
                var function = AIFunctionFactory.Create(method, target, CreateOptions(options));
                return new AIFunctionTool(function);
            }
        }
    '''})
    assert found == {}


def test_a_tool_function_from_elsewhere_is_not_counted(tmp_path):
    # `tool` from the project's own module, a name in a comment, and an
    # unrelated .tool() method: none is a framework tool definition.
    found = _found(tmp_path, {"src/app.ts": '''
        import { tool } from "./helpers";
        // tool({ name: "in_a_comment" })
        const t = tool({ name: "own_helper" });
        const drill = workshop.tool("hammer");
    '''})
    assert found == {}


# ── C# ────────────────────────────────────────────────────────────────────────

CS_SEMANTIC_KERNEL = '''
    using System.ComponentModel;
    using Microsoft.SemanticKernel;

    public sealed class BillingPlugin
    {
        [KernelFunction, Description("Refund an order")]
        public string RefundOrder(string orderId, decimal amount) => $"refunded {amount}";

        [KernelFunction("close_account")]
        [Description("Close a customer account")]
        public async Task<string> CloseAsync(string userId)
        {
            return "closed";
        }

        // Not exposed to the model.
        public string Helper() => "x";
    }
'''

CS_MCP = '''
    using ModelContextProtocol.Server;

    [McpServerToolType]
    public static class FileTools
    {
        [McpServerTool(Name = "delete_file"), Description("Delete a file")]
        public static string Delete(string path) => "deleted";
    }
'''

CS_FACTORY = '''
    using Microsoft.Extensions.AI;
    using OpenAI.Chat;

    public static class Setup
    {
        public static void Build()
        {
            var lookup = AIFunctionFactory.Create((string id) => $"order {id}", "lookup_order");
            var refund = AIFunctionFactory.Create(Tools.IssueRefund, name: "issue_refund");
            var schemaOnly = ChatTool.CreateFunctionTool(functionName: "send_email", functionDescription: "Email");
        }
    }
'''

CS_TOOLS = '''
    public static class Tools
    {
        public static string IssueRefund(string orderId, double amount)
        {
            return $"refunded {amount}";
        }
    }
'''


def test_csharp_tools_are_agent_actions(tmp_path):
    results = _scan(_write(tmp_path, {
        "src/BillingPlugin.cs": CS_SEMANTIC_KERNEL, "src/FileTools.cs": CS_MCP,
        "src/Setup.cs": CS_FACTORY, "src/Tools.cs": CS_TOOLS,
    }))
    tools = _tools(results)
    assert tools == {
        "RefundOrder": False, "close_account": False,  # Semantic Kernel
        "delete_file": False,  # MCP
        "lookup_order": False, "issue_refund": False, "send_email": False,  # M.E.AI, OpenAI .NET
    }
    items = {i["name"]: i for i in results["gamma_breakdown"] if i["kind"] == "agent_tool"}
    # A factory tool sits on the method it wraps, not on the Create call...
    assert items["issue_refund"]["file"] == "src/Tools.cs"
    # ...and a lambda has no method, so it stays on the call.
    assert items["lookup_order"]["file"] == "src/Setup.cs"


def test_a_factory_tool_whose_method_name_is_ambiguous_stays_on_the_call(tmp_path):
    found = _found(tmp_path, {
        "src/Setup.cs": CS_FACTORY, "src/Tools.cs": CS_TOOLS,
        "src/Other.cs": "public class Other { public string IssueRefund() { return \"x\"; } }",
    })
    assert found["issue_refund"]["file"] == "src/Setup.cs"


def test_a_kernel_function_attribute_must_sit_on_a_method(tmp_path):
    found = _found(tmp_path, {"src/Notes.cs": '''
        public class Notes
        {
            // [KernelFunction] is how Semantic Kernel exposes a method.
            private const string Doc = "[KernelFunction]";
            public string Plain() => Doc;
        }
    '''})
    assert found == {}


# ── VSL gates still govern them ──────────────────────────────────────────────

TS_GATED_TOOL = '''
    import { tool } from "@langchain/core/tools";
    import { Invariant } from "@supersemantics/vsl-core";
    import { LangGraphAdapter } from "@supersemantics/vsl-langgraph";

    const cap = new Invariant({ name: "refund-cap", description: "d", rule: async (i: any) => i.amount <= 500 });
    const capGate = new LangGraphAdapter().compileInvariant(cap);

    export const issueRefund = tool(
      async (input: any) => {
        await capGate(input);
        return "refunded";
      },
      { name: "issue_refund" },
    );

    export const deleteAccount = tool(async () => "deleted", { name: "delete_account" });
'''


def test_a_vsl_gate_inside_a_typescript_tool_governs_it(tmp_path):
    results = _scan(_write(tmp_path, {"src/tools.ts": TS_GATED_TOOL}))
    assert _tools(results) == {"issue_refund": True, "delete_account": False}
    items = {i["name"]: i for i in results["gamma_breakdown"]}
    assert items["issue_refund"]["checkpoint"]["type"] == "vsl_gate"
    assert results["summary"]["structural_gamma"] == 0.5
