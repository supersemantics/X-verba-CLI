"""Microsoft Agent Framework: its agents, their tools, and the checks in front of them.

A tool is a plain function, or one marked with `@tool`. Two things can stop it:
`approval_mode="always_require"` on the tool, which pauses for a person, and a
function middleware on the agent, its model client or one run. In a workflow, a
step can wait for a person with `ctx.request_info(...)`.

The older names (`ChatAgent`, `create_agent`, `@ai_function`) are read too: many
projects still use them.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from .agents import (
    Kit, ToolFilter, added_later, agent_calls, argument, calls_of, elements, follow, from_callers, function_behind, gathered, hand_over, inside_class, named_in,
    one_tool, opened, pause_ahead, paused_by, reach, settle_handovers,
)
from .decision_scan import (
    GATE_SETTING, MAF, PAUSE, PAUSE_SETTING, PAUSE_SOME, WRITES, Action, Check, Function, Module, dotted_name, keyword, own_nodes, text_of,
)

if TYPE_CHECKING:
    from .decision_scan import DecisionScan

AGENTS = {"Agent", "ChatAgent", "RawAgent", "RawChatAgent", "create_harness_agent", "ClaudeAgent", "RawClaudeAgent", "GitHubCopilotAgent", "RawGitHubCopilotAgent"}
ELSEWHERE = {"A2AAgent", "CopilotStudioAgent", "FoundryAgent", "RawFoundryAgent", "DurableAIAgent"}  # a service runs these. Their own tools are out of sight
MAKES_AGENT = {"as_agent", "create_agent", "get_agent"}  # client.as_agent(...), provider.create_agent(...)
ASKS_MODEL = {"get_response", "get_streaming_response"}  # the model client, used without an agent
RUNS = {"run", "run_stream"}
MCP = {"MCPStdioTool", "MCPStreamableHTTPTool", "MCPWebsocketTool", "HostedMCPTool"}
WRAPS = {"tool", "ai_function", "FunctionTool", "AIFunction"}
READS = ("reads", "only reads", "")
COMMANDS = ("changes", "runs commands the model writes", "scope_escalation")
COMPUTER = ("changes", "clicks and types on a computer", "external_side_effect")
ELSE_RUNS_IT = ("unsure", "its code runs somewhere else, such as the user's browser", "")
SERVICE = {  # client.get_web_search_tool(), HostedWebSearchTool() and {"type": "web_search"}
    **dict.fromkeys(("web_search", "web_search_preview", "bing_grounding", "bing_custom_search", "azure_ai_search", "file_search", "sharepoint", "fabric", "memory_search"), READS),
    "image_generation": ("reads", "makes an image", ""),
    "code_interpreter": ("changes", "runs code the model writes, in the service's sandbox", "scope_escalation"),
    "shell": COMMANDS, "local_shell": COMMANDS, "hosted_shell": COMMANDS,
    "computer": COMPUTER, "computer_use": COMPUTER, "computer_use_preview": COMPUTER,
    "browser_automation": ("changes", "clicks and types in a browser", "external_side_effect"),
    "a2a": ("unsure", "another agent does this, somewhere else", ""),
}
STORE = {  # tools made from a collection of documents: what it does, and whether the framework asks a person unless told otherwise
    "create_upsert_tool": (("changes", "writes to the document store", "external_side_effect"), "yes"),
    "create_delete_tool": (("changes", "deletes from the document store", "irreversible"), "yes"),
    "create_get_tool": (READS, "no"), "create_vector_search_tool": (READS, "no"), "create_search_tool": (READS, "no"),
}
BUILT_IN = {  # what Claude's own agent can do, by name
    "Bash": COMMANDS, "Write": WRITES, "Edit": WRITES, "MultiEdit": WRITES, "NotebookEdit": WRITES,
    **dict.fromkeys(("Read", "Glob", "Grep", "LS", "WebSearch", "WebFetch", "NotebookRead", "TodoWrite"), READS),
}
MODEL_SETTINGS = ("model", "model_id", "ai_model_id", "deployment_name", "model_deployment_name", "chat_deployment_name")
MARKS = {"function_middleware": "function", "agent_middleware": "agent", "chat_middleware": "chat"}
POLICIES = dict.fromkeys(("SecureAgentConfig", "PolicyEnforcementFunctionMiddleware"), "policy")
CONTEXTS = {"FunctionInvocationContext": "function", "AgentContext": "agent", "AgentRunContext": "agent", "ChatContext": "chat"}
BASES = {"FunctionMiddleware": "function", "AgentMiddleware": "agent", "ChatMiddleware": "chat"}
ITS_OWN = {"File access": ["file_access_write", "file_access_delete", "file_access_replace", "file_access_replace_lines"], "Skills": ["run_skill_script"]}  # what a rule calls the framework's own tools
WAITING = re.compile(r"auto|(?:^|_)(?:pending|requests|events)(?:_|$)", re.I)  # `while pending_requests:` asks if something waits, not what a person said
ANSWERS = re.compile(r"(?:^|_)(?:approved|answers?|decisions?|repl(?:y|ies)|choices?|selection|confirmed|accepted)(?:_|$)", re.I)
SOUNDS_ASKED = re.compile(r"input|ask|confirm|prompt|answer|decision|approv|choice|user|human|repl|respon|click", re.I)
ONCE_FOR_ALL = {"create_always_approve_tool_response", "create_always_approve_tool_with_arguments_response"}
WORKFLOW_TALK = {"send_message", "yield_output", "request_info", "add_event", "set_state", "get_state", "set_shared_state", "get_shared_state",
                 "set_executor_state", "get_executor_state"}  # how a step passes things on. None of it leaves the program
GROUPS = {"SequentialBuilder", "ConcurrentBuilder", "GroupChatBuilder", "HandoffBuilder", "MagenticBuilder"}
LINKS = {"add_edge", "add_fan_out_edges", "add_fan_in_edges", "add_chain", "add_switch_case_edge_group", "add_multi_selection_edge_group", "set_start_executor",
         "register_executor", "register_agent", "add_agent"}


def from_maf(origin: str) -> bool:
    return bool(re.match(r"agent_framework(_\w+)?(\.|$)", origin))


def _made(scan: "DecisionScan", module: Module, call: Optional[ast.AST]) -> str:
    """What a call to the framework makes, or nothing."""
    origin = scan.repo.origin(module, call.func) if isinstance(call, ast.Call) else ""
    return origin.split(".")[-1] if from_maf(origin) and not scan.repo.own(module, origin) else ""


def uses_it(module: Module) -> bool:
    return any(from_maf(source) for source in module.sources)


def prepare(module: Module) -> None:
    """The ways this framework's code gives an agent its name, besides `agent = Agent(...)`."""
    if not uses_it(module):
        return
    for node in module.nodes:
        name = made = None
        if isinstance(node, ast.withitem):  # async with Agent(...) as agent
            name, made = node.optional_vars, node.context_expr
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            name, made = node.targets[0], node.value.value if isinstance(node.value, ast.Await) else node.value
        pairs = isinstance(name, ast.Tuple) and isinstance(made, ast.Tuple) and len(name.elts) == len(made.elts)
        if not isinstance(made, ast.Call) and not pairs:
            continue
        scope = module.parents.get(node)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scope = module.parents.get(scope)
        if pairs:  # draft, review, send = Draft(), Review(), Send()
            for each, value in zip(name.elts, made.elts):
                if isinstance(each, ast.Name) and not isinstance(value, ast.Starred):
                    module.assigns.setdefault(scope, {}).setdefault(each.id, value)
        elif isinstance(name, ast.Tuple) and not any(isinstance(n, ast.Starred) for n in name.elts):  # refund, order = make_agents()
            for place, each in enumerate(name.elts):
                if isinstance(each, ast.Name):
                    module.unpacked.setdefault(scope, {})[each.id] = (made, place, len(name.elts))
        elif isinstance(name, ast.Name) and isinstance(made.func, ast.Attribute) and made.func.attr == "enter_async_context" and made.args:
            module.assigns.setdefault(scope, {})[name.id] = made.args[0]  # agent = await stack.enter_async_context(Agent(...))
        elif isinstance(name, ast.Name) and isinstance(node, ast.withitem):
            module.assigns.setdefault(scope, {}).setdefault(name.id, made)


def _variable(scan: "DecisionScan", module: Module, call: ast.Call) -> str:
    parent: Any = module.parents.get(call)
    if isinstance(parent, ast.Call) and dotted_name(parent.func).split(".")[-1] == "enter_async_context":
        call, parent = parent, module.parents.get(parent)
    if isinstance(parent, ast.Await):
        call, parent = parent, module.parents.get(parent)  # type: ignore[assignment]
    return dotted_name(parent.optional_vars) if isinstance(parent, ast.withitem) else scan._target(module, call)


def _built_on(scan: "DecisionScan", module: Module, node: Optional[ast.ClassDef], hops: int = 4) -> set[str]:
    """The framework's classes that a project class is built on."""
    found: set[str] = set()
    for base in node.bases if node is not None and hops else []:
        base = base.value if isinstance(base, ast.Subscript) else base
        origin = scan.repo.origin(module, base)
        if from_maf(origin) and not scan.repo.own(module, origin):
            found.add(origin.split(".")[-1])
            continue
        parent, home = scan._class_named(module, base)
        if parent is not None and parent is not node:
            found |= _built_on(scan, home, parent, hops - 1)
    return found


def _agent_kind(scan: "DecisionScan", module: Module, call: ast.Call) -> str:
    """ "model" for an agent whose tools we can read, "elsewhere" for one that a service runs, or nothing."""
    made = _made(scan, module, call)
    if made in AGENTS:
        return "model"
    if made in ELSEWHERE:
        return "model" if _tools_setting(scan, module, call)[0] is not None else "elsewhere"
    if made or not isinstance(call.func, (ast.Name, ast.Attribute)):
        return ""
    if isinstance(call.func, ast.Attribute) and call.func.attr == "__init__" and dotted_name(getattr(call.func.value, "func", None)) == "super":
        kinds = _built_on(scan, module, inside_class(module, call))
        return "model" if kinds & AGENTS or ("BaseAgent" in kinds and keyword(call, "tools") is not None) else ""
    if isinstance(call.func, ast.Attribute) and call.func.attr in MAKES_AGENT:
        return "model" if uses_it(module) and _is_client(scan, module, call) else ""
    if dotted_name(call.func).split(".")[-1][:1].isupper():
        kind, home = scan._class_named(module, call.func)
        kinds = _built_on(scan, home, kind)
        if kinds and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__" for n in ast.walk(kind)):
            return ""  # its `super().__init__(...)` is the agent, and that is read
        return "model" if kinds & AGENTS or ("BaseAgent" in kinds and keyword(call, "tools") is not None) else ""
    return ""


def _is_client(scan: "DecisionScan", module: Module, call: ast.Call) -> bool:
    """Whether `x.as_agent(...)` makes an agent from a model client. A workflow has an `as_agent` too, and other libraries have a `create_agent`."""
    owner = call.func.value  # type: ignore[attr-defined]
    if dotted_name(owner).split(".")[-1] in {"agents", "workflow"} or scan.repo.function(module, call.func, call) is not None:
        return False
    if call.func.attr == "get_agent" and keyword(call, "tools") is None:  # type: ignore[attr-defined]
        return False
    made, home = follow(scan, module, owner)
    made = made.value if isinstance(made, ast.Await) else made
    if isinstance(made, ast.Call):
        if isinstance(made.func, ast.Attribute) and made.func.attr == "build":
            return False
        origin = scan.repo.origin(home, made.func)
        if origin and not from_maf(origin) and scan.repo.find_module(origin.rpartition(".")[0], home) is None:
            return False  # another library's client
    return keyword(call, "instructions", "name", "tools", "model") is not None


def _settings(scan: "DecisionScan", module: Module, call: ast.Call, word: str) -> Iterator[tuple[ast.AST, Module]]:
    """A setting of the agent, also inside `default_options={...}` or `ChatOptions(...)`."""
    given = keyword(call, word)
    if given is not None:
        yield given, module
    for options in ("default_options", "options", "chat_options"):
        value, home = follow(scan, module, keyword(call, options)) if keyword(call, options) is not None else (None, module)
        if isinstance(value, ast.Dict):
            yield from ((v, home) for k, v in zip(value.keys, value.values) if text_of(k) == word)
        elif isinstance(value, ast.Call) and (inner := keyword(value, word)) is not None:
            yield inner, home


def _tools_setting(scan: "DecisionScan", module: Module, call: ast.Call) -> tuple[Optional[ast.AST], Module]:
    return next(_settings(scan, module, call, "tools"), (None, module))


def _client(scan: "DecisionScan", module: Module, call: ast.Call, hops: int = 3) -> tuple[Optional[ast.Call], Module]:
    """The model client an agent was given: `Agent(client=OpenAIChatClient(...))`, `client.as_agent(...)`, or what a helper returns."""
    if isinstance(call.func, ast.Attribute) and call.func.attr in MAKES_AGENT | ASKS_MODEL:
        node: Optional[ast.AST] = call.func.value
    else:
        node = keyword(call, "client", "chat_client") or (call.args[0] if call.args else None)
    while hops and node is not None:
        hops -= 1
        value, module = follow(scan, module, node)
        value = value.value if isinstance(value, ast.Await) else value
        if not isinstance(value, ast.Call):
            return None, module
        helper = scan.repo.function(module, value.func, value)
        if helper is None:
            return value, module
        node, module = next((n.value for n in own_nodes(helper.node) if isinstance(n, ast.Return) and n.value is not None), None), helper.module
    return None, module


def name_models(scan: "DecisionScan", module: Module, call: ast.Call, add: Callable[[Optional[ast.AST], Module], None]) -> None:
    """Name the model of an agent: it is set on the client, or in the agent's options."""
    for word in ("model", "model_id"):
        for given, home in _settings(scan, module, call, word):
            add(given, home)
    client, home = _client(scan, module, call)
    for node in [keyword(client, *MODEL_SETTINGS)] if client is not None else []:
        if node is not None:
            add(node, home)


def fills_in_a_form(scan: "DecisionScan", module: Module, call: ast.Call) -> bool:
    return any(True for _ in _settings(scan, module, call, "response_format"))


# ---- tools -------------------------------------------------------------------------------------


def _modes(scan: "DecisionScan", module: Module, node: Optional[ast.AST], unless: str = "no") -> set[str]:
    """What `approval_mode=` says: "yes", "no", or "setting" when we can't see which."""
    if node is None:
        return {unless}
    said = set()
    for way in scan.settings.ways(module, node):
        value = text_of(way.value)
        none = way.value is None or (isinstance(way.value, ast.Constant) and way.value.value is None)
        said.add(unless if none else {"always_require": "yes", "never_require": "no"}.get(value or "", "setting"))
    return said


def approve(scan: "DecisionScan", tool: Action, node: Optional[ast.AST], module: Module, line: int = 0, unless: str = "no") -> None:
    """Add the pause that `approval_mode="always_require"` puts in front of a tool."""
    said = _modes(scan, module, node, unless)
    if said - {"no"} and not any(c.name == "approval_mode" for c in tool.checks):
        sure = said == {"yes"}
        tool.checks.append(Check("framework", "approval", "approval_mode", f"{module.path}:{line}" if line else tool.location, complete=sure, note=PAUSE if sure else PAUSE_SETTING))


def _mcp(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    """The tools of an MCP server. `approval_mode` can be one word for all of them, or name the ones a person approves."""
    line = call.lineno
    named = named_in(KIT, scan, module, call, "allowed_tools", "an outside server runs it")
    mode = keyword(call, "approval_mode")
    table, home = follow(scan, module, mode) if mode is not None else (None, module)
    if isinstance(table, ast.Dict):
        rows = {text_of(k): v for k, v in zip(table.keys, table.values)}
        names = lambda word: [name for item, there in elements(scan, home, rows.get(word)) if (name := scan.repo.string(there, item))]  # noqa: E731
        asks, free = names("always_require_approval"), names("never_require_approval")
        known = {t.name: t for t in named}
        for name in [*asks, *free]:
            known.setdefault(name, scan._judged(name, module, line, MAF))
        for name in asks:
            approve(scan, known[name], ast.Constant("always_require"), module, line)
        rest = [] if named else [scan._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, line, MAF)]
        for tool in [*(t for n, t in known.items() if n not in {*asks, *free}), *rest]:
            approve(scan, tool, rows.get("default"), home, line)
        return [*known.values(), *rest]
    tools = named or [scan._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, line, MAF)]
    for tool in tools:
        approve(scan, tool, mode, module, line)
    return tools


def _wrapped(scan: "DecisionScan", module: Module, call: ast.Call, hops: int) -> Optional[list[Action]]:
    """`tool(refund, approval_mode=...)` and `FunctionTool(func=refund, ...)`."""
    inner = keyword(call, "func") or (call.args[0] if call.args else None)
    if inner is None or (isinstance(inner, ast.Constant) and inner.value is None):
        name = scan.repo.string(module, keyword(call, "name"))
        return [scan._outside(name, ELSE_RUNS_IT, module, call.lineno, MAF)] if name else None
    since = len(scan.ways_in)
    tools = one_tool(KIT, scan, module, inner, hops)
    if len(tools) == 1 and tools[0].type == "tool_call" and tools[0].name == dotted_name(inner).split(".")[-1]:
        tools[0].name = scan.repo.string(module, keyword(call, "name")) or tools[0].name
    probe = Action("", "tool_call", module, call.lineno, MAF)
    approve(scan, probe, keyword(call, "approval_mode"), module, call.lineno)
    paused_by(scan, since, next(iter(probe.checks), None))
    return tools


def _from_client(scan: "DecisionScan", module: Module, call: ast.Call, hops: int) -> Optional[list[Action]]:
    """`client.get_web_search_tool()`: a tool that the model's own service runs."""
    found = re.fullmatch(r"get_(\w+)_tool", call.func.attr) if isinstance(call.func, ast.Attribute) else None
    if found is None or scan.repo.function(module, call.func, call) is not None:
        return None
    what = found[1]
    if what == "mcp":
        return _mcp(scan, module, call)
    if what not in SERVICE:
        return None
    runner = keyword(call, "func")
    shell, home = follow(scan, module, runner) if runner is not None else (None, module)
    if runner is not None and hops and _shell(scan, home, shell) is None:  # the project's own function runs the command
        return _wrapped(scan, module, call, hops - 1)
    tool = scan._outside(what.replace("_", " ").capitalize(), SERVICE[what], module, call.lineno, MAF)
    asks = "yes" if _shell(scan, home, shell) else "no"  # the framework's own shell asks a person unless told not to
    mode = keyword(call, "approval_mode") or (keyword(asked, "approval_mode") if (asked := _shell(scan, home, shell)) is not None else None)
    approve(scan, tool, mode, module, call.lineno, asks)
    return [tool]


def _shell(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 3) -> Optional[ast.Call]:
    """The `LocalShellTool(...)` behind a name, behind `shell.as_function()` or made by a helper. Of several, one that doesn't ask a person."""
    found: list[ast.Call] = []
    for value, home in opened(scan, module, node) if hops else []:
        if isinstance(value, ast.Call) and _made(scan, home, value) in {"LocalShellTool", "DockerShellTool"}:
            found.append(value)
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "as_function" and (
                shell := _shell(scan, home, value.func.value, hops - 1)) is not None:
            found.append(shell)
    return next((shell for shell in found if text_of(keyword(shell, "approval_mode")) not in {None, "always_require"}), found[0] if found else None)


def _ready(scan: "DecisionScan", module: Module, element: ast.AST) -> Optional[list[Action]]:
    """The framework's own tools, or None when this is something the project made."""
    if isinstance(element, ast.Dict):  # {"type": "web_search"}
        given = {text_of(k): v for k, v in zip(element.keys, element.values)}
        kind, name = scan.repo.string(module, given.get("type")) or "", scan.repo.string(module, given.get("name") or given.get("server_label"))
        if kind in SERVICE:
            return [scan._outside(kind.replace("_", " ").capitalize(), SERVICE[kind], module, element.lineno, MAF)]
        if kind == "mcp":
            return [scan._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, element.lineno, MAF)]
        return [scan._outside(name or "Tool written as data", ELSE_RUNS_IT, module, element.lineno, MAF)]
    if isinstance(element, ast.Attribute) and element.attr in {"functions", "tools"} and not isinstance(
            follow(scan, module, element)[0], (ast.List, ast.Tuple)) and dotted_name(element.value) != "self":  # [*mcp.functions]
        value, home = follow(scan, module, element.value)
        return _mcp(scan, home, value) if isinstance(value, ast.Call) and _made(scan, home, value) in MCP else [
            scan._outside(f"Tools in {dotted_name(element.value).split('.')[-1] or 'a list'}", ("unsure", "they are added while the program runs", ""), module, element.lineno, MAF)]
    if not isinstance(element, ast.Call):
        return None
    if isinstance(element.func, ast.Attribute) and element.func.attr == "as_tool":
        if scan.repo.function(module, element.func, element) is not None:
            return None
        tool = hand_over(KIT, scan, module, element.func.value, element.lineno)
        approve(scan, tool, keyword(element, "approval_mode"), module, element.lineno)
        return [tool]
    if (shell := _shell(scan, module, element)) is not None:
        tool = scan._outside("Shell", COMMANDS, module, element.lineno, MAF)
        approve(scan, tool, keyword(shell, "approval_mode"), module, element.lineno, "yes")
        return [tool]
    hosted = _from_client(scan, module, element, 3)
    if hosted is not None:
        return hosted
    if isinstance(element.func, ast.Call) and _made(scan, module, element.func) in {"tool", "ai_function"} and element.args:  # tool(approval_mode=...)(refund)
        return _wrapped(scan, module, ast.copy_location(ast.Call(element.func.func, element.args, element.func.keywords), element), 3)
    made = _made(scan, module, element)
    if not made:
        return None
    if made in MCP:
        return _mcp(scan, module, element)
    if made in WRAPS:
        return _wrapped(scan, module, element, 3) or [scan._outside(made, ("unsure", "we couldn't read its code", ""), module, element.lineno, MAF)]
    if made.endswith(("CodeActProvider", "ExecuteCodeTool")):
        return _code_runner(scan, module, element)
    if made in STORE:
        given, asks = STORE[made]
        tool = scan._outside(scan.repo.string(module, keyword(element, "name")) or made.removeprefix("create_").removesuffix("_tool").replace("_", " ").capitalize(),
                             given, module, element.lineno, MAF)
        approve(scan, tool, keyword(element, "approval_mode"), module, element.lineno, asks)
        return [tool]
    if (what := re.fullmatch(r"Hosted(\w+)Tool", made)) is not None:
        name = re.sub(r"(?<!^)(?=[A-Z])", "_", what[1]).lower()
        return [scan._outside(name.replace("_", " ").capitalize(), SERVICE.get(name, ("unsure", "an outside service decides what it does", "")), module, element.lineno, MAF)]
    return None


def _toolset(scan: "DecisionScan", module: Module, kind: Optional[ast.ClassDef]) -> Optional[Function]:
    return None


def _remote(scan: "DecisionScan", module: Module, made: Optional[ast.AST]) -> str:
    return "elsewhere" if _made(scan, module, made) in ELSEWHERE else ""


KIT = Kit(MAF, _ready, _agent_kind, _toolset, _remote)


def _code_runner(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    """`MontyCodeActProvider(tools=[...])`: the model writes code, and that code can call the tools. A person is asked once, before the code runs."""
    since, line = len(scan.ways_in), call.lineno
    inner = [t for element, home in elements(scan, module, keyword(call, "tools")) for t in one_tool(KIT, scan, home, element)]
    asked = any(c.name == "approval_mode" and c.complete for c in [*(way[1] for way in scan.ways_in[since:] if way[1]), *(c for t in inner for c in t.checks)])
    runs = scan._outside("Execute code", ("changes", "runs code the model writes, in a sandbox", "scope_escalation"), module, line, MAF)
    approve(scan, runs, ast.Constant("always_require") if asked else keyword(call, "approval_mode"), module, line)  # one tool that asks is enough
    paused_by(scan, since, next((c for c in runs.checks if c.name == "approval_mode"), None))
    return [runs, *inner]


def _runs_scripts(scan: "DecisionScan", module: Module, call: ast.Call, hops: int = 6) -> bool:
    """Whether the skills come with scripts the agent can run: a runner for files, on the provider or on one of its sources, or functions marked `@skill.script`."""
    if any(given is not None and not (isinstance(given, ast.Constant) and not given.value) for given in (
            keyword(call, word) for word in ("script_runner", "script_executor", "code_executor", "scripts"))):
        return True
    made, (kind, there) = _made(scan, module, call), scan._class_named(module, call.func)
    marked = lambda f: [d for d in f.node.decorator_list if dotted_name(d.func if isinstance(d, ast.Call) else d).endswith(".script")]  # noqa: E731
    if kind is not None and any(name.startswith(f"{kind.name}.") and marked(f) for name, f in there.functions.items()):
        return True
    for f in module.functions.values() if made == "InlineSkill" or made == "Skill" else []:
        if any(follow(scan, module, (d.func if isinstance(d, ast.Call) else d).value)[0] is call for d in marked(f)):  # type: ignore[attr-defined]
            return True
    for given in [*call.args, *(k.value for k in call.keywords)] if hops else []:
        given = given.value if isinstance(given, (ast.Subscript, ast.Starred)) else given
        for value, home in opened(scan, module, given):
            value = value.value if isinstance(value, ast.Subscript) else value  # sources[0]
            for element, where in elements(scan, home, value) if isinstance(value, (ast.List, ast.Tuple, ast.Name)) else [(value, home)]:
                inside = follow(scan, where, element)
                if isinstance(inside[0], ast.Call) and inside[0] is not call and _is_skill(scan, inside[1], inside[0]) and _runs_scripts(scan, inside[1], inside[0], hops - 1):
                    return True
    return False


def _is_skill(scan: "DecisionScan", module: Module, call: ast.Call) -> bool:
    kind, _ = scan._class_named(module, call.func)
    names = [_made(scan, module, call), *(dotted_name(base).split(".")[-1] for base in (kind.bases if kind is not None else []))]
    return any(name.endswith(("Skill", "SkillsSource")) for name in names)


def _from_providers(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    """`context_providers=[...]` can hand the agent tools as well, and so can `skills_provider=` of `create_harness_agent`."""
    found: list[Action] = []
    given = list(elements(scan, module, keyword(call, "context_providers", "context_provider")))
    harness = _made(scan, module, call) == "create_harness_agent"
    if harness and (skills := keyword(call, "skills_provider")) is not None:
        given.append((skills, module))
    for value, home in {id(v): (v, h) for item, where in given for v, h in opened(scan, where, item)}.values():
        if not isinstance(value, ast.Call):
            continue
        made, line = _made(scan, home, value), value.lineno
        off = lambda word, call=value, where=home: (v := scan.repo.value(where, keyword(call, word))[0]) is not None and not (isinstance(v, ast.Constant) and not v.value)  # noqa: E731
        if made == "FileAccessProvider":
            if not off("disable_write_tools"):
                tool = scan._outside("File access", WRITES, home, line, MAF)
                approve(scan, tool, ast.Constant("never_require" if off("disable_write_tool_approval") else "always_require"), home, line)
                found.append(tool)
        elif made.startswith("SkillsProvider") or (isinstance(value.func, ast.Attribute) and scan.repo.origin(home, value.func).split(".")[-2:-1] == ["SkillsProvider"]):
            runs = _runs_scripts(scan, home, value)
            tool = scan._outside("Skills", ("changes", "runs the scripts that come with a skill", "scope_escalation") if runs else ("reads", "only loads instructions", ""), home, line, MAF)
            if runs and keyword(value, "require_script_approval") is not None:  # its older name
                approve(scan, tool, ast.Constant("always_require" if off("require_script_approval") else "never_require"), home, line)
            elif runs and not off("disable_run_skill_script_approval"):
                tool.checks.append(Check("framework", "approval", "approval_mode", f"{home.path}:{line}", complete=False,
                                         note="Newer versions of Microsoft Agent Framework pause for a person before a skill runs a script. Does yours?"))
            found.append(tool)
        elif made.endswith("CodeActProvider"):
            found += _code_runner(scan, home, value)
        elif made == "BackgroundAgentsProvider":
            found += [hand_over(KIT, scan, where, each, line) for each, where in elements(scan, home, keyword(value, "agents") or (value.args[0] if value.args else None))]
        elif not made:
            kind, there = scan._class_named(home, value.func)
            for name, function in there.functions.items() if kind is not None else []:
                if not name.startswith(f"{kind.name}."):
                    continue
                for inner in own_nodes(function.node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and inner.func.attr in {"extend_tools", "add_tools"} and inner.args:
                        for element, where in elements(scan, there, inner.args[-1]):
                            found += one_tool(KIT, scan, where, element)
    return found


# ---- checks around the tools -------------------------------------------------------------------


class Middleware(ToolFilter):
    """A function middleware, read for one tool at a time. The tool runs when `call_next()` is called, and not before."""

    def __init__(self, scan: "DecisionScan", function: Function):
        given = [a.arg for a in [*function.node.args.posonlyargs, *function.node.args.args] if a.arg not in {"self", "cls"}]
        self.goes_on = given[1] if len(given) > 1 else "call_next"
        super().__init__(scan, function, f"{given[0] if given else 'context'}.function.name"[:-len(".name")])

    def _runs_it(self, part: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and n.id == self.goes_on for n in ast.walk(part))

    def _may_refuse(self, body: list[Any]) -> bool:
        """Whether something before `call_next()` can raise: `check_limit(...)` from the project itself."""
        for part in body:
            if self._runs_it(part):
                return False
            for call in ast.walk(part):
                helper = self.scan.repo.function(self.function.module, call.func, call) if isinstance(call, ast.Call) else None
                if isinstance(call, ast.Raise) or (helper is not None and any(isinstance(n, ast.Raise) for n in own_nodes(helper.node))):
                    return True
        return False

    def reaches(self, name: str, line: Optional[int] = None) -> bool:
        """Whether there is a way through it where this tool never runs."""
        def walk(body: list[Any], ran: set[bool]) -> tuple[bool, set[bool]]:
            """Whether the code can leave with the tool not run, and whether it has run when the code goes on."""
            stops = False
            for part in body:
                if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(part, ast.If):
                    known = self.means(part.test, name)
                    ways = [walk(lines, ran) for lines, taken in ((part.body, True), (part.orelse, False)) if known is None or known is taken]
                    stops, ran = stops or any(w[0] for w in ways), set().union(*(w[1] for w in ways))
                elif isinstance(part, ast.Try):
                    tried = walk([*part.body, *part.orelse], ran)
                    inside = any(self._runs_it(p) for p in part.body)
                    start = ({True} | (ran if self._may_refuse(part.body) else set())) if inside else ran
                    ways = [tried, *(walk(h.body, start) for h in part.handlers)]
                    last = walk(part.finalbody, set().union(*(w[1] for w in ways)))
                    stops, ran = stops or last[0] or any(w[0] for w in ways), last[1]
                elif isinstance(part, (ast.With, ast.AsyncWith)):
                    inner = walk(part.body, ran)
                    stops, ran = stops or inner[0], inner[1]
                elif isinstance(part, (ast.For, ast.AsyncFor, ast.While)):
                    inner = walk([*part.body, *part.orelse], ran)
                    stops, ran = stops or inner[0], {True} if self._runs_it(part) else ran | inner[1]
                elif isinstance(part, ast.Match):
                    ways = [walk(c.body, ran) for c in part.cases]
                    stops, ran = stops or any(w[0] for w in ways), ran.union(*(w[1] for w in ways))
                elif isinstance(part, (ast.Return, ast.Raise)):
                    return stops or (False in ran and not self._runs_it(part)), set()
                elif self._runs_it(part):
                    ran = {True}
                if not ran:
                    return stops, ran
            return stops, ran

        body = self.function.node.body
        if not isinstance(body, list):
            return False
        stops, ran = walk(body, {False})
        return stops or False in ran


class Rule(ToolFilter):
    """`auto_approval_rules=[small_orders]`: a rule that can say yes in a person's place."""

    LETS_THROUGH = (None, False)


@dataclass
class Layer:
    """One middleware around an agent."""

    kind: str  # function, agent, chat, vsl, approval, policy, unread, or nothing when it is the framework's own and stops no tool
    node: ast.AST
    home: Module
    sure: bool = True  # whether the agent is given it every time
    function: Optional[Function] = None
    label: str = ""


def _what_it_is(scan: "DecisionScan", node: ast.AST, home: Module, sure: bool) -> Layer:
    made = _made(scan, home, node)
    if isinstance(node, ast.Call) and scan._is_vsl(home, node.func):
        return Layer("vsl", node, home, sure)
    if made:
        return Layer({"ToolApprovalMiddleware": "approval", **POLICIES}.get(made, ""), node, home, sure, None, made)
    label = (dotted_name(node.func if isinstance(node, ast.Call) else node).split(".")[-1]) or "A middleware"
    function = None
    if isinstance(node, ast.Call):
        kind, there = scan._class_named(home, node.func)
        if kind is not None:
            bases = _built_on(scan, there, kind)
            what = next((BASES[b] for b in ("FunctionMiddleware", "AgentMiddleware", "ChatMiddleware") if b in bases), "")
            function = there.functions.get(f"{kind.name}.process") or there.functions.get(f"{kind.name}.__call__")
            if what and function is not None:
                return Layer(what, node, home, sure, function, label)
    function = function or function_behind(scan, home, node)
    if function is None:
        return Layer("unread", node, home, sure, None, label)
    marks = [MARKS.get(dotted_name(d.func if isinstance(d, ast.Call) else d).split(".")[-1], "") for d in getattr(function.node, "decorator_list", [])]
    given = [a for a in [*function.node.args.posonlyargs, *function.node.args.args] if a.arg not in {"self", "cls"}]
    note = given[0].annotation if given else None
    named = (text_of(note) or dotted_name(note)).split(".")[-1]
    what = next((m for m in marks if m), "") or CONTEXTS.get(named, "")
    if not what and given:  # no mark at all: what it looks at says what it is
        reads = {dotted_name(n) for n in own_nodes(function.node) if isinstance(n, ast.Attribute)}
        what = "function" if f"{given[0].arg}.function" in reads or f"{given[0].arg}.arguments" in reads else "agent"
    return Layer(what or "unread", node, home, sure, function, function.name if function.name != "process" else label)


def _layers(scan: "DecisionScan", module: Module, call: ast.Call, variable: str = "") -> list[Layer]:
    """The middleware that an agent, a model client or one run is given."""
    from .settings import Found, either

    def read(item: ast.AST, home: Module) -> Found:
        here = {id(item): (item, home)}
        return Found(dict(here), dict(here))

    given, always = scan.settings.given(module, call, "middleware")
    if not given:
        given = list(_settings(scan, module, call, "middleware"))
        always = True
    passed = [(value, home) for node, home in given for value, home in (scan.repo.value(home, node),)]
    handed = [pair for value, home in passed if isinstance(value, ast.Name) for pair in elements(scan, home, value) if not isinstance(pair[0], ast.Name) or pair[0].id != value.id]
    found = either([scan.settings.held(home, node, read) for node, home in given])
    rows = [(node, home, always and key in found.sure and not handed) for key, (node, home) in found.maybe.items() if not (isinstance(node, ast.Name) and any(node is v for v, _ in passed) and (
        handed or scan.repo.function(home, node, node) is None))]
    rows += [(*follow(scan, home, node), False) if scan.repo.function(home, node, node) is None else (node, home, False) for node, home in handed]
    rows += [(*scan.repo.value(home, node), True) for node, home in added_later(scan, module, call, "middleware", variable)]
    for item, home in elements(scan, module, keyword(call, "context_providers", "context_provider")):  # a provider can bring its own middleware
        value, there = follow(scan, home, item)
        if _made(scan, there, value) in POLICIES:
            rows.append((value, there, True))
    rows = [row for node, home, sure in rows for row in ([(item, there, sure) for item, there in _handed_over(scan, home, node)] or [(node, home, sure)])]
    return [_what_it_is(scan, node, home, sure) for node, home, sure in rows if node is not None and not isinstance(node, ast.Constant)]


def _handed_over(scan: "DecisionScan", home: Module, node: ast.AST) -> list[tuple[ast.AST, Module]]:
    """What is in the list behind `bridge.middleware`, a property of the project's own class."""
    function = function_behind(scan, home, node) if isinstance(node, ast.Attribute) else None
    if function is None or not any(dotted_name(d).split(".")[-1] in {"property", "cached_property"} for d in getattr(function.node, "decorator_list", [])):
        return []
    return [(item, there) for n in own_nodes(function.node) if isinstance(n, ast.Return) and n.value is not None for found, where in elements(scan, function.module, n.value)
            for item, there in (follow(scan, where, found),) if item is not None]


def _around(scan: "DecisionScan", module: Module, call: ast.Call, variable: str) -> list[Layer]:
    """Everything that runs around an agent's tools: on the agent itself and on its model client."""
    client, home = _client(scan, module, call)
    rules = [Layer("approval", call, module)] if _made(scan, module, call) == "create_harness_agent" and keyword(call, "auto_approval_rules") is not None else []
    return rules + _layers(scan, module, call, variable) + (_layers(scan, home, client) if client is not None and client is not call else [])


def _check(scan: "DecisionScan", layer: Layer) -> Optional[Callable[[str], Optional[Check]]]:
    """The check a function middleware makes in front of the tool with a given name."""
    if layer.kind == "unread":
        unread = Check("own", "loose", "function_middleware", f"{layer.home.path}:{getattr(layer.node, 'lineno', 0)}",
                       note=f"`{layer.label}` runs around this agent. We couldn't read what it checks")
        return lambda name: unread
    if layer.kind == "policy" and isinstance(layer.node, ast.Call):
        return _policy(scan, layer, layer.node)
    if layer.kind != "function" or layer.function is None:
        return None
    middleware, where = Middleware(scan, layer.function), f"{layer.function.module.path}:{layer.function.node.lineno}"

    def look(name: str) -> Optional[Check]:
        note = middleware.stops(name, f"`{layer.label}`")
        return Check("own", "hook", "function_middleware", where, note=note) if note else None
    return look


def _policy(scan: "DecisionScan", layer: Layer, call: ast.Call) -> Optional[Callable[[str], Optional[Check]]]:
    """Microsoft's own security policy. It stops a tool, or asks a person, when the agent has read something it can't trust."""
    def on(word: str, unless: bool) -> bool:
        said = scan.repo.value(layer.home, keyword(call, word))[0]
        return unless if said is None else not (isinstance(said, ast.Constant) and not said.value)

    if not on("enable_policy_enforcement", True) or not (on("block_on_violation", True) or on("approval_on_violation", False)):
        return None
    allowed = {name for item, home in elements(scan, layer.home, keyword(call, "allow_untrusted_tools")) if (name := scan.repo.string(home, item))}
    where = f"{layer.home.path}:{call.lineno}"

    def look(name: str) -> Check:
        if name in allowed:
            return Check("own", "loose", "function_middleware", where, note=f"`{layer.label}` runs around this agent, and this tool is on its list of exceptions")
        return Check("own", "hook", "function_middleware", where, note=f"`{layer.label}` runs before it, and can stop it")
    return look


def _gates(scan: "DecisionScan", layers: list[Layer], name: str) -> list[Check]:
    """The VSL gates in front of one tool: `VSLFunctionMiddleware(gate, function_name="issue_refund")`. Without a name it covers every tool."""
    found = []
    for layer in layers:
        if layer.kind != "vsl" or not isinstance(layer.node, ast.Call):
            continue
        call, home = layer.node, layer.home
        only = keyword(call, "function_name")
        if only is not None and not (isinstance(only, ast.Constant) and only.value is None):
            named = scan.repo.string(home, only)
            if named is None:
                scan._note(f"A VSL gate names its tool while the program runs, so we couldn't match it (`{home.path}:{call.lineno}`).")
            if named != name:
                continue
        for check in scan._gate(home, call.args[0] if call.args else keyword(call, "gate"), call):
            check.complete, check.varies, check.note = layer.sure, not layer.sure, check.note if layer.sure else GATE_SETTING
            found.append(check)
    return found


# ---- agents ------------------------------------------------------------------------------------


def find_agents(scan: "DecisionScan", module: Module) -> None:
    """First look: note every agent, so that a later file can refer to one in an earlier file and the other way round."""
    for node in module.nodes:
        if isinstance(node, ast.Call):
            kind = _agent_kind(scan, module, node)
            if kind:
                owner = inside_class(module, node) if dotted_name(node.func).endswith("__init__") else None
                variable = _variable(scan, module, node)
                label = scan.repo.string(module, keyword(node, "name")) or variable.split(".")[-1] or (owner.name if owner else "") or "agent"
                scan.made_agents[id(node)] = {"framework": MAF, "kind": kind, "label": label, "variable": variable, "module": module, "call": node, "tools": [], "next": [], "layers": []}


def _runs(scan: "DecisionScan") -> dict[int, list[tuple[Module, ast.Call]]]:
    """`agent.run(question, tools=[...], middleware=[...])`: what one run adds, by the agent it runs."""
    if scan._maf_runs is None:
        scan._maf_runs = {}
        for module in scan.repo.modules:
            for node in module.nodes if uses_it(module) else []:
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in RUNS and (
                        keyword(node, "tools", "middleware") is not None or _tools_setting(scan, module, node)[0] is not None):
                    found = list(agent_calls(scan, module, node.func.value))
                    for agent in {id(a): a for a in found}.values():
                        scan._maf_runs.setdefault(id(agent), []).append((module, node))
                    if not found and _tools_setting(scan, module, node)[0] is not None and scan.repo.function(module, node.func, node) is None:
                        scan._maf_runs.setdefault(0, []).append((module, node))  # an agent we can't find
    return scan._maf_runs


def _given(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    """The tools in `tools=`, in the options and from the context providers."""
    tools: list[Action] = []
    for given, where in _settings(scan, module, call, "tools"):
        found: list[Action] = []
        value, home = follow(scan, where, given)
        one = not isinstance(value, (ast.List, ast.Tuple, ast.Set, ast.BinOp, ast.ListComp, ast.IfExp, ast.BoolOp, ast.Name, ast.Starred)) or scan.repo.function(home, value, value) is not None
        for element, there in [(given, where)] if one and value is not None else elements(scan, where, given):  # tools=get_weather, without a list
            if isinstance(element, ast.Constant):
                if isinstance(element.value, str) and _made(scan, module, call) in {"ClaudeAgent", "RawClaudeAgent"}:
                    found.append(scan._outside(element.value, BUILT_IN.get(element.value, ("unsure", "a tool of Claude's own agent", "")), there, element.lineno, MAF))
                continue
            found += one_tool(KIT, scan, there, element)
        if not found and not isinstance(given, (ast.List, ast.Constant)) and not isinstance(value, (ast.List, ast.Constant)):  # filled in somewhere we didn't follow
            label = dotted_name(given.func if isinstance(given, ast.Call) else given).split(".")[-1] or "a list"
            found.append(scan._outside(f"Tools in {label}", ("unsure", "they are added while the program runs", ""), where, given.lineno, MAF))
        tools += found
    return tools + _from_providers(scan, module, call)


def _harness(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    """What `create_harness_agent(...)` brings along when it is asked to."""
    found = []
    says = lambda word: [not (isinstance(v, ast.Constant) and not v.value) for v, _ in opened(scan, module, keyword(call, word))]  # noqa: E731
    on = lambda word: any(says(word)) if not word.startswith("file_access_disable") else bool(says(word)) and all(says(word))  # noqa: E731  # it may be there: that is enough to show it
    if on("file_access_store") and not on("file_access_disable_write_tools"):
        found.append(scan._outside("File access", WRITES, module, call.lineno, MAF))
        approve(scan, found[-1], ast.Constant("never_require" if on("file_access_disable_write_tool_approval") else "always_require"), module, call.lineno)
    if on("shell_executor"):
        shell = _shell(scan, module, keyword(call, "shell_executor"))
        found.append(scan._outside("Shell", COMMANDS, module, call.lineno, MAF))
        if shell is not None:
            approve(scan, found[-1], keyword(shell, "approval_mode"), module, call.lineno, "yes")
        else:  # we can't see how it was made, so we can't say that it asks
            found[-1].checks.append(Check("framework", "approval", "approval_mode", f"{module.path}:{call.lineno}", complete=False,
                                          note="Microsoft's own shell pauses for a person first, unless that is switched off. Is it on here?"))
    if on("skills_paths"):
        found.append(scan._outside("Skills", ("reads", "only loads instructions", ""), module, call.lineno, MAF))
    for each, where in elements(scan, module, keyword(call, "background_agents")):
        found.append(hand_over(KIT, scan, where, each, call.lineno))
    return found


def read_agents(scan: "DecisionScan", module: Module) -> None:
    if any(_made(scan, module, node) in {"AgentFactory", "WorkflowFactory"} for node in module.nodes if isinstance(node, ast.Call)):
        scan._note("Some agents here are written in YAML and loaded while the program runs. We read Python only, so their tools are not in this report.")
    for agent in [a for a in scan.made_agents.values() if a["module"] is module and a["framework"] == MAF]:
        call, variable = agent["call"], agent["variable"]
        if agent["kind"] == "elsewhere":
            continue
        runs, since = _runs(scan).get(id(call), []), len(scan.ways_in)
        tools = _given(scan, module, call)
        for element, home in added_later(scan, module, call, "tools", variable):
            tools += one_tool(KIT, scan, home, element)
        if _made(scan, module, call) == "create_harness_agent":
            tools += _harness(scan, module, call)
        layers = _around(scan, module, call, variable)
        agent["layers"] = layers
        _put_in_front(scan, agent, tools, since, module, call, layers)
        for home, run in runs:  # tools for one run only, and checks for one run only
            since = len(scan.ways_in)
            extra = _given(scan, home, run)
            _put_in_front(scan, agent, extra, since, home, run, layers + _layers(scan, home, run))
            tools += extra
            if keyword(run, "middleware") is not None:
                agent["run_only"] = agent.get("run_only", []) + _layers(scan, home, run)
        agent["tools"] = list({id(t): t for t in tools}.values())
        for layer in layers:
            if layer.kind in {"agent", "chat"} and layer.function is not None and Middleware(scan, layer.function).reaches(ToolFilter.OTHER):
                what = ("agent middleware", "whether the agent starts") if layer.kind == "agent" else ("chat middleware", "what goes to the model")
                places = scan.guardrails.setdefault(what, [])
                if (where := f"`{layer.function.module.path}:{layer.function.node.lineno}`") not in places:
                    places.append(where)
        scan.actions.append(Action("Agent", "ai_call", module, call.lineno, MAF, effect="ai", why="calls the model", call=call, display=agent["label"]))
    for home, run in _runs(scan).get(0, []):
        if home is module:
            since = len(scan.ways_in)
            tools = _given(scan, module, run)
            _put_in_front(scan, None, tools, since, module, run, _layers(scan, module, run))
    for node in module.nodes if uses_it(module) else []:  # the model client by itself: client.get_response(question, tools=...)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ASKS_MODEL and scan.repo.function(module, node.func, node) is None:
            since = len(scan.ways_in)
            tools = _given(scan, module, node)
            client, home = _client(scan, module, node)
            _put_in_front(scan, None, tools, since, module, node, _layers(scan, home, client) if client is not None else [])
            scan.actions.append(Action(f"client.{node.func.attr}", "ai_call", module, node.lineno, MAF, effect="ai", why="calls the model", call=node))


def _put_in_front(scan: "DecisionScan", agent: Optional[dict[str, Any]], tools: list[Action], since: int, module: Module, call: ast.Call, layers: list[Layer]) -> None:
    checks = [check for layer in layers if (check := _check(scan, layer)) is not None]
    scan._maf_placed |= {id(layer.node) for layer in layers if layer.kind == "vsl"}
    for tool, pause in gathered(scan, tools, since):
        if tool.type != "tool_call":
            continue
        if agent is not None:
            tool.agent_var = tool.agent_var or agent["variable"]
        covered = [check for look in checks if (check := look(tool.name)) is not None]
        tool.routes.append({"module": module, "call": call, "checks": pause + covered + _gates(scan, layers, tool.name), "layers": layers, "agent": agent})


# ---- workflows ---------------------------------------------------------------------------------


@dataclass
class Step:
    """A step of a workflow that the project's own code carries out."""

    label: str
    module: Module
    handlers: list[Function] = field(default_factory=list)  # what starts it
    answers: list[Function] = field(default_factory=list)  # what runs once a person has answered
    actions: list[Action] = field(default_factory=list)


def passes_on(module: Module, call: ast.Call) -> bool:
    """`ctx.send_message(...)` hands something to the next step of the workflow. It sends nobody a message."""
    return isinstance(call.func, ast.Attribute) and call.func.attr in WORKFLOW_TALK and uses_it(module) and bool(
        re.fullmatch(r"(self\.)?_?(\w+_)?(ctx|context)", dotted_name(call.func.value)))


def for_itself(repo: Any, module: Module, call: ast.Call) -> bool:
    """`asyncio.create_task(...)` and `span.set_attribute(...)`: the program's own bookkeeping."""
    if not isinstance(call.func, ast.Attribute) or not uses_it(module):
        return False
    return repo.origin(module, call.func).startswith("asyncio.") or (
        call.func.attr in {"set_attribute", "set_attributes", "set_status", "add_event", "record_exception"} and "span" in dotted_name(call.func.value).lower())


def only_data(repo: Any, module: Module, call: ast.Call) -> bool:
    """`AgentExecutorRequest(messages=[...])`, or a plain record of the project's own: something to hand on, not something done."""
    if not uses_it(module):
        return False
    name, _, method = dotted_name(call.func).partition(".")
    if method and method not in {"model_validate", "model_validate_json"}:
        return False
    if from_maf(repo.origin(module, call.func)):
        return name in {"executor", "handler", "response_handler", "step", "Message", "ChatMessage", "Content", "TextContent", "AgentExecutorRequest", "AgentExecutorResponse", "AgentResponse"}
    kind = module.classes.get(name)
    return kind is not None and (any("dataclass" in dotted_name(d.func if isinstance(d, ast.Call) else d) for d in kind.decorator_list)
                                 or any(dotted_name(b).split(".")[-1] == "BaseModel" for b in kind.bases))


def asks(module: Module, call: ast.Call) -> bool:
    return passes_on(module, call) and call.func.attr == "request_info"  # type: ignore[attr-defined]


def _marked(function: Function, name: str) -> Optional[ast.AST]:
    return next((d for d in function.node.decorator_list if dotted_name(d.func if isinstance(d, ast.Call) else d).split(".")[-1] == name), None) if hasattr(function.node, "decorator_list") else None


def _executor_class(scan: "DecisionScan", home: Module, kind: ast.ClassDef, label: str) -> Step:
    step = Step(label, home)
    seen: set[str] = set()
    parent: Optional[ast.ClassDef] = kind
    for _ in range(3):
        for item in parent.body if parent is not None else []:
            function = home.functions.get(f"{parent.name}.{getattr(item, 'name', '')}") if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            if function is None or function.name in seen:
                continue
            if _marked(function, "handler"):
                step.handlers.append(function)
                seen.add(function.name)
            elif _marked(function, "response_handler"):
                step.answers.append(function)
                seen.add(function.name)
        parent, home = next(((c, m) for c, m in (scan._class_named(home, b) for b in (parent.bases if parent is not None else [])) if c is not None and c is not parent), (None, home))
        if parent is None:
            break
    return step


class _Graph:
    """One workflow: its steps, and which leads to which."""

    def __init__(self, scan: "DecisionScan", root: ast.Call, module: Module):
        self.scan, self.root, self.module = scan, root, module
        self.steps: dict[Any, Step] = {}
        self.agents: dict[Any, ast.Call] = {}
        self.waits: dict[Any, tuple[Module, int]] = {}  # the older RequestInfoExecutor
        self.edges: list[tuple[Any, Any]] = []
        self.whole = True  # whether we could follow every link
        self.named: dict[str, tuple[ast.AST, Module]] = {}  # register_executor(lambda: Upper(), name="upper")

    def key(self, node: Optional[ast.AST], home: Module, hops: int = 5) -> Any:
        scan = self.scan
        if node is None or not hops:
            self.whole = False
            return ("unknown", id(node))
        text = text_of(node)
        if text is not None:
            if text in self.named:
                return self.key(*self.named[text], hops - 1)
            self.whole = False
            return ("unknown", text)
        function = scan.repo.function(home, node, node) if isinstance(node, (ast.Name, ast.Attribute)) else None
        if function is not None:
            mark = _marked(function, "executor")
            if mark is not None:
                name = scan.repo.string(function.module, keyword(mark, "id") or (mark.args[0] if mark.args else None)) if isinstance(mark, ast.Call) else None
                self.steps.setdefault(id(function.node), Step(name or function.name, function.module, [function]))
                return id(function.node)
            return self._from_function(function, hops)
        value, there = follow(scan, home, node)
        if isinstance(value, ast.Await):
            value = value.value
        if isinstance(value, ast.Lambda):
            return self.key(value.body, there, hops - 1)
        if not isinstance(value, ast.Call):
            if value is not node and value is not None:
                return self.key(value, there, hops - 1)
            self.whole = False
            return ("unknown", dotted_name(node) or id(node))
        if id(value) in scan.made_agents:
            self.agents[id(value)] = value
            return id(value)
        made = _made(scan, there, value)
        if made == "AgentExecutor":
            return self.key(value.args[0] if value.args else keyword(value, "agent"), there, hops - 1)
        if made == "RequestInfoExecutor":
            self.waits[id(value)] = (there, value.lineno)
            return id(value)
        if made in {"FunctionExecutor"} and value.args:
            return self.key(value.args[0], there, hops - 1)
        if made:
            return id(value)  # a step of the framework's own, such as a workflow inside this one
        kind, where = scan._class_named(there, value.func)
        if kind is not None:
            if "Executor" in _built_on(scan, where, kind):
                given = scan.repo.string(there, keyword(value, "id")) or next((text for c in ast.walk(kind) if isinstance(c, ast.Call) and dotted_name(c.func).endswith("__init__")
                                                                               and (text := scan.repo.string(where, keyword(c, "id")))), None)
                self.steps.setdefault(id(value), _executor_class(scan, where, kind, given or kind.name))
                return id(value)
            return id(value)
        function = scan.repo.function(there, value.func, value)
        if function is None:
            return id(value)
        made_by = self._from_function(function, hops)
        for known in (self.steps, self.agents, self.waits):
            if made_by in known:
                known[id(value)] = known[made_by]  # type: ignore[index]
                return id(value)  # first, second = reviewer("legal"), reviewer("finance"): two steps from one helper
        return made_by

    def _from_function(self, function: Function, hops: int) -> Any:
        """`create_writer()`, a helper that makes the step."""
        back = next((n.value for n in own_nodes(function.node) if isinstance(n, ast.Return) and n.value is not None), None)
        if back is None:
            return id(function.node)
        return self.key(back, function.module, hops - 1)

    def many(self, node: Optional[ast.AST], home: Module) -> list[Any]:
        found = []
        for item, there in elements(self.scan, home, node):
            value, where = follow(self.scan, there, item)
            if isinstance(value, ast.Call) and dotted_name(value.func).split(".")[-1] in {"Case", "Default", "SwitchCaseEdgeGroupCase", "SwitchCaseEdgeGroupDefault"}:
                item, there = keyword(value, "target") or (value.args[-1] if value.args else None), where
            found.append(self.key(item, there))
        if not found:
            self.whole = False
        return found

    def link(self, call: ast.Call, home: Module) -> None:
        how, args = call.func.attr, call.args  # type: ignore[attr-defined]
        one = lambda place, *words: keyword(call, *words) or (args[place] if len(args) > place else None)  # noqa: E731
        if how == "add_edge":
            self.edges.append((self.key(one(0, "source"), home), self.key(one(1, "target"), home)))
        elif how == "set_start_executor":
            self.edges.append(("START", self.key(one(0, "executor"), home)))
        elif how in {"add_fan_out_edges", "add_switch_case_edge_group", "add_multi_selection_edge_group"}:
            source = self.key(one(0, "source"), home)
            self.edges += [(source, target) for target in self.many(one(1, "targets", "cases"), home)]
        elif how == "add_fan_in_edges":
            target = self.key(one(1, "target"), home)
            self.edges += [(source, target) for source in self.many(one(0, "sources"), home)]
        elif how == "add_chain":
            chain = self.many(one(0, "executors"), home)
            self.edges += list(zip(chain, chain[1:]))


def _root(scan: "DecisionScan", module: Module, node: ast.AST, builders: set[str], hops: int = 40) -> Optional[ast.Call]:
    """The `WorkflowBuilder(...)` at the start of `builder.add_edge(...).add_edge(...)`."""
    seen: set[int] = set()
    while hops and id(node) not in seen:
        seen.add(id(node))
        hops -= 1
        if isinstance(node, ast.Call):
            if _made(scan, module, node) in builders:
                return node
            node = node.func
        elif isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Name):
            scope = scan.repo.scope(module, node)
            made = [n.value for n in module.nodes if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == node.id for t in n.targets) and scan.repo.scope(module, n) is scope]
            return next((found for value in made if id(value) not in seen and not (isinstance(value, ast.Call) and _starts_from(value, node.id))
                         and (found := _root(scan, module, value, builders, hops)) is not None), None)
        else:
            return None
    return None


def _starts_from(node: ast.AST, name: str) -> bool:
    while isinstance(node, (ast.Call, ast.Attribute)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return isinstance(node, ast.Name) and node.id == name


def _pause_of(scan: "DecisionScan", step: Step) -> Optional[Check]:
    """The pause in a step. Nothing goes on to the next step until a person has answered, unless another part of it sends something on."""
    for function in step.handlers:
        line = scan._pauses(function)
        if not line:
            continue
        goes_round = any(isinstance(n, ast.Call) and passes_on(f.module, n) and n.func.attr == "send_message" for f in step.handlers for n in own_nodes(f.node))  # type: ignore[attr-defined]
        return Check("framework", "approval", "request_info", f"{function.module.path}:{line}", complete=not goes_round, note=PAUSE_SOME if goes_round else PAUSE)
    return None


def _read_step(scan: "DecisionScan", step: Step, module: Module) -> None:
    """One action for the step, or one for each part of it that changes something."""
    acting = [f for f in [*step.handlers, *step.answers] if any(e.strong for e in scan.effects.of(f))]
    chosen = acting or [f for f in step.handlers if scan._pauses(f)][:1] or step.handlers[:1] or step.answers[:1]
    for function in chosen:
        known = next((a for a in scan.actions if a.function is not None and a.function.node is function.node), None)
        name = step.label if len(chosen) == 1 else f"{step.label}.{function.name}"
        action = known or scan._step(name, {"fn": function, "gates": [], "line": function.node.lineno, "tool": False}, module, [], MAF)
        step.actions.append(action)
        if known is None and function in step.answers and (pause := next((line for f in step.handlers if (line := scan._pauses(f))), None)):
            action.checks.append(Check("framework", "approval", "request_info", f"{function.module.path}:{pause}", note=PAUSE))


def read_workflows(scan: "DecisionScan", module: Module) -> None:
    if not uses_it(module):
        return
    for node in module.nodes:  # a tool that reaches its agent by a route we can't follow
        if isinstance(node, ast.Call) and _made(scan, module, node) in WRAPS and not (isinstance(getattr(module.parents.get(node), "decorator_list", None), list)):
            inner = keyword(node, "func") or (node.args[0] if node.args else None)
            function = scan.repo.function(module, inner, node) if inner is not None else None
            if function is not None and id(function.node) not in scan.tools:
                since = len(scan.ways_in)
                for tool, pause in gathered(scan, _wrapped(scan, module, node, 2) or [], since):
                    tool.checks += pause
    graphs: dict[int, _Graph] = {}
    calls = [n for n in module.nodes if isinstance(n, ast.Call)]
    for call in calls:
        if _made(scan, module, call) == "WorkflowBuilder":
            graphs[id(call)] = _Graph(scan, call, module)
    links = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr in LINKS] if graphs else []
    placed = [(root, c) for c in links if (root := _root(scan, module, c.func.value, {"WorkflowBuilder"})) is not None]  # type: ignore[attr-defined]
    for root, call in placed:
        if call.func.attr in {"register_executor", "register_agent", "add_agent"} and call.args:  # type: ignore[attr-defined]
            name = scan.repo.string(module, keyword(call, "name") or (call.args[1] if len(call.args) > 1 else None))
            if name:
                graphs[id(root)].named[name] = (call.args[0], module)
    for root, call in placed:
        graphs[id(root)].link(call, module)
    for graph in graphs.values():
        start = keyword(graph.root, "start_executor")
        if start is not None:
            graph.edges.append(("START", graph.key(start, module)))
        for step in graph.steps.values():
            if step.handlers or step.answers:
                _read_step(scan, step, module)
        scan._maf_graphs.append(graph)
    _read_functional(scan, module)
    for call in calls:
        if (builder := _made(scan, module, call)) in GROUPS:
            _read_group(scan, module, call, builder)


def _read_functional(scan: "DecisionScan", module: Module) -> None:
    """A workflow written as one plain function: `@workflow async def review(topic, ctx)`. What comes after its pause waits for a person."""
    for function in module.defs:
        mark = _marked(function, "workflow")
        if mark is None or not from_maf(scan.repo.origin(module, mark.func if isinstance(mark, ast.Call) else mark)):
            continue
        pause = scan._pauses(function)
        check = scan._pause_check(function, pause, module, pause, leaving=True) if pause else None
        for call in sorted((n for n in own_nodes(function.node) if isinstance(n, ast.Call)), key=lambda n: n.lineno):
            inner = scan.repo.function(module, call.func, call)
            if inner is None or _marked(inner, "step") is None:
                continue
            known = next((a for a in scan.actions if a.function is not None and a.function.node is inner.node), None)
            action = known or scan._step(inner.name, {"fn": inner, "gates": [], "line": inner.node.lineno, "tool": False}, module, [], MAF)
            if known is None or known.node_fn:
                action.routes.append({"module": module, "call": call, "checks": [check] if check is not None and call.lineno > pause else []})
        if any(e.strong and e.direct for e in scan.effects.of(function)):
            scan._step(function.name, {"fn": function, "gates": [], "line": function.node.lineno, "tool": False}, module, [], MAF)


def _chain(module: Module, call: ast.Call) -> Iterator[ast.Call]:
    """`HandoffBuilder(...).with_start_agent(a).add_handoff(a, [b])`: each call in the chain."""
    node: Any = call
    while isinstance(module.parents.get(node), ast.Attribute) and isinstance(module.parents.get(module.parents[node]), ast.Call):
        node = module.parents[module.parents[node]]
        yield node


def _read_group(scan: "DecisionScan", module: Module, call: ast.Call, builder: str) -> None:
    """Agents that work as a group: who can pass the work to whom, and whether a person is asked in between."""
    after = [*_chain(module, call), *(c for c in module.nodes if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                                      and c.func.attr in {"participants", "add_handoff", "with_start_agent", "set_coordinator", "with_request_info", "with_plan_review"}
                                      and isinstance(c.func.value, ast.Name) and _root(scan, module, c.func.value, GROUPS) is call)]
    members: list[tuple[ast.AST, Module]] = list(elements(scan, module, keyword(call, "participants")))
    links: list[tuple[ast.AST, ast.AST]] = []
    first: Optional[ast.AST] = None
    pause = plan = call.lineno if (on := keyword(call, "enable_plan_review")) is not None and not (isinstance(on, ast.Constant) and not on.value) else 0
    for other in after:
        how = other.func.attr  # type: ignore[attr-defined]
        given = other.args[0] if other.args else None
        if how == "participants":
            members += list(elements(scan, module, given))
        elif how in {"with_start_agent", "set_coordinator"}:
            first = given
        elif how == "add_handoff" and (targets := keyword(other, "targets") or (other.args[1] if len(other.args) > 1 else None)) is not None:
            links += [(given, target) for target, _ in elements(scan, module, targets)]
        elif how in {"with_request_info", "with_plan_review", "with_human_input_hook"}:
            pause = other.lineno
            plan = pause if how == "with_plan_review" else plan
    agents = [(next(agent_calls(scan, home, node), None), node, home) for node, home in members]
    if pause:
        check = Check("framework", "loose", "request_info", f"{module.path}:{pause}", complete=False,
                      note=f"A person reviews the plan of this group of agents (`{module.path}:{plan}`), but there is no pause before each action. Is that enough here?" if plan else
                      f"This group of agents pauses for a person (`{module.path}:{pause}`), but we couldn't match that to this action")
        for made, _, _ in agents:
            for tool in scan.made_agents[id(made)]["tools"] if made is not None else []:
                if tool.type == "tool_call":
                    tool.checks.append(check)
    if builder == "HandoffBuilder":
        start = next(agent_calls(scan, module, first), None) if first is not None else None
        targets = [(t, module) for _, t in links] or [(node, home) for made, node, home in agents if made is None or made is not start]
        listed: set[int] = set()
        for node, home in targets:
            made = next(agent_calls(scan, home, node), None)
            itself = follow(scan, home, node)[0]  # one helper can make several agents
            if id(itself) in listed and made is not None:
                continue
            listed.add(id(itself))
            action = hand_over(KIT, scan, home, node, getattr(node, "lineno", call.lineno))
            towards = lambda t, one=node, same=itself: t is one or follow(scan, module, t)[0] is same  # noqa: E731
            sources = [next(agent_calls(scan, module, s), None) for s, t in links if towards(t)] or [m for m, _, _ in agents if m is not made]
            for source in sources:
                if source is not None:
                    scan.made_agents[id(source)]["tools"].append(action)
    leader = keyword(call, "manager_agent", "orchestrator_agent", "manager")
    made = next(agent_calls(scan, module, leader), None) if leader is not None else None
    if made is not None:
        scan.made_agents[id(made)]["leads"] = True


# ---- once every file has been read ---------------------------------------------------------------


def _says_yes_by_itself(scan: "DecisionScan") -> Iterator[tuple[set[str], str]]:
    """`request.to_function_approval_response(approved=True)` with no answer from a person in sight: the files it is about, and what to say."""
    for module in scan.repo.modules:
        for node in module.nodes if uses_it(module) else []:
            if not isinstance(node, ast.Call):
                continue
            if _made(scan, module, node) in ONCE_FOR_ALL:
                yield _used_by(scan, module, node), f"We saw a pause before this, and a way to approve every later one in advance (`{module.path}:{node.lineno}`). Is that fine here?"
            if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"to_function_approval_response", "create_response"} or _answered(module, node):
                continue
            yes = _yes(scan, module, keyword(node, "approved") or (node.args[0] if node.args else None))
            if yes is not None:
                home, said = yes
                yield _used_by(scan, module, node) | _used_by(scan, home, said), (
                    f"We saw a pause before this, and code that answers it with a yes (`{home.path}:{said.lineno}`). Does a person still see it?")  # type: ignore[attr-defined]


def _yes(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 6) -> Optional[tuple[Module, ast.AST]]:
    """Where the code itself says yes: a plain `True`, also behind a name, an argument or a field. Nothing if it may depend on what a person answered."""
    if node is None or not hops or _answered(module, node):
        return None
    ways: list[tuple[ast.AST, Module]] = []
    if isinstance(node, ast.Constant):
        return (module, node) if node.value is True else None
    if isinstance(node, ast.IfExp):
        ways = [(node.body, module), (node.orelse, module)]
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        ways = [(part, module) for part in node.values]
    elif isinstance(node, ast.Call) and dotted_name(node.func) == "bool":
        ways = [(part, module) for part in node.args[:1]]
    elif isinstance(node, ast.Name):
        scope = scan.repo.scope(module, node)
        given = [n.value for n in module.nodes if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and scan.repo.scope(module, n) is scope and any(
            isinstance(t, ast.Name) and t.id == node.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
        if any(_answered(module, value) for value in given):  # approved = True, and False after a no
            return None
        loops = [n.iter for n in module.nodes if isinstance(n, (ast.For, ast.AsyncFor)) and isinstance(n.target, ast.Name) and n.target.id == node.id and scan.repo.scope(module, n) is scope]
        ways = [(value, module) for value in given] + [pair for loop in loops for pair in elements(scan, module, loop)] or list(from_callers(scan, module, node))  # for approve in (False, True)
        if not ways:
            value, home = scan.repo.value(module, node)
            ways = [(value, home)] if value is not None and value is not node else []
    elif isinstance(node, ast.Attribute):
        ways = list(_field(scan, module, node.attr))
    return next((found for part, home in ways if (found := _yes(scan, home, part, hops - 1)) is not None), None)


def _field(scan: "DecisionScan", module: Module, name: str) -> Iterator[tuple[ast.AST, Module]]:
    """What the code puts in `scenario.approve`, when a class of the project has such a field: `Scenario("refund", approve=True)`."""
    near = _leads_to(scan, module)
    for home in scan.repo.modules:
        for kind in home.classes.values() if home.path in near else []:
            order = [part.target.id for part in kind.body if isinstance(part, ast.AnnAssign) and isinstance(part.target, ast.Name)]
            for other, call in calls_of(scan, kind.name) if name in order else []:
                if scan._class_named(other, call.func)[0] is kind and (given := argument(call, order, name)) is not None:
                    yield given, other


def _answered(module: Module, node: ast.AST) -> bool:
    """Whether the code only gets here after something that may be a person's answer: `if answer == "y":`, or `if answer == "n": return` before it."""
    inner, current = node, module.parents.get(node)
    while current is not None:
        if isinstance(current, (ast.If, ast.IfExp, ast.While)) and inner is not current.test and not _only_what_it_is(current.test):
            return True
        if isinstance(current, ast.match_case):
            return True
        for block in (getattr(current, word, None) for word in ("body", "orelse", "finalbody")):
            if isinstance(block, list) and any(inner is part for part in block):
                before = block[:next(i for i, part in enumerate(block) if part is inner)]
                if any(isinstance(n, ast.Call) and dotted_name(n.func).split(".")[-1] in {"input", "ainput", "confirm", "prompt"} for part in before for n in ast.walk(part)):
                    return True
                if any(isinstance(part, ast.If) and part.body and isinstance(part.body[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break)) and not _only_what_it_is(part.test, True) and
                       SOUNDS_ASKED.search(ast.unparse(part.test)) for part in before):
                    return True
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return False
        inner, current = current, module.parents.get(current)  # type: ignore[assignment]
    return False


def _only_what_it_is(test: ast.AST, leaving: bool = False) -> bool:
    """`if request.type == "function_approval_request"` asks what kind of request it is, and `if auto_approve` what the settings are. Neither is a person's answer."""
    for part in test.values if isinstance(test, ast.BoolOp) else [test]:
        part = part.operand if isinstance(part, ast.UnaryOp) else part
        if leaving and isinstance(part, ast.Compare) and isinstance(part.ops[0], ast.IsNot):
            continue
        if isinstance(part, ast.Constant) or (isinstance(part, ast.Compare) and (isinstance(part.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) or (
                isinstance(part.ops[0], ast.Is) and isinstance(part.comparators[0], ast.Constant) and part.comparators[0].value is None))):
            continue
        names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(part) if isinstance(n, (ast.Attribute, ast.Name))}
        if any(ANSWERS.search(n) and "auto" not in n.lower() for n in names) or not any(n in {"type", "isinstance", "function_call"} or WAITING.search(n) for n in names):
            return False
    return True


def _used_by(scan: "DecisionScan", module: Module, node: ast.AST) -> set[str]:
    """The project's files that the code around `node` is about: what its own file uses, and what the files use that call it."""
    files, seen, todo = {module.path: module}, set(), [(module, node, 4)]
    while todo:
        home, at, hops = todo.pop()
        scope = scan.repo.scope(home, at)
        while scope is not None and hops:
            name = getattr(scope, "name", "")
            if id(scope) not in seen and name:
                seen.add(id(scope))
                for other, call in calls_of(scan, name):
                    known = scan.repo.function(other, call.func, call)
                    if known is not None and known.node is scope:
                        files[other.path] = other
                        todo.append((other, call, hops - 1))
            scope = scan.repo.scope(home, scope)
    return set().union(*(_leads_to(scan, home) for home in files.values()))


def _leads_to(scan: "DecisionScan", module: Module) -> set[str]:
    """The project's files that a file uses, directly or through others."""
    seen, todo = {module.path}, [module]
    while todo:
        here = todo.pop()
        for source in here.sources:
            other = scan.repo.find_module(source, here) or scan.repo.find_module(source.rpartition(".")[0], here)
            if other is not None and other.path not in seen:
                seen.add(other.path)
                todo.append(other)
    return seen


def settle(scan: "DecisionScan") -> None:
    """What can only be said once every file has been read."""
    settle_handovers(KIT, scan)
    _only_sometimes(scan)
    _unplaced_gates(scan)
    for graph in scan._maf_graphs:
        _pauses_in(scan, graph)
    answers = list(_says_yes_by_itself(scan)) if any(a.framework == MAF and a.type == "tool_call" for a in scan.actions) else []
    later = next((f"{m.path}:{n.lineno}" for m in scan.repo.modules if uses_it(m) for n in m.nodes if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Attribute) and t.attr == "approval_mode" and dotted_name(t.value) != "self" for t in n.targets) and not (
            isinstance(n.value, ast.Constant) and n.value.value in {None, "never_require"})), None)
    for action in scan.actions:
        if action.framework != MAF or action.type != "tool_call":
            continue
        if later and not action.node_fn and not any(c.construct == "approval" for c in [*action.checks, *(c for r in action.routes for c in r["checks"])]):
            action.checks.append(Check("framework", "loose", "approval_mode", later, complete=False,
                                       note=f"The code sets which tools pause for a person while it runs (`{later}`). Does that cover this?"))
        for route, check in [*((None, c) for c in action.checks), *((r, c) for r in action.routes for c in r["checks"])]:
            if check.name != "approval_mode" or not check.complete:
                continue
            places = {action.module.path} | {r["module"].path for r in action.routes if route is None or r is route}
            by_code = next((says for files, says in answers if files & places), None)
            if by_code is not None:
                check.complete, check.note = False, by_code
            elif any(_approves_by_itself(scan, layer, action.name) for r in action.routes if route is None or r is route for layer in r.get("layers", [])):
                check.complete, check.note = False, PAUSE_SOME


def _approves_by_itself(scan: "DecisionScan", layer: Layer, name: str) -> bool:
    """Whether `ToolApprovalMiddleware(auto_approval_rules=[...])` has a rule that can say yes for this tool."""
    if layer.kind != "approval" or not isinstance(layer.node, ast.Call):
        return False
    off = scan.repo.value(layer.home, keyword(layer.node, "disable_tool_auto_approval"))[0]
    if isinstance(off, ast.Constant) and off.value:
        return False
    for item, home in elements(scan, layer.home, keyword(layer.node, "auto_approval_rules")):
        own = dotted_name(item.func if isinstance(item, ast.Call) else item).split(".")[-1]
        if own.endswith("tools_auto_approval_rule"):  # the framework's own rules are about its own file and skill tools
            owner = dotted_name(item.func if isinstance(item, ast.Call) else item).split(".")[-2:-1]
            if "all_tools" in own and name in ITS_OWN and {"FileAccessProvider": "File access", "SkillsProvider": "Skills"}.get("".join(owner), name) == name:
                return True
            continue
        function = function_behind(scan, home, item)
        if function is None:
            return True
        given = [a.arg for a in function.node.args.args if a.arg not in {"self", "cls"}]
        if not isinstance(function.node.body, list) or any(Rule(scan, function, given[0] if given else "function_call").reaches(n) for n in ITS_OWN.get(name, [name])):
            return True
    return False


def _only_sometimes(scan: "DecisionScan") -> None:
    """A check given to one run with `agent.run(..., middleware=[...])` covers that run, not the others."""
    for agent in scan.made_agents.values():
        layers = agent.get("run_only") if agent["framework"] == MAF else None
        for tool in agent["tools"] if layers else []:
            if tool.type != "tool_call":
                continue
            for check in [*_gates(scan, layers, tool.name), *(c for layer in layers if (look := _check(scan, layer)) is not None and (c := look(tool.name)) is not None)]:
                check.complete, check.varies = False, check.source == "vsl"
                check.note = "We saw a VSL gate before this, in some of the runs. Is it in every run?" if check.source == "vsl" else check.note
                if check.source != "vsl":
                    check.construct = "loose"
                for route in tool.routes[:1]:
                    route["checks"].append(check)


def _unplaced_gates(scan: "DecisionScan") -> None:
    """A VSL gate we didn't see on any agent."""
    for module in scan.repo.modules:
        for node in module.nodes:
            if not isinstance(node, ast.Call) or not scan._is_vsl(module, node.func) or dotted_name(node.func).split(".")[-1] != "VSLFunctionMiddleware" or id(node) in scan._maf_placed:
                continue
            name = scan.repo.string(module, keyword(node, "function_name"))
            if name is None:
                continue
            attached = scan._used(module, node)
            for action in scan.actions:
                if action.type == "tool_call" and action.name == name:
                    for check in scan._gate(module, node.args[0] if node.args else keyword(node, "gate"), node):
                        if not attached:
                            check.complete, check.note = False, "A VSL gate is declared but never attached"
                        action.checks.append(check)


def _pauses_in(scan: "DecisionScan", graph: _Graph) -> None:
    """Put a step's pause in front of the steps and agents that come after it, if every way there goes through it."""
    pausing = {key: check for key, step in graph.steps.items() if (check := _pause_of(scan, step)) is not None}
    pausing |= {key: Check("framework", "approval", "request_info", f"{home.path}:{line}", note=PAUSE) for key, (home, line) in graph.waits.items()}
    ahead = pause_ahead(graph.edges, pausing) if pausing and graph.whole else {}
    after = {}  # the steps that can follow a pause, also when another way there has none
    for pause, check in pausing.items() if graph.whole else []:
        todo = [b for a, b in graph.edges if a == pause]
        while todo:
            step = todo.pop()
            if step not in after and step != pause:
                after[step] = check
                todo += [b for a, b in graph.edges if a == step]
    if graph.whole:
        scan.known_pauses |= {check.where for check in pausing.values()}
        scan.known_pauses |= {f"{f.module.path}:{n.lineno}" for step in graph.steps.values() for f in [*step.handlers, *step.answers]  # also when it asks again after an unclear answer
                              for n in own_nodes(f.node) if isinstance(n, ast.Call) and scan.repo.pauses(f.module, n)}
    for key, step in graph.steps.items():
        check = ahead.get(key)
        if check is None and key in after and key not in pausing:
            check = Check("framework", "approval", "request_info", after[key].where, complete=False, note=PAUSE_SOME)
        for action in step.actions:
            action.routes.append({"module": graph.module, "call": graph.root, "checks": [check] if check is not None else []})
    for key, call in graph.agents.items():
        check = ahead.get(key)
        if check is None:
            continue
        note = f"The workflow pauses for a person before this agent starts (`{check.where}`). Does that cover this?"
        for tool in reach(scan, call, set()):
            tool.checks.append(Check("framework", "loose", "request_info", check.where, complete=False, note=note))


__all__ = ["approve", "asks", "find_agents", "from_maf", "passes_on", "prepare", "read_agents", "read_workflows", "settle"]
