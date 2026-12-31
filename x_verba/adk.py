"""Google ADK: its agents, their tools, and the checks in front of them.

ADK differs from the other frameworks in three ways that matter here. A tool is
usually a plain function in `tools=[...]`, with nothing on the function itself to
mark it. `adk run` starts the agent, so there is often no call to run it in the
code. And a check on tools is a callback on the agent, not something on the tool.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from .decision_scan import (
    ADK, ANY_SQL, OUTSIDE, PAUSE, PAUSE_SOME, READ_VERBS, RUNS_CODE, WRITES, Action, Check, Function, Module, dotted_name, keyword, own_nodes, root_name, text_of,
    verb_effect, words,
)

if TYPE_CHECKING:
    from .decision_scan import DecisionScan

LLM_AGENTS = {"Agent", "LlmAgent"}
CODE_AGENTS = {"SequentialAgent", "ParallelAgent", "LoopAgent", "Workflow"}  # they run their agents in a fixed order: no model decides
READS = ("reads", "only reads", "")
SERVICE = ("unsure", "an outside service decides what they do", "")
GOOGLE = ("unsure", "a ready-made set of Google tools. Some of them can change things", "")
READY: dict[str, tuple[str, str, str]] = {  # tools ADK ships: effect, why, kind
    **dict.fromkeys(("google_search", "GoogleSearchTool", "GoogleSearchAgentTool", "url_context", "UrlContextTool", "load_web_page", "enterprise_web_search",
                     "EnterpriseWebSearchTool", "google_maps_grounding", "GoogleMapsGroundingTool", "load_memory", "preload_memory", "load_memory_tool",
                     "preload_memory_tool", "LoadMemoryTool", "PreloadMemoryTool", "load_artifacts", "load_artifacts_tool", "LoadArtifactsTool", "VertexAiSearchTool",
                     "DiscoveryEngineSearchTool", "VertexAiRagRetrieval", "FilesRetrieval", "LlamaIndexRetrieval", "VertexAiLoadProfilesTool", "BigtableToolset",
                     "SpannerToolset", "GoogleMapsToolset", "LoadMcpResourceTool"), READS),
    **dict.fromkeys(("get_user_choice", "get_user_choice_tool", "request_input"), ("asks", "asks a person", "")),
    "SkillToolset": ("reads", "only loads instructions", ""),
    "exit_loop": ("reads", "only ends the loop", ""),
    "built_in_code_execution": RUNS_CODE,
    "ExecuteBashTool": ("changes", "runs commands the model writes", "scope_escalation"),
    "EnvironmentToolset": ("changes", "runs commands and writes files", "scope_escalation"),
    "ComputerUseToolset": ("changes", "clicks and types on a computer", "external_side_effect"),
    "PubSubToolset": ("changes", "publishes messages", "external_side_effect"),
    **dict.fromkeys(("CalendarToolset", "GmailToolset", "YoutubeToolset", "SlidesToolset", "SheetsToolset", "DocsToolset", "GoogleApiToolset",
                     "GCSToolset", "GCSAdminToolset", "SpannerAdminToolset", "EventarcToolset"), GOOGLE),
}
EXECUTORS = {  # where `code_executor=` runs the code
    "BuiltInCodeExecutor": "in Google's sandbox", "VertexAiCodeExecutor": "in Google Cloud", "AgentEngineSandboxCodeExecutor": "in Google's sandbox",
    "ContainerCodeExecutor": "in a container", "GkeCodeExecutor": "in a container", "UnsafeLocalCodeExecutor": "on the computer the agent runs on",
}
MCP = {"McpToolset", "MCPToolset"}
WRAPS = {"FunctionTool", "LongRunningFunctionTool", "AuthenticatedFunctionTool", "GoogleTool"}


def from_adk(origin: str) -> bool:
    return origin == "google.adk" or origin.startswith("google.adk.")


def _made(scan: "DecisionScan", module: Module, call: ast.AST) -> str:
    """The ADK class a call creates, or nothing."""
    origin = scan.repo.origin(module, call.func) if isinstance(call, ast.Call) else ""
    return origin.split(".")[-1] if from_adk(origin) else ""


def _agent_class(scan: "DecisionScan", module: Module, node: Optional[ast.ClassDef], hops: int = 4) -> str:
    """The ADK agent a project class is built on."""
    for base in node.bases if node is not None and hops else []:
        origin = scan.repo.origin(module, base)
        if from_adk(origin):
            return origin.split(".")[-1]
        parent, home = scan._class_named(module, base)
        if parent is not None and parent is not node:
            found = _agent_class(scan, home, parent, hops - 1)
            if found:
                return found
    return ""


def _inside_class(module: Module, node: ast.AST) -> Optional[ast.ClassDef]:
    current = module.parents.get(node)
    while current is not None and not isinstance(current, ast.ClassDef):
        current = module.parents.get(current)
    return current


def _agent_kind(scan: "DecisionScan", module: Module, call: ast.Call) -> str:
    """`Agent(...)`, a project class built on it, or that class's own `super().__init__(...)`."""
    made = _made(scan, module, call)
    if made:
        return made if made in LLM_AGENTS | CODE_AGENTS else ""
    if isinstance(call.func, ast.Attribute) and call.func.attr == "__init__" and dotted_name(getattr(call.func.value, "func", None)) == "super":
        kind = _agent_class(scan, module, _inside_class(module, call))
    elif isinstance(call.func, (ast.Name, ast.Attribute)) and dotted_name(call.func).split(".")[-1][:1].isupper():
        kind = _agent_class(scan, *reversed(scan._class_named(module, call.func)))
    else:
        return ""
    if kind == "BaseAgent" and keyword(call, "tools") is not None:  # the project's own agent, which is given tools
        return "LlmAgent"
    return kind if kind in LLM_AGENTS | CODE_AGENTS else ""


def follow(scan: "DecisionScan", module: Module, node: Optional[ast.AST]) -> tuple[Optional[ast.AST], Module]:
    """The value behind a name, also when it is reached through a file: `booking.root_agent`."""
    value, home = scan.repo.value(module, node)
    if isinstance(value, ast.Attribute):
        place, _, name = scan.repo.origin(home, value).rpartition(".")
        other = scan.repo.find_module(place, home) if place else None
        if other is not None and other is not home:
            found, there = scan.repo.assigned(other, None, name)
            if found is not None:
                return scan.repo.value(there, found)
    return value, home


def _agent_calls(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 5) -> Iterator[ast.Call]:
    """The `Agent(...)` a name, a helper or a class of the project stands for."""
    node, module = follow(scan, module, node)
    if isinstance(node, ast.Await):
        node = node.value
    if not hops or not isinstance(node, ast.Call):
        return
    if id(node) in scan.adk_agents:
        yield node
        return
    function = scan.repo.function(module, node.func, node)
    if function is not None:
        for inner in own_nodes(function.node):
            if isinstance(inner, ast.Return) and inner.value is not None:
                yield from _agent_calls(scan, function.module, inner.value, hops - 1)
        return
    kind, home = scan._class_named(module, node.func)
    for inner in ast.walk(kind) if kind is not None else []:
        if id(inner) in scan.adk_agents:
            yield inner
            return


def _from_callers(scan: "DecisionScan", module: Module, name: ast.Name) -> Iterator[tuple[ast.AST, Module]]:
    """What the project passes in, when `name` is an argument of the function that makes the agent."""
    function = scan.repo.scope(module, name)
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    order = [a.arg for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs] if a.arg not in {"self", "cls"}]
    if name.id not in order:
        return
    owner = module.parents.get(function)
    called = owner.name if function.name == "__init__" and isinstance(owner, ast.ClassDef) else function.name
    for other in scan.repo.modules:
        for call in other.nodes:
            if isinstance(call, ast.Call) and dotted_name(call.func).split(".")[-1] == called:
                place = order.index(name.id)
                passed = keyword(call, name.id) or (call.args[place] if place < len(call.args) else None)
                if passed is not None and not (isinstance(passed, ast.Name) and scan.repo.scope(other, call) is function):
                    yield passed, other


def _elements(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 3) -> Iterator[tuple[ast.AST, Module]]:
    """What a `tools=` or `sub_agents=` setting holds, one by one."""
    if node is None:
        return
    value, home = follow(scan, module, node)
    if isinstance(value, ast.Name):
        given = list(_from_callers(scan, home, value)) if hops else []
        for passed, where in given:
            yield from _elements(scan, where, passed, hops - 1)
        if not given:
            yield value, home  # we can't see what it holds, and we say so
        return
    if isinstance(value, ast.ListComp):  # [FunctionTool(f) for f in FUNCTIONS]
        for each in value.generators[:1]:
            yield from _elements(scan, home, each.iter, hops)
        return
    if isinstance(value, ast.IfExp):
        yield from _elements(scan, home, value.body, hops)
        yield from _elements(scan, home, value.orelse, hops)
        return
    if isinstance(value, ast.BoolOp):  # tools or []
        for part in value.values:
            yield from _elements(scan, home, part, hops)
        return
    for element, where in [*scan.repo.items(home, value), *scan.repo.added(module, node)]:
        if isinstance(element, ast.IfExp):
            yield from ((e, where) for e in (element.body, element.orelse))
        else:
            yield element, where


def _nodes(scan: "DecisionScan", module: Module, edges: Optional[ast.AST], hops: int = 8) -> Iterator[tuple[ast.AST, Module]]:
    """Every step named in `Workflow(edges=[("START", check, {"ok": pay, "no": refuse})])`."""
    value, home = follow(scan, module, edges) if edges is not None else (None, module)
    if value is None or not hops:
        return
    if isinstance(value, (ast.List, ast.Tuple, ast.Dict)):
        for part in value.values if isinstance(value, ast.Dict) else value.elts:
            yield from _nodes(scan, home, part.value if isinstance(part, ast.Starred) else part, hops - 1)
    elif not isinstance(value, ast.Constant):
        if isinstance(edges, (ast.Name, ast.Attribute)) and scan.repo.function(module, edges, edges) is not None:
            value, home = edges, module
        yield value, home


def added_later(scan: "DecisionScan", module: Module, agent: ast.Call, attribute: str, variable: str) -> Iterator[tuple[ast.AST, Module]]:
    """`agent.tools.append(x)`, once the agent is made."""
    if variable:
        place = ast.copy_location(ast.Attribute(ast.copy_location(ast.Name(variable, ast.Load()), agent), attribute, ast.Load()), agent)
        module.parents[place] = module.parents.get(agent)
        yield from scan.repo.added(module, place)


def _returned(scan: "DecisionScan", function: Function, hops: int) -> list[Action]:
    """The tools a function of the project gives back."""
    found: list[Action] = []
    for inner in own_nodes(function.node):
        if isinstance(inner, ast.Return) and inner.value is not None:
            for element, home in _elements(scan, function.module, inner.value):
                found += _tool(scan, home, element, hops - 1)
    return list({id(t): t for t in found}.values())


# ---- tools -------------------------------------------------------------------------------------


def _by_filter(scan: "DecisionScan", module: Module, call: ast.Call, server: str) -> list[Action]:
    """A set of tools narrowed to the ones named in `tool_filter`."""
    found = []
    for item, home in _elements(scan, module, keyword(call, "tool_filter")):
        name = scan.repo.string(home, item)
        if name:
            tool = scan._judged(name, module, call.lineno, ADK)
            last = words(name)[-1]
            if tool.effect == "unsure" and last in {"get", "list", "query", "search", "read"} | READ_VERBS:  # calendar_events_list
                tool.effect, tool.why = "reads", "only reads"
            elif tool.effect == "unsure":
                changes = verb_effect(name) == "changes" or verb_effect(last) == "changes" or last == "patch"
                tool.why = f"its name suggests it changes something, and {server}" if changes else server
            found.append(tool)
    return found


def _ready_made(scan: "DecisionScan", module: Module, node: ast.AST, name: str) -> list[Action]:
    """A tool or a set of tools that ADK ships."""
    call = node if isinstance(node, ast.Call) else None
    line = node.lineno
    if name in WRAPS and call:
        inner = keyword(call, "func") or (call.args[0] if call.args else None)
        tools = _tool(scan, module, inner) if inner is not None else []
        for tool in tools:
            if tool.type == "tool_call" and not any(c.name == "needs_approval" for c in tool.checks):
                scan._approval(tool, keyword(call, "require_confirmation"), None, module)
        return tools
    if name == "AgentTool" and call:
        return [_handover(scan, module, keyword(call, "agent") or (call.args[0] if call.args else None), line)]
    if name in {"ExampleTool", "SetModelResponseTool"}:
        return []  # they shape the answer, and do nothing
    if name in MCP:
        tools = _by_filter(scan, module, call, "an outside server runs it") if call else []
        tools = tools or [scan._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, line, ADK)]
    elif name in {"LangchainTool", "CrewaiTool"} and call:
        inner, home = scan.repo.value(module, keyword(call, "tool") or (call.args[0] if call.args else None))
        origin = scan.repo.origin(home, inner.func) if isinstance(inner, ast.Call) else ""
        label = scan.repo.string(module, keyword(call, "name")) or origin.split(".")[-1] or dotted_name(inner).split(".")[-1] or name
        given = next((tools[origin.split(".")[-1]] for start, tools in OUTSIDE.items() if origin.startswith(start) and origin.split(".")[-1] in tools), None)
        tools = [scan._outside(label, given, module, line, ADK) if given else scan._judged(label, module, line, ADK)]
    elif name == "SkillToolset" and call:
        runner, home = scan.repo.value(module, keyword(call, "code_executor", "environment"))
        where = EXECUTORS.get(_made(scan, home, runner), "") if runner is not None else ""
        given = (SERVICE if keyword(call, "registry") is not None else READY[name]) if runner is None or isinstance(runner, ast.Constant) else (
            "changes", f"runs the scripts that come with a skill{', ' if where else ''}{where}", "scope_escalation")
        tools = [scan._outside(name, given, module, line, ADK)]
        return tools + [t for each, there in _elements(scan, module, keyword(call, "additional_tools")) for t in _tool(scan, there, each)]
    elif name == "BigQueryToolset":
        writes = any(isinstance(n, ast.Attribute) and n.attr == "ALLOWED" and dotted_name(n).endswith("WriteMode.ALLOWED") for m in scan.repo.modules for n in m.nodes)
        tools = [scan._outside("BigQuery tools", ANY_SQL if writes else ("reads", "only reads, unless `write_mode` allows more", ""), module, line, ADK)]
    else:
        given = READY.get(name) or (SERVICE if name.endswith("Toolset") else ("unsure", "a ready-made tool we don't know", ""))
        tools = _by_filter(scan, module, call, "a Google service runs it") if call and given is GOOGLE else []
        tools = tools or [scan._outside(name, given, module, line, ADK)]
        if name == "ExecuteBashTool" and not tools[0].checks:
            tools[0].checks.append(Check("framework", "approval", "ExecuteBashTool", f"{module.path}:{line}", note=PAUSE))
    for tool in tools:
        if call and not tool.checks:
            scan._approval(tool, keyword(call, "require_confirmation"), None, module)
    return tools


def _tool(scan: "DecisionScan", module: Module, element: ast.AST, hops: int = 4) -> list[Action]:
    """One entry of `tools=[...]`. Always gives something back: leaving it out would look like there is nothing there."""
    if isinstance(element, ast.Constant) or not hops:
        return []
    origin = scan.repo.origin(module, element.func if isinstance(element, ast.Call) else element)
    if from_adk(origin):
        return _ready_made(scan, module, element, origin.split(".")[-1])
    function = scan.repo.function(module, element, element) if isinstance(element, (ast.Name, ast.Attribute)) else None
    if function is not None:
        return [scan._add_tool(function.name, function.module, function.node.lineno, ADK, function)]
    value, home = follow(scan, module, element)
    if isinstance(value, ast.Await):
        value = value.value
    if value is not element and value is not None:
        return _tool(scan, home, value, hops - 1)
    if isinstance(element, ast.Call):
        if dotted_name(element.func).split(".")[-1] == "partial" and element.args:
            return _tool(scan, module, element.args[0], hops - 1)
        if next(_agent_calls(scan, module, element), None) is not None or _agent_kind(scan, module, element):
            return [_handover(scan, module, element, element.lineno)]
        kind, there = scan._class_named(module, element.func)
        made = scan.repo.function(module, element.func, element)
        inner = keyword(element, "func") or (element.args[0] if element.args else None)
        if (kind is not None or made is not None) and inner is not None and scan.repo.function(module, inner, element) is not None:
            return _tool(scan, module, inner, hops - 1)  # traced(issue_refund), OurTool(func=issue_refund)
        if kind is not None and id(kind) in scan.tools:
            return [scan.tools[id(kind)]]
        if _agent_class(scan, there, kind).endswith("Toolset"):
            made = there.functions.get(f"{kind.name}.get_tools")
        if made is not None:
            label, before = kind.name if kind is not None else made.name, len(scan.actions)
            found = _returned(scan, made, hops)
            if found and not all(t.name.startswith("Tools ") for t in found):
                return found
            del scan.actions[before:]  # nothing we can name: one line that names the project's own code says more
            return [scan._outside(f"Tools from {label}", ("unsure", "this project makes them while it runs", ""), module, element.lineno, ADK)]
        found = scan._listed(module, ast.List([element], ast.Load()), ADK, True)
        if found:
            return found
        label = dotted_name(element.func).split(".")[-1] or getattr(element.func, "attr", "") or "a service"
        return [scan._outside(f"Tools from {label}", ("unsure", "they come from outside this project", ""), module, element.lineno, ADK)]
    if isinstance(element, ast.Lambda):
        return [scan._outside("unnamed tool", ("unsure", "it has no name we can show", ""), module, element.lineno, ADK)]
    label = dotted_name(element).split(".")[-1]
    if not label:
        return []
    inside = scan.repo.scope(module, element)
    if isinstance(element, ast.Name) and inside is not None and any(isinstance(a, ast.arg) and a.arg == label for a in ast.walk(inside)):
        return [scan._outside(f"Tools passed in as {label}", ("unsure", "they are chosen while the program runs", ""), module, element.lineno, ADK)]
    tool = scan._judged(label, module, element.lineno, ADK)
    if tool.effect == "unsure":
        tool.why = "its name suggests it changes something, but we couldn't find its code" if verb_effect(label) == "changes" else "we couldn't find its code"
    return [tool]


def read_tool_class(scan: "DecisionScan", module: Module, node: ast.ClassDef, action: Action) -> None:
    """A tool written as a class: its name is given to `super().__init__`, and its input arrives as `args`."""
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "__init__":
            action.name = scan.repo.string(module, keyword(call, "name")) or action.name
    if action.function is None:
        return
    keys: list[str] = []
    for item in own_nodes(action.function.node):
        key = None
        if isinstance(item, ast.Subscript) and dotted_name(item.value) in {"args", "tool_args"} and isinstance(item.ctx, ast.Load):
            key = text_of(item.slice)
        elif isinstance(item, ast.Call) and dotted_name(item.func) in {"args.get", "tool_args.get"} and item.args:
            key = text_of(item.args[0])
        if key and key not in keys:
            keys.append(key)
    action.params = keys


# ---- agents ------------------------------------------------------------------------------------


def _handover(scan: "DecisionScan", module: Module, target: Optional[ast.AST], line: int) -> Action:
    action = Action("transfer_to_agent", "handover", module, line, ADK, target=dotted_name(target))
    scan.adk_handovers.append((action, module, target))
    scan.actions.append(action)
    return action


def find_agents(scan: "DecisionScan", module: Module) -> None:
    """First look: note every agent, so a later file can refer to one in an earlier file and the other way round."""
    for node in module.nodes:
        if isinstance(node, ast.Call):
            kind = _agent_kind(scan, module, node)
            if kind:
                owner = _inside_class(module, node) if dotted_name(node.func).endswith("__init__") else None
                variable = scan._target(module, node)
                label = scan.repo.string(module, keyword(node, "name")) or variable or (owner.name if owner else "") or "agent"
                scan.adk_agents[id(node)] = {"kind": kind, "label": label, "variable": variable, "module": module, "call": node, "tools": [], "next": []}


def read_agents(scan: "DecisionScan", module: Module) -> None:
    for agent in [a for a in scan.adk_agents.values() if a["module"] is module]:
        call, variable = agent["call"], agent["variable"]
        inner = [*_elements(scan, module, keyword(call, "sub_agents")), *added_later(scan, module, call, "sub_agents", variable)]
        if agent["kind"] == "Workflow":
            inner = list(_nodes(scan, module, keyword(call, "edges")))
        agent["next"] = inner
        if agent["kind"] in CODE_AGENTS:
            continue
        for target, home in inner:
            _handover(scan, home, target, getattr(target, "lineno", call.lineno))
        given = keyword(call, "tools")
        tools: list[Action] = []
        for element, home in [*_elements(scan, module, given), *added_later(scan, module, call, "tools", variable)]:
            tools += _tool(scan, home, element)
        if not tools and given is not None and not isinstance(given, (ast.List, ast.Constant)):  # filled in somewhere we didn't follow
            label = dotted_name(given.func if isinstance(given, ast.Call) else given).split(".")[-1] or "a list"
            tools.append(scan._outside(f"Tools in {label}", ("unsure", "they are added while the program runs", ""), module, given.lineno, ADK))
        tools = [t for t in {id(t): t for t in tools}.values()]
        runners = _executor(scan, module, call)
        scan.adk_runners |= {id(t) for t in runners}
        agent["tools"] = tools + runners
        callbacks = _callbacks(scan, module, call, "before_tool_callback", variable)
        checks = [_callback_check(scan, home, node) for node, home in callbacks]
        for tool in tools:
            if tool.type != "tool_call":
                continue
            tool.agent_var = tool.agent_var or variable
            covered = [check for look in checks if (check := look(tool.name)) is not None]
            tool.routes.append({"module": module, "call": call, "checks": covered, "callbacks": [node for node, _ in callbacks]})
        scan.adk_callbacks |= {id(node) for node, _ in callbacks}
        for word, looks_at in (("before_model_callback", "what goes to the model"), ("before_agent_callback", "whether the agent starts")):
            if any((f := _callback_function(scan, home, node)) is not None and _can_stop(f) for node, home in _callbacks(scan, module, call, word, variable)):
                scan.guardrails.setdefault((f"ADK `{word}`", looks_at), []).append(f"`{module.path}:{call.lineno}`")
        scan.actions.append(Action("LlmAgent", "ai_call", module, call.lineno, ADK, effect="ai", why="calls the model", call=call, display=agent["label"]))


def read_steps(scan: "DecisionScan", module: Module) -> None:
    """The steps the project's own code carries out: functions in a `Workflow`, and agents written as a class."""
    for agent in [a for a in scan.adk_agents.values() if a["module"] is module and a["kind"] == "Workflow"]:
        for node, home in agent["next"]:
            if isinstance(node, ast.Call):  # node(pay, ...), FunctionNode(func=pay)
                if id(node) in scan.adk_agents:
                    continue
                node = keyword(node, "func", "node_like") or (node.args[0] if node.args else node)
            function = scan.repo.function(home, node, node)
            if function is None or next(_agent_calls(scan, home, node), None) is not None:
                continue
            known = next((a for a in scan.actions if a.function is not None and a.function.node is function.node), None)
            agent["tools"].append(known or scan._step(function.name, {"fn": function, "gates": [], "line": function.node.lineno, "tool": False}, home, [], ADK))
    given_tools = {id(scan._class_named(a["module"], a["call"].func)[0]) for a in scan.adk_agents.values() if a["kind"] == "LlmAgent"}
    for name, node in module.classes.items():
        function = module.functions.get(f"{name}._run_async_impl")
        if function is None or id(node) in given_tools or _agent_class(scan, module, node) != "BaseAgent":
            continue
        starts_others = any(isinstance(n, ast.Attribute) and n.attr == "run_async" for n in own_nodes(function.node))
        if any(e.strong for e in scan.effects.of(function)) or not starts_others:
            scan._step(name, {"fn": function, "gates": [], "line": node.lineno, "tool": False}, module, [], ADK)


def _executor(scan: "DecisionScan", module: Module, call: ast.Call) -> list[Action]:
    given, home = scan.repo.value(module, keyword(call, "code_executor"))
    if not isinstance(given, ast.Call):
        return []
    made = _made(scan, home, given)
    where = EXECUTORS.get(made, "")
    return [scan._outside(made or "code executor", ("changes", f"runs code the model writes{', ' if where else ''}{where}", "scope_escalation"), home, given.lineno, ADK)]


def _reach(scan: "DecisionScan", call: Optional[ast.Call], seen: set[int]) -> Iterator[Action]:
    """The tools an agent can use, and those of the agents it can start in turn."""
    if call is None or id(call) in seen:
        return
    seen.add(id(call))
    agent = scan.adk_agents[id(call)]
    yield from (t for t in agent["tools"] if t.type == "tool_call")
    targets = [*agent["next"], *((node, home) for action, home, node in scan.adk_handovers if action in agent["tools"])]
    for node, home in targets:
        for inner in _agent_calls(scan, home, node):
            yield from _reach(scan, inner, seen)


def settle(scan: "DecisionScan") -> None:
    """What can only be said once every file has been read."""
    for action, module, target in scan.adk_handovers:
        call = next(_agent_calls(scan, module, target), None)
        made, there = follow(scan, module, target)
        named = scan.repo.string(there, keyword(made, "name")) if isinstance(made, ast.Call) else None
        label = scan.adk_agents[id(call)]["label"] if call is not None else named or dotted_name(target).split(".")[-1] or "another agent"
        plain = " ".join(words(label)) or "another agent"
        action.name, action.display = "transfer_to_" + "_".join(words(label)), f"Hand over to {plain}"
        if call is None and _made(scan, there, made) in {"RemoteA2aAgent", "ManagedAgent"}:
            action.effect, action.why = "unsure", "that agent runs somewhere else, so we couldn't read it"
        elif call is None:
            action.effect, action.why = "unsure", "we couldn't find the agent it hands over to"
        elif any(t.effect == "changes" for t in _reach(scan, call, set())):
            action.effect, action.why = "changes", f"{plain} can change things"
        else:
            action.effect, action.why = "unsure", f"we saw nothing that {plain} changes"
    scan._confirms = any(isinstance(n, ast.Attribute) and n.attr == "request_confirmation" for m in scan.repo.modules for n in m.nodes)
    plugins = [c for module in scan.repo.modules for c in _plugin_checks(scan, module)]
    _workflow_pauses(scan)
    for action in scan.actions:
        if action.framework != ADK or action.type != "tool_call":
            continue
        if id(action) not in scan.adk_runners and not action.node_fn:  # ADK runs these checks in front of the tools the model calls, and nothing else
            action.checks += [check for look in plugins if (check := look(action.name)) is not None]
        if action.function is not None:
            asked = _asks_first(scan, action.function)
            if asked:
                line, always = asked
                action.checks.append(Check("framework", "approval", "request_confirmation", f"{action.function.module.path}:{line}", complete=always,
                                           note=PAUSE if always else PAUSE_SOME))


# ---- checks ------------------------------------------------------------------------------------


def _callbacks(scan: "DecisionScan", module: Module, call: ast.Call, word: str, variable: str) -> list[tuple[ast.AST, Module]]:
    """The functions given as a callback, on the agent or set on it afterwards."""
    given = [keyword(call, word)]
    if variable:
        given += [names[f"{variable}.{word}"] for names in module.assigns.values() if f"{variable}.{word}" in names]
    found = []
    for node in given:
        if node is None or (isinstance(node, ast.Constant) and node.value is None):
            continue
        value, home = scan.repo.value(module, node)
        for item, where in scan.repo.items(home, value) if isinstance(value, (ast.List, ast.Tuple)) else [(value, home)]:
            found.append(scan.repo.value(where, item))
    return found


def _callback_function(scan: "DecisionScan", module: Module, node: ast.AST) -> Optional[Function]:
    if isinstance(node, (ast.Name, ast.Attribute)):
        found = scan.repo.function(module, node, node)
        if found is None and isinstance(node, ast.Attribute):  # guard.check, on an object of the project's own
            kind, home = scan.repo.class_of(module, node.value)
            found = home.functions.get(f"{kind.name}.{node.attr}") if kind is not None else None
        return found
    if isinstance(node, ast.Call):  # block_over(500), or an object that can be called
        made = scan.repo.function(module, node.func, node)
        if made is not None:
            inner = [n for n in own_nodes(made.node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            return Function(inner[0].name, inner[0], made.module) if inner else made
        kind, home = scan._class_named(module, node.func)
        if kind is not None:
            return home.functions.get(f"{kind.name}.__call__")
    return None


def _can_stop(function: Function) -> bool:
    """Whether it can answer in place of the tool or the model. A callback that only logs always gives back nothing."""
    return any(isinstance(n, ast.Raise) or (isinstance(n, ast.Return) and n.value is not None and not (isinstance(n.value, ast.Constant) and n.value.value is None))
               for n in own_nodes(function.node))


class _Callback:
    """A `before_tool_callback`, read for one tool at a time: `if tool.name == "status": return None` lets that tool through, and no other."""

    OTHER = "\0"  # stands for any tool the callback doesn't name

    def __init__(self, scan: "DecisionScan", function: Function):
        self.scan, self.function, given = scan, function, function.node.args
        first = [a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs] if a.arg not in {"self", "cls"}]
        tool = "tool" if "tool" in first else first[0] if first else "tool"
        self.local = function.module.assigns.get(function.node, {})
        self.same = {f"{tool}.name"} | {n for n, v in self.local.items() if dotted_name(v) == f"{tool}.name" or (
            isinstance(v, ast.Call) and any(dotted_name(x) == f"{tool}.name" or text_of(x) == "name" for x in v.args))}
        self.named: set[str] = set()
        for node in own_nodes(function.node):
            if isinstance(node, ast.Compare):
                for side in [node.left, *node.comparators] if any(dotted_name(s) in self.same for s in [node.left, *node.comparators]) else []:
                    self.named |= self._listed(side)[0] if dotted_name(side) not in self.same else set()

    def _listed(self, node: ast.AST) -> tuple[set[str], bool]:
        """The names in `"refund"`, `{"refund", "pay"}` or `RISKY`, and whether those are all of them."""
        scan, module = self.scan, self.function.module
        one = scan.repo.string(module, node)
        if one is not None:
            return {one}, True
        table, home = scan.repo.value(module, node)
        if isinstance(table, ast.Call) and dotted_name(table.func) in {"set", "frozenset", "list", "tuple"} and len(table.args) == 1:
            table, home = scan.repo.value(home, table.args[0])
        if not isinstance(table, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
            return set(), False
        keys = [(k, home) for k in table.keys] if isinstance(table, ast.Dict) else list(scan.repo.items(home, table))
        found = [scan.repo.string(where, k) if k is not None else None for k, where in keys]
        return {n for n in found if n}, None not in found

    def means(self, test: ast.AST, name: str, hops: int = 4) -> Optional[bool]:
        """What a test comes to for this tool, or None if something else decides it."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self.means(test.operand, name, hops)
            return None if inner is None else not inner
        if isinstance(test, ast.BoolOp):
            parts, settles = [self.means(part, name, hops) for part in test.values], isinstance(test.op, ast.Or)
            return settles if settles in parts else None if None in parts else not settles
        if isinstance(test, ast.Name) and hops and test.id in self.local:
            return self.means(self.local[test.id], name, hops - 1)
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and dotted_name(test.func.value) in self.same and len(test.args) == 1:
            part = text_of(test.args[0])
            return None if part is None or test.func.attr not in {"startswith", "endswith"} else getattr(name, test.func.attr)(part)
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return None
        left, right, how = test.left, test.comparators[0], test.ops[0]
        if dotted_name(right) in self.same and isinstance(how, (ast.In, ast.NotIn)):  # "delete" in tool.name
            part = text_of(left)
            return None if part is None else (part in name) == isinstance(how, ast.In)
        if not {dotted_name(left), dotted_name(right)} & self.same or not isinstance(how, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
            return None
        names, all_of_them = self._listed(right if dotted_name(left) in self.same else left)
        if name not in names and not all_of_them:
            return None
        return (name in names) == isinstance(how, (ast.Eq, ast.In))

    def reaches(self, name: str, line: Optional[int] = None) -> bool:
        """Whether it can stop this tool or, with `line`, whether it can get to that line."""
        def answers(value: Optional[ast.AST]) -> bool:
            if isinstance(value, ast.IfExp):
                known = self.means(value.test, name)
                return any(answers(part) for part, taken in ((value.body, True), (value.orelse, False)) if known is None or known is taken)
            return value is not None and not (isinstance(value, ast.Constant) and value.value is None)

        def there(part: ast.AST) -> bool:
            if line is not None:
                return any(getattr(n, "lineno", 0) == line for n in ast.walk(part))
            return isinstance(part, ast.Raise) or (isinstance(part, ast.Return) and answers(part.value))

        def walk(body: list[Any]) -> tuple[bool, bool]:
            """Whether these lines get there, and whether the code goes on after them."""
            got = False
            for part in body:
                if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(part, ast.If):
                    known = self.means(part.test, name)
                    ways = [walk(lines) for lines, taken in ((part.body, True), (part.orelse, False)) if known is None or known is taken]
                    got, on = got or there(part.test) or any(w[0] for w in ways), any(w[1] for w in ways)
                elif isinstance(part, ast.Try):
                    ways = [walk([*part.body, *part.orelse]), *(walk(h.body) for h in part.handlers)]
                    last = walk(part.finalbody)
                    got, on = got or last[0] or any(w[0] for w in ways), last[1] and any(w[1] for w in ways)
                elif isinstance(part, (ast.With, ast.AsyncWith)):
                    inner = walk(part.body)
                    got, on = got or inner[0] or any(there(i) for i in part.items), inner[1]
                elif isinstance(part, (ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    inside = [c.body for c in part.cases] if isinstance(part, ast.Match) else [part.body, part.orelse]
                    got, on = got or any(walk(lines)[0] for lines in inside), True
                else:
                    got, on = got or there(part), not isinstance(part, (ast.Return, ast.Raise))
                if not on:
                    return got, False
            return got, True

        return isinstance(self.function.node.body, list) and walk(self.function.node.body)[0]

    def passes_over(self) -> list[str]:
        """The tools it names only to let them through."""
        return sorted(n for n in self.named if not self.reaches(n)) if self.reaches(self.OTHER) else []

    def stops(self, name: str, who: str) -> Optional[str]:
        """What to say about it in front of this tool, or None if it can't stop it."""
        if not self.reaches(name):
            return None
        if not self.reaches(self.OTHER):
            return f"{who} runs before it, and can stop it"
        skipped = [f"`{n}`" for n in self.passes_over()]
        but = f" but {' and '.join(skipped)}" if 0 < len(skipped) < 3 else f" but the {len(skipped)} it skips" if skipped else ""
        return f"{who} runs before every tool{but}, and can stop it. We can't tell what it checks"


def _callback_check(scan: "DecisionScan", module: Module, node: ast.AST) -> Callable[[str], Optional[Check]]:
    """The check a `before_tool_callback` makes in front of the tool with a given name."""
    if isinstance(node, ast.Call) and scan._is_vsl(module, node.func):
        return lambda name: None  # read with the other VSL gates
    function = _callback_function(scan, module, node)
    if function is None:
        called = dotted_name(node.func if isinstance(node, ast.Call) else node).split(".")[-1]
        unread = Check("own", "loose", "before_tool_callback", f"{module.path}:{getattr(node, 'lineno', 0)}",
                       note=f"{f'`{called}`' if called else 'A callback'} runs before every tool. We couldn't read what it checks")
        return lambda name: unread
    callback, where = _Callback(scan, function), f"{function.module.path}:{function.node.lineno}"

    def look(name: str) -> Optional[Check]:
        asked = _asks_first(scan, function, callback=callback, name=name)
        if asked and callback.reaches(name, asked[0]):
            singled = not callback.reaches(callback.OTHER, asked[0])
            note = f"We saw a pause before this, in `{function.name}`" + (". Can it be skipped?" if asked[1] else ", when its own rule asks for it. Does the rule cover every case?"
                                                                      if singled else ", and code that can skip it. Do you know when it does?")
            return Check("framework", "approval", "request_confirmation", where, complete=asked[1] or singled, note=note)
        note = callback.stops(name, f"`{function.name}`")
        return Check("own", "hook", "before_tool_callback", where, note=note) if note else None

    return look


def _plugin_checks(scan: "DecisionScan", module: Module) -> Iterator[Callable[[str], Optional[Check]]]:
    """A plugin of the project's own covers every agent that runs in the app."""
    for node in module.nodes:
        if not isinstance(node, ast.Call) or keyword(node, "plugins") is None:
            continue
        for item, home in _elements(scan, module, keyword(node, "plugins")):
            made, there = scan.repo.value(home, item)
            kind, where = scan._class_named(there, made.func) if isinstance(made, ast.Call) else (None, there)
            function = where.functions.get(f"{kind.name}.before_tool_callback") if kind is not None else None
            if function is not None and _can_stop(function):
                def look(name: str, callback: _Callback = _Callback(scan, function), who: str = f"The plugin `{kind.name}`", at: str = f"{where.path}:{function.node.lineno}") -> Optional[Check]:
                    note = callback.stops(name, who)
                    return Check("own", "hook", "before_tool_callback", at, note=note) if note else None
                yield look


def _workflow_edges(scan: "DecisionScan", module: Module, edges: Optional[ast.AST]) -> Optional[list[tuple[Any, Any]]]:
    """Which step leads to which in `Workflow(edges=[("START", check, {"ok": pay, "no": refuse})])`, or None if we can't read all of them."""
    def step(node: ast.AST, home: Module) -> Any:
        if text_of(node) == "START" or scan.repo.origin(home, node).endswith(".START"):
            return "START"
        found, there = node, home
        for _ in range(4):
            if isinstance(found, ast.Call) and id(found) not in scan.adk_agents and (inner := keyword(found, "func", "node_like") or (found.args[0] if found.args else None)) is not None:
                found = inner  # node(pay), FunctionNode(func=pay)
            function = scan.repo.function(there, found, found) if isinstance(found, (ast.Name, ast.Attribute)) else None
            if function is not None:
                return id(function.node)
            value, there = follow(scan, there, found)
            if value is None or value is found:
                break
            found = value
        return id(next(_agent_calls(scan, home, node), None) or found)

    def spread(node: ast.AST, home: Module) -> Optional[list[Any]]:
        value, there = (node, home) if scan.repo.function(home, node, node) is not None else follow(scan, home, node)
        if not isinstance(value, (ast.Tuple, ast.List, ast.Dict)):
            return [step(node, home)] if value is not None else None
        parts = value.values if isinstance(value, ast.Dict) else value.elts
        inner = [None if isinstance(p, ast.Starred) else spread(p, there) for p in parts]
        return None if None in inner or (isinstance(value, ast.Dict) and None in value.keys) else [s for part in inner for s in part]

    given, home = follow(scan, module, edges) if edges is not None else (None, module)
    if not isinstance(given, (ast.List, ast.Tuple)):
        return None
    found: list[tuple[Any, Any]] = []
    for item in given.elts:
        chain, there = follow(scan, home, item)
        if isinstance(chain, ast.Call) and dotted_name(chain.func).split(".")[-1] == "Edge":
            ends = [keyword(chain, "from_node"), keyword(chain, "to_node")]
        elif isinstance(chain, ast.Tuple):
            ends = chain.elts
        else:
            return None
        steps = [spread(end, there) if end is not None and not isinstance(end, ast.Starred) else None for end in ends]
        if None in steps:
            return None
        found += [(a, b) for before, after in zip(steps, steps[1:]) for a in before for b in after]
    return found


def _workflow_pauses(scan: "DecisionScan") -> None:
    """`(review, ask_a_person, pay)`: the steps after a pause. It counts only if every way to the step goes through one."""
    workflows = [a for a in scan.adk_agents.values() if a["kind"] == "Workflow"]
    by_itself = {id(f.node) for m in scan.repo.modules for n in m.nodes if workflows and isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run_node" and n.args
                 for f in [scan.repo.function(m, n.args[0], n)] if f is not None}  # ctx.run_node(pay): started from code, whatever the edges say
    for agent in workflows:
        steps = {id(a.function.node): a for a in agent["tools"] if a.function is not None}
        pausing = {key: scan._pause_check(a.function, line, a.function.module, line, leaving=True) for key, a in steps.items() if (line := scan._pauses(a.function))}
        edges = _workflow_edges(scan, agent["module"], keyword(agent["call"], "edges")) if pausing else None
        if edges is None:
            continue
        ahead: dict[Any, Optional[Check]] = {}  # the pause every way to a step goes through, as far as we have followed them
        for _ in range(len({end for edge in edges for end in edge}) + 1):
            for target in {b for _, b in edges}:
                ways = [pausing.get(a) or (None if a == "START" or not any(b == a for _, b in edges) else ahead.get(a, "not yet")) for a, b in edges if b == target and a != target]
                ways = [w for w in ways if w != "not yet"]
                if ways:
                    ahead[target] = None if None in ways else min(ways, key=lambda c: c.complete)
        for key, action in steps.items():
            check = ahead.get(key)
            if check is not None and key not in by_itself:
                if action.node_fn:
                    action.checks.append(check)
                else:  # a tool the model can call too: this is only one of the ways to it
                    action.routes.append({"module": agent["module"], "call": agent["call"], "checks": [check]})


REFUSES = re.compile(r"error|invalid|fail|reject|den(y|ied)|declin|refus|cannot|can't|\bnot\b|not_|\bno\b|missing|unknown|unauthori|forbidden|exceed|unable|unsupported|\bmust\b|required", re.I)


def _refuses(value: Optional[ast.AST]) -> bool:
    """`return {"error": "No such order"}`: the tool gave up, so there was nothing to ask about."""
    if value is None or (isinstance(value, ast.Constant) and not value.value):
        return True
    keys: set[int] = set()
    for node in ast.walk(value):
        if isinstance(node, ast.Dict):
            for key, given in zip(node.keys, node.values):
                keys.add(id(key))
                empty = isinstance(given, ast.Constant) and not given.value
                if (isinstance(given, ast.Constant) and given.value is False) or (REFUSES.search(text_of(key) or "") and not empty):
                    return True  # {"success": False}, {"error": reason}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in keys and REFUSES.search(node.value):
            return True
        elif isinstance(node, (ast.Name, ast.Attribute)) and REFUSES.search(node.id if isinstance(node, ast.Name) else node.attr):
            return True
    return False


def _left_without_asking(scan: "DecisionScan", function: Function, way_out: ast.If) -> bool:
    """`if days <= 2: return {"status": "ok"}` before the tool asks: whether it did, or granted, something that nobody was asked about."""
    value = way_out.body[-1].value
    acts = lambda f: any(e.strong or e.kind == "http" for e in scan.effects.of(f))  # noqa: E731
    if any(isinstance(n, ast.Call) for n in ast.walk(ast.Module(way_out.body[:-1], []))):
        return True
    for node in ast.walk(value) if value is not None else []:
        if isinstance(node, ast.Call):
            helper = scan.repo.function(function.module, node.func, node)
            if acts(helper) if helper is not None else scan._acts(function.module, node):  # we can read `email_required()`, so its name doesn't count
                return True
    if _refuses(value) or scan._nothing_to_ask(function, way_out.test, True, True):
        return False
    return not acts(function)  # its real work comes after the pause, so it left without doing it


def _asks_first(scan: "DecisionScan", function: Function, hops: int = 2, callback: Optional[_Callback] = None, name: str = "") -> Optional[tuple[int, bool]]:
    """Where a tool calls `request_confirmation`, itself or through a helper, and whether it does so every time.

    With `callback`: the same for a callback, when it runs for the tool `name`. There, giving back nothing lets the tool run."""
    module = function.module
    calls = [n for n in own_nodes(function.node) if isinstance(n, ast.Call)]
    call, sure = next((n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "request_confirmation"), None), True
    if call is None and hops > 1 and scan._confirms:
        for n in calls:
            helper = scan.repo.function(module, n.func, n)
            asked = _asks_first(scan, helper, hops - 1) if helper is not None and helper.node is not function.node else None
            if asked:
                call, sure = n, asked[1]
                break
    if call is None:
        return None
    answers = {n for n, v in module.assigns.get(function.node, {}).items() if any(isinstance(x, ast.Attribute) and x.attr == "tool_confirmation" for x in ast.walk(v))}

    def about_the_answer(test: ast.AST) -> bool:
        """`if not tool_context.tool_confirmation:` only asks whether the person has answered yet."""
        parts = test.values if isinstance(test, ast.BoolOp) else [test]
        return all((callback is not None and callback.means(part, name) is not None) or any(
            (isinstance(n, ast.Attribute) and n.attr in {"tool_confirmation", "confirmed"}) or (isinstance(n, ast.Name) and n.id in answers) for n in ast.walk(part)) for part in parts)

    always, inner, current = sure, call, module.parents.get(call)
    while current is not None and current is not function.node:
        if isinstance(current, ast.If) and inner is not current.test and not about_the_answer(current.test):
            always = False
        if isinstance(current, ast.BoolOp) and inner is not current.values[0]:
            always = False  # `amount > 100 and not ask(...)`: the first part decides whether anybody is asked
        inner, current = current, module.parents.get(current)
    for node in own_nodes(function.node):  # an early way out that depends on a value
        if isinstance(node, ast.If) and node.lineno < call.lineno and not about_the_answer(node.test) and node.body[-1].lineno < call.lineno and isinstance(node.body[-1], ast.Return):
            value = node.body[-1].value
            if callback is not None and (callback.means(node.test, name) is not None or not (value is None or (isinstance(value, ast.Constant) and value.value is None))):
                continue  # it is about another tool, or it stops the tool
            if callback is not None or _left_without_asking(scan, function, node):
                always = False
    return call.lineno, always


__all__ = ["find_agents", "read_agents", "read_steps", "read_tool_class", "settle"]
