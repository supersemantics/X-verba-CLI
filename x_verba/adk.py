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

from .agents import (
    Kit, ToolFilter, added_later, agent_calls, elements, follow, function_behind, gathered, given_to_agent, hand_over, inside_class, named_in,
    one_tool, pause_ahead, paused_by, settle_handovers,
)
from .decision_scan import (
    ADK, ANY_SQL, OUTSIDE, PAUSE, PAUSE_SOME, RUNS_CODE, Action, Check, Function, Module, dotted_name, keyword, own_nodes, text_of,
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


def _agent_kind(scan: "DecisionScan", module: Module, call: ast.Call) -> str:
    """`Agent(...)`, a project class built on it, or that class's own `super().__init__(...)`."""
    made = _made(scan, module, call)
    if made:
        return made if made in LLM_AGENTS | CODE_AGENTS else ""
    if isinstance(call.func, ast.Attribute) and call.func.attr == "__init__" and dotted_name(getattr(call.func.value, "func", None)) == "super":
        kind = _agent_class(scan, module, inside_class(module, call))
    elif isinstance(call.func, (ast.Name, ast.Attribute)) and dotted_name(call.func).split(".")[-1][:1].isupper():
        kind = _agent_class(scan, *reversed(scan._class_named(module, call.func)))
    else:
        return ""
    if kind == "BaseAgent" and keyword(call, "tools") is not None:  # the project's own agent, which is given tools
        return "LlmAgent"
    return kind if kind in LLM_AGENTS | CODE_AGENTS else ""


def _ready(scan: "DecisionScan", module: Module, element: ast.AST) -> Optional[list[Action]]:
    origin = scan.repo.origin(module, element.func if isinstance(element, ast.Call) else element)
    return _ready_made(scan, module, element, origin.split(".")[-1]) if from_adk(origin) else None


def _toolset(scan: "DecisionScan", module: Module, kind: Optional[ast.ClassDef]) -> Optional[Function]:
    return module.functions.get(f"{kind.name}.get_tools") if kind is not None and _agent_class(scan, module, kind).endswith("Toolset") else None


def _remote(scan: "DecisionScan", module: Module, made: Optional[ast.AST]) -> str:
    return "elsewhere" if _made(scan, module, made) in {"RemoteA2aAgent", "ManagedAgent"} else ""


KIT = Kit(ADK, _ready, _agent_kind, _toolset, _remote)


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


# ---- tools -------------------------------------------------------------------------------------


def _ready_made(scan: "DecisionScan", module: Module, node: ast.AST, name: str) -> list[Action]:
    """A tool or a set of tools that ADK ships."""
    call = node if isinstance(node, ast.Call) else None
    line = node.lineno
    if name in WRAPS and call:
        inner = keyword(call, "func") or (call.args[0] if call.args else None)
        since = len(scan.ways_in)
        tools = one_tool(KIT, scan, module, inner) if inner is not None else []
        probe = Action(name, "tool_call", module, line, ADK)
        scan._approval(probe, keyword(call, "require_confirmation"), None, module)
        paused_by(scan, since, next(iter(probe.checks), None))
        return tools
    if name == "AgentTool" and call:
        return [hand_over(KIT, scan, module, keyword(call, "agent") or (call.args[0] if call.args else None), line)]
    if name in {"ExampleTool", "SetModelResponseTool"}:
        return []  # they shape the answer, and do nothing
    if name in MCP:
        tools = named_in(KIT, scan, module, call, "tool_filter", "an outside server runs it") if call else []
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
        return tools + [t for each, there in elements(scan, module, keyword(call, "additional_tools")) for t in one_tool(KIT, scan, there, each)]
    elif name == "BigQueryToolset":
        writes = any(isinstance(n, ast.Attribute) and n.attr == "ALLOWED" and dotted_name(n).endswith("WriteMode.ALLOWED") for m in scan.repo.modules for n in m.nodes)
        tools = [scan._outside("BigQuery tools", ANY_SQL if writes else ("reads", "only reads, unless `write_mode` allows more", ""), module, line, ADK)]
    else:
        given = READY.get(name) or (SERVICE if name.endswith("Toolset") else ("unsure", "a ready-made tool we don't know", ""))
        tools = named_in(KIT, scan, module, call, "tool_filter", "a Google service runs it") if call and given is GOOGLE else []
        tools = tools or [scan._outside(name, given, module, line, ADK)]
        if name == "ExecuteBashTool" and not tools[0].checks:
            tools[0].checks.append(Check("framework", "approval", "ExecuteBashTool", f"{module.path}:{line}", note=PAUSE))
    for tool in tools:
        if call and not tool.checks:
            scan._approval(tool, keyword(call, "require_confirmation"), None, module)
    return tools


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


def find_agents(scan: "DecisionScan", module: Module) -> None:
    """First look: note every agent, so a later file can refer to one in an earlier file and the other way round."""
    for node in module.nodes:
        if isinstance(node, ast.Call):
            kind = _agent_kind(scan, module, node)
            if kind:
                owner = inside_class(module, node) if dotted_name(node.func).endswith("__init__") else None
                variable = scan._target(module, node)
                label = scan.repo.string(module, keyword(node, "name")) or variable or (owner.name if owner else "") or "agent"
                scan.made_agents[id(node)] = {"framework": ADK, "kind": kind, "label": label, "variable": variable, "module": module, "call": node, "tools": [], "next": []}


def read_agents(scan: "DecisionScan", module: Module) -> None:
    for agent in [a for a in scan.made_agents.values() if a["module"] is module and a["framework"] == ADK]:
        call, variable = agent["call"], agent["variable"]
        inner = [*elements(scan, module, keyword(call, "sub_agents")), *added_later(scan, module, call, "sub_agents", variable)]
        if agent["kind"] == "Workflow":
            inner = list(_nodes(scan, module, keyword(call, "edges")))
        agent["next"] = inner
        if agent["kind"] in CODE_AGENTS:
            continue
        for target, home in inner:
            hand_over(KIT, scan, home, target, getattr(target, "lineno", call.lineno))
        given = keyword(call, "tools")
        tools, since = [], len(scan.ways_in)
        for element, home in [*elements(scan, module, given), *added_later(scan, module, call, "tools", variable)]:
            tools += one_tool(KIT, scan, home, element)
        if not tools and given is not None and not isinstance(given, (ast.List, ast.Constant)):  # filled in somewhere we didn't follow
            label = dotted_name(given.func if isinstance(given, ast.Call) else given).split(".")[-1] or "a list"
            tools.append(scan._outside(f"Tools in {label}", ("unsure", "they are added while the program runs", ""), module, given.lineno, ADK))
        ways = gathered(scan, tools, since)
        tools = [tool for tool, _ in ways]
        runners = _executor(scan, module, call)
        scan.adk_runners |= {id(t) for t in runners}
        agent["tools"] = tools + runners
        callbacks = given_to_agent(scan, module, call, "before_tool_callback", variable)
        checks = [_callback_check(scan, home, node) for node, home in callbacks]
        for tool, pause in ways:
            if tool.type != "tool_call":
                continue
            tool.agent_var = tool.agent_var or variable
            covered = [check for look in checks if (check := look(tool.name)) is not None]
            tool.routes.append({"module": module, "call": call, "checks": pause + covered, "callbacks": [node for node, _ in callbacks]})
        scan.adk_callbacks |= {id(node) for node, _ in callbacks}
        for word, looks_at in (("before_model_callback", "what goes to the model"), ("before_agent_callback", "whether the agent starts")):
            if any((f := function_behind(scan, home, node)) is not None and _can_stop(f) for node, home in given_to_agent(scan, module, call, word, variable)):
                scan.guardrails.setdefault((f"ADK `{word}`", looks_at), []).append(f"`{module.path}:{call.lineno}`")
        scan.actions.append(Action("LlmAgent", "ai_call", module, call.lineno, ADK, effect="ai", why="calls the model", call=call, display=agent["label"]))


def read_steps(scan: "DecisionScan", module: Module) -> None:
    """The steps the project's own code carries out: functions in a `Workflow`, and agents written as a class."""
    for agent in [a for a in scan.made_agents.values() if a["module"] is module and a["kind"] == "Workflow"]:
        for node, home in agent["next"]:
            if isinstance(node, ast.Call):  # node(pay, ...), FunctionNode(func=pay)
                if id(node) in scan.made_agents:
                    continue
                node = keyword(node, "func", "node_like") or (node.args[0] if node.args else node)
            function = scan.repo.function(home, node, node)
            if function is None or next(agent_calls(scan, home, node), None) is not None:
                continue
            known = next((a for a in scan.actions if a.function is not None and a.function.node is function.node), None)
            agent["tools"].append(known or scan._step(function.name, {"fn": function, "gates": [], "line": function.node.lineno, "tool": False}, home, [], ADK))
    given_tools = {id(scan._class_named(a["module"], a["call"].func)[0]) for a in scan.made_agents.values() if a["kind"] == "LlmAgent"}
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


def settle(scan: "DecisionScan") -> None:
    """What can only be said once every file has been read."""
    settle_handovers(KIT, scan)
    scan._confirms = any(isinstance(n, ast.Attribute) and n.attr == "request_confirmation" for m in scan.repo.modules for n in m.nodes)
    plugins = [c for module in scan.repo.modules for c in _plugin_checks(scan, module)]
    _workflow_pauses(scan)
    for action in scan.actions:
        if action.framework != ADK or action.type != "tool_call":
            continue
        if not action.routes:
            action.checks += scan.adk_wraps.get(id(action), [])
        if id(action) not in scan.adk_runners and not action.node_fn:  # ADK runs these checks in front of the tools the model calls, and nothing else
            action.checks += [check for look in plugins if (check := look(action.name)) is not None]
        if action.function is not None:
            asked = _asks_first(scan, action.function)
            if asked:
                line, always = asked
                action.checks.append(Check("framework", "approval", "request_confirmation", f"{action.function.module.path}:{line}", complete=always,
                                           note=PAUSE if always else PAUSE_SOME))


# ---- checks ------------------------------------------------------------------------------------


def _can_stop(function: Function) -> bool:
    """Whether it can answer in place of the tool or the model. A callback that only logs always gives back nothing."""
    return any(isinstance(n, ast.Raise) or (isinstance(n, ast.Return) and n.value is not None and not (isinstance(n.value, ast.Constant) and n.value.value is None))
               for n in own_nodes(function.node))


def _callback_check(scan: "DecisionScan", module: Module, node: ast.AST) -> Callable[[str], Optional[Check]]:
    """The check a `before_tool_callback` makes in front of the tool with a given name."""
    if isinstance(node, ast.Call) and scan._is_vsl(module, node.func):
        return lambda name: None  # read with the other VSL gates
    function = function_behind(scan, module, node)
    if function is None:
        called = dotted_name(node.func if isinstance(node, ast.Call) else node).split(".")[-1]
        unread = Check("own", "loose", "before_tool_callback", f"{module.path}:{getattr(node, 'lineno', 0)}",
                       note=f"{f'`{called}`' if called else 'A callback'} runs before every tool. We couldn't read what it checks")
        return lambda name: unread
    callback, where = ToolFilter(scan, function), f"{function.module.path}:{function.node.lineno}"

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
        for item, home in elements(scan, module, keyword(node, "plugins")):
            made, there = scan.repo.value(home, item)
            kind, where = scan._class_named(there, made.func) if isinstance(made, ast.Call) else (None, there)
            function = where.functions.get(f"{kind.name}.before_tool_callback") if kind is not None else None
            if function is not None and _can_stop(function):
                def look(name: str, callback: ToolFilter = ToolFilter(scan, function), who: str = f"The plugin `{kind.name}`", at: str = f"{where.path}:{function.node.lineno}") -> Optional[Check]:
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
            if isinstance(found, ast.Call) and id(found) not in scan.made_agents and (inner := keyword(found, "func", "node_like") or (found.args[0] if found.args else None)) is not None:
                found = inner  # node(pay), FunctionNode(func=pay)
            function = scan.repo.function(there, found, found) if isinstance(found, (ast.Name, ast.Attribute)) else None
            if function is not None:
                return id(function.node)
            value, there = follow(scan, there, found)
            if value is None or value is found:
                break
            found = value
        return id(next(agent_calls(scan, home, node), None) or found)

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
    workflows = [a for a in scan.made_agents.values() if a["kind"] == "Workflow"]
    by_itself = {id(f.node) for m in scan.repo.modules for n in m.nodes if workflows and isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run_node" and n.args
                 for f in [scan.repo.function(m, n.args[0], n)] if f is not None}  # ctx.run_node(pay): started from code, whatever the edges say
    for agent in workflows:
        steps = {id(a.function.node): a for a in agent["tools"] if a.function is not None}
        pausing = {key: scan._pause_check(a.function, line, a.function.module, line, leaving=True) for key, a in steps.items() if (line := scan._pauses(a.function))}
        edges = _workflow_edges(scan, agent["module"], keyword(agent["call"], "edges")) if pausing else None
        if edges is None:
            continue
        ahead = pause_ahead(edges, pausing)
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


def _asks_first(scan: "DecisionScan", function: Function, hops: int = 2, callback: Optional[ToolFilter] = None, name: str = "") -> Optional[tuple[int, bool]]:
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
