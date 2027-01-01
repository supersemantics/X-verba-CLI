"""Does an AI call decide what happens next, or only produce output?

decides  it picks a tool, an agent or a route, or the code acts on its answer
output   it writes something, and nothing in the code we read acts on it by itself
unsure   the code doesn't settle it
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any, Iterator, Optional

from . import maf
from .ai_models import _dotted, _names, clean_name
from .decision_scan import MAF

if TYPE_CHECKING:
    from .decision_scan import Action, DecisionScan, Module

FunctionNode = (ast.FunctionDef, ast.AsyncFunctionDef)


def _last(node: ast.AST) -> str:
    if isinstance(node, ast.Subscript):
        node = node.value
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _keyword(call: ast.Call, *names: str) -> Optional[ast.expr]:
    return next((k.value for k in call.keywords if k.arg in names), None)


def _chain(scan: "DecisionScan", module: "Module", node: Optional[ast.AST], depth: int = 6) -> Iterator[tuple[ast.Call, "Module"]]:
    """Every call that built a model: ChatOpenAI(...), .bind_tools(...), a helper's return value."""
    if node is None or not depth:
        return
    if isinstance(node, (ast.Name, ast.Attribute)):
        value, home = scan.repo.assigned(module, node, _dotted(node))
        if value is not None and value is not node:
            yield from _chain(scan, home, value, depth - 1)
    elif isinstance(node, ast.BinOp):
        yield from _chain(scan, module, node.left, depth - 1)
        yield from _chain(scan, module, node.right, depth - 1)
    elif isinstance(node, ast.Call):
        yield node, module
        if isinstance(node.func, ast.Attribute):
            yield from _chain(scan, module, node.func.value, depth - 1)
        function = scan.repo.function(module, node.func, node)
        if function is not None:
            for inner in ast.walk(function.node):
                if isinstance(inner, ast.Return):
                    yield from _chain(scan, function.module, inner.value, depth - 1)


AI_CALLS = {"run", "run_sync", "run_streamed", "invoke", "ainvoke", "stream", "astream", "kickoff", "kickoff_async", "create", "parse"}


def _carriers(module: "Module", call: ast.Call, function: ast.AST) -> set[str]:
    """Names holding the answer. Handing it to another AI call ends the trail: that call has its own answer."""
    parent: Any = module.parents.get(call)
    while parent is not None and not isinstance(parent, ast.stmt):
        parent = module.parents.get(parent)
    carries: set[str] = set()
    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
        for target in parent.targets if isinstance(parent, ast.Assign) else [parent.target]:
            carries |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
    for _ in range(3):
        for node in ast.walk(function):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and _mentions(node.value, carries):
                if not any(isinstance(n, ast.Call) and _last(n.func) in AI_CALLS for n in ast.walk(node.value)):
                    carries |= {n.id for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
                                for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return carries


def _mentions(node: Optional[ast.AST], names: set[str]) -> bool:
    if node is None:
        return False
    # `result.interruptions` asks about approvals, not about what the AI answered.
    skipped = {id(n.value) for n in ast.walk(node) if isinstance(n, ast.Attribute) and n.attr in {"interruptions", "is_complete", "last_response_id"}}
    return any(isinstance(n, ast.Name) and n.id in names and id(n) not in skipped for n in ast.walk(node))


def _tests(function: ast.AST) -> Iterator[ast.AST]:
    """Every place in a function that chooses between ways to go."""
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            yield node.test
        elif isinstance(node, ast.Match):
            yield node.subject
        elif isinstance(node, ast.Call) and _last(node.func) in {"Command", "GuardrailFunctionOutput"}:
            given = _keyword(node, "goto", "tripwire_triggered")
            if given is not None:
                yield given


def _saved_and_tested(scan: "DecisionScan", key: str) -> bool:
    """Whether any step, or the route after it, chooses its way by `state[key]`."""
    for module in scan.repo.modules:
        for call in module.nodes:  # add_conditional_edges("supervisor", lambda state: state["next"])
            if isinstance(call, ast.Call) and _last(call.func) == "add_conditional_edges" and len(call.args) > 1:
                route = call.args[1] if isinstance(call.args[1], ast.Lambda) else getattr(scan.repo.function(module, call.args[1], call), "node", None)
                given = route.args.args[0].arg if route is not None and route.args.args else ""
                for returned in [route.body] if isinstance(route, ast.Lambda) else [n.value for n in ast.walk(route) if isinstance(n, ast.Return)] if route is not None else []:
                    if (isinstance(returned, ast.Subscript) and _last(returned.value) == given and getattr(returned.slice, "value", None) == key) or (
                            isinstance(returned, ast.Attribute) and returned.attr == key and _last(returned.value) == given):
                        return True
        for function in module.defs:
            for test in _tests(function.node):
                for node in ast.walk(test):
                    found = None
                    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                        found = node.slice.value
                    elif isinstance(node, ast.Call) and _last(node.func) == "get" and node.args and isinstance(node.args[0], ast.Constant):
                        found = node.args[0].value
                    elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "state":
                        found = node.attr
                    if found == key:
                        return True
    return False


def _acted_on(scan: "DecisionScan", module: "Module", call: ast.Call, function: Optional[ast.AST], hops: int = 2) -> str:
    """How code acts on the answer, or nothing if we saw none."""
    if function is None or not hops:
        return ""
    parent: Any = module.parents.get(call)
    while parent is not None and not isinstance(parent, ast.stmt):
        if isinstance(module.parents.get(parent), (ast.If, ast.While)) and getattr(module.parents[parent], "test", None) is parent:
            return "Your code acts on its answer"
        parent = module.parents.get(parent)
    carries = _carriers(module, call, function)
    if any(_mentions(test, carries) for test in _tests(function)):
        return "Your code acts on its answer"
    for node in ast.walk(function):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if isinstance(node.value, ast.Dict):
            for key, value in zip(node.value.keys, node.value.values):
                name = key.value if isinstance(key, ast.Constant) else None
                if name and name != "messages" and _mentions(value, carries) and _saved_and_tested(scan, name):
                    return f"Its answer is saved as `{name}`, and a later step acts on it"
        elif _mentions(node.value, carries) or any(n is call for n in ast.walk(node.value)):
            name = getattr(function, "name", "")
            for inner in module.nodes:
                if name and isinstance(inner, ast.Call) and _last(inner.func) == name:
                    if _acted_on(scan, module, inner, scan.repo.scope(module, inner), hops - 1):
                        return "Your code acts on its answer"
    return ""


def _guardrail(function: Optional[ast.AST]) -> bool:
    return isinstance(function, FunctionNode) and any(
        "guardrail" in _last(d.func if isinstance(d, ast.Call) else d) for d in function.decorator_list)


def _has(scan: "DecisionScan", module: "Module", node: Optional[ast.AST]) -> bool:
    if node is None:
        return False
    if any(True for _ in scan.repo.items(module, node)):
        return True
    value, _ = scan.repo.value(module, node)
    return not isinstance(value, (ast.List, ast.Tuple, ast.Constant))


def settle_roles(scan: "DecisionScan") -> None:
    for action in scan.actions:
        if action.type == "ai_call" and action.call is not None:
            action.role, action.role_note, action.models = _role(scan, action)
            action.display = _plain_name(scan, action)


def _plain_name(scan: "DecisionScan", action: "Action") -> str:
    """What to call an AI call: the agent it runs, or the step it sits in."""
    from .decision_scan import words

    module, call = action.module, action.call
    if action.name.startswith("Runner."):
        agent, home = scan.repo.value(module, call.args[0] if call.args else _keyword(call, "starting_agent"))
        name = scan.repo.string(home, _keyword(agent, "name")) if isinstance(agent, ast.Call) else None
        if name:
            return f"Run {name}"
    if id(call) in scan.made_agents:
        return "Run " + " ".join(words(action.display) or ["the agent"])
    if action.name.startswith("crew.") and isinstance(call.func, ast.Attribute):
        owner, _ = scan.repo.class_of(module, call.func.value)
        if owner is not None:
            return "Run the " + " ".join(w for w in words(owner.name) if w != "crew") + " crew"
    function = scan.repo.scope(module, call)
    while isinstance(function, ast.Lambda):
        function = scan.repo.scope(module, function)
    parts = [w for w in words(getattr(function, "name", "")) if w not in {"node", "async", "fn"}]
    if not parts or set(parts) <= {"main", "run", "call", "invoke", "kickoff", "go", "model", "llm", "init"}:
        return "Run the crew" if action.name.startswith("crew.") else "Run the agent" if "agent" in action.name or action.name.startswith("Runner.") else "Ask the model"
    return " ".join(parts).capitalize()


def _role(scan: "DecisionScan", action: "Action") -> tuple[str, str, list[str]]:
    module, call = action.module, action.call
    function = scan.repo.scope(module, call)
    last = _last(call.func)
    models: list[str] = []

    def name_models(node: Optional[ast.AST], where: "Module") -> None:
        for name, _ in _names(scan, where, node):
            if clean_name(name) not in models:
                models.append(clean_name(name))

    picks = ""
    known, structured = True, False
    if action.name.startswith("Runner."):
        agent, home = scan.repo.value(module, call.args[0] if call.args else _keyword(call, "starting_agent"))
        known = isinstance(agent, ast.Call) and _last(agent.func).endswith("Agent")
        if known:
            variable = _dotted(call.args[0]) if call.args else ""
            structured = _keyword(agent, "output_type") is not None
            name_models(_keyword(agent, "model"), home)
            tools = _has(scan, home, _keyword(agent, "tools", "mcp_servers"))
            source = module.imports.get(variable, variable).rpartition(".")[2]
            appended = any(isinstance(n, ast.Call) and _last(n.func) in {"append", "extend"} and _dotted(n.func).startswith(f"{source}.handoffs.") for n in home.nodes)
            handoffs = appended or _has(scan, home, _keyword(agent, "handoffs"))
            picks = "which tool to use, and which agent takes over" if tools and handoffs else "which tool to use" if tools else "which agent takes over" if handoffs else ""
    elif id(call) in scan.made_agents:  # Google ADK starts the agent itself, so the agent is what we look at. The same goes for Microsoft Agent Framework
        agent = scan.made_agents[id(call)]
        given, home = scan.repo.value(module, _keyword(call, "model"))
        name_models(given, home)
        if agent.get("framework") == MAF:
            maf.name_models(scan, module, call, name_models)
        if isinstance(given, ast.Call) and _last(given.func)[:1].isupper():  # LiteLlm(model="openai/gpt-5")
            name_models(_keyword(given, "model") or (given.args[0] if given.args else None), home)
        moves = any(t.type == "handover" for t in agent["tools"]) or bool(agent["next"])
        tools = any(t.type == "tool_call" for t in agent["tools"])
        picks = "which tool to use, and which agent takes over" if tools and moves else "which tool to use" if tools else "which agent takes over" if moves else ""
        if agent.get("leads"):
            picks = "which agent does what" + (", and which tool to use" if tools else "")
        structured = _keyword(call, "output_schema") is not None or (agent.get("framework") == MAF and maf.fills_in_a_form(scan, module, call))
        saved = _keyword(call, "output_key")
        key = scan.repo.string(module, saved) if saved is not None else None
        if not picks and key and _saved_and_tested(scan, key):
            return "decides", f"Its answer is saved as `{key}`, and a later step acts on it", models
    elif action.name.startswith("crew."):
        crew = call.func.value if isinstance(call.func, ast.Attribute) else None
        crews = [(c, m) for c, m in _chain(scan, module, crew) if _last(c.func) == "Crew"]
        agents = [(e, h) for c, m in crews for e, h in scan.repo.items(m, _keyword(c, "agents"))]
        built = [(v, h) for v, h in (scan.repo.value(h, e) for e, h in agents) if isinstance(v, ast.Call)]
        built = [pair for v, h in built for pair in ([(v, h)] if _last(v.func) == "Agent" else [(c, m) for c, m in _chain(scan, h, v) if _last(c.func) == "Agent"])]
        owner, home = scan.repo.class_of(module, crew)
        if owner is not None and not built:  # CrewAI's standard layout: a class with @agent methods
            inside = [n for n in ast.walk(owner) if isinstance(n, ast.Call)]
            built = [(n, home) for n in inside if _last(n.func) == "Agent"]
            crews += [(n, home) for n in inside if _last(n.func) == "Crew"]
        known = bool(built)
        for agent, home in built:
            name_models(_keyword(agent, "llm"), home)
            if _has(scan, home, _keyword(agent, "tools")):
                picks = "which tool to use"
        if any("hierarchical" in _dotted(_keyword(c, "process") or ast.Constant("")) for c, _ in crews):
            picks = "which agent does what" + (", and which tool to use" if picks else "")
    elif last in {"create_react_agent", "create_agent", "create_supervisor", "create_swarm", "create_tool_calling_agent", "create_openai_tools_agent"}:
        given = _keyword(call, "model") or (call.args[0] if call.args else None)
        name_models(given, module)
        for made, home in _chain(scan, module, given):
            name_models(_keyword(made, "model", "model_name") or (made.args[0] if made.args else None), home)
        if last in {"create_supervisor", "create_swarm"}:
            picks = "which agent does what"
        elif _has(scan, module, _keyword(call, "tools") or (call.args[1] if len(call.args) > 1 else None)):
            picks = "which tool to use"
    else:
        name_models(_keyword(call, "model"), module)
        settings, home = scan.repo.value(module, _keyword(call, "config", "generation_config"))  # Gemini takes its tools and its form in here
        settings = settings if isinstance(settings, ast.Call) else None
        if _has(scan, module, _keyword(call, "tools")) or (settings and _has(scan, home, _keyword(settings, "tools"))):
            picks = "which tool to use"
        structured = settings is not None and _keyword(settings, "response_schema", "response_json_schema") is not None
        if isinstance(call.func, ast.Attribute):
            for made, home in _chain(scan, module, call.func.value):
                if _last(made.func) == "bind_tools":
                    picks = "which tool to use"
                elif _last(made.func) == "with_structured_output":
                    structured = True
                elif _last(made.func)[:1].isupper() or _last(made.func) == "init_chat_model":
                    name_models(_keyword(made, "model", "model_name") or (made.args[0] if made.args else None), home)

    if _guardrail(function):
        return "decides", "Decides whether a request is let through", models
    if picks:
        return "decides", f"Decides {picks}", models
    if not known and action.name.startswith("Runner.") and len(scan.agents) > 1:
        acting = sum(1 for _, tools in scan.agents.values() if tools)
        if acting * 2 > len(scan.agents):
            return "decides", f"The agent is chosen while the program runs. {acting} of the {len(scan.agents)} agents here pick tools", models
    acted = _acted_on(scan, module, call, function)
    if acted:
        return "decides", acted, models
    if not known:
        return "unsure", "We couldn't find the agent it runs", models
    if structured:
        return "unsure", "Fills in a form for your code. We couldn't see what acts on it", models
    return "output", "Writes an answer. We saw nothing act on it by itself", models
