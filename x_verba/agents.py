"""What Google ADK and Microsoft Agent Framework have in common.

In both, a tool is usually a plain function in `tools=[...]`, one agent can be
another agent's tool, and the checks on tools sit on the agent, not on the tool.
Each framework tells this file what is its own through a `Kit`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from .decision_scan import PAUSE_SOME, READ_VERBS, Action, Check, Function, Module, dotted_name, keyword, own_nodes, text_of, verb_effect, words

if TYPE_CHECKING:
    from .decision_scan import DecisionScan


@dataclass(frozen=True)
class Kit:
    """How to recognise one framework's own parts."""

    name: str
    ready: Callable[["DecisionScan", Module, ast.AST], Optional[list[Action]]]  # the framework's own tools, or None if this isn't one
    kind: Callable[["DecisionScan", Module, ast.Call], str]  # the kind of agent a call makes, or nothing
    toolset: Callable[["DecisionScan", Module, Optional[ast.ClassDef]], Optional[Function]]  # the method of a project class that gives back tools
    remote: Callable[["DecisionScan", Module, Optional[ast.AST]], str]  # "elsewhere" for an agent that runs somewhere we can't read


def inside_class(module: Module, node: ast.AST) -> Optional[ast.ClassDef]:
    current = module.parents.get(node)
    while current is not None and not isinstance(current, ast.ClassDef):
        current = module.parents.get(current)
    return current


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


def agent_calls(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 5) -> Iterator[ast.Call]:
    """The `Agent(...)` a name, a helper or a class of the project stands for."""
    node, module = follow(scan, module, node)
    if isinstance(node, ast.Await):
        node = node.value
    if hops and isinstance(node, ast.Name):  # def ask(agent): what the project passes in
        for passed, home in from_callers(scan, module, node):
            yield from agent_calls(scan, home, passed, hops - 1)
    if not hops or not isinstance(node, ast.Call):
        return
    if id(node) in scan.made_agents:
        yield node
        return
    function = scan.repo.function(module, node.func, node)
    if function is not None:
        for inner in own_nodes(function.node):
            if isinstance(inner, ast.Return) and inner.value is not None:
                yield from agent_calls(scan, function.module, inner.value, hops - 1)
        return
    kind, home = scan._class_named(module, node.func)
    for inner in ast.walk(kind) if kind is not None else []:
        if id(inner) in scan.made_agents:
            yield inner
            return


def from_callers(scan: "DecisionScan", module: Module, name: ast.Name) -> Iterator[tuple[ast.AST, Module]]:
    """What the project passes in, when `name` is an argument of the function that makes the agent."""
    function = scan.repo.scope(module, name)
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    order = [a.arg for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs] if a.arg not in {"self", "cls"}]
    if name.id not in order:
        return
    owner = module.parents.get(function)
    called = owner.name if function.name == "__init__" and isinstance(owner, ast.ClassDef) else function.name
    for other, call in calls_of(scan, called):
        if _may_be(scan, other, call, function, owner):
            given = argument(call, order, name.id)
            if given is not None and not (isinstance(given, ast.Name) and scan.repo.scope(other, call) is function):
                yield given, other


def opened(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 4) -> list[tuple[ast.AST, Module]]:
    """Everything a setting can turn out to be: through names, `if`s, helpers of the project, `with` and what the code that calls hands over. `None` counts as one."""
    found: list[tuple[ast.AST, Module]] = []
    for way in scan.settings.ways(module, node) if node is not None else []:
        value, home = way.value, way.home
        if isinstance(value, ast.Name):
            behind, there = follow(scan, home, value)
            if behind is not value and hops:  # async with make_shell() as shell
                found += opened(scan, there, behind, hops - 1)
                continue
        given = list(from_callers(scan, home, value)) if isinstance(value, ast.Name) and hops else []
        entered = isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in {"enter_async_context", "enter_context"} and bool(value.args)
        for passed, where in given or ([(value.args[0], home)] if entered and hops else []):  # type: ignore[union-attr]
            found += opened(scan, where, passed, hops - 1)
        if value is not None and not given and not entered:
            found.append((value, home))
    return list({id(v): (v, h) for v, h in found}.values())


def calls_of(scan: "DecisionScan", name: str) -> list[tuple[Module, ast.Call]]:
    """Every call in the project to something with this name."""
    if scan.calls_to is None:
        scan.calls_to = {}
        for other in scan.repo.modules:
            for call in other.nodes:
                if isinstance(call, ast.Call):
                    scan.calls_to.setdefault(dotted_name(call.func).split(".")[-1], []).append((other, call))
    return scan.calls_to.get(name, [])


def argument(call: ast.Call, order: list[str], name: str) -> Optional[ast.expr]:
    """What a call gives for one argument, by name or by place."""
    place = order.index(name)
    return keyword(call, name) or (call.args[place] if place < len(call.args) else None)


def _named_by_helper(scan: "DecisionScan", module: Module, target: Optional[ast.AST], agent: ast.Call) -> Optional[str]:
    """`billing = specialist("billing", ...)`: the name that a helper puts on the agent it makes."""
    made, home = follow(scan, module, target)
    made = made.value if isinstance(made, ast.Await) else made
    name = keyword(agent, "name")
    helper = scan.repo.function(home, made.func, made) if isinstance(made, ast.Call) and made is not agent and isinstance(name, ast.Name) else None
    if helper is None:
        return None
    order = [a.arg for a in [*helper.node.args.posonlyargs, *helper.node.args.args, *helper.node.args.kwonlyargs] if a.arg not in {"self", "cls"}]
    return scan.repo.string(home, argument(made, order, name.id)) if name.id in order else None


def _may_be(scan: "DecisionScan", module: Module, call: ast.Call, function: ast.AST, owner: Optional[ast.AST]) -> bool:
    """Whether `build(...)` is a call to this function, and not to another one with the same name."""
    if isinstance(owner, ast.ClassDef) and dotted_name(call.func).split(".")[-1] == owner.name:
        kind, _ = scan._class_named(module, call.func)
        return kind is None or kind is owner
    known = scan.repo.function(module, call.func, call)
    if known is not None:
        return known.node is function
    return isinstance(owner, ast.ClassDef) and isinstance(call.func, ast.Attribute)  # factory.build(...): we can't see what `factory` is


def elements(scan: "DecisionScan", module: Module, node: Optional[ast.AST], hops: int = 3) -> Iterator[tuple[ast.AST, Module]]:
    """What a `tools=` or `sub_agents=` setting holds, one by one."""
    if node is None:
        return
    value, home = follow(scan, module, node)
    if isinstance(value, ast.Name):
        given = list(from_callers(scan, home, value)) if hops else []
        for passed, where in given:
            yield from elements(scan, where, passed, hops - 1)
        if not given:
            yield value, home  # we can't see what it holds, and we say so
        return
    if isinstance(value, ast.ListComp):  # [FunctionTool(f) for f in FUNCTIONS]
        for each in value.generators[:1]:
            for element, where in elements(scan, home, each.iter, hops):
                yield _wrapped_in(home, value.elt, each.target, element) if where is home else element, where
        return
    if isinstance(value, (ast.IfExp, ast.BoolOp)):  # tools or []
        for part in value.values if isinstance(value, ast.BoolOp) else (value.body, value.orelse):
            if isinstance(part, ast.Name) and follow(scan, home, part)[0] is value:  # tools = tools or []: what the caller gave
                for passed, where in from_callers(scan, home, part) if hops else []:
                    yield from elements(scan, where, passed, hops - 1)
            else:
                yield from elements(scan, home, part, hops)
        return
    for element, where in [*scan.repo.items(home, value), *scan.repo.added(module, node)]:
        if isinstance(element, ast.IfExp):
            yield from ((e, where) for e in (element.body, element.orelse))
        else:
            yield element, where


def _wrapped_in(module: Module, wrapper: ast.expr, each: ast.expr, element: ast.AST) -> ast.AST:
    """`FunctionTool(f, require_confirmation=True)` in a loop, with one of the functions filled in for `f`."""
    def put(node: ast.expr) -> Any:
        return element if isinstance(node, ast.Name) and isinstance(each, ast.Name) and node.id == each.id else node

    if not isinstance(wrapper, ast.Call) or all(put(a) is a for a in [*wrapper.args, *(k.value for k in wrapper.keywords)]):
        return element
    call = ast.copy_location(ast.Call(wrapper.func, [put(a) for a in wrapper.args], [ast.keyword(k.arg, put(k.value)) for k in wrapper.keywords]), wrapper)
    module.parents[call] = module.parents[wrapper]
    return call


def paused_by(scan: "DecisionScan", since: int, check: Optional[Check]) -> None:
    """Note the pause that a wrapper adds to the functions inside it. It belongs to the wrapper: another agent can have the same function without it."""
    for way in scan.ways_in[since:]:
        way[1] = way[1] or check


def gathered(scan: "DecisionScan", tools: list[Action], since: int) -> list[tuple[Action, list[Check]]]:
    """Each of an agent's tools once, with the pause that its wrapper adds, if it has one every time."""
    found = []
    for tool in {id(t): t for t in tools}.values():
        pauses = [check for given, check in scan.ways_in[since:] if given is tool]
        some = next((p for p in pauses if p is not None), None)
        found.append((tool, [] if some is None else [replace(some, complete=False, note=PAUSE_SOME) if None in pauses else min(pauses, key=lambda p: p.complete)]))
    return found


def added_later(scan: "DecisionScan", module: Module, agent: ast.Call, attribute: str, variable: str) -> Iterator[tuple[ast.AST, Module]]:
    """`agent.tools.append(x)`, once the agent is made."""
    if variable:
        place = ast.copy_location(ast.Attribute(ast.copy_location(ast.Name(variable, ast.Load()), agent), attribute, ast.Load()), agent)
        module.parents[place] = module.parents.get(agent)
        yield from scan.repo.added(module, place)


def returned_tools(kit: Kit, scan: "DecisionScan", function: Function, hops: int) -> list[Action]:
    """The tools a function of the project gives back."""
    found: list[Action] = []
    for inner in own_nodes(function.node):
        if isinstance(inner, ast.Return) and inner.value is not None:
            for element, home in elements(scan, function.module, inner.value):
                found += one_tool(kit, scan, home, element, hops - 1)
    return list({id(t): t for t in found}.values())


def one_tool(kit: Kit, scan: "DecisionScan", module: Module, element: ast.AST, hops: int = 4) -> list[Action]:
    """One entry of `tools=[...]`. Always gives something back: leaving it out would look like there is nothing there."""
    if isinstance(element, ast.Constant) or not hops:
        return []
    ready = kit.ready(scan, module, element)
    if ready is not None:
        return ready
    function = scan.repo.function(module, element, element) if isinstance(element, (ast.Name, ast.Attribute)) else None
    if function is not None:
        tool = scan._add_tool(function.name, function.module, function.node.lineno, kit.name, function)
        scan.ways_in.append([tool, None])
        return [tool]
    value, home = follow(scan, module, element)
    if isinstance(value, ast.IfExp):  # ask = tool(pay, approval_mode="always_require") if CAREFUL else tool(pay)
        return [t for part in (value.body, value.orelse) for t in one_tool(kit, scan, home, part, hops - 1)]
    if isinstance(value, ast.Await):
        value = value.value
    if value is not element and value is not None:
        return one_tool(kit, scan, home, value, hops - 1)
    if isinstance(element, ast.Call):
        if dotted_name(element.func).split(".")[-1] == "partial" and element.args:
            return one_tool(kit, scan, module, element.args[0], hops - 1)
        if next(agent_calls(scan, module, element), None) is not None or kit.kind(scan, module, element):
            return [hand_over(kit, scan, module, element, element.lineno)]
        kind, there = scan._class_named(module, element.func)
        made = scan.repo.function(module, element.func, element)
        inner = keyword(element, "func") or (element.args[0] if element.args else None)
        if (kind is not None or made is not None) and inner is not None and scan.repo.function(module, inner, element) is not None:
            return one_tool(kit, scan, module, inner, hops - 1)  # traced(issue_refund), OurTool(func=issue_refund)
        if kind is not None and id(kind) in scan.tools:
            return [scan.tools[id(kind)]]
        made = kit.toolset(scan, there, kind) or made
        if made is not None:
            label, before = kind.name if kind is not None else made.name, len(scan.actions)
            found = returned_tools(kit, scan, made, hops)
            if found and not all(t.name.startswith("Tools ") for t in found):
                return found
            del scan.actions[before:]  # nothing we can name: one line that names the project's own code says more
            return [scan._outside(f"Tools from {label}", ("unsure", "this project makes them while it runs", ""), module, element.lineno, kit.name)]
        found = scan._listed(module, ast.List([element], ast.Load()), kit.name, True)
        if found:
            return found
        for given in element.args:  # config.describe([find_order, pay]): what goes in are the project's own tools
            listed = given.args[0] if isinstance(given, ast.Call) and dotted_name(given.func) in {"list", "tuple"} and len(given.args) == 1 else given
            inside = list(elements(scan, module, listed)) if isinstance(follow(scan, module, listed)[0], (ast.List, ast.Tuple)) else []
            if inside and all(scan.repo.function(where, each, each) is not None for each, where in inside):
                return [t for each, where in inside for t in one_tool(kit, scan, where, each, hops - 1)]
        label = dotted_name(element.func).split(".")[-1] or getattr(element.func, "attr", "") or "a service"
        return [scan._outside(f"Tools from {label}", ("unsure", "they come from outside this project", ""), module, element.lineno, kit.name)]
    if isinstance(element, ast.Lambda):
        return [scan._outside("unnamed tool", ("unsure", "it has no name we can show", ""), module, element.lineno, kit.name)]
    label = dotted_name(element).split(".")[-1]
    if not label:
        return []
    inside = scan.repo.scope(module, element)
    if isinstance(element, ast.Name) and inside is not None and any(isinstance(a, ast.arg) and a.arg == label for a in ast.walk(inside)):
        return [scan._outside(f"Tools passed in as {label}", ("unsure", "they are chosen while the program runs", ""), module, element.lineno, kit.name)]
    tool = scan._judged(label, module, element.lineno, kit.name)
    if tool.effect == "unsure":
        tool.why = "its name suggests it changes something, but we couldn't find its code" if verb_effect(label) == "changes" else "we couldn't find its code"
    return [tool]


def hand_over(kit: Kit, scan: "DecisionScan", module: Module, target: Optional[ast.AST], line: int) -> Action:
    action = Action("transfer_to_agent", "handover", module, line, kit.name, target=dotted_name(target))
    scan.made_handovers.append((action, module, target))
    scan.actions.append(action)
    return action


def reach(scan: "DecisionScan", call: Optional[ast.Call], seen: set[int]) -> Iterator[Action]:
    """The tools an agent can use, and those of the agents it can start in turn."""
    if call is None or id(call) in seen:
        return
    seen.add(id(call))
    agent = scan.made_agents[id(call)]
    yield from (t for t in agent["tools"] if t.type == "tool_call")
    targets = [*agent["next"], *((node, home) for action, home, node in scan.made_handovers if action in agent["tools"])]
    for node, home in targets:
        for inner in agent_calls(scan, home, node):
            yield from reach(scan, inner, seen)


def settle_handovers(kit: Kit, scan: "DecisionScan") -> None:
    """Who an agent hands over to, once every agent has been found."""
    for action, module, target in scan.made_handovers:
        if action.framework != kit.name:
            continue
        call = next(agent_calls(scan, module, target), None)
        made, there = follow(scan, module, target)
        named = scan.repo.string(there, keyword(made, "name")) if isinstance(made, ast.Call) else None
        label = (_named_by_helper(scan, module, target, call) or scan.made_agents[id(call)]["label"]) if call is not None else named or dotted_name(target).split(".")[-1] or "another agent"
        plain = " ".join(words(label)) or "another agent"
        action.name, action.display = "transfer_to_" + "_".join(words(label)), f"Hand over to {plain}"
        if (scan.made_agents[id(call)]["kind"] if call is not None else kit.remote(scan, there, made)) == "elsewhere":
            action.effect, action.why = "unsure", "that agent runs somewhere else, so we couldn't read it"
        elif call is None:
            action.effect, action.why = "unsure", "we couldn't find the agent it hands over to"
        elif any(t.effect == "changes" for t in reach(scan, call, set())):
            action.effect, action.why = "changes", f"{plain} can change things"
        else:
            action.effect, action.why = "unsure", f"we saw nothing that {plain} changes"


def given_to_agent(scan: "DecisionScan", module: Module, call: ast.Call, word: str, variable: str) -> list[tuple[ast.AST, Module]]:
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


def function_behind(scan: "DecisionScan", module: Module, node: ast.AST) -> Optional[Function]:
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


class ToolFilter:
    """A `before_tool_callback`, read for one tool at a time: `if tool.name == "status": return None` lets that tool through, and no other."""

    OTHER = "\0"  # stands for any tool the callback doesn't name
    LETS_THROUGH: tuple[Any, ...] = (None,)  # what it gives back when it has nothing against the tool

    def __init__(self, scan: "DecisionScan", function: Function, tool: str = ""):
        """`tool`: what the code calls the tool, when it isn't an argument named `tool` or the first one."""
        self.scan, self.function, given = scan, function, function.node.args
        first = [a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs] if a.arg not in {"self", "cls"}]
        tool = tool or ("tool" if "tool" in first else first[0] if first else "tool")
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
            if False in self.LETS_THROUGH and value is not None and self.means(value, name) is False:  # return tool.name == "refund" and amount < 10
                return False
            return value is not None and not (isinstance(value, ast.Constant) and value.value in self.LETS_THROUGH)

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


def pause_ahead(edges: list[tuple[Any, Any]], pausing: dict[Any, Any]) -> dict[Any, Any]:
    """The pause every way to a step goes through, or None where there is a way without one. `edges` starts from "START"."""
    ahead: dict[Any, Any] = {}  # as far as we have followed them
    for _ in range(len({end for edge in edges for end in edge}) + 1):
        for target in {b for _, b in edges}:
            ways = [pausing.get(a) or (None if a == "START" or not any(b == a for _, b in edges) else ahead.get(a, "not yet")) for a, b in edges if b == target and a != target]
            ways = [w for w in ways if w != "not yet"]
            if ways:
                ahead[target] = None if None in ways else min(ways, key=lambda c: c.complete)
    return ahead


def named_in(kit: Kit, scan: "DecisionScan", module: Module, call: ast.Call, word: str, server: str) -> list[Action]:
    """A set of tools narrowed to the ones named in `tool_filter=[...]` or `allowed_tools=[...]`."""
    found = []
    for item, home in elements(scan, module, keyword(call, word)):
        name = scan.repo.string(home, item)
        if name:
            tool = scan._judged(name, module, call.lineno, kit.name)
            last = (words(name) or [""])[-1]
            if tool.effect == "unsure" and last in {"get", "list", "query", "search", "read"} | READ_VERBS:  # calendar_events_list
                tool.effect, tool.why = "reads", "only reads"
            elif tool.effect == "unsure":
                changes = verb_effect(name) == "changes" or verb_effect(last) == "changes" or last == "patch"
                tool.why = f"its name suggests it changes something, and {server}" if changes else server
            found.append(tool)
    return found
