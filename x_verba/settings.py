"""What a setting can hold, following the `if`s.

`interrupt_before=stops` pauses nothing when `stops` is only filled `if FULL:`. For the settings that decide whether a person is asked, the last
value a name was given isn't enough. This follows the code down to the place that uses the name, and keeps one entry for each way it can go.
What is there every way is `sure`. What is there only some ways is `maybe`.

It only reads. Nothing in the project is imported or run.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from . import typescript
from .decision_scan import dotted_name, own_nodes, text_of

if TYPE_CHECKING:
    from .decision_scan import Module, Repo

MANY = 32  # more ways than this and we stop following: then nothing is sure
SAME = {"list", "tuple", "set", "frozenset", "sorted", "dict"}  # `list(stops)` holds what `stops` holds
SAME_IN_SCRIPT = {"flat", "sort", "reverse", "toSorted", "toReversed"}
UNREAD = ast.Constant(...)  # stands for something this can't follow


@dataclass(frozen=True)
class Way:
    """One way a setting can turn out: the value it starts from, and what was put in afterwards."""
    value: Optional[ast.AST]
    home: "Module"
    more: tuple[tuple[str, Any, ast.AST], ...] = ()  # ("one", None, x), ("all", None, xs) or ("key", key, x)

    def same(self) -> tuple[int, ...]:
        return (id(self.value), *(id(part[2]) for part in self.more))


@dataclass
class Found:
    sure: dict[str, Any] = field(default_factory=dict)
    maybe: dict[str, Any] = field(default_factory=dict)  # everything in `sure`, and more
    unread: bool = False  # part of it is something we couldn't follow

    def add(self, other: "Found") -> None:
        self.sure = {**other.sure, **self.sure}
        self.maybe = {**other.maybe, **self.maybe}
        self.unread = self.unread or other.unread


def either(ways: list[Found]) -> Found:
    """The run takes one of these ways, and we don't know which."""
    if not ways:
        return Found()
    maybe: dict[str, Any] = {}
    for way in ways:
        maybe = {**way.maybe, **maybe}
    return Found({k: v for k, v in ways[0].sure.items() if all(k in way.sure for way in ways)}, maybe, any(way.unread for way in ways))


class Settings:
    def __init__(self, repo: "Repo") -> None:
        self.repo = repo
        self._left: list[Way] = []  # what the name held where the function returned: a function made inside it still sees that

    # ---- the ways a value can turn out -------------------------------------------------------

    def ways(self, module: "Module", node: Optional[ast.AST], depth: int = 6) -> list[Way]:
        if node is None or not depth:
            return [Way(node, module)]
        found: list[Way] = []
        if isinstance(node, ast.IfExp):
            found = self.ways(module, node.body, depth - 1) + self.ways(module, node.orelse, depth - 1)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):  # ASK and [...]
            found = [*self.ways(module, node.values[-1], depth - 1), Way(ast.Constant(None), module)]
        elif isinstance(node, ast.BoolOp):  # given or [...]
            found = [way for part in node.values for way in self.ways(module, part, depth - 1)]
        elif isinstance(node, ast.Await):
            found = self.ways(module, node.value, depth - 1)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            found = self._named(module, node, depth)
        elif isinstance(node, ast.Call) and (made := self.repo.function(module, node.func, node)) is not None:
            for inner in own_nodes(made.node):
                if isinstance(inner, ast.Return):
                    found += self.ways(made.module, inner.value, depth - 1) if inner.value is not None else [Way(ast.Constant(None), made.module)]
        found = found or [Way(node, module)]
        return found if len(found) <= MANY else [Way(UNREAD, module)]

    def _named(self, module: "Module", node: ast.AST, depth: int) -> list[Way]:
        name = dotted_name(node)
        owner = self.repo._owner(module, node, name) if name else None
        if isinstance(owner, ast.ClassDef):  # self.stops: filled in by one of the methods
            places = [place for place, names in module.assigns.items() if name in names and place is not None and self._class(module, place) is owner]
            ends = [end for place in places for end in self._run(module, place, name, node)]
        elif name in module.assigns.get(owner, {}):
            ends = self._run(module, owner, name, node)
        elif owner is not None or not name:
            return []  # handed to the function: its caller decides
        else:
            value, home = self.repo.assigned(module, node, name)
            if value is None or value is node:
                return []
            there = next((n for n, v in home.assigns.get(None, {}).items() if v is value), None)
            ends = self._run(home, None, there, None) if there else [Way(value, home)]
        found = []
        for end in ends:
            if end.value is None or end.value is node:
                found.append(end)
            else:
                found += [Way(way.value, way.home, way.more + end.more) for way in self.ways(end.home, end.value, depth - 1)]
        return found

    @staticmethod
    def _class(module: "Module", node: Any) -> Any:
        while node is not None and not isinstance(node, ast.ClassDef):
            node = module.parents.get(node)
        return node

    def _run(self, module: "Module", place: Any, name: str, use: Optional[ast.AST]) -> list[Way]:
        """Go through the code from the top, down to `use` when that is in the same function, and note what `name` holds each way.
        A `use` in a function made inside this one sees what `name` holds when this one is done."""
        down: set[ast.AST] = set()
        if use is not None and self.repo.scope(module, use) is place:
            current: Any = use
            while current is not None and current is not place:
                down.add(current)
                current = module.parents.get(current)
        body = module.tree.body if place is None else place.body if isinstance(place.body, list) else []
        kept, self._left = self._left, []
        ends, _ = self._block(module, body, name, down, [])
        if not down:
            ends = self._both(ends, self._left)
        self._left = kept
        return ends if len(ends) <= MANY else [Way(UNREAD, module)]

    def _block(self, module: "Module", body: list[Any], name: str, down: set[ast.AST], now: list[Way]) -> tuple[list[Way], bool]:
        """What `name` can hold after these lines, and whether the run stops in them."""
        for line in body:
            if len(now) > MANY:
                return now, False
            if line in down:
                inside = self._inside(line, down)
                if inside is None:
                    return now, True
                if isinstance(line, (ast.For, ast.AsyncFor, ast.While)):  # a later time round
                    now = self._both(now, self._block(module, line.body, name, set(), now)[0])
                return self._block(module, inside, name, down, now)[0], True
            if isinstance(line, ast.Return):
                self._left = self._both(self._left, now)
            if isinstance(line, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                return ([] if isinstance(line, (ast.Return, ast.Raise)) else now), True
            if isinstance(line, ast.If):
                yes, yes_stops = self._block(module, line.body, name, down, now)
                no, no_stops = self._block(module, line.orelse, name, down, now)
                if yes_stops and no_stops:
                    return self._both(yes, no), True
                now = self._both([] if yes_stops else yes, [] if no_stops else no)
            elif isinstance(line, (ast.For, ast.AsyncFor)):
                again, _ = self._block(module, line.body, name, down, now)
                now = again if isinstance(line, ast.For) and self._goes_round(module, line) else self._both(now, again)
            elif isinstance(line, ast.While):
                now = self._both(now, self._block(module, line.body, name, down, now)[0])
            elif isinstance(line, (ast.With, ast.AsyncWith)):
                now, stops = self._block(module, line.body, name, down, now)
                if stops:
                    return now, True
            elif isinstance(line, ast.Try):
                fine, stops = self._block(module, [*line.body, *line.orelse], name, down, now)
                ways = [] if stops else fine
                for caught in line.handlers:
                    after, stopped = self._block(module, caught.body, name, down, self._both(now, fine))
                    ways = ways if stopped else self._both(ways, after)
                now, _ = self._block(module, line.finalbody, name, down, ways)
            elif isinstance(line, ast.Match):
                ways = [] if any(isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None and c.guard is None for c in line.cases) else now
                for case in line.cases:
                    after, stopped = self._block(module, case.body, name, down, now)
                    ways = ways if stopped and not after else self._both(ways, after)
                now = ways
            else:
                now = self._line(module, line, name, now)
        return now, False

    @staticmethod
    def _both(one: list[Way], other: list[Way]) -> list[Way]:
        return list({way.same(): way for way in [*one, *other]}.values())

    @staticmethod
    def _inside(line: Any, down: set[ast.AST]) -> Optional[list[Any]]:
        """The lines inside this `if` or loop that lead to the place we are going to, or None when that is this line itself."""
        blocks = [getattr(line, part, None) for part in ("body", "orelse", "finalbody")]
        blocks += [part.body for part in [*getattr(line, "handlers", []), *getattr(line, "cases", [])]]
        return next((b for b in blocks if isinstance(b, list) and any(part in down for part in b)), None)

    def _goes_round(self, module: "Module", loop: ast.For) -> bool:
        """A loop over a list that is written in the code runs. Over anything else, it may not."""
        source, _ = self.repo.value(module, loop.iter)
        return isinstance(source, (ast.List, ast.Tuple, ast.Set)) and bool(source.elts) or isinstance(source, ast.Dict) and bool(source.keys)

    def _line(self, module: "Module", line: Any, name: str, now: list[Way]) -> list[Way]:
        if isinstance(line, (ast.Assign, ast.AnnAssign)):
            for target in line.targets if isinstance(line, ast.Assign) else [line.target]:
                if dotted_name(target) == name and isinstance(target, (ast.Name, ast.Attribute)):
                    return [Way(line.value if line.value is not None else ast.Constant(None), module)]
                if isinstance(target, ast.Subscript) and dotted_name(target.value) == name:  # stops["pay"] = True
                    return self._more(now, ("key", target.slice, line.value))
                if isinstance(target, ast.Attribute) and dotted_name(target.value) == name and line.value is not None:
                    return self._more(now, ("key", ast.Constant(target.attr), line.value))
        elif isinstance(line, ast.AugAssign) and dotted_name(line.target) == name:
            return self._more(now, ("all", None, line.value))
        elif isinstance(line, ast.Delete) and any(isinstance(t, ast.Subscript) and dotted_name(t.value) == name for t in line.targets):
            return [Way(UNREAD, module)]
        elif isinstance(line, ast.Expr) and isinstance(line.value, ast.Call):
            return self._put_in(module, line.value, name, now)
        elif isinstance(line, ast.Expr):  # ask && stops.push("pay")
            for call in ast.walk(line.value):
                if isinstance(call, ast.Call):
                    now = self._both(now, self._put_in(module, call, name, now))
        return now

    @staticmethod
    def _more(now: list[Way], *parts: tuple[str, Any, ast.AST]) -> list[Way]:
        return [Way(way.value, way.home, way.more + parts) for way in now]

    def _put_in(self, module: "Module", call: ast.Call, name: str, now: list[Way]) -> list[Way]:
        """`stops.append("pay")`, `stops.extend(more)`, `table.update(more)`, `Object.assign(table, more)`."""
        func = call.func
        if not isinstance(func, ast.Attribute):
            return now
        if dotted_name(func) == "Object.assign" and call.args and dotted_name(call.args[0]) == name:
            return self._more(now, *(("all", None, part) for part in call.args[1:]))
        if dotted_name(func.value) != name:
            return now
        if func.attr in {"append", "add", "insert", "unshift"} and call.args:
            made = [("one", None, copy.args[-1]) for copy in self.repo.unrolled(module, call)]
            loop: Any = module.parents.get(call)
            while loop is not None and not isinstance(loop, (ast.For, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                loop = module.parents.get(loop)
            if isinstance(loop, ast.For) and len(made) == 1 and dotted_name(made[0][2]) == dotted_name(loop.target):
                made = [("all", None, loop.iter)]  # for t in made_elsewhere(): stops.append(t)
            return self._more(now, *made)
        if func.attr in {"extend", "update"} and call.args:
            return self._more(now, ("all", None, call.args[0]))
        if func.attr in {"clear", "pop", "remove", "splice", "shift", "discard", "popitem"}:
            return [Way(UNREAD, module)]
        return now

    # ---- what is in them ---------------------------------------------------------------------

    def held(self, module: "Module", node: Optional[ast.AST], read: Callable[[ast.AST, "Module"], Optional[Found]], depth: int = 5) -> Found:
        """What a list holds. `read` says what one element stands for, or None when it can't tell."""
        if not depth:
            return Found(unread=True)
        found = either([self._held(way, read, depth) for way in self.ways(module, node)])
        if depth == 5:  # what other code puts in, such as another method of the class: we saw it, and can't say when it happens
            for item, home in self.repo.items(module, node):
                item, home = self.repo.value(home, item)
                other = read(item, home) if item is not None else None
                found.maybe = {**(other.maybe if other else {}), **found.maybe}
        return found

    def _held(self, way: Way, read: Callable[[ast.AST, "Module"], Optional[Found]], depth: int) -> Found:
        value, home, found = way.value, way.home, Found()
        inner: Optional[list[ast.AST]] = None
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            inner = [part.value if isinstance(part, ast.Starred) else part for part in value.elts]
        elif isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.BitOr)):
            inner = [value.left, value.right]
        elif isinstance(value, ast.Call) and dotted_name(value.func).split(".")[-1] in SAME and value.args:
            inner = value.args[:1]
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and home.language != "Python":
            keeps = value.func.attr in SAME_IN_SCRIPT or value.func.attr == "filter" and value.args and dotted_name(value.args[0]) == "Boolean"
            if keeps:
                inner = [value.func.value]
            elif typescript.parts_of(self.repo, home, value) is not None:  # nodes.filter(isRisky): some of them, and we can't tell which
                some = self.held(home, value.func.value, read, depth - 1)
                found.add(Found({}, some.maybe, True))
                inner = []
        if inner is None:
            if value is None or isinstance(value, ast.Constant) and not value.value:
                inner = []
            else:
                said = read(value, home) if value is not UNREAD else None
                found.add(said if said is not None else Found(unread=True))
        for part in inner or []:
            found.add(self.held(home, part, read, depth - 1))
        for kind, _, part in way.more:
            found.add(self.held(home, part, read, depth - 1) if kind != "key" else Found(unread=True))
        return found

    def table(self, module: "Module", node: Optional[ast.AST], depth: int = 5) -> Found:
        """The keys of a table, each with the places its value comes from: `{"issue_refund": True}`."""
        return either_table([self._table(way, depth) for way in self.ways(module, node)]) if depth else Found(unread=True)

    def _table(self, way: Way, depth: int) -> Found:
        value, home, found = way.value, way.home, Found()
        rows: list[tuple[Optional[ast.AST], ast.AST]] = []
        if isinstance(value, ast.Dict):
            rows = list(zip(value.keys, value.values))
        elif isinstance(value, ast.Call) and dotted_name(value.func) == "dict":
            rows = [(ast.Constant(k.arg) if k.arg else None, k.value) for k in value.keywords] + [(None, part) for part in value.args]
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            rows = [(None, value.left), (None, value.right)]
        elif not (value is None or isinstance(value, ast.Constant) and not value.value):
            found.unread = True
        rows += [(key if kind == "key" else None, part) for kind, key, part in way.more]
        for key, part in rows:
            if key is None:
                more = self.table(home, part, depth - 1)
                found = Found({**found.sure, **more.sure}, {k: found.maybe.get(k, []) + more.maybe.get(k, []) for k in {**found.maybe, **more.maybe}}
                              | {k: v for k, v in more.sure.items()}, found.unread or more.unread)
            elif name := text_of(key) or self.repo.string(home, key):
                found.sure[name] = found.maybe[name] = [(part, home)]
            else:
                found.unread = True
        return found

    def given(self, module: "Module", call: ast.Call, *names: str) -> tuple[list[tuple[ast.AST, "Module"]], bool]:
        """The values a call gives one of its settings, one for each way, and whether it gives one every way.
        Follows `**options`, and in TypeScript an options object that has a name."""
        for each in call.keywords:
            if each.arg in names:
                return [(each.value, module)], True
        found = Found()
        whole = [k.value for k in call.keywords if k.arg is None]
        if module.language != "Python":
            whole += [part for part in call.args[:1] if isinstance(part, (ast.Name, ast.Attribute, ast.IfExp, ast.Call, ast.BoolOp))]
        for part in whole:
            here = self.table(module, part)
            found = Found({**found.sure, **here.sure}, {**found.maybe, **here.maybe}, found.unread or here.unread)
        key = next((n for n in names if n in found.maybe), None)
        return ([], False) if key is None else (found.sure.get(key) or found.maybe[key], key in found.sure)


def either_table(ways: list[Found]) -> Found:
    """Like `either`, and a key that is there every way keeps the value it has in each of them."""
    found = either(ways)
    found.sure = {key: [value for way in ways for value in way.sure[key]] for key in found.sure}
    found.maybe = {key: [value for way in ways for value in way.maybe.get(key, [])] for key in found.maybe}
    return found
