"""VSL gate recognition for TypeScript/JavaScript and C#.

The same wiring vsl.py reads from Python's AST, read here by pattern, since
the engine analyses these languages by pattern too:

- TypeScript/JavaScript, @supersemantics/vsl-core and @supersemantics/vsl-langgraph:
  ``new PreNode({name})`` / ``new Invariant({name})``, ``adapter.compilePreNode(x)``,
  graph nodes ``.addNode("n", gatedNode(gate, inner))``, the gate-node pattern
  ``.addConditionalEdges("gateNode", routeOnDenial("blocked", "next"))``, and
  an explicit ``await gate(...)``.
- C#, SuperSemantics.Vsl and SuperSemantics.Vsl.AgentFramework:
  ``Invariant X = new(name, ...)`` / ``new PreNode(name, ...)``,
  ``adapter.CompileInvariant(x)``, ``.UseVslGate(gate, "tool")`` /
  ``.UseVslGates([gates], functionName: "tool")`` with
  ``AIFunctionFactory.Create(Tools.Method, "tool")``, and ``await gate(...)``.
- Both: ``writeGateDecision`` / ``WriteGateDecision`` and ``writeAction`` /
  ``WriteAction`` record decisions and actions.

Like vsl.py it reads the wiring only; it does not run anything.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

JS_EXTENSIONS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"})
CS_EXTENSIONS = frozenset({".cs"})

_JS_IMPORTS_VSL = re.compile(r"""(?:from\s+|require\(\s*)["']@supersemantics/vsl-(?:core|langgraph)["']""")
_CS_USES_VSL = re.compile(r"^\s*using\s+SuperSemantics\.Vsl\b", re.M)

_JS_FUNCTION = re.compile(r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(")
_JS_ARROW = re.compile(
    r"(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+?)?=>"
)
_CS_METHOD = re.compile(
    r"(?:public|private|internal|protected)(?:\s+(?:static|async|override|virtual|sealed|partial|readonly))*"
    r"\s+[\w<>\[\],.? ]+?\s+([A-Z]\w*)\s*\("
)

_JS_CONSTRUCT = re.compile(r"(?:(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::\s*\w+)?\s*=\s*)?new\s+(PreNode|Invariant|ClusterPreNode)\s*\(")
_CS_CONSTRUCT = re.compile(
    r"(?:\b(PreNode|Invariant|var)\s+([A-Za-z_]\w*)\s*=\s*)?new\s*(PreNode|Invariant)?\s*\(\s*([^,)\n]+)"
)
_CS_CONST = re.compile(r"\bconst\s+string\s+([A-Za-z_]\w*)\s*=\s*\"([^\"]*)\"")
# `gate = adapter.compileInvariant(x)`, or straight off a new adapter:
# `gate = new LangGraphAdapter().compileInvariant(x)`.
_JS_COMPILE = re.compile(
    r"([A-Za-z_$][\w$]*)\s*=\s*(?:new\s+[\w$.]+\s*\([^)]*\)\s*)?[\w$.]*\.compile(PreNode|Invariant)\(\s*([\w$.]+)"
)
_CS_COMPILE = re.compile(
    r"([A-Za-z_]\w*)\s*=\s*(?:new\s*[\w.]*\s*\([^)]*\)\s*)?[\w.]*\.Compile(PreNode|Invariant)\(\s*([\w.]+)"
)

_JS_ADD_NODE = re.compile(r"\.addNode\(\s*[\"'`]([^\"'`]+)[\"'`]\s*,\s*(gatedNode\(\s*([\w$.]+)\s*,\s*([\w$.]+)|[\w$.]+)")
_JS_ROUTE = re.compile(
    r"\.addConditionalEdges\(\s*[\"'`]([^\"'`]+)[\"'`]\s*,\s*routeOnDenial\(\s*[\"'`]([^\"'`]+)[\"'`]\s*,\s*[\"'`]([^\"'`]+)[\"'`]"
)
_CS_USE_GATE = re.compile(r"\.UseVslGates?\(\s*(\[[^\]]*\]|[\w.]+)\s*(?:,\s*(?:functionName:\s*)?\"([^\"]+)\")?")
_CS_TOOL = re.compile(r"AIFunctionFactory\.Create\(\s*(?:[\w.]+\.)?([A-Za-z_]\w*)\s*,\s*(?:name:\s*)?\"([^\"]+)\"")
_AWAIT_GATE = re.compile(r"\bawait\s+([A-Za-z_$][\w$]*)\s*\(")


def _brace_end(text: str, open_at: int) -> int:
    """Index of the brace closing the one at `open_at`, skipping strings and comments."""
    depth, i, n = 0, open_at, len(text)
    while i < n:
        c = text[i]
        if c in "\"'`":
            quote, i = c, i + 1
            while i < n and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
        elif text.startswith("//", i):
            i = text.find("\n", i)
            if i < 0:
                return n - 1
        elif text.startswith("/*", i):
            i = text.find("*/", i)
            if i < 0:
                return n - 1
            i += 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _paren_end(text: str, open_at: int) -> int:
    """Index of the parenthesis closing the one at `open_at`, skipping strings."""
    depth, i, n = 0, open_at, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            quote, i = c, i + 1
            while i < n and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _enclosing_block_end(text: str, index: int) -> Optional[int]:
    """Last line of the innermost `{...}` block holding `index`, or None."""
    depth, i = 0, index
    while i > 0:
        i -= 1
        c = text[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                return _line_of(text, _brace_end(text, i))
            depth -= 1
    return None


def _cs_methods(text: str) -> Dict[str, Tuple[int, int]]:
    """C# method name -> (first line, last line). Parameters may hold attributes
    such as [Description("...")], so the parameter list is matched by counting
    parentheses."""
    found: Dict[str, Tuple[int, int]] = {}
    for m in _CS_METHOD.finditer(text):
        name = m.group(1)
        if name in found:
            continue
        close = _paren_end(text, m.end() - 1)
        if close < 0:
            continue
        after = text[close + 1:close + 400].lstrip()
        start = _line_of(text, m.start())
        if after.startswith("where") or after.startswith("{"):
            brace = text.find("{", close)
            if brace >= 0:
                found[name] = (start, _line_of(text, _brace_end(text, brace)))
        elif after.startswith("=>"):
            semi = text.find(";", close)
            found[name] = (start, _line_of(text, semi if semi >= 0 else len(text) - 1))
    return found


def _functions(text: str, is_cs: bool) -> Dict[str, Tuple[int, int]]:
    """Function or method name -> (first line, last line)."""
    if is_cs:
        return _cs_methods(text)
    found: Dict[str, Tuple[int, int]] = {}
    patterns = (_JS_FUNCTION, _JS_ARROW)
    for pattern in patterns:
        for m in pattern.finditer(text):
            name = m.group(1)
            if name in found:
                continue
            start = _line_of(text, m.start())
            rest = m.end()
            brace = text.find("{", rest)
            semi = text.find(";", rest)
            arrow_expr = text[rest - 2:rest] == "=>" or text[m.end() - 2:m.end()] == "=>"
            if brace >= 0 and (semi < 0 or brace < semi or not arrow_expr):
                end = _line_of(text, _brace_end(text, brace))
            else:
                end = _line_of(text, semi if semi >= 0 else len(text) - 1)
            found[name] = (start, max(start, end))
    return found


def _object_name(text: str, at: int) -> Optional[str]:
    """`name: "..."` in the object literal starting at `at` (JS)."""
    brace = text.find("{", at, at + 40)
    if brace < 0:
        return None
    body = text[brace:_brace_end(text, brace) + 1]
    m = re.search(r"\bname\s*:\s*[\"'`]([^\"'`]+)[\"'`]", body)
    return m.group(1) if m else None


def analyse_pattern_files(
    parsed_files: List[dict],
    base_path: Path,
    report,
    gate_label: Callable[[str, Optional[str]], str],
    make_scope: Callable[..., object],
    make_gate: Callable[..., object],
) -> None:
    """Add what the TypeScript/JavaScript and C# files declare and wire to `report`."""
    vsl_files: List[Tuple[str, str, bool]] = []  # (rel, text, is_cs) that use VSL
    pattern_files: List[Tuple[str, str, bool]] = []  # every TS/JS and C# file
    for fd in parsed_files:
        ext = (fd.get("extension") or "").lower()
        if ext not in JS_EXTENSIONS and ext not in CS_EXTENSIONS:
            continue
        text = fd.get("content") or ""
        is_cs = ext in CS_EXTENSIONS
        try:
            rel = str(Path(fd["path"]).relative_to(base_path)).replace("\\", "/")
        except ValueError:
            rel = str(fd["path"]).replace("\\", "/")
        pattern_files.append((rel, text, is_cs))
        if _CS_USES_VSL.search(text) if is_cs else _JS_IMPORTS_VSL.search(text):
            vsl_files.append((rel, text, is_cs))
    if not vsl_files:
        return
    report.detected = True

    consts: Dict[str, str] = {}
    for _, text, is_cs in vsl_files:
        if is_cs:
            consts.update({m.group(1): m.group(2) for m in _CS_CONST.finditer(text)})

    labels: Dict[str, str] = {}  # variable (last name segment) holding a gate -> label

    def label_of(var: Optional[str]) -> str:
        key = (var or "").split(".")[-1]
        return labels.get(key, f"VSL gate '{key}'" if key else "VSL gate")

    # Declared gates, then compiled gates.
    for rel, text, is_cs in vsl_files:
        for m in (_CS_CONSTRUCT if is_cs else _JS_CONSTRUCT).finditer(text):
            if is_cs:
                declared_type, var, new_type, first_arg = m.group(1), m.group(2), m.group(3), m.group(4).strip()
                kind = new_type or (declared_type if declared_type in ("PreNode", "Invariant") else None)
                if kind is None:
                    continue
                if first_arg.startswith('"'):
                    name = first_arg.strip('"')
                else:
                    name = consts.get(first_arg.split(".")[-1].split(":")[-1].strip())
            else:
                var, js_kind = m.group(1), m.group(2)
                kind = "PreNode" if js_kind == "ClusterPreNode" else js_kind
                name = _object_name(text, m.end() - 1)
            label = gate_label(kind, name)
            report.gates.append(make_gate(kind=kind, name=name, location=f"{rel}:{_line_of(text, m.start())}"))
            if var:
                labels[var] = label
    for rel, text, is_cs in vsl_files:
        for m in (_CS_COMPILE if is_cs else _JS_COMPILE).finditer(text):
            var, kind, construct = m.group(1), m.group(2), m.group(3)
            report.compiled_gates.add(var)
            labels[var] = labels.get(construct.split(".")[-1], gate_label(kind, None))

    def add_action(rel: str, fns: Dict[str, Tuple[int, int]], fn: Optional[str], gate: str, label: str) -> None:
        if fn and fn in fns:
            start, end = fns[fn]
            report.gated_scopes.append(make_scope(file=rel, function=fn, start=start, end=end, gate=gate))
            report.guarded_actions.append({"file": rel, "line": start, "start": start, "end": end, "name": label, "gate": gate})

    functions = {rel: _functions(text, is_cs) for rel, text, is_cs in pattern_files}
    cs_tools: Dict[str, str] = {}  # tool name -> method name
    cs_gated: Dict[str, str] = {}  # tool name -> gate label
    for rel, text, is_cs in vsl_files:
        fns = functions[rel]
        if re.search(r"\bwriteGateDecision\(|\bWriteGateDecision\(", text):
            report.records_gate_decisions = True
        if re.search(r"\bwriteAction\(|\bWriteAction\(", text):
            report.records_actions = True

        if not is_cs:
            node_functions: Dict[str, str] = {}
            gate_nodes: Dict[str, str] = {}
            for m in _JS_ADD_NODE.finditer(text):
                node, gate_var, inner = m.group(1), m.group(3), m.group(4)
                if gate_var:
                    gate_nodes[node] = label_of(gate_var)
                    node_functions[node] = inner.split(".")[-1]
                    # gatedNode(gate, inner): inner runs behind the gate.
                    if inner in fns:
                        start, end = fns[inner]
                        report.gated_scopes.append(make_scope(file=rel, function=inner, start=start, end=end, gate=gate_nodes[node]))
                else:
                    node_functions[node] = m.group(2).split(".")[-1]
            for m in _JS_ROUTE.finditer(text):
                source, blocked, allowed = m.group(1), m.group(2), m.group(3)
                report.denial_nodes.setdefault(rel, {})[blocked] = f"VSL denial route to '{blocked}'"
                if source in gate_nodes and allowed not in gate_nodes and allowed in node_functions:
                    report.gated_graph_nodes.setdefault(rel, {})[allowed] = gate_nodes[source]
                    add_action(rel, fns, node_functions[allowed], gate_nodes[source], f"graph node {allowed}")
        else:
            for m in _CS_USE_GATE.finditer(text):
                gates, tool = m.group(1), m.group(2)
                first = gates.strip("[] ").split(",")[0].strip() if gates else None
                if tool:
                    cs_gated[tool] = label_of(first)
            for m in _CS_TOOL.finditer(text):
                cs_tools[m.group(2)] = m.group(1)

        # await gate(...): the code after it in that function is guarded.
        for m in _AWAIT_GATE.finditer(text):
            var = m.group(1)
            if var not in report.compiled_gates:
                continue
            line = _line_of(text, m.start())
            for fn, (start, end) in fns.items():
                if start <= line <= end:
                    report.gated_scopes.append(make_scope(file=rel, function=fn, start=line, end=end, gate=label_of(var)))
                    break
            else:
                # An anonymous function, such as a tool's handler: the rest of
                # the block the gate is awaited in.
                end = _enclosing_block_end(text, m.start())
                if end is not None:
                    report.gated_scopes.append(
                        make_scope(file=rel, function="(anonymous)", start=line, end=end, gate=label_of(var))
                    )

    # C#: a tool a UseVslGate(s) call names, defined by the method AIFunctionFactory
    # wraps. Credited where exactly one VSL file defines a method of that name.
    for tool, gate in cs_gated.items():
        method = cs_tools.get(tool)
        if not method:
            continue
        defining = [rel for rel, _, is_cs in pattern_files if is_cs and method in functions[rel]]
        if len(defining) == 1:
            report.gated_tools[tool] = gate
            add_action(defining[0], functions[defining[0]], method, gate, f"tool {tool}")
