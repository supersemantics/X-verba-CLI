"""Tools an agent's model can call, in TypeScript/JavaScript and C#.

Python tools are found from the AST (``@tool``, see engine._agent_tool_actions).
These languages are analysed by pattern, so their tool definitions are found
by pattern too. Each tool is one consequential action, ungoverned unless a VSL
gate covers it or the scan sees a guard in front of it, exactly as for Python.

TypeScript/JavaScript, only in files that import the framework:

- LangChain.js: ``tool(fn, { name })`` from ``@langchain/core/tools``,
  ``new DynamicStructuredTool({ name })`` / ``new DynamicTool({ name })``, and
  ``class X extends StructuredTool`` / ``extends Tool``.
- OpenAI Agents SDK: ``tool({ name, execute })`` from ``@openai/agents``.
- Vercel AI SDK: ``tool({ execute })`` from ``ai``, named by the key or
  variable it is assigned to.
- Mastra: ``createTool({ id })`` from ``@mastra/core``.
- MCP servers: ``server.tool("name", ...)`` / ``server.registerTool("name", ...)``
  from ``@modelcontextprotocol/sdk``.

C#:

- Microsoft.Extensions.AI / Microsoft Agent Framework:
  ``AIFunctionFactory.Create(Tools.Method, "name")``. Placed on the method it
  wraps when exactly one C# file defines it, so a VSL gate on that method is
  credited to the same tool.
- Semantic Kernel: methods marked ``[KernelFunction]``.
- MCP C# SDK: methods marked ``[McpServerTool]``.
- OpenAI .NET: ``ChatTool.CreateFunctionTool("name", ...)``.

It reads the code only; it does not run anything.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .vsl_patterns import CS_EXTENSIONS, JS_EXTENSIONS, _cs_methods, _line_of

# ── Matching brackets, skipping strings and comments ────────────────────────

_OPEN = {"(": ")", "{": "}", "[": "]"}


def _close_of(text: str, open_at: int) -> int:
    """Index of the bracket closing the one at `open_at`, or -1."""
    stack: List[str] = []
    i, n = open_at, len(text)
    while i < n:
        c = text[i]
        if c in "\"'`":
            quote, i = c, i + 1
            while i < n and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
        elif text.startswith("//", i):
            nl = text.find("\n", i)
            if nl < 0:
                return -1
            i = nl
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                return -1
            i = end + 1
        elif c in _OPEN:
            stack.append(_OPEN[c])
        elif c in ")}]":
            if not stack or stack.pop() != c:
                return -1
            if not stack:
                return i
        i += 1
    return -1


def _top_level_args(text: str, open_at: int, close_at: int) -> List[str]:
    """The arguments of the call whose parentheses are at open_at..close_at."""
    args, depth, start, i = [], 0, open_at + 1, open_at + 1
    while i < close_at:
        c = text[i]
        if c in "\"'`":
            quote, i = c, i + 1
            while i < close_at and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
        elif text.startswith("//", i):
            i = max(i, text.find("\n", i))
        elif text.startswith("/*", i):
            i = max(i, text.find("*/", i + 2) + 1)
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            args.append(text[start:i].strip())
            start = i + 1
        i += 1
    last = text[start:close_at].strip()
    if last:
        args.append(last)
    return args


_STRING = re.compile(r"""^\s*(["'`])((?:\\.|(?!\1).)*)\1""", re.S)


def _string_value(expr: str) -> Optional[str]:
    m = _STRING.match(expr)
    if m and "${" not in m.group(2):
        return m.group(2)
    return None


def _object_prop(obj: str, keys: Tuple[str, ...]) -> Optional[str]:
    """A top-level string property of an object literal, e.g. `name: "x"`."""
    if not obj.startswith("{"):
        return None
    close = _close_of(obj, 0)
    if close < 0:
        return None
    for part in _top_level_args("(" + obj[1:close] + ")", 0, close):
        m = re.match(r"""^["']?([A-Za-z_$][\w$]*)["']?\s*:\s*(.+)$""", part, re.S)
        if m and m.group(1) in keys:
            value = _string_value(m.group(2))
            if value:
                return value
    return None


# ── TypeScript / JavaScript ──────────────────────────────────────────────────

def _imports(text: str, modules: str, name: Optional[str] = None) -> bool:
    """The file imports from one of `modules` (a regex), optionally the binding `name`."""
    if name:
        named = re.compile(
            r"import\s*(?:type\s+)?\{[^}]*\b" + re.escape(name) + r"\b(?!\s+as)[^}]*\}\s*from\s*[\"'](?:"
            + modules + r")[\"']"
        )
        required = re.compile(
            r"\{[^}]*\b" + re.escape(name) + r"\b[^}]*\}\s*=\s*require\(\s*[\"'](?:" + modules + r")[\"']"
        )
        return bool(named.search(text) or required.search(text))
    return bool(re.search(r"(?:from\s*|require\(\s*|import\s*)[\"'](?:" + modules + r")[\"']", text))


_LANGCHAIN = r"@langchain/core/tools|langchain/tools|@langchain/core|langchain"
_OPENAI_AGENTS = r"@openai/agents|@openai/agents-core|@openai/agents-openai"
_VERCEL_AI = r"ai"
_MASTRA = r"@mastra/core|@mastra/core/tools"
_MCP = r"@modelcontextprotocol/(?:sdk|server)(?:/[\w./-]+)?"

_TOOL_CALL = re.compile(r"(?<![\w$.])tool\s*\(")
_CREATE_TOOL = re.compile(r"(?<![\w$.])createTool\s*\(")
_DYNAMIC_TOOL = re.compile(r"\bnew\s+(DynamicStructuredTool|DynamicTool)\s*\(")
_CLASS_TOOL = re.compile(r"\bclass\s+([A-Za-z_$][\w$]*)\s+extends\s+(?:StructuredTool|Tool)\b[^{]*\{")
_MCP_TOOL = re.compile(r"\.(?:tool|registerTool)\s*\(")
_ASSIGNED = re.compile(r"""(?:([A-Za-z_$][\w$]*)|["']([^"']+)["'])\s*(?::\s*[\w$.<>\[\]]+\s*)?[:=]\s*(?:await\s+)?$""")


_FACTORY_ARROW = re.compile(
    r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?\([^)]*\)\s*(?::[^=]+?)?=>\s*(?:\{\s*return\s*)?$",
    re.S,
)


def _assigned_name(text: str, at: int) -> Optional[str]:
    """`getWeather` in `getWeather: tool(` or `const getWeather = tool(`, or
    `createDocument` in `const createDocument = (props) => tool(`."""
    line_start = text.rfind("\n", 0, at) + 1
    m = _ASSIGNED.search(text[line_start:at])
    if m:
        return m.group(1) or m.group(2)
    m = _FACTORY_ARROW.search(text[max(0, at - 300):at])
    return m.group(1) if m else None


def _const_string(text: str, ident: str) -> Optional[str]:
    """The value of `const ident = "..."` in the file."""
    m = re.search(r"\bconst\s+" + re.escape(ident) + r"\s*(?::\s*\w+\s*)?=\s*([\"'`][^\"'`]*[\"'`])", text)
    return _string_value(m.group(1)) if m else None


def _js_tools(rel: str, text: str) -> List[dict]:
    found: List[dict] = []

    def add(at: int, open_paren: int, name: Optional[str], framework: str) -> None:
        close = _close_of(text, open_paren)
        if close < 0:
            return
        start = _line_of(text, at)
        found.append({
            "file": rel, "line": start, "start": start, "end": _line_of(text, close),
            "name": name or "anonymous tool", "framework": framework,
        })

    langchain = _imports(text, _LANGCHAIN)
    tool_sources = [
        (src, fw) for src, fw in (
            (_LANGCHAIN, "langchain"), (_OPENAI_AGENTS, "openai_agents_sdk"), (_VERCEL_AI, "vercel_ai"),
        ) if _imports(text, src, "tool")
    ]
    if tool_sources:
        framework = tool_sources[0][1]
        for m in _TOOL_CALL.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            if close < 0:
                continue
            args = _top_level_args(text, open_paren, close)
            name = None
            for arg in reversed(args):  # tool(fn, { name }) or tool({ name, execute })
                name = _object_prop(arg, ("name",))
                if name:
                    break
            add(m.start(), open_paren, name or _assigned_name(text, m.start()), framework)

    if _imports(text, _MASTRA, "createTool"):
        for m in _CREATE_TOOL.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            args = _top_level_args(text, open_paren, close) if close > 0 else []
            name = _object_prop(args[0], ("id", "name")) if args else None
            add(m.start(), open_paren, name or _assigned_name(text, m.start()), "mastra")

    if langchain:
        for m in _DYNAMIC_TOOL.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            args = _top_level_args(text, open_paren, close) if close > 0 else []
            name = _object_prop(args[0], ("name",)) if args else None
            add(m.start(), open_paren, name or _assigned_name(text, m.start()), "langchain")
        for m in _CLASS_TOOL.finditer(text):
            brace = m.end() - 1
            close = _close_of(text, brace)
            if close < 0:
                continue
            body = text[brace:close]
            named = re.search(r"""\bname\s*(?::\s*\w+\s*)?=\s*["'`]([^"'`]+)["'`]""", body)
            start = _line_of(text, m.start())
            found.append({
                "file": rel, "line": start, "start": start, "end": _line_of(text, close),
                "name": named.group(1) if named else m.group(1), "framework": "langchain",
            })

    if _imports(text, _MCP):
        for m in _MCP_TOOL.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            if close < 0:
                continue
            args = _top_level_args(text, open_paren, close)
            first = args[0] if args else ""
            name = _string_value(first)
            if name is None and re.fullmatch(r"[A-Za-z_$][\w$]*", first):
                name = _const_string(text, first)  # const name = "echo"; server.registerTool(name, ...)
            if name:  # server.tool("name", ...): a registered MCP tool
                add(m.start(), open_paren, name, "mcp")
    return found


# ── C# ────────────────────────────────────────────────────────────────────────

_CS_FACTORY = re.compile(r"\bAIFunctionFactory\.Create\s*\(")
# [KernelFunction], [KernelFunction("name")], [McpServerTool(Name = "x"), Description("...")]
_CS_ATTRIBUTE = re.compile(r"\[\s*(KernelFunction|McpServerTool)(?:Attribute)?\b(\s*\([^)]*\))?[^\]]*\]")
_CS_CHAT_TOOL = re.compile(r"\bChatTool\.CreateFunctionTool\s*\(")
_CS_METHOD_REF = re.compile(r"^(?:[\w.]+\.)?([A-Za-z_]\w*)$")
_CS_HEADER = re.compile(
    r"(?:public|private|internal|protected)(?:\s+(?:static|async|override|virtual|sealed|partial|new))*"
    r"\s+[\w<>\[\],.? ]+?\s+([A-Za-z_]\w*)\s*\("
)


def _cs_named_arg(args: List[str], names: Tuple[str, ...], position: Optional[int]) -> Optional[str]:
    # `name: "x"` (a named argument) or `Name = "x"` (an attribute property).
    for arg in args:
        m = re.match(r"^([A-Za-z_]\w*)\s*[:=]\s*(.+)$", arg, re.S)
        if m and m.group(1) in names:
            return _string_value(m.group(2))
    positional = [a for a in args if not re.match(r"^[A-Za-z_]\w*\s*[:=]", a)]
    if position is not None and len(positional) > position:
        return _string_value(positional[position])
    return None


def _cs_tools(files: List[Tuple[str, str]]) -> List[dict]:
    found: List[dict] = []
    methods = {rel: _cs_methods(text) for rel, text in files}

    def defining(method: str) -> Optional[Tuple[str, int, int]]:
        hits = [(rel, *methods[rel][method]) for rel, _ in files if method in methods[rel]]
        return hits[0] if len(hits) == 1 else None

    for rel, text in files:
        for m in _CS_FACTORY.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            if close < 0:
                continue
            args = _top_level_args(text, open_paren, close)
            target = args[0] if args else ""
            literal = _cs_named_arg(args[1:], ("name",), 0)
            if literal is None and re.fullmatch(r"[a-z_]\w*", target):
                # Create(method, ...) on a variable with no name given: a
                # library building tools generically, not a tool of its own.
                continue
            ref = _CS_METHOD_REF.match(target)
            method = ref.group(1) if ref else None
            name = literal or method or _assigned_name(text, m.start())
            place = defining(method) if method else None
            if place:
                def_rel, start, end = place
                found.append({"file": def_rel, "line": start, "start": start, "end": end,
                              "name": name or "anonymous tool", "framework": "microsoft_extensions_ai"})
            else:
                start = _line_of(text, m.start())
                found.append({"file": rel, "line": start, "start": start, "end": _line_of(text, close),
                              "name": name or "anonymous tool", "framework": "microsoft_extensions_ai"})

        for m in _CS_ATTRIBUTE.finditer(text):
            header = _CS_HEADER.search(text, m.end())
            # The attribute must belong to the next method: only other
            # attributes and whitespace may sit between them.
            if not header or not re.fullmatch(r"(?:\s*\[[^\]]*\])*\s*", text[m.end():header.start()]):
                continue
            method = header.group(1)
            arg = (m.group(2) or "").strip()
            arg = arg[1:-1].strip() if arg.startswith("(") and arg.endswith(")") else ""
            explicit = None
            if arg:
                parts = _top_level_args("(" + arg + ")", 0, len(arg) + 1)
                explicit = _cs_named_arg(parts, ("Name", "name"), 0)
            span = methods[rel].get(method)
            start = span[0] if span else _line_of(text, header.start())
            end = span[1] if span else start
            framework = "semantic_kernel" if m.group(1) == "KernelFunction" else "mcp"
            found.append({"file": rel, "line": start, "start": start, "end": end,
                          "name": explicit or method, "framework": framework})

        for m in _CS_CHAT_TOOL.finditer(text):
            open_paren = m.end() - 1
            close = _close_of(text, open_paren)
            if close < 0:
                continue
            args = _top_level_args(text, open_paren, close)
            name = _cs_named_arg(args, ("functionName",), 0)
            start = _line_of(text, m.start())
            found.append({"file": rel, "line": start, "start": start, "end": _line_of(text, close),
                          "name": name or "anonymous tool", "framework": "openai"})
    return found


# ── Entry point ───────────────────────────────────────────────────────────────

def find_tools(parsed_files: List[dict], base_path: Path) -> List[dict]:
    """Every TypeScript/JavaScript and C# tool definition, one per place:
    {file, line, start, end, name, framework}."""
    js: List[Tuple[str, str]] = []
    cs: List[Tuple[str, str]] = []
    for fd in parsed_files:
        ext = (fd.get("extension") or "").lower()
        if ext not in JS_EXTENSIONS and ext not in CS_EXTENSIONS:
            continue
        try:
            rel = str(Path(fd["path"]).relative_to(base_path))
        except ValueError:
            rel = str(fd["path"])
        rel = rel.replace("\\", "/")
        (cs if ext in CS_EXTENSIONS else js).append((rel, fd.get("content") or ""))

    tools: List[dict] = []
    for rel, text in js:
        tools.extend(_js_tools(rel, text))
    if cs:
        tools.extend(_cs_tools(cs))

    seen, unique = set(), []
    for t in tools:
        key = (t["file"], t["line"])
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique
