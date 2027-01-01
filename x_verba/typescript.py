"""Read TypeScript and JavaScript.

The scanner's rules work on Python's syntax tree. This module writes a TypeScript
file down as that same tree, so every rule (what an action changes, which check is
in front of it, whether the AI decides) is the same for both languages. Library
names become their Python ones: `createReactAgent` is `create_react_agent`, and an
options object is a list of named arguments.

It only reads. Nothing in the project is imported or run.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Iterator, Optional

if TYPE_CHECKING:
    from .decision_scan import Effect, Effects, Module, Repo

SUFFIXES = {".ts": "TypeScript", ".tsx": "TypeScript", ".mts": "TypeScript", ".cts": "TypeScript",
            ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript"}
SKIP_DIRS = {".next", ".nuxt", ".output", ".turbo", ".vercel", ".svelte-kit", "coverage", "out", "e2e", "cypress"}
# A project whose files never name one of these holds no agent this version can read.
WORTH_READING = re.compile(rb"""(?:from|import|require\()\s*\(?\s*["'](@langchain/(?!langgraph-sdk|react|vue|svelte|angular)|langchain["'/]|deepagents["'/]|@supersemantics/vsl-)""")
NOT_YET = {  # npm package -> what the report calls it
    "@openai/agents": "OpenAI Agents SDK", "@google/adk": "Google ADK", "@strands-agents/sdk": "AWS Strands",
    "bedrock-agentcore": "AWS Bedrock AgentCore", "rclnodejs": "ROS 2", "@mastra/core": "Mastra", "ai": "Vercel AI SDK",
}
NAMES_NOT_YET = re.compile((r"""(?:from|import|require\()\s*["'](""" + "|".join(map(re.escape, NOT_YET)) + r""")(?:/[\w./-]*)?["']""").encode())

PACKAGES = [  # npm package -> the Python one with the same job
    (r"@langchain/langgraph/prebuilt", "langgraph.prebuilt"), (r"@langchain/langgraph-(supervisor|swarm)", r"langgraph.\1"),
    (r"@langchain/langgraph-checkpoint[\w-]*(/.*)?", "langgraph.checkpoint"), (r"@langchain/langgraph-sdk(/.*)?", "langgraph_sdk"),
    (r"@langchain/langgraph(/.*)?", "langgraph.graph"), (r"@langchain/mcp-adapters", "langchain_mcp_adapters"),
    (r"@langchain/([\w-]+)((/[\w-]+)*)", r"langchain_\1\2"), (r"langchain((/[\w-]+)*)", r"langchain\1"),
    (r"deepagents(/.*)?", "deepagents"), (r"@supersemantics/vsl-([\w-]+)", r"vsl_\1"),
]
LIBRARIES = ("langchain", "langgraph", "deepagents", "vsl_")
TYPES = {"interrupt": "langgraph.types", "Command": "langgraph.types", "Send": "langgraph.types", "NodeInterrupt": "langgraph.errors"}  # where Python keeps these
CALLED = {  # names that aren't just camelCase for snake_case
    "tool": "StructuredTool", "DynamicTool": "Tool", "DynamicStructuredTool": "StructuredTool", "humanInTheLoopMiddleware": "HumanInTheLoopMiddleware",
    "vslToolMiddleware": "VSLToolMiddleware",
    "createOpenAIToolsAgent": "create_openai_tools_agent", "createOpenAIFunctionsAgent": "create_openai_tools_agent",
    "createStructuredChatAgent": "create_tool_calling_agent", "Tool": "BaseTool",
}
METHODS = {
    "addNode": "add_node", "addEdge": "add_edge", "addConditionalEdges": "add_conditional_edges", "setEntryPoint": "set_entry_point", "addSequence": "add_sequence",
    "bindTools": "bind_tools", "withStructuredOutput": "with_structured_output", "withConfig": "with_config", "withRetry": "with_retry",
    "withFallbacks": "with_fallbacks", "getTools": "get_tools", "compilePreNode": "compile_pre_node", "compileInvariant": "compile_invariant",
    "gateTools": "gate_tools", "asTool": "as_tool", "startsWith": "startswith", "endsWith": "endswith", "generateContent": "generate_content", "generateContentStream": "generate_content_stream", "_call": "_run",
    "vslToolMiddleware": "VSLToolMiddleware",
}
CHAINED = {"add_node", "add_edge", "add_conditional_edges", "set_entry_point", "add_sequence"}
GLOBALS = {  # part of the language, so calling them changes nothing outside
    "JSON", "Math", "Date", "Number", "String", "Boolean", "Object", "Array", "BigInt", "Intl", "RegExp", "Set", "Map", "Error", "URL", "URLSearchParams",
    "console", "parseInt", "parseFloat", "isNaN", "encodeURIComponent", "decodeURIComponent", "structuredClone", "Promise", "performance", "crypto", "Symbol",
}
COMPARE = {"==": ast.Eq, "===": ast.Eq, "!=": ast.NotEq, "!==": ast.NotEq, "<": ast.Lt, "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE, "in": ast.In}
MATH = {"+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div, "%": ast.Mod, "**": ast.Pow, "&": ast.BitAnd, "|": ast.BitOr, "^": ast.BitXor,
        "<<": ast.LShift, ">>": ast.RShift, ">>>": ast.RShift}
FUNCTIONS = {"arrow_function", "function_expression", "generator_function", "function"}
SIMPLE = {"as_expression", "satisfies_expression", "non_null_expression", "parenthesized_expression", "instantiation_expression", "type_assertion"}


WRAPS_A_CHECK = re.compile(r"approv|confirm|permission|guard|authori|polic|gate|protect|consent|allow|restrict", re.I)
DATA_WORK = {"process", "merge"}  # processChunk, mergeAnswers: work on the data, unless it is one of these
REAL_THINGS = {"payment", "payments", "order", "orders", "refund", "transaction", "invoice", "claim", "return", "pr", "pull", "branch", "request", "payout", "withdrawal", "transfer", "accounts", "contacts"}
KEPT = re.compile(r"cache|memo|seen|pending|inflight", re.I)  # what a program remembers to save itself work


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])([A-Z])", lambda m: "_" + m[1].lower(), name) if name[:1].islower() else name


@lru_cache(maxsize=None)
def _parser(tsx: bool) -> Any:
    import tree_sitter_typescript
    from tree_sitter import Language, Parser
    return Parser(Language(tree_sitter_typescript.language_tsx() if tsx else tree_sitter_typescript.language_typescript()))


def dotted_path(relative: str) -> str:
    """`src/tools/refund.tool.ts` as `src.tools.refund_tool`, and a folder's `index.ts` as the folder."""
    path = PurePosixPath(relative)
    parts = [p.replace(".", "_") for p in (*path.parts[:-1], path.stem)]
    return ".".join(parts[:-1] if parts[-1] == "index" and len(parts) > 1 else parts)


def is_test(file: str) -> bool:
    return bool(re.search(r"[._-](test|spec|e2e|stories)\.[cm]?[jt]sx?$", file))


class Own(str):
    """The name of the variable a value is given to, for the one function that may carry it."""

    spent = False


class Reader:
    """Writes one file as a Python syntax tree. The names it can't put in the tree are left in `default` and `renamed`."""

    def __init__(self, source: bytes, relative: str) -> None:
        self.source = source
        self.relative = relative
        self.is_index = PurePosixPath(relative).stem == "index"
        self.root = _parser(PurePosixPath(relative).suffix not in {".ts", ".mts", ".cts"}).parse(source).root_node
        self.known: dict[str, str] = {}  # a library's name in this file -> what the scanner calls it
        self.default = ""  # what `export default` stands for
        self.renamed: dict[str, str] = {}  # export { a as b }
        self.before: list[list[ast.stmt]] = [[]]
        self.depth = 0
        self.inlined = False
        self.used: set[str] = set()
        self.declared = {self.text(n.child_by_field_name("name")) for n in self._all(self.root)
                         if n.type in {"function_declaration", "variable_declarator", "class_declaration"} and n.child_by_field_name("name") is not None}

    def module(self) -> ast.Module:
        return ast.Module(body=self.block(self.root), type_ignores=[])

    # ---- helpers ---------------------------------------------------------------------------

    def text(self, node: Any) -> str:
        return self.source[node.start_byte:node.end_byte].decode("utf-8", "replace") if node is not None else ""

    @staticmethod
    def _all(node: Any) -> Iterator[Any]:
        stack = [node]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.named_children)

    @staticmethod
    def at(made: Any, node: Any) -> Any:
        made.lineno, made.col_offset = node.start_point[0] + 1, node.start_point[1]
        made.end_lineno, made.end_col_offset = node.end_point[0] + 1, node.end_point[1]
        return made

    def name(self, text: str, node: Any, store: bool = False) -> ast.Name:
        return self.at(ast.Name(text, ast.Store() if store else ast.Load()), node)

    def constant(self, value: Any, node: Any) -> ast.Constant:
        return self.at(ast.Constant(value), node)

    def assign(self, target: ast.expr, value: ast.expr, node: Any) -> ast.Assign:
        return self.at(ast.Assign([target], value), node)

    def block(self, node: Any) -> list[ast.stmt]:
        """The statements in a block, or a single statement without braces."""
        if node is None:
            return []
        inside = node.named_children if node.type in {"program", "statement_block", "class_static_block"} else [node]
        found = []
        for child in inside:
            self.before.append([])
            made = self.statement(child)
            found += self.before.pop() + made
        return found

    # ---- statements ------------------------------------------------------------------------

    def statement(self, node: Any) -> list[ast.stmt]:
        method = getattr(self, "_" + node.type, None)
        if method is not None:
            return method(node)
        if node.type in {"lexical_declaration", "variable_declaration"}:
            return [s for child in node.named_children if child.type == "variable_declarator" for s in self._declarator(child)]
        if node.type in {"function_declaration", "generator_function_declaration"}:
            return [self.define(node, self.text(node.child_by_field_name("name")))]
        if node.type in {"class_declaration", "abstract_class_declaration"}:
            return [self.class_(node, self.text(node.child_by_field_name("name")))]
        if node.type in {"internal_module", "module", "labeled_statement"}:
            return self.block(node.child_by_field_name("body"))
        return []

    _statement_block = block

    def _import_statement(self, node: Any) -> list[ast.stmt]:
        source = self.string_text(node.child_by_field_name("source"))
        clause = next((c for c in node.named_children if c.type == "import_clause"), None)
        if source is None or clause is None or any(c.type == "type" for c in node.children):
            return []
        made: list[ast.stmt] = []
        for child in clause.named_children:
            if child.type == "identifier":
                made += self.bring(source, [("default", self.text(child))], node)
            elif child.type == "namespace_import":
                made += self.bring(source, [("*", self.text(child.named_children[0]))], node)
            elif child.type == "named_imports":
                made += self.bring(source, [(self.text(s.child_by_field_name("name")), self.text(s.child_by_field_name("alias") or s.child_by_field_name("name")))
                                            for s in child.named_children if s.type == "import_specifier" and not any(c.type == "type" for c in s.children)], node)
        return made

    def bring(self, source: str, names: list[tuple[str, str]], node: Any) -> list[ast.stmt]:
        """An import, as Python would write it. `names` holds (name there, name here)."""
        if source.startswith("."):
            parts = source.split("/")
            up = 1 + sum(p == ".." for p in parts)
            home, level = ".".join(self._file(parts[-1]) if i == len(parts) - 1 else p.replace(".", "_") for i, p in enumerate(parts) if p not in {".", ".."}), up
            home = re.sub(r"(^|\.)index$", "", home)
        else:
            own = re.match(r"(@|~|\$lib|#)/(.+)", source) or re.match(r"(#)([\w-].*)", source) or re.match(r"()((?:src|app|lib)/.+)", source)
            home, level = (".".join([*(p.replace(".", "_") for p in own[2].split("/")[:-1]), self._file(own[2].split("/")[-1])]), 0) if own else (self.library(source), 0)
        made: list[ast.stmt] = []
        for there, here in names:
            if there == "*" or (there == "default" and not level and not home.startswith(LIBRARIES) and ("npm:" in home or "/" in home)):
                if level:  # import * as tools from "./tools"
                    made.append(self.at(ast.ImportFrom(".".join(home.split(".")[:-1]) or None, [ast.alias(home.split(".")[-1], here)], level), node))
                else:
                    made.append(self.at(ast.Import([ast.alias(home, here)]), node))
                continue
            name = there
            if home.startswith(LIBRARIES):
                name = CALLED.get(there) or (there if there in {"createMiddleware"} else snake(there))
                self.known[here] = here = name
            place = TYPES.get(there, home) if home.startswith("langgraph.") else home
            made.append(self.at(ast.ImportFrom(place or None, [ast.alias(name, here)], level), node))
        return made

    @staticmethod
    def _file(name: str) -> str:
        return re.sub(r"\.([cm]?[jt]sx?|json)$", "", name).replace(".", "_")

    @staticmethod
    def library(source: str) -> str:
        for pattern, python in PACKAGES:
            match = re.fullmatch(pattern, source)
            if match:
                return match.expand(python).replace("/", ".").replace("-", "_")
        return "npm:" + source.removeprefix("node:")

    def _export_statement(self, node: Any) -> list[ast.stmt]:
        source, declared = self.string_text(node.child_by_field_name("source")), node.child_by_field_name("declaration")
        if any(c.type == "type" for c in node.children):
            return []
        clause = next((c for c in node.named_children if c.type == "export_clause"), None)
        pairs = [(self.text(s.child_by_field_name("name")), self.text(s.child_by_field_name("alias") or s.child_by_field_name("name")))
                 for s in clause.named_children if s.type == "export_specifier"] if clause is not None else []
        if source is not None:
            if clause is None:
                made = self.bring(source, [("*", "*")], node)
                for each in made:  # `from tools import *`, whatever it was written as
                    if isinstance(each, ast.ImportFrom):
                        inner = each.names[0].name
                        each.module, each.names = ".".join(p for p in (each.module, inner) if p), [ast.alias("*")]
                return [m for m in made if isinstance(m, ast.ImportFrom)]
            return self.bring(source, pairs, node)
        for there, here in pairs:
            if here == "default":
                self.default = there
            elif here != there:
                self.renamed[here] = there
        value = node.child_by_field_name("value")
        is_default = any(c.type == "default" for c in node.children)
        if declared is not None:
            made = self.statement(declared)
            if is_default and made and isinstance(made[-1], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.default = made[-1].name
            return made
        if value is not None and is_default:
            made_value = self.expr(value, "default")
            if isinstance(made_value, ast.Name):
                self.default = made_value.id
                return []
            self.default = "default"
            return [self.assign(self.name("default", node, True), made_value, node)]
        return []

    def _declarator(self, node: Any) -> list[ast.stmt]:
        target, value = node.child_by_field_name("name"), node.child_by_field_name("value")
        if value is None:
            return []
        source = self._required(value)
        if source is not None:
            if target.type == "identifier":
                return self.bring(source, [("*", self.text(target))], node)
            return self.bring(source, [(self.text(k), self.text(v)) for k, v in self._pattern_pairs(target)], node)
        if target.type == "identifier":
            label = self.text(target)
            if self.bare(value).type in FUNCTIONS:
                return [self.define(self.bare(value), label, node)]
            if self.bare(value).type == "class":
                return [self.class_(self.bare(value), label)]
            made = self.expr(value, Own(label))
            if isinstance(made, ast.Name) and made.id == label:  # a graph, already made under this name
                return []
            return [self.assign(self.name(label, target, True), made, node), *self._fields(self.name(label, target), made, node)]
        return self.unpack(target, self.expr(value), node)

    def _fields(self, owner: ast.expr, value: ast.expr, node: Any) -> list[ast.stmt]:
        """`const NODES = {REFUND: "refund"}` also sets `NODES.REFUND`, because that is how TypeScript reads it back."""
        if not isinstance(value, ast.Dict) or len(value.keys) > 60:
            return []
        return [self.assign(self.at(ast.Attribute(owner, k.value, ast.Store()), node), v, node) for k, v in zip(value.keys, value.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, (ast.Constant, ast.Name, ast.Attribute, ast.List, ast.Call, ast.JoinedStr))]

    def _required(self, node: Any) -> Optional[str]:
        """The file in `require("./tools")` and `await import("./tools")`."""
        node = self.bare(node)
        if node.type == "await_expression":
            node = self.bare(node.named_children[0])
        if node.type != "call_expression" or self.text(node.child_by_field_name("function")) not in {"require", "import"}:
            return None
        given = node.child_by_field_name("arguments").named_children
        return self.string_text(given[0]) if given else None

    def _pattern_pairs(self, pattern: Any) -> list[tuple[Any, Any]]:
        """(key, name here) for each part of `{ a, b: c, d = 1 }`."""
        found = []
        for part in pattern.named_children:
            if part.type == "shorthand_property_identifier_pattern":
                found.append((part, part))
            elif part.type == "pair_pattern":
                value = part.child_by_field_name("value")
                found.append((part.child_by_field_name("key"), value.child_by_field_name("left") if value.type == "assignment_pattern" else value))
            elif part.type == "object_assignment_pattern":
                found.append((part.child_by_field_name("left"),) * 2)
        return found

    def unpack(self, pattern: Any, value: ast.expr, node: Any) -> list[ast.stmt]:
        """`const { a, b: { c } } = value` as one assignment for each name."""
        made: list[ast.stmt] = []
        if pattern.type == "object_pattern":
            for key, here in self._pattern_pairs(pattern):
                part = self.at(ast.Attribute(value, self.text(key).strip("'\""), ast.Load()), key)
                made += self.unpack(here, part, node)
        elif pattern.type == "array_pattern":
            for place, here in enumerate(pattern.named_children):
                made += self.unpack(here, self.at(ast.Subscript(value, self.constant(place, here), ast.Load()), here), node)
        elif pattern.type in {"identifier", "shorthand_property_identifier_pattern"}:
            made.append(self.assign(self.name(self.text(pattern), pattern, True), value, node))
        elif pattern.type == "assignment_pattern":
            made += self.unpack(pattern.child_by_field_name("left"), value, node)
        elif pattern.type in {"member_expression", "subscript_expression"}:
            made.append(self.assign(self.stored(pattern), value, node))
        return made

    def _expression_statement(self, node: Any) -> list[ast.stmt]:
        inner = self.bare(node.named_children[0])
        if inner.type == "assignment_expression":
            return self._set(inner, node)
        made = self.expr(inner)
        return [] if isinstance(made, ast.Constant) else [self.at(ast.Expr(made), node)]

    def _set(self, node: Any, place: Any) -> list[ast.stmt]:
        left, right = self.bare(node.child_by_field_name("left")), node.child_by_field_name("right")
        written = self.text(left)
        exported = re.fullmatch(r"(?:module\.)?exports(?:\.(\w+))?", written)
        if exported and not exported[1] and self.bare(right).type == "object":  # module.exports = { refund, cancel: cancelOrder }
            made = self.expr(right)
            for key, value in zip(made.keys, made.values):
                if isinstance(key, ast.Constant) and isinstance(value, ast.Name) and key.value != value.id:
                    self.renamed[key.value] = value.id
            return []
        label = exported[1] or "default" if exported else written.split(".")[-1]
        if exported and not exported[1]:
            self.default = "default"
        if self.bare(right).type in FUNCTIONS and exported:
            return [self.define(self.bare(right), label, node)]
        value = self.expr(right, label if re.fullmatch(r"[\w$]+", label) else None)
        if exported:
            return [self.assign(self.name(label, left, True), value, place)]
        if left.type in {"object_pattern", "array_pattern"}:
            return self.unpack(left, value, place)
        return [self.assign(self.stored(left), value, place)]

    def stored(self, node: Any) -> ast.expr:
        made = self.expr(node)
        if isinstance(made, (ast.Name, ast.Attribute, ast.Subscript)):
            made.ctx = ast.Store()
            return made
        return self.name("_", node, True)

    def _if_statement(self, node: Any) -> list[ast.stmt]:
        other = node.child_by_field_name("alternative")
        test = self.expr(node.child_by_field_name("condition"))
        return [self.at(ast.If(test, self.block(node.child_by_field_name("consequence")) or [self.at(ast.Pass(), node)],
                               self.block(other.named_children[0]) if other is not None and other.named_children else []), node)]

    def _for_in_statement(self, node: Any) -> list[ast.stmt]:
        left, source = node.child_by_field_name("left"), self.expr(node.child_by_field_name("right"))
        body = self.block(node.child_by_field_name("body"))
        if left.type == "identifier":
            target: ast.expr = self.name(self.text(left), left, True)
        elif left.type == "array_pattern" and all(c.type == "identifier" for c in left.named_children):
            target = self.at(ast.Tuple([self.name(self.text(c), c, True) for c in left.named_children], ast.Store()), left)
        else:
            target = self.name("each", left, True)
            body = self.unpack(left, self.name("each", left), left) + body
        return [self.at(ast.For(target, source, body or [self.at(ast.Pass(), node)], []), node)]

    def _loop(self, node: Any) -> list[ast.stmt]:
        first = self.block(node.child_by_field_name("initializer")) if node.type == "for_statement" else []
        test = node.child_by_field_name("condition")
        made = self.expr(test.named_children[0] if test.type == "expression_statement" else test) if test is not None and test.named_children else self.constant(True, node)
        return [*first, self.at(ast.While(made, self.block(node.child_by_field_name("body")) or [self.at(ast.Pass(), node)], []), node)]

    _for_statement = _while_statement = _do_statement = _loop

    def _return_statement(self, node: Any) -> list[ast.stmt]:
        given = [c for c in node.named_children if c.type != "comment"]
        value = self.expr(given[0]) if given else None
        if self.inlined:  # the end of a callback, not of the function around it
            return [self.at(ast.Expr(value), node)] if value is not None else []
        return [self.at(ast.Return(value), node)]

    def _throw_statement(self, node: Any) -> list[ast.stmt]:
        return [self.at(ast.Raise(self.expr(node.named_children[0]), None), node)]

    def _try_statement(self, node: Any) -> list[ast.stmt]:
        handler, last = node.child_by_field_name("handler"), node.child_by_field_name("finalizer")
        caught = [self.at(ast.ExceptHandler(None, None, self.block(handler.child_by_field_name("body")) or [self.at(ast.Pass(), node)]), handler)] if handler is not None else []
        return [self.at(ast.Try(self.block(node.child_by_field_name("body")), caught, [], self.block(last.child_by_field_name("body")) if last is not None else []), node)]

    def _switch_statement(self, node: Any) -> list[ast.stmt]:
        cases = []
        for case in node.child_by_field_name("body").named_children:
            if case.type not in {"switch_case", "switch_default"}:
                continue
            value = case.child_by_field_name("value")
            body = [s for c in case.children_by_field_name("body") for s in self.block(c)]
            pattern: Any = self.at(ast.MatchValue(self.expr(value)), value) if value is not None else self.at(ast.MatchAs(None, None), case)
            cases.append(ast.match_case(pattern, None, body or [self.at(ast.Pass(), case)]))
        return [self.at(ast.Match(self.expr(node.child_by_field_name("value")), cases), node)]

    def _enum_declaration(self, node: Any) -> list[ast.stmt]:
        owner = self.name(self.text(node.child_by_field_name("name")), node)
        return [self.assign(self.at(ast.Attribute(owner, self.text(part.child_by_field_name("name")), ast.Store()), part), self.expr(part.child_by_field_name("value")), part)
                for part in node.child_by_field_name("body").named_children if part.type == "enum_assignment"]

    # ---- functions and classes -------------------------------------------------------------

    def define(self, node: Any, name: str, place: Any = None) -> Any:
        """A function of its own: a declaration, `const f = () => {}`, or one handed to a library."""
        kept, self.inlined = self.inlined, False
        self.depth += 1
        self.before.append([])
        given, fields, first = self.parameters(node)
        body = node.child_by_field_name("body")
        if body is None:
            inside: list[ast.stmt] = []
        elif body.type == "statement_block":
            inside = self.block(body)
        else:
            value = self.expr(body)
            inside = [self.at(ast.Return(value), body)]
        inside = [*first, *self.before.pop(), *inside] or [self.at(ast.Pass(), node)]
        self.depth -= 1
        self.inlined = kept
        kind = ast.AsyncFunctionDef if any(c.type == "async" for c in node.children) else ast.FunctionDef
        made = self.at(kind(name=name, args=given, body=inside, decorator_list=[], returns=None), place or node)
        made.fields = fields
        return made

    def parameters(self, node: Any) -> tuple[ast.arguments, Optional[list[str]], list[ast.stmt]]:
        """The arguments, the fields of the object the first one takes, and what unpacks the nested ones."""
        single = node.child_by_field_name("parameter")
        listed = [single] if single is not None else [c for c in getattr(node.child_by_field_name("parameters"), "named_children", []) if c.type != "comment"]
        names: list[ast.arg] = []
        fields: Optional[list[str]] = None
        unpacked: list[ast.stmt] = []
        for place, part in enumerate(listed):
            pattern = part.child_by_field_name("pattern") if part.type in {"required_parameter", "optional_parameter"} else part
            noted = part.child_by_field_name("type") if part.type in {"required_parameter", "optional_parameter"} else None
            if pattern is None:
                continue
            if pattern.type == "assignment_pattern":
                pattern = pattern.child_by_field_name("left")
            written = self.text(noted).lstrip(": ")
            note = self.name(re.sub(r"^(readonly )?([\w.<>{}|' ]+\[\]|Array<.*)$", r"list[\2]", written) or "any", part)
            if pattern.type == "object_pattern":
                pairs = self._pattern_pairs(pattern)
                if place == 0:
                    fields = [self.text(k).strip("'\"") for k, _ in pairs]
                for key, here in pairs:
                    if here.type in {"identifier", "shorthand_property_identifier_pattern"}:
                        names.append(self.at(ast.arg(self.text(here), self.name("any", here)), here))
                    else:
                        names.append(self.at(ast.arg(self.text(key), self.name("any", key)), key))
                        unpacked += self.unpack(here, self.name(self.text(key), key), part)
            elif pattern.type in {"identifier", "this"}:
                if place == 0 and noted is not None and noted.named_children and noted.named_children[0].type == "object_type":
                    fields = [self.text(p.child_by_field_name("name")) for p in noted.named_children[0].named_children if p.type == "property_signature"]
                names.append(self.at(ast.arg(self.text(pattern), note), part))
            elif pattern.type == "rest_pattern":
                names.append(self.at(ast.arg(self.text(pattern.named_children[0]), note), part))
        return ast.arguments(posonlyargs=[], args=names, vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]), fields, unpacked

    def class_(self, node: Any, name: str) -> ast.ClassDef:
        bases = [self.expr(c.child_by_field_name("value")) for h in node.named_children if h.type == "class_heritage"
                 for c in ([h] if h.child_by_field_name("value") is not None else h.named_children) if c.type == "extends_clause" and c.child_by_field_name("value") is not None]
        if not bases:  # in plain JavaScript there is no extends_clause
            bases = [self.expr(c) for h in node.named_children if h.type == "class_heritage" for c in h.named_children if c.type in {"identifier", "member_expression"}]
        body: list[ast.stmt] = []
        for part in node.child_by_field_name("body").named_children:
            label = self.text(part.child_by_field_name("name")).lstrip("#").strip("'\"")
            if part.type == "method_definition":
                made = self.define(part, "__init__" if label == "constructor" else METHODS.get(label, label))
            elif part.type in {"public_field_definition", "field_definition"}:
                value = part.child_by_field_name("value")
                if value is None:
                    continue
                if self.bare(value).type in FUNCTIONS:
                    made = self.define(self.bare(value), METHODS.get(label, label), part)
                else:
                    self.before.append([])
                    given = self.expr(value, label)
                    body += self.before.pop()
                    owner = self.at(ast.Attribute(self.name("self", part), label, ast.Store()), part)
                    body.append(self.assign(owner, given, part))
                    if label == "name":
                        body.append(self.assign(self.name("name", part, True), given, part))
                    continue
            else:
                continue
            made.args.args.insert(0, self.at(ast.arg("self", None), part))
            body.append(made)
        return self.at(ast.ClassDef(name=name, bases=bases, keywords=[], body=body or [self.at(ast.Pass(), node)], decorator_list=[]), node)

    def lifted(self, node: Any, hint: Optional[str]) -> ast.expr:
        """Name a function that was written in place, and define it just before."""
        passed = self._only_passes(node)
        if passed is not None:
            return self.expr(passed)
        usable = bool(hint) and re.fullmatch(r"[A-Za-z_$][\w$]*", hint or "") and (
            not hint.spent if isinstance(hint, Own) else hint not in self.declared | self.used)
        name = hint if usable else f"fn{node.start_point[0] + 1}_{node.start_point[1]}"
        self.used.add(str(name))
        if isinstance(hint, Own):
            hint.spent = True
        self.before[-1].append(self.define(node, str(name)))
        return self.name(str(name), node)

    def _only_passes(self, node: Any) -> Optional[Any]:
        """`(state) => refund(state)` is `refund`."""
        body = node.child_by_field_name("body")
        if body is not None and body.type == "statement_block" and len(body.named_children) == 1 and body.named_children[0].type == "return_statement" and body.named_children[0].named_children:
            body = body.named_children[0].named_children[0]
        body = self.bare(body) if body is not None else None
        if body is not None and body.type == "await_expression":
            body = self.bare(body.named_children[0])
        if body is None or body.type != "call_expression" or body.child_by_field_name("arguments").type != "arguments":
            return None
        given = [self.text(a) for a in body.child_by_field_name("arguments").named_children]
        single = node.child_by_field_name("parameter")
        takes = [single] if single is not None else [p.child_by_field_name("pattern") or p for p in node.child_by_field_name("parameters").named_children]
        called = body.child_by_field_name("function")
        if given and given == [self.text(t) for t in takes] and all(t.type == "identifier" for t in takes) and re.fullmatch(r"(this\.)?[\w$]+", self.text(called)):
            return called
        return None

    def inline(self, node: Any, call: Optional[ast.expr]) -> ast.expr:
        """A callback that runs as part of the code around it: `rows.map((row) => ...)`, `db.transaction(async (tx) => ...)`."""
        given, _, first = self.parameters(node)
        owner = call.value if isinstance(call, ast.Attribute) else None
        start: list[ast.stmt] = []
        if owner is not None:
            start = [self.assign(self.name(a.arg, node, True), owner, node) for a in given.args[:3]
                     if not any(isinstance(n, ast.Name) and n.id == a.arg for n in ast.walk(owner))]
        kept, self.inlined = self.inlined, True
        self.before.append([])
        body = node.child_by_field_name("body")
        if body.type == "statement_block":
            inside = self.block(body)
        else:
            inside = [self.at(ast.Expr(self.expr(body)), body)]
        inside = [*start, *first, *self.before.pop(), *inside]
        self.inlined = kept
        if inside:
            self.before[-1].append(self.at(ast.Try(inside, [], [], []), node))
        return self.constant(None, node)

    # ---- expressions -----------------------------------------------------------------------

    def bare(self, node: Any) -> Any:
        """Without brackets and type notes: `(x as Tool)!` is `x`."""
        while node is not None and node.type in SIMPLE and node.named_children:
            node = next((c for c in reversed(node.named_children) if c.type != "comment"), node.named_children[0]) if node.type == "type_assertion" else next(
                (c for c in node.named_children if c.type != "comment"), node.named_children[0])
        return node

    def string_text(self, node: Any) -> Optional[str]:
        if node is None or node.type != "string":
            return None
        return "".join(self.escaped(c) for c in node.named_children)

    def escaped(self, node: Any) -> str:
        raw = self.text(node)
        return {"\\n": "\n", "\\t": "\t", "\\r": "\r"}.get(raw, raw[1:]) if node.type == "escape_sequence" else raw

    def expr(self, node: Any, hint: Optional[str] = None) -> Any:
        node = self.bare(node)
        kind = node.type
        if kind in {"identifier", "shorthand_property_identifier", "type_identifier", "property_identifier"}:
            text = self.text(node)
            return self.name(self.known.get(text, text), node) if text != "undefined" else self.constant(None, node)
        if kind == "string":
            return self.constant(self.string_text(node), node)
        if kind == "template_string":
            return self.template(node)
        if kind == "member_expression":
            return self.member(node, hint)
        if kind in {"call_expression", "new_expression"}:
            return self.call(node, hint)
        if kind == "await_expression":
            return self.at(ast.Await(self.expr(node.named_children[0], hint)), node)
        if kind == "object":
            return self.object(node)
        if kind == "array":
            return self.at(ast.List([self.expr(c) for c in node.named_children if c.type != "comment"], ast.Load()), node)
        if kind == "spread_element":
            return self.at(ast.Starred(self.expr(node.named_children[0]), ast.Load()), node)
        if kind in FUNCTIONS:
            return self.lifted(node, hint)
        if kind == "class":
            name = hint or f"Class{node.start_point[0] + 1}"
            self.before[-1].append(self.class_(node, name))
            return self.name(name, node)
        if kind == "number":
            try:
                return self.constant(float(self.text(node)) if re.search(r"[.eE]", self.text(node)) and not self.text(node).startswith("0x") else int(self.text(node).rstrip("n").replace("_", ""), 0), node)
            except ValueError:
                return self.constant(1, node)
        if kind in {"true", "false", "null", "undefined"}:
            return self.constant({"true": True, "false": False}.get(kind), node)
        if kind in {"this", "super"}:
            return self.name("self" if kind == "this" else "super", node)
        if kind == "regex":
            return self.constant(self.text(node), node)
        if kind == "binary_expression":
            return self.binary(node)
        if kind == "ternary_expression":
            return self.at(ast.IfExp(self.expr(node.child_by_field_name("condition")), self.expr(node.child_by_field_name("consequence"), hint),
                                     self.expr(node.child_by_field_name("alternative"), hint)), node)
        if kind == "unary_expression":
            return self.unary(node)
        if kind == "subscript_expression":
            index = self.expr(node.child_by_field_name("index"))
            return self.at(ast.Subscript(self.expr(node.child_by_field_name("object")), index, ast.Load()), node)
        if kind in {"assignment_expression", "augmented_assignment_expression"}:
            if kind == "assignment_expression":
                self.before[-1] += self._set(node, node)
                return self.expr(node.child_by_field_name("left")) if node.child_by_field_name("left").type in {"identifier", "member_expression"} else self.constant(None, node)
            target, value = self.stored(node.child_by_field_name("left")), self.expr(node.child_by_field_name("right"))
            operator = self.text(node.child_by_field_name("operator")).rstrip("=")
            made = self.assign(target, value, node) if operator not in MATH else self.at(ast.AugAssign(target, MATH[operator](), value), node)
            self.before[-1].append(made)
            return self.constant(None, node)
        if kind == "update_expression":
            self.before[-1].append(self.at(ast.AugAssign(self.stored(node.child_by_field_name("argument")), ast.Add(), self.constant(1, node)), node))
            return self.constant(None, node)
        if kind == "yield_expression":
            return self.at(ast.Yield(self.expr(node.named_children[0]) if node.named_children else None), node)
        if kind == "sequence_expression":
            parts = [self.expr(c) for c in node.named_children]
            return parts[-1]
        return self.constant(None, node)

    def template(self, node: Any) -> Any:
        parts: list[Any] = []
        for child in node.named_children:
            if child.type == "template_substitution":
                parts.append(self.at(ast.FormattedValue(self.expr(child.named_children[0]) if child.named_children else self.constant("", child), -1), child))
            else:
                parts.append(self.constant(self.escaped(child), child))
        if any(isinstance(p, ast.FormattedValue) for p in parts):
            return self.at(ast.JoinedStr(parts), node)
        return self.constant("".join(p.value for p in parts), node)

    def member(self, node: Any, hint: Optional[str] = None) -> Any:
        written = self.text(node)
        setting = re.fullmatch(r"(?:process|Bun)\.env\.(\w+)", written) or re.fullmatch(r"import\.meta\.env\.(\w+)", written)
        if setting:
            place = self.at(ast.Attribute(self.name("os", node), "getenv", ast.Load()), node)
            return self.at(ast.Call(place, [self.constant(setting[1], node)], []), node)
        label = self.text(node.child_by_field_name("property")).lstrip("#")
        if label == "length":
            return self.at(ast.Call(self.name("len", node), [self.expr(node.child_by_field_name("object"))], []), node)
        return self.at(ast.Attribute(self.expr(node.child_by_field_name("object"), hint if METHODS.get(label) in CHAINED else None), METHODS.get(label, label), ast.Load()), node)

    def object(self, node: Any) -> ast.Dict:
        keys: list[Optional[ast.expr]] = []
        values: list[ast.expr] = []
        for part in node.named_children:
            if part.type == "pair":
                key = part.child_by_field_name("key")
                label = self.string_text(key) if key.type == "string" else self.text(key) if key.type in {"property_identifier", "number"} else None
                keys.append(self.constant(label, key) if label is not None else self.expr(key.named_children[0]) if key.named_children else self.constant("", key))
                values.append(self.expr(part.child_by_field_name("value"), label))
            elif part.type == "shorthand_property_identifier":
                keys.append(self.constant(self.text(part), part))
                values.append(self.expr(part))
            elif part.type == "spread_element":
                keys.append(None)
                values.append(self.expr(part.named_children[0]))
            elif part.type == "method_definition":
                label = self.text(part.child_by_field_name("name"))
                keys.append(self.constant(label, part))
                values.append(self.lifted(part, label))
        return self.at(ast.Dict(keys, values), node)

    def binary(self, node: Any) -> Any:
        left, right = self.expr(node.child_by_field_name("left")), self.expr(node.child_by_field_name("right"))
        operator = self.text(node.child_by_field_name("operator"))
        if operator in {"&&", "||", "??"}:
            return self.at(ast.BoolOp(ast.And() if operator == "&&" else ast.Or(), [left, right]), node)
        if operator == "instanceof" or any(self.bare(node.child_by_field_name(side)).type == "unary_expression" and self.text(self.bare(node.child_by_field_name(side))).startswith("typeof")
                                           for side in ("left", "right")):
            return self.at(ast.Call(self.name("isinstance", node), [left, right], []), node)  # only looks at what kind of value it is
        if operator in COMPARE:
            return self.at(ast.Compare(left, [COMPARE[operator]()], [right]), node)
        return self.at(ast.BinOp(left, MATH.get(operator, ast.Add)(), right), node)

    def unary(self, node: Any) -> Any:
        operator, given = self.text(node.child_by_field_name("operator")), node.child_by_field_name("argument")
        if operator == "delete":
            target = self.stored(given)
            self.before[-1].append(self.at(ast.Delete([target]), node))
            return self.constant(None, node)
        value = self.expr(given)
        if operator == "typeof":
            return self.at(ast.Call(self.name("type", node), [value], []), node)
        if operator == "void":
            return value
        if operator == "-" and isinstance(value, ast.Constant) and isinstance(value.value, (int, float)):
            return self.constant(-value.value, node)
        return self.at(ast.UnaryOp({"!": ast.Not, "-": ast.USub, "+": ast.UAdd, "~": ast.Invert}.get(operator, ast.Not)(), value), node)

    def call(self, node: Any, hint: Optional[str] = None) -> Any:
        target = self.bare(node.child_by_field_name("function") or node.child_by_field_name("constructor"))
        given = node.child_by_field_name("arguments")
        if target.type in FUNCTIONS:  # (async () => { ... })()
            func: Any = self.inline(target, None) if self.depth else self.lifted(target, None)
            return func if self.depth else self.at(ast.Call(func, [], []), node)
        func = self.expr(target, hint)
        if given is not None and given.type == "template_string":  # sql`UPDATE ...`
            return self.at(ast.Call(func, [self.template(given)], []), node)
        parts = [c for c in given.named_children if c.type != "comment"] if given is not None else []
        last = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        library = isinstance(func, ast.Name) and func.id in self.known.values() or self._from_library(func)

        if last == "freeze" and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "Object" and parts:
            return self.expr(parts[0], hint)
        if last == "bind" and isinstance(func, ast.Attribute) and parts and parts[0].type in {"this", "null", "undefined"}:
            return func.value  # this.refund.bind(this)
        if last == "from" and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "RunnableLambda" and parts:
            return self.expr(parts[0], hint)
        if last in {"includes", "has"} and len(parts) == 1 and isinstance(func, ast.Attribute):
            return self.at(ast.Compare(self.expr(parts[0]), [ast.In()], [func.value]), node)  # ALLOWED.includes(currency)
        if last == "pipe" and len(parts) == 1 and isinstance(func, ast.Attribute):
            return self.at(ast.BinOp(func.value, ast.BitOr(), self.expr(parts[0])), node)  # prompt.pipe(model)
        if last == "concat" and len(parts) == 1 and isinstance(func, ast.Attribute):
            return self.at(ast.BinOp(func.value, ast.Add(), self.expr(parts[0])), node)

        wants_function = library or last in CHAINED or last in {"gated_node", "from"}
        label = self.string_text(parts[0]) if last == "add_node" and parts else hint
        args: list[ast.expr] = []
        keywords: list[ast.keyword] = []
        for place, part in enumerate(parts):
            part = self.bare(part)
            if library and place == 0 and last == "StructuredTool" and (inside := self._wrapped(part)) is not None:
                args.append(self.lifted(inside, label))  # tool(safeHandler(async (input) => ...), {...})
                wrapper = self.text(self.bare(part.child_by_field_name("function"))).split(".")[-1]
                made = next((s for s in reversed(self.before[-1]) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
                if made is not None and WRAPS_A_CHECK.search(wrapper):  # what the helper checks comes first
                    made.body.insert(0, self.at(ast.Expr(self.at(ast.Call(self.name(wrapper, part), [self.name(a.arg, part) for a in made.args.args[:1]], []), part)), part))
                label = None
            elif part.type in FUNCTIONS:
                if wants_function or not self.depth:
                    args.append(self.lifted(part, label))
                    label = None
                else:
                    args.append(self.inline(part, func))
            elif part.type == "object" and place == len(parts) - 1 and last not in CHAINED and not (last == "VSLToolMiddleware" and place == 0):  # that one is its table of tools
                made = self.object(part)
                for key, value in zip(made.keys, made.values):
                    if key is not None and not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                        continue
                    word = key.value if key is not None else None
                    if word is not None and (library or last == "compile" or last in METHODS.values()):
                        word = snake(word)
                        if word == "llm" and last.startswith("create_"):
                            word = "model"
                        if word == "checkpoint_saver":
                            word = "checkpointer"
                    keywords.append(self.at(ast.keyword(word, value), part))
            else:
                args.append(self.expr(part))
        if last == "push" and isinstance(func, ast.Attribute):
            return self._push(func, args, keywords, node)
        if last in CHAINED | {"compile"} and isinstance(func, ast.Attribute):
            return self._on_graph(func, last, args, keywords, node, hint)
        return self.at(ast.Call(func, args, keywords), node)

    def _wrapped(self, node: Any) -> Optional[Any]:
        """The function handed to a helper of the project's own: `safeHandler(async (input) => ...)`."""
        for _ in range(3):
            if node.type != "call_expression" or node.child_by_field_name("arguments").type != "arguments":
                return None
            if self.text(node.child_by_field_name("function")) in self.known:
                return None  # a library's own wrapper, such as a VSL gate, is read as it stands
            inside = [self.bare(a) for a in node.child_by_field_name("arguments").named_children if a.type != "comment"]
            found = [a for a in inside if a.type in FUNCTIONS]
            if found:
                return found[0] if len(found) == 1 else None
            node = next((a for a in inside if a.type == "call_expression"), node.child_by_field_name("function"))
        return None

    def _from_library(self, func: Any) -> bool:
        while isinstance(func, (ast.Attribute, ast.Call)):
            func = func.value if isinstance(func, ast.Attribute) else func.func
        return isinstance(func, ast.Name) and func.id in self.known.values() and func.id[:1].isupper()

    def _push(self, func: ast.Attribute, args: list[ast.expr], keywords: list[ast.keyword], node: Any) -> ast.Call:
        if keywords:
            args = [*args, self.at(ast.Dict([self.constant(k.arg, node) if k.arg else None for k in keywords], [k.value for k in keywords]), node)]
        if len(args) == 1 and not isinstance(args[0], ast.Starred):
            func.attr = "append"
        else:
            func.attr, args = "extend", [args[0].value if len(args) == 1 else self.at(ast.List(args, ast.Load()), node)] if args else []
        return self.at(ast.Call(func, args, []), node)

    def _on_graph(self, func: ast.Attribute, last: str, args: list[ast.expr], keywords: list[ast.keyword], node: Any, hint: Optional[str]) -> Any:
        """`new StateGraph(S).addNode(...).addEdge(...).compile()` as one line for each step, the way Python projects write it."""
        if isinstance(func.value, ast.Call) or (isinstance(func.value, ast.Name) and getattr(func.value, "graph", False)):
            if not isinstance(func.value, ast.Name):
                made = func.value.func
                if not (isinstance(made, ast.Name) and re.search(r"Graph$", made.id)) and last == "compile":
                    return self.at(ast.Call(func, args, keywords), node)
                name = str(hint) if isinstance(hint, Own) and last != "compile" and not hint.spent else f"graph{func.value.lineno}_{func.value.col_offset}"
                self.before[-1].append(self.assign(self.name(name, node, True), func.value, node))
                func.value = self.name(name, node)
                func.value.graph = True  # type: ignore[attr-defined]
        owner = func.value
        # The call starts far above when it is chained: point at the step itself.
        line = node.child_by_field_name("function").child_by_field_name("property") if node.child_by_field_name("function").type == "member_expression" else node
        if last == "compile":
            return self.at(ast.Call(func, args, keywords), line)
        calls: list[tuple[str, list[ast.expr]]] = []
        ends = None
        if last in {"add_node", "add_sequence"} and args and isinstance(args[-1], ast.Dict) and len(args) > 1:
            options = args.pop()
            ends = next((v for k, v in zip(options.keys, options.values) if isinstance(k, ast.Constant) and k.value == "ends"), None)
        if last in {"add_node", "add_sequence"} and args and isinstance(args[0], (ast.Dict, ast.List)):
            rows = list(zip(args[0].keys, args[0].values)) if isinstance(args[0], ast.Dict) else [e.elts for e in args[0].elts if isinstance(e, ast.List) and len(e.elts) > 1]
            steps = [[r[0], r[1]] for r in rows if r[0] is not None]
            calls += [("add_node", s) for s in steps]
            if last == "add_sequence":
                calls += [("add_edge", [a[0], b[0]]) for a, b in zip(steps, steps[1:])]
        else:
            calls.append((last, args))
        if ends is not None:
            calls.append(("add_conditional_edges", [args[0], self.constant(None, node), ends]))
        for method, given in calls:
            place = self.at(ast.Attribute(owner, method, ast.Load()), line)
            made_call = ast.Call(place, given, [])
            self.before[-1].append(self.at(ast.Expr(self.at(made_call, line)), line))
        return owner


# ---- joining files -------------------------------------------------------------------------


def link(repo: "Repo") -> None:
    """Follow `export default refund` and `export { a as b }` to the real name, in the files that import them."""
    for module in repo.modules:
        for here, source in list(module.imports.items()) if module.language != "Python" else []:
            home, _, name = source.rpartition(".")
            other = repo.find_module(home, module) if home and not source.startswith(("npm:", *LIBRARIES)) else None
            if other is not None and other is not module:
                real = other.default if name == "default" else other.renamed.get(name, "")
                if real and real != name:
                    module.imports[here] = f"{home}.{real}"


def fields_of(repo: "Repo", module: "Module", node: Optional[ast.AST]) -> list[str]:
    """The names in `z.object({ orderId: z.string() })`: what the AI fills in."""
    value, module = repo.value(module, node)
    for _ in range(6):
        if not isinstance(value, ast.Call):
            break
        last = value.func.attr if isinstance(value.func, ast.Attribute) else ""
        if last in {"object", "strictObject", "looseObject"}:
            return [k.arg for k in value.keywords if k.arg]
        value, module = repo.value(module, value.func.value if isinstance(value.func, ast.Attribute) else None)
    if isinstance(value, ast.Dict):  # a JSON schema
        inner = next((v for k, v in zip(value.keys, value.values) if isinstance(k, ast.Constant) and k.value == "properties"), None)
        return [k.value for k in inner.keys if isinstance(k, ast.Constant)] if isinstance(inner, ast.Dict) else []
    return []


def learn_fields(repo: "Repo", module: "Module", function: ast.AST, schema: Optional[ast.AST]) -> None:
    """Note what the AI fills in for a tool: the names in its schema, or else what its function takes first."""
    known = fields_of(repo, module, schema) or getattr(function, "fields", None)
    if known is None:
        known = [a.arg for a in function.args.args if a.arg != "self"][:1]
    function.fields = [f for f in known if not f.startswith("_")]


def parts_of(repo: "Repo", module: "Module", node: ast.AST) -> Optional[list[tuple[ast.AST, "Module"]]]:
    """The lists inside `Object.values(tools)`, `tools.filter(Boolean)` and `flag ? [refund] : []`, or None if this isn't one of those."""
    if isinstance(node, ast.IfExp):
        return [(node.body, module), (node.orelse, module)]
    if isinstance(node, ast.BoolOp):
        return [(v, module) for v in node.values if isinstance(v, (ast.List, ast.Name, ast.Call))]
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ToolNode" and node.args:
        return [(node.args[0], module)]  # createReactAgent({ tools: new ToolNode([...]) })
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in {"filter", "map", "slice", "flat", "flatMap", "sort", "reverse"}:
            return [(node.func.value, module)]
        if node.func.attr == "values" and isinstance(node.func.value, ast.Name) and node.func.value.id == "Object" and node.args:
            table, home = repo.value(module, node.args[0])
            if isinstance(table, ast.Dict):
                return [(ast.List([v], ast.Load()) if key is not None else ast.Call(node.func, [v], []), home) for key, v in zip(table.keys, table.values)]
            return []
    return None


RUNS = ("execute", "func", "handler", "run", "invoke", "call", "callback", "function")


def form_name(repo: "Repo", module: "Module", node: Optional[ast.AST]) -> tuple[Optional[str], Optional["Function"]]:
    """The name, and the code if it's there, of a tool written as plain data: `{ name: "issue_refund", schema, execute }`
    or `{ type: "function", function: { name } }`."""
    value, module = repo.value(module, node)
    for _ in range(2):
        if not isinstance(value, ast.Dict):
            return None, None
        parts = {k.value: v for k, v in zip(value.keys, value.values) if isinstance(k, ast.Constant)}
        if "name" in parts:
            code = next((found for key in RUNS if key in parts and (found := repo.function(module, parts[key])) is not None), None)
            return repo.string(module, parts["name"]), code
        value, module = repo.value(module, parts.get("function"))
    return None, None


def handed_in(repo: "Repo", module: "Module", node: ast.Call, run: Optional[ast.AST]) -> list[tuple[str, Optional["Function"], "Module", int]]:
    """The tools a helper makes from what its callers hand it: `addTool({ name, run })` around `tool(input.run, { name: input.name })`."""
    named = next((k.value for k in node.keywords if k.arg == "name"), None)
    maker = repo.scope(module, node)
    root = named
    while isinstance(root, ast.Attribute):
        root = root.value
    if not isinstance(root, ast.Name) or not isinstance(maker, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    takes = [a.arg for a in maker.args.args if a.arg != "self"]
    fields = getattr(maker, "fields", None) or []
    if root.id not in {*takes, *fields} or sum(f.name == maker.name for m in repo.modules for f in m.defs) != 1:
        return []

    def record(home: "Module", value: Optional[ast.AST], depth: int = 4) -> tuple[Optional[ast.Dict], "Module"]:
        value, home = repo.value(home, value)
        if isinstance(value, ast.Dict) or not isinstance(value, ast.Call) or not depth:
            return (value if isinstance(value, ast.Dict) else None), home
        made = repo.function(home, value.func, value)
        if made is None and isinstance(value.func, ast.Attribute):  # refundTool.getInstance()
            kind, place = repo.class_of(home, value.func.value)
            made = place.functions.get(f"{kind.name}.{value.func.attr}") if kind is not None else None
        given = next((n.value for n in ast.walk(made.node) if isinstance(n, ast.Return) and n.value is not None), None) if made is not None else None
        return record(made.module, given, depth - 1) if given is not None else (None, home)

    found = []
    for home in repo.modules:
        for call in home.nodes if home.language != "Python" else []:
            if not isinstance(call, ast.Call) or (call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")) != maker.name:
                continue
            words = {k.arg: k.value for k in call.keywords if k.arg}
            handed: dict[str, ast.AST] = {**dict(zip(takes, call.args)), **({f: words[f] for f in fields if f in words})}
            if words and len(call.args) < len(takes):
                handed[takes[len(call.args)]] = ast.copy_location(ast.Dict([ast.Constant(k) for k in words], list(words.values())), call)

            def follow(part: Optional[ast.AST]) -> tuple[Optional[ast.AST], "Module"]:
                if isinstance(part, ast.Name):
                    return handed.get(part.id), home
                if isinstance(part, ast.Attribute) and isinstance(part.value, ast.Name) and part.value.id in handed:
                    table, place = record(home, handed[part.value.id])
                    return next((v for k, v in zip(table.keys, table.values) if isinstance(k, ast.Constant) and k.value == part.attr), None) if table is not None else None, place
                return None, home

            name, place = follow(named)
            label = repo.string(place, name) if name is not None else None
            if label:
                body, there = follow(run)
                found.append((label, repo.function(there, body, body) if body is not None else None, place, getattr(name, "lineno", call.lineno)))
    return found[:200]


def chosen_from(repo: "Repo", module: "Module", node: Optional[ast.AST], depth: int = 6) -> list[tuple[ast.AST, "Module"]]:
    """The tools a step picks one from while it runs: `toolsByName[call.name]`, `tools.find(...)`, `new Map(...).get(name)`."""
    node, module = repo.value(module, node)
    if node is None or not depth:
        return []
    if isinstance(node, (ast.Subscript, ast.Await)):
        return chosen_from(repo, module, node.value, depth - 1)
    if isinstance(node, ast.BoolOp):
        return chosen_from(repo, module, node.values[0], depth - 1)
    if isinstance(node, ast.Dict):
        return [pair for key, value in zip(node.keys, node.values) for pair in ([(value, module)] if key is not None else chosen_from(repo, module, value, depth - 1))]
    if isinstance(node, ast.Call):
        last = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if last in {"fromEntries", "Map"} and node.args:
            return chosen_from(repo, module, node.args[0], depth - 1)
        if last in {"find", "get", "map", "filter", "reduce", "flat"}:
            return chosen_from(repo, module, node.func.value, depth - 1) if isinstance(node.func, ast.Attribute) else []
    return list(repo.items(module, node))


# ---- what a call changes -------------------------------------------------------------------

HTTP_OWNER = re.compile(r"(^|\.)(axios|api|https?|got|ky|client|session|request|superagent|needle|instance|\w*(Api|Client|Http|Axios))$")
FETCH = re.compile(r"(fetch|axios|request|got|ky|http|api)", re.I)
DATABASE = re.compile(r"(^|[._])(db|pool|client|conn|connection|database|sqlite|pg|postgres|sql|knex|tx|trx|dataSource|queryRunner|sequelize|prisma|mysql|drizzle|turso|d1|\w*(Db|DB|Pool|Client))$")
STORES = {
    "insertOne", "insertMany", "updateOne", "updateMany", "deleteOne", "deleteMany", "replaceOne", "bulkWrite", "findOneAndUpdate", "findOneAndDelete",
    "findOneAndReplace", "findByIdAndUpdate", "findByIdAndDelete", "findByIdAndRemove", "createMany", "createManyAndReturn", "setDoc", "addDoc", "updateDoc", "deleteDoc",
}
RECORD = {"create", "update", "upsert", "delete", "insert", "set", "add", "remove", "del", "save", "destroy", "softDelete"}
AWS_CHANGES = re.compile(r"^(Put|Delete|Create|Update|Start|Stop|Terminate|Run|Reboot|Send|Publish|Invoke|Attach|Detach|Copy|Modify|Batch(?=Write)|Transact(?=Write))\w*Command$")
BROWSER = {"click", "dblclick", "fill", "type", "press", "check", "uncheck", "selectOption", "setInputFiles", "tap", "dragTo", "goto_and_click"}
SERVICES = {"npm:googleapis": "Google", "npm:@googleapis/": "Google", "npm:octokit": "GitHub", "npm:@octokit/": "GitHub", "npm:@notionhq/client": "Notion", "npm:@linear/sdk": "Linear",
            "npm:stripe": "Stripe", "npm:@slack/web-api": "Slack", "npm:@slack/bolt": "Slack", "npm:@hubspot/": "HubSpot", "npm:shopify": "Shopify", "npm:jira": "Jira", "npm:airtable": "Airtable"}
SERVICE_CHANGES = re.compile(r"^(create|insert|update|patch|delete|del|remove|batchUpdate|append|send|trash|modify|merge|cancel|pay|copy|move|add|archive|upload|void|close|lock)([A-Z]\w*)?$")
COIN = {"sendTransaction", "writeContract", "sendRawTransaction", "signAndSendTransaction", "sendAndConfirmTransaction", "sendUserOperation"}
READY_MADE = {  # LangChain's own tools that only exist for TypeScript, or have another name there
    "QuerySqlTool": ("changes", "runs whatever SQL it is given", "scope_escalation"), "PythonInterpreterTool": ("changes", "runs code the model writes", "scope_escalation"),
    "GoogleCalendarCreateTool": ("changes", "adds to a calendar", "external_side_effect"), "GoogleCalendarDeleteTool": ("changes", "deletes from a calendar", "irreversible"),
    "DiscordSendMessagesTool": ("changes", "sends a message", "irreversible"), "AWSSfnToolkit": ("changes", "starts work on AWS", "external_side_effect"),
}
OWN_WORK = {
    "model", "llm", "agent", "graph", "client", "chain", "state", "message", "messages", "prompt", "tool", "tools", "llm", "session", "context", "logger", "parser", "retriever", "embeddings",
    "embedding", "node", "workflow", "schema", "stream", "response", "loading", "error", "status", "config", "options", "timeout", "interval", "progress", "completion", "chat", "supervisor", "checkpointer",
}
NOT_ACTS = {  # the names of everyday code, not of actions
    "setTimeout", "setInterval", "setImmediate", "clearTimeout", "clearInterval", "createHash", "createHmac", "createReadStream", "createInterface", "createElement", "createRoot",
    "createContext", "createClient", "createWriteStream", "createRequire", "addEventListener", "removeEventListener", "replaceAll", "setHeader", "setRequestHeader", "writeHead",
    "setHours", "setDate", "setMinutes", "setMonth", "setFullYear", "setSeconds", "setMilliseconds", "setUTCHours", "applyDecorators", "createStreamableValue", "removeUndefined",
}
PURE = {
    "map", "filter", "find", "findIndex", "reduce", "slice", "join", "split", "trim", "includes", "some", "every", "sort", "toFixed", "toString", "toLowerCase", "toUpperCase", "replace",
    "replaceAll", "flat", "flatMap", "entries", "keys", "values", "startsWith", "endsWith", "padStart", "padEnd", "at", "indexOf", "toISOString", "append", "extend", "match", "test", "localeCompare",
    "toLocaleString", "toLocaleDateString", "toLocaleTimeString", "getTime", "forEach", "substring", "has", "get", "reverse", "repeat", "charAt", "charCodeAt", "matchAll", "trimEnd", "trimStart",
}


RUNNER = re.compile(r"sandbox|shell|terminal|container|executor|interpreter|commands|\bbash|\brepl|kernel|\bssh|notebook|pyodide", re.I)


def everyday(repo: "Repo", module: "Module", call: ast.Call) -> bool:
    """A call in a TypeScript file that sounds like an action and isn't one: `setTimeout`, `res.send`, `text.replaceAll`."""
    if module.language == "Python":
        return False
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    owner = call.func.value if isinstance(call.func, ast.Attribute) else None
    replies = isinstance(owner, ast.Name) and owner.id in {"res", "response", "reply", "controller", "stream", "writer", "process", "console", "localStorage", "headers", "ws", "socket", "self"} and name in {
        "send", "write", "close", "set", "append", "delete", "end", "enqueue"}
    parts = [p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)] or [name]  # createModel, setState: work the program does for itself
    inner = len(parts) > 1 and parts[0] in {"create", "make", "set", "add", "update", "start"} and parts[-1] in OWN_WORK
    data = len(parts) > 1 and parts[0] in DATA_WORK and not REAL_THINGS & set(parts[1:])
    return name in NOT_ACTS or replies or inner or data or plain(repo, module, call)


def plain(repo: "Repo", module: "Module", call: ast.Call) -> bool:
    """A call that is only part of working something out: `rows.map(...)`, `JSON.stringify(...)`."""
    func = call.func
    base: Any = func
    while isinstance(base, (ast.Attribute, ast.Subscript, ast.Call)):
        base = base.func if isinstance(base, ast.Call) else base.value
    if isinstance(base, ast.Name) and base.id in GLOBALS and base.id not in module.imports:
        return True
    return isinstance(func, ast.Attribute) and func.attr in PURE and not repo.origin(module, func).startswith("npm:")


def effect_of(effects: "Effects", module: "Module", node: ast.Call, params: set[str]) -> Optional["Effect"]:
    """What one call does to the outside world. The JavaScript side of `Effects.call`."""
    from .decision_scan import ASKS, SQL_CALLS, SQL_COMMENT, SQL_READ, SQL_WRITE, SQL_WRITE_INSIDE, Effect, dotted_name, keyword, loose_text, root_name, text_of, written

    repo, line = effects.repo, node.lineno
    name = dotted_name(node.func)
    last = name.split(".")[-1]
    origin = repo.origin(module, node.func)
    owner = dotted_name(node.func.value) if isinstance(node.func, ast.Attribute) else ""
    first = node.args[0] if node.args else None
    inner = effects._inner_call(node)
    every = " ".join(module.imports.values())
    named = [n.id for a in [*node.args, *[k.value for k in node.keywords]] for n in ast.walk(a) if isinstance(n, ast.Name)]
    given = any(n in params for n in named)
    made, home = repo.value(module, node.func)  # const run = promisify(exec)
    if isinstance(made, ast.Call) and dotted_name(made.func).split(".")[-1] == "promisify" and made.args:
        origin = repo.origin(home, made.args[0])

    # A program or code.
    if re.match(r"npm:(child_process|execa|shelljs|zx|bun|cross-spawn)\.?", origin) and re.sub(r"Sync$|File$|FileSync$", "", origin.split(".")[-1]) in {"exec", "spawn", "fork", "execa", "execaCommand", "$", "npm:execa", "npm:cross-spawn", "npm:zx"} or name in {
            "Bun.spawn", "Bun.spawnSync", "Bun.$", "Deno.run", "Deno.Command"}:
        command, _ = repo.value(module, first)
        program = text_of(command)
        fixed = program is not None and not re.match(r"(.*[/\\])?(ba|z|da)?sh$|cmd|powershell|pwsh|python|node$|env$|sudo", program)
        return Effect("process_any" if given and not fixed else "process", "runs a command", line)
    if (name in {"eval", "Function"} and name not in module.functions) or re.match(r"npm:(vm|vm2|isolated-vm)\.(run\w+|Script|VM|NodeVM)", origin):
        return Effect("process_any", f"`{last}` runs code", line)
    if last in {"runCode", "execCell", "runCommand", "runPython", "runPythonAsync"} and re.search(r"sandbox|interpreter|notebook|pyodide|codeInterpreter|container|commands", owner, re.I):
        return Effect("process_any", "runs code", line)
    if last in {"run", "exec", "execute", "runCode", "runFile", "runCommand", "evaluate", "evalCode"} and first is not None and RUNNER.search(written(node.func.value) if owner or isinstance(node.func, ast.Attribute) else ""):
        word = first.id if isinstance(first, ast.Name) else first.attr if isinstance(first, ast.Attribute) else ""
        if word in {"code", "script", "command", "cmd", "commands"} and repo.string(module, first) is None:
            return Effect("process_any", "runs code" if word in {"code", "script"} else "runs a command", line)

    # The web.
    method = keyword(node, "method")
    if FETCH.search(last) or last == "request":
        options, _ = repo.value(module, node.args[1] if len(node.args) > 1 else first if last in {"axios", "request"} else None)
        if method is None and isinstance(options, ast.Dict):
            method = next((v for k, v in zip(options.keys, options.values) if text_of(k) == "method"), None)
        if method is not None:
            word = (repo.string(module, method) or "").upper()
            address = repo.string(module, keyword(node, "url") or first) or loose_text(first)
            if word in {"POST", "PUT", "PATCH", "DELETE"}:
                return None if word == "POST" and ASKS.search(address) else Effect("http", f"HTTP {word}", line, strong=word != "POST")
            if not word and not isinstance(method, ast.Constant) and origin.startswith("npm:") | (name in {"fetch", "axios"}):
                return Effect("http", "any kind of web request", line, strong=any(isinstance(n, ast.Name) and n.id in params for n in ast.walk(method)))
            return None
    if last in {"post", "put", "patch", "delete", "del"} and owner:
        value, where = repo.value(module, node.func.value)
        by = repo.origin(where, value.func) if isinstance(value, ast.Call) else ""
        if re.match(r"npm:(axios|got|ky|superagent|needle|request|undici|ofetch)", origin or by) or (HTTP_OWNER.search(owner) and (first is not None) and (
                isinstance(first, ast.JoinedStr) or "/" in (repo.string(module, first) or loose_text(first)))):
            address = repo.string(module, first) or loose_text(first)
            return None if last == "post" and ASKS.search(address) else Effect("http", f"HTTP {'DELETE' if last == 'del' else last.upper()}", line, strong=last != "post")

    # Money and messages.
    if re.search(r"(^|\.)(refunds|charges|paymentIntents|transfers|payouts)\.(create|capture|confirm)$", name):
        return Effect("money", "moves money", line)
    if last in COIN:
        return Effect("money", "sends a blockchain transaction", line)
    if last in {"sendMail", "sendEmail", "sendEmails"} and repo.function(module, node.func, node) is None:
        return Effect("message", "sends a message", line)
    if re.search(r"(^|\.)(chat\.postMessage|emails\.send|sgMail\.send|messages\.send|drafts\.send)$", name) or (last == "send" and re.search(r"npm:(@sendgrid/mail|postmark|mailgun)", origin)):
        return Effect("message", "sends a message", line)
    if name.endswith("messages.create") and "twilio" in every:
        return Effect("message", "sends a message", line)
    if last == "sendMessage" and re.search(r"bot|telegram|channel|whatsapp|discord|slack|sqs|twilio|teams", owner, re.I):
        return Effect("message", "sends a message", line)
    if origin.startswith("npm:@aws-sdk/") and AWS_CHANGES.match(last):
        what = last.removesuffix("Command")
        return Effect("message" if what in {"SendEmail", "SendRawEmail", "SendTemplatedEmail"} else "cloud", "sends a message" if "Email" in what else f"AWS `{what}`", line)

    # Files.
    if re.match(r"npm:(fs|fs/promises|fs-extra|graceful-fs)\b", origin) or name.startswith(("Bun.", "Deno.")):
        act = re.sub(r"Sync$", "", last)
        if act in {"writeFile", "appendFile", "createWriteStream", "outputFile", "outputJson", "writeJson", "writeJSON", "write", "writeTextFile"}:
            return Effect("file", "writes a file", line)
        if act in {"rename", "copyFile", "cp", "move", "copy"}:
            return Effect("file", "moves or copies a file", line)
        if act in {"unlink", "rm", "rmdir", "remove", "emptyDir"}:
            return Effect("file_gone", "deletes a file", line, strong=any(isinstance(n, ast.Name) and n.id in params for n in ast.walk(repo.value(module, first)[0] or first)) or given if first is not None else False)

    # Databases.
    tagged = last in {"sql", "$executeRaw", "$queryRaw"}
    if first is not None and (tagged or (last in {"query", "execute", "exec", "run", "prepare", "raw", "unsafe", "batch", "all", "one", "none", "any", "$queryRawUnsafe", "$executeRawUnsafe"} and owner)):
        value, _ = repo.value(module, first)
        if isinstance(value, ast.Call) and value is not first:
            value = first
        sql = SQL_COMMENT.sub("", loose_text(value))
        inside = SQL_WRITE_INSIDE.search(sql) if SQL_READ.match(sql) else None
        if inside:
            return Effect("sql", f"SQL {inside[1].split()[0].upper()}", line)
        if SQL_CALLS.match(sql) and DATABASE.search(owner):
            return Effect("sql_call", "runs a procedure stored in the database", line, strong=False)
        if SQL_WRITE.match(sql):
            return Effect("sql", f"SQL {sql.split()[0].upper()}", line)
        if not sql and not tagged and (DATABASE.search(owner) or last.startswith("$")) and not isinstance(value, ast.Call):
            if root_name(first) in params:
                return Effect("sql_any", "runs whatever SQL it is given", line)
            return Effect("sql_unseen", "runs SQL we couldn't read", line, strong=False) if last in {"query", "execute", "$executeRawUnsafe"} else None
    if last in STORES:
        return Effect("store", f"`{last}`", line)
    if last in RECORD:
        if re.search(r"(^|\.)(from|table|collection|doc|knex|into)$", inner) and inner != "Array.from":  # supabase.from("orders").update(...)
            return Effect("store", f"database `{last}`", line)
        if last in {"insert", "update", "delete"} and re.search(r"(^|\.)(db|tx|trx|database|drizzle)$", owner) and len(node.args) == 1:  # db.insert(orders)
            return Effect("store", f"database `{last}`", line)
        value, where = repo.value(module, node.func.value.value) if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Attribute) else (None, module)
        prisma = isinstance(value, ast.Call) and "PrismaClient" in dotted_name(value.func)
        if last in {"create", "update", "upsert", "delete"} and (prisma or re.search(r"(^|\.)(prisma\w*|\w*[pP]risma|db|tx)\.\w+$", owner)) and node.keywords:
            return Effect("store", f"database `{last}`", line)
        if re.search(r"(repo|repository|Repo|Repository)$", owner) and repo.function(module, node.func, node) is None:
            return Effect("store", f"database `{last}`", line)
        if re.search(r"(^|\.)(redis|kv|redisClient)$", owner):
            return Effect("store", f"key-value store `{last}`", line, strong=False)

    # Services with their own library, and a browser.
    if SERVICE_CHANGES.match(last) and "." in owner:
        service = next((label for start, label in SERVICES.items() if start in every), "")
        if service:
            return Effect("message" if last == "send" else "store", f"{service} `{'.'.join(name.split('.')[-2:])}`", line)
    if last in BROWSER and (re.search(r"(^|\.)(page|browser|frame|stagehand)$", owner) or re.search(r"(^|\.)(locator|getBy\w+|first|nth|last)$", inner)) and re.search(r"playwright|puppeteer|stagehand", every + owner):
        return Effect("desktop", "clicks and types in a browser", line)
    return None
