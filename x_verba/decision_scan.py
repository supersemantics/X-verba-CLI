"""Find an agent's actions and decision points by reading its code.

An action is something the agent does: a tool call or an AI call. A decision
point is an action that matters (it changes something outside the agent, can't
be undone, or hands control to an agent that can), so something should check it
before it runs.

This module only reads code. It never imports or runs the project it scans. When
the code doesn't settle a question, the answer is "unsure", never a guess
presented as a fact.
"""

from __future__ import annotations

import ast
import builtins
import copy
import io
import os
import re
import sys
import threading
import tokenize
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from . import typescript

if TYPE_CHECKING:
    from .settings import Found


SKIP_DIRS = {
    ".git", ".hg", ".venv", "venv", "env", "node_modules", "__pycache__", "site-packages",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".verba", ".eggs",
}
TEST_DIRS = {"test", "tests", "testing", "__tests__"}
MAX_FILE_BYTES = 1_000_000
OTHER_LANGUAGES = {
    **typescript.SUFFIXES, ".cs": ".NET", ".hs": "Haskell", ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin",
    ".ipynb": "Jupyter notebook",
}
MAYBE_CODE = {"build", "dist", "env"}  # usually generated files or a virtual environment, but a project may keep code there


LANGGRAPH, LANGCHAIN, OPENAI, CREWAI, ADK, MAF = "LangGraph", "LangChain", "OpenAI Agents SDK", "CrewAI", "Google ADK", "Microsoft Agent Framework"
# Recognised, but this version can't read them yet. Said out loud in the report.
NOT_YET = {
    "strands": "AWS Strands",
    "bedrock_agentcore": "AWS Bedrock AgentCore", "rclpy": "ROS 2",
    "agent_os": "Microsoft Agent Governance Toolkit", "autogen": "AutoGen", "autogen_agentchat": "AutoGen",
    "autogen_core": "AutoGen", "autogen_ext": "AutoGen",
    **{f"npm:{package}": f"{name} (TypeScript)" for package, name in typescript.NOT_YET.items()},
}
OPENAI_NAMES = {
    "Agent", "Runner", "function_tool", "handoff", "FunctionTool", "WebSearchTool",
    "FileSearchTool", "RunContextWrapper", "InputGuardrail", "input_guardrail",
}

READ_VERBS = set(
    "get list search lookup read fetch find check calculate compute faq query retrieve view show describe "
    "analyze analyse summarize summarise validate verify count load browse scrape crawl extract compare "
    "estimate convert translate classify parse inspect preview status weather info ask explain recommend "
    "suggest rank score display calculator calculation counter evaluate answer plan think serper tavily wikipedia track monitor research look watch listen".split())
CHANGE_VERBS = set(
    "update change set create delete remove cancel issue refund pay charge transfer send email post publish "
    "book schedule submit approve write execute run deploy buy sell order place notify add insert modify edit "
    "reset revoke grant assign close open ship reserve withdraw deposit purchase drop kill stop start restart "
    "upload move rename apply commit merge push tweet reply message sms call invite register save store "
    "mark confirm finalize escalate process reject enable disable shell bash terminal interpreter "
    "share prescribe deny decline flag organize organise archive forward empty clear purge dispatch "
    "remember memorize refer block unblock subscribe unsubscribe provision install uninstall rollback "
    "setup initiate configure reschedule trigger activate deactivate lock unlock quarantine reimburse disburse".split())
# Verbs that are safe to trust anywhere in a name ("customer_refund_tool").
STRONG_ANYWHERE = set(
    "refund delete cancel transfer pay payment send publish deploy purchase withdraw execute shell bash "
    "write update interpreter".split())
IRREVERSIBLE = set(
    "delete remove drop refund pay payment charge transfer send email publish post tweet sms purchase buy "
    "sell withdraw ship kill issue".split())
FILLER = {"do", "handle", "perform", "tool", "node", "the", "a", "my", "agent", "function", "fn", "step"}
# Method names too common to match across a repo by name alone.
COMMON_METHODS = set(
    "get set run add append pop update items keys values join split strip format lower upper call invoke "
    "close open read write save load create delete remove execute send start stop exit copy clear index "
    "count find search insert extend encode decode match group replace".split())


@dataclass
class Module:
    path: str
    dotted: str
    tree: ast.Module
    imports: dict[str, str] = field(default_factory=dict)
    functions: dict[str, "Function"] = field(default_factory=dict)
    classes: dict[str, ast.ClassDef] = field(default_factory=dict)
    assigns: dict[Optional[ast.AST], dict[str, ast.expr]] = field(default_factory=dict)
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)
    defs: list["Function"] = field(default_factory=list)  # every function, also those that share a name
    sources: set[str] = field(default_factory=set)  # everything imported, by its full name
    stars: list[str] = field(default_factory=list)  # `from tools import *`
    later: Optional[dict[str, list[ast.AST]]] = None  # `tools.append(x)` and `tools += [x]`, by the name of the list
    nodes: list[ast.AST] = field(default_factory=list)  # every node, walked once: walking again is the slow part
    language: str = "Python"
    default: str = ""  # TypeScript: what `export default` stands for
    renamed: dict[str, str] = field(default_factory=dict)  # TypeScript: export { a as b }
    unpacked: dict[Optional[ast.AST], dict[str, tuple[ast.Call, int, int]]] = field(default_factory=dict)  # `refund, order = make_agents()`: the call, which one, of how many


@dataclass
class Function:
    name: str
    node: Any
    module: Module
    owner: Optional[str] = None

    @property
    def params(self) -> list[str]:
        a = self.node.args
        found = []
        fields = getattr(self.node, "fields", None)  # TypeScript hands over one object: `({ orderId, amount }) => ...`
        if fields is not None:
            return [f for f in fields if f not in {"state", "config", "runtime", "messages"}]
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs]:
            note = written(arg.annotation)
            if arg.arg in {"self", "cls", "ctx", "context", "config", "runtime", "state", "wrapper", "tool_context", "callback_context", "input_stream"}:
                continue
            if re.search(r"Context|RunnableConfig|ToolRuntime|Injected", note):
                continue
            found.append(arg.arg)
        return found


@dataclass
class Effect:
    kind: str  # http, sql, file, process, message, money, cloud, store, state, session
    detail: str
    line: int
    strong: bool = True
    direct: bool = True


@dataclass
class Check:
    source: str  # vsl, framework, own
    construct: str
    name: str = ""
    where: str = ""
    complete: bool = True
    note: str = ""
    terminal: Optional[str] = None
    varies: bool = False  # only there in some ways of starting the agent


@dataclass
class Action:
    name: str
    type: str  # tool_call, ai_call, handover
    module: Module
    line: int
    framework: str = ""
    function: Optional[Function] = None
    params: list[str] = field(default_factory=list)
    effect: str = "unsure"  # changes, reads, unsure
    why: str = ""
    kind: str = ""
    checks: list[Check] = field(default_factory=list)
    target: str = ""
    agent_var: str = ""
    node_fn: str = ""
    host: str = ""
    call: Any = None  # for an AI call: the code that makes it
    role: str = ""  # decides, output, unsure
    role_note: str = ""
    models: list[str] = field(default_factory=list)
    display: str = ""
    state: list[str] = field(default_factory=list)  # for a step of a graph: the parts of the graph's state it reads
    routes: list[dict[str, Any]] = field(default_factory=list)  # each agent or graph that can run it, with the checks on that way in

    @property
    def location(self) -> str:
        return f"{self.module.path}:{self.line}"

    @property
    def is_decision_point(self) -> bool:
        return self.effect == "changes" and self.type == "tool_call"

    @property
    def group(self) -> str:
        """What kind of action it is, as the report names it."""
        if self.type == "handover":
            return "hands_over"
        if self.effect == "changes":
            return "runs_code" if self.kind == "scope_escalation" else "changes_something"
        return {"reads": "only_reads", "asks": "asks_a_person", "ai": "only_calls_ai"}.get(self.effect, "you_decide")


def words(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])|([A-Z])(?=[A-Z][a-z])", lambda m: f"{m[1]} {m[2]}" if m[1] else f"{m[3]} ", name)
    return [w.lower() for w in re.split(r"[\W_]+", spaced) if w]  # any alphabet: an agent may be called 批評マン


def verb_effect(name: str) -> str:
    """What a name alone suggests: reads, changes or unsure."""
    parts = [w for w in words(name) if w not in FILLER]
    if len(parts) > 2 and name.isupper() and parts[0] not in READ_VERBS | CHANGE_VERBS:
        parts = parts[1:]  # GMAIL_SEND_EMAIL: the service comes first
    if not parts:
        return "unsure"
    if parts[0] in READ_VERBS:
        return "reads"
    if parts[0] in {"record", "log"} and set(parts) & {"trade", "payment", "order", "sale", "transaction", "expense", "invoice", "booking"}:
        return "changes"
    if parts[0] == "call" and set(parts[1:]) & {"model", "llm", "agent", "ai", "openai", "gpt", "claude", "gemini"}:
        return "unsure"  # call_model asks the AI; it rings nobody
    if parts[0] in {"run", "execute"} and any(w in READ_VERBS for w in parts[1:]):
        return "reads"  # run_check, execute_search
    if parts[0] in CHANGE_VERBS:
        return "changes"
    if any(w in READ_VERBS for w in parts):
        return "reads"
    if any(w in STRONG_ANYWHERE for w in parts):
        return "changes"
    if len(parts) > 1 and parts[1] in {"save", "create", "add", "remove", "insert", "modify", "edit", "upload", "submit", "remember"}:
        return "changes"  # notion_create_page
    return "unsure"


def asks_a_person(name: str) -> bool:
    """Asking for approval, or passing the work to a person, is itself the safety step."""
    parts = words(name)
    if not parts:
        return False
    if "approval" in parts:
        return parts[0] in {"request", "ask", "seek"} or (parts[0] in {"create", "send", "raise", "open"} and "request" in parts)
    return parts[0] in {"escalate", "transfer", "handoff", "ask"} and bool(set(parts) & {"human", "person", "supervisor"})


def with_room(work: Callable[[], Any]) -> Any:
    """Run `work` with a bigger stack. Before Python 3.11, code nested very deeply could crash Python itself instead of raising RecursionError."""
    result: list[Any] = []
    failed: list[BaseException] = []

    def run() -> None:
        try:
            result.append(work())
        except BaseException as error:
            failed.append(error)

    before = threading.stack_size(64 * 1024 * 1024)
    try:
        thread = threading.Thread(target=run)
        thread.start()
    finally:
        threading.stack_size(before)
    thread.join()
    if failed:
        raise failed[0]
    return result[0]


def written(node: Optional[ast.AST]) -> str:
    """The code as text, or nothing when it is nested too deeply to write out."""
    try:
        return ast.unparse(node) if node is not None else ""
    except RecursionError:
        return ""


def dotted_name(node: Optional[ast.AST]) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def owner_name(call: ast.Call) -> str:
    """What a method is called on: `conn` in `conn.commit()`, and `conn.cursor` in `conn.cursor().execute(...)`."""
    if not isinstance(call.func, ast.Attribute):
        return ""
    value = call.func.value
    return dotted_name(value.func if isinstance(value, ast.Call) else value)


def root_name(node: Optional[ast.AST]) -> str:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else ""


def text_of(node: Optional[ast.AST]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def keyword(call: ast.Call, *names: str) -> Optional[ast.expr]:
    return next((k.value for k in call.keywords if k.arg in names), None)


def loose_text(node: Optional[ast.AST]) -> str:
    """The fixed part of a string, f-string or text("...") call."""
    while isinstance(node, ast.BinOp):  # a long "a" + "b" + ... is nested as deep as it is long
        node = node.left
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    if isinstance(node, ast.Call) and node.args:
        return loose_text(node.args[0])
    return text_of(node) or ""


def own_nodes(function: Any) -> Iterator[ast.AST]:
    """Walk a function without entering functions defined inside it."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


class Repo:
    """The parsed project, with names resolved across its files."""

    def __init__(self, root: Path, include_tests: bool = False) -> None:
        self._fields: Optional[dict[str, list[tuple[ast.expr, Module]]]] = None
        self.root = root
        self.modules: list[Module] = []
        self.unreadable: dict[str, str] = {}  # file -> why
        self.left_out: dict[str, int] = {}  # folder we skipped -> Python files in it
        self.skipped_tests = 0
        self.packages: set[str] = set()  # folders with a package.json
        self.other_languages: dict[str, int] = {}
        self.yaml_models: list[tuple[str, int, str]] = []  # CrewAI names models in agents.yaml
        self._own: Optional[str] = None
        self.named_only: set[str] = set()  # frameworks named in TypeScript files we don't read
        self.yaml_agents: list[str] = []  # Google ADK also lets you write a whole agent in YAML
        self.methods: dict[str, list[Function]] = {}
        self.tools: dict[int, Action] = {}  # filled in by the scan
        self._walk(include_tests)
        self.by_dotted = {m.dotted: m for m in self.modules if m.language == "Python"}
        self.scripts = {m.dotted: m for m in self.modules if m.language != "Python"}
        typescript.link(self)

    def _walk(self, include_tests: bool) -> None:
        single = self.root.is_file()
        walker = [(str(self.root.parent), [], [self.root.name])] if single else os.walk(self.root)
        base = self.root.parent if single else self.root
        scripts: list[tuple[Path, str, bool]] = []
        packages: set[str] = set()
        for folder, dirs, files in walker:
            relative = Path(folder).relative_to(base)
            for name in MAYBE_CODE & set(dirs):
                if not (Path(folder) / name / "pyvenv.cfg").exists():
                    count = sum(f.endswith(".py") for _, _, inside in os.walk(Path(folder) / name) for f in inside)
                    if count:
                        self.left_out[(relative / name).as_posix()] = count
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info"))
            in_tests = any(part in TEST_DIRS for part in relative.parts)
            for file in sorted(files):
                path = Path(folder) / file
                if path.is_symlink():
                    continue
                if file == "package.json":
                    packages.add(relative.as_posix())
                if path.suffix in typescript.SUFFIXES:
                    if not re.search(r"\.d\.[cm]?ts$|\.min\.", file) and not set(relative.parts) & typescript.SKIP_DIRS:
                        scripts.append((path, (relative / file).as_posix(), in_tests or typescript.is_test(file)))
                    continue
                if path.suffix in OTHER_LANGUAGES and not in_tests:
                    language = OTHER_LANGUAGES[path.suffix]
                    self.other_languages[language] = self.other_languages.get(language, 0) + 1
                if re.match(r"(root_)?(agents?|crew|llm).*\.ya?ml$", file) and not in_tests:
                    self._yaml_models(path, (relative / file).as_posix())
                if path.suffix != ".py":
                    continue
                is_test = in_tests or file.startswith("test_") or file.endswith("_test.py") or file == "conftest.py"
                if is_test and not include_tests and not single:
                    self.skipped_tests += 1
                    continue
                self._parse(path, (relative / file).as_posix())
        self.packages = packages
        self._scripts(scripts, packages, include_tests or single)

    def _scripts(self, found: list[tuple[Path, str, bool]], packages: set[str], include_tests: bool) -> None:
        """Read the TypeScript packages that hold an agent. Most Python projects have a website next to them: that is only counted."""
        sources: dict[str, tuple[str, bytes]] = {}  # file -> its package, its text
        wanted: set[str] = set()
        names = {file for _, file, _ in found}
        for path, file, is_test in found:
            stem, _, suffix = file.rpartition(".")
            if "js" in suffix and (f"{stem}.ts" in names or f"{stem}.tsx" in names):
                continue  # made from the TypeScript file next to it
            home = next((str(p.as_posix()) for p in Path(file).parents if p.as_posix() in packages), "")
            try:
                raw = path.read_bytes() if path.stat().st_size <= MAX_FILE_BYTES else b""
            except OSError:
                self.unreadable[file] = "couldn't be opened"
                continue
            if not raw and path.stat().st_size:
                self.unreadable[file] = "too large"
                continue
            if is_test and not include_tests:
                self.skipped_tests += 1
                continue
            sources[file] = (home, raw)
            if typescript.WORTH_READING.search(raw):
                wanted.add(home)
        for file, (home, raw) in sources.items():
            if home in wanted:
                self._parse_script(file, raw)
                continue
            language = typescript.SUFFIXES["." + file.rpartition(".")[2]]
            self.other_languages[language] = self.other_languages.get(language, 0) + 1
            self.named_only |= {f"{typescript.NOT_YET[m[1].decode()]} (TypeScript)" for m in typescript.NAMES_NOT_YET.finditer(raw)}
        if not wanted:
            self.skipped_tests -= sum(t for _, _, t in found) if not include_tests else 0

    def _yaml_models(self, path: Path, relative: str) -> None:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()[:2000]
        except (OSError, ValueError):
            return
        if any(re.match(r"(agent_class|sub_agents)\s*:", line) for line in lines):
            self.yaml_agents.append(relative)
        for number, line in enumerate(lines, 1):
            match = re.match(r"\s*(?:llm|model)\s*:\s*[\"']?([\w./:-]+)", line)
            if match:
                self.yaml_models.append((relative, number, match[1]))

    def _parse(self, path: Path, relative: str) -> None:
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                self.unreadable[relative] = "too large"
                return
            raw = path.read_bytes()
            source = raw.decode(tokenize.detect_encoding(io.BytesIO(raw).readline)[0])  # the file may name its own encoding
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    # `except A, B:` is allowed from Python 3.14. Older parsers need the brackets.
                    tree = ast.parse(re.sub(r"^(\s*except\*? +)([\w.]+(?: *, *[\w.]+)+)( *:)", r"\1(\2)\3", source, flags=re.M))
        except (OSError, SyntaxError, ValueError, LookupError, RecursionError, MemoryError) as error:
            self.unreadable[relative] = self._reason(error)
            return
        dotted = relative[:-3].replace("/", ".")
        self._index(Module(relative, dotted[:-9] if dotted.endswith(".__init__") else dotted, tree), relative.endswith("__init__.py"))

    def _parse_script(self, relative: str, raw: bytes) -> None:
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 3000))  # a graph written as one long chain is nested as deep as it is long
        try:
            reader = typescript.Reader(raw, relative)
            tree = with_room(reader.module)
        except (RecursionError, MemoryError) as error:
            self.unreadable[relative] = self._reason(error)
            return
        except Exception:  # code the parser could only half read must not cost the reader the whole report
            self.unreadable[relative] = "a syntax we don't know"
            return
        finally:
            sys.setrecursionlimit(limit)
        self._index(Module(relative, typescript.dotted_path(relative), tree, language=typescript.SUFFIXES["." + relative.rpartition(".")[2]],
                           default=reader.default, renamed=reader.renamed), reader.is_index and "/" in relative)

    def _index(self, module: Module, is_folder: bool) -> None:
        """Write down what a file imports, defines and assigns."""
        module.nodes.append(module.tree)
        for parent in module.nodes:  # grows as we go, in the same order as ast.walk
            for child in ast.iter_child_nodes(parent):
                module.parents[child] = parent
                module.nodes.append(child)
        for node in module.nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module.sources.add(alias.name)
                    module.imports[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                source = node.module or ""
                if node.level:
                    package = module.dotted.split(".") if is_folder else module.dotted.split(".")[:-1]
                    package = package[: len(package) - node.level + 1]
                    source = ".".join([*package, *([source] if source else [])])
                for alias in node.names:
                    if alias.name == "*":
                        module.stars.append(source)
                    module.imports[alias.asname or alias.name] = f"{source}.{alias.name}"
                    module.sources.add(f"{source}.{alias.name}")
            elif isinstance(node, ast.ClassDef):
                module.classes[node.name] = node
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parent = module.parents.get(node)
                owner = parent.name if isinstance(parent, ast.ClassDef) else None
                function = Function(node.name, node, module, owner)
                module.functions[f"{owner}.{node.name}" if owner else node.name] = function
                module.defs.append(function)
                if owner:
                    self.methods.setdefault(node.name, []).append(function)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                scope = module.assigns.setdefault(self.scope(module, node), {})
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    label = dotted_name(target)
                    if label:
                        scope[label] = node.value
            elif isinstance(node, ast.withitem) and dotted_name(node.optional_vars) and isinstance(node.context_expr, ast.Call) and (
                    dotted_name(node.context_expr.func).split(".")[-1] in {"MCPServerAdapter", "load_mcp_tools", "MultiServerMCPClient",
                                                                           "Client", "AsyncClient", "ClientSession", "Session"}):
                module.assigns.setdefault(self.scope(module, node), {})[dotted_name(node.optional_vars)] = node.context_expr
            elif isinstance(node, ast.NamedExpr):
                module.assigns.setdefault(self.scope(module, node), {})[node.target.id] = node.value
        self.modules.append(module)

    @staticmethod
    def _reason(error: BaseException) -> str:
        if isinstance(error, OSError):
            return "couldn't be opened"
        if isinstance(error, (RecursionError, MemoryError)):
            return "nested too deeply"
        if isinstance(error, (UnicodeDecodeError, LookupError)) or "encoding" in str(error) or "utf-8" in str(error):
            return "not saved as UTF-8"
        if "Missing parentheses in call to" in str(error):
            return "written for Python 2"
        return "a syntax error, or code for a newer Python"

    @staticmethod
    def scope(module: Module, node: ast.AST) -> Optional[ast.AST]:
        current = module.parents.get(node)
        while current is not None and not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            current = module.parents.get(current)
        return current

    def find_module(self, dotted: str, near: Optional[Module] = None) -> Optional[Module]:
        """The project file behind an import. With several `tools.py`, the one closest to `near`."""
        if not dotted:
            return None
        if near is not None and near.language != "Python":
            return self._script(dotted, near)
        if near is not None:  # `from tools import X` run from its own folder, or from a folder above it
            folder = near.dotted.split(".")[:-1]
            while folder:
                match = self.by_dotted.get(".".join([*folder, dotted]))
                if match is not None and match is not near:
                    return match
                folder.pop()
        if dotted in self.by_dotted:
            return self.by_dotted[dotted]
        matches = [m for name, m in self.by_dotted.items() if name.endswith("." + dotted)]
        first, _, rest = dotted.partition(".")
        if not matches and rest and first in {self.root.name, self._own_name()}:  # the folder we were given is itself the package
            return self.find_module(rest, near)
        return matches[0] if len(matches) == 1 else None

    def _script(self, dotted: str, near: Module) -> Optional[Module]:
        if dotted.startswith("npm:"):
            return None
        if dotted in self.scripts:
            return self.scripts[dotted]
        matches = [m for name, m in self.scripts.items() if name.endswith("." + dotted)]  # `@/tools/refund`
        package = max((p for p in self.packages if p != "." and near.path.startswith(p + "/")), key=len, default="")
        package = package.replace(".", "_").replace("/", ".") + "." if package else ""

        def fit(module: Module) -> tuple[bool, int]:
            base = module.dotted[: -len(dotted)]  # "web.src." when `@/types` is web/src/types.ts
            if near.dotted.startswith(base) and base.startswith(package):
                return True, -len(base)  # the project's own src/types, not a types.ts next to us
            return False, len(os.path.commonprefix([module.dotted.split("."), near.dotted.split(".")]))

        return max(matches, key=fit, default=None)

    def _own_name(self) -> str:
        """The name a project imports itself by, when its folder is called something else (a download, a renamed copy)."""
        if self._own is None:
            fits: dict[str, bool] = {}
            for source in {s for m in self.modules for s in m.sources} if "__init__" in self.by_dotted else ():
                first, _, rest = source.partition(".")
                home, _, name = rest.rpartition(".")
                if rest and first not in self.by_dotted:
                    other = self.by_dotted.get(home)
                    known = rest in self.by_dotted or (other is not None and (name in other.functions or name in other.classes or name in other.assigns.get(None, {})))
                    fits[first] = fits.get(first, True) and known
            self._own = next((name for name, fit in fits.items() if fit), "")
        return self._own

    def origin(self, module: Module, node: Optional[ast.AST]) -> str:
        """Where a name comes from, e.g. `tool` -> `crewai.tools.tool`."""
        if isinstance(node, ast.Subscript):  # Agent[Context](...)
            node = node.value
        name = dotted_name(node)
        head, _, rest = name.partition(".")
        source = module.imports.get(head)
        return (f"{source}.{rest}" if rest else source) if source else ""

    def everyday(self, module: Module, call: ast.Call) -> bool:
        """Code whose name sounds like an action and isn't one, such as handing something to the next step of a workflow."""
        from . import maf
        return typescript.everyday(self, module, call) or maf.passes_on(module, call) or maf.for_itself(self, module, call)

    def pauses(self, module: Module, call: ast.Call) -> bool:
        """Whether this call stops the run until a person answers."""
        from . import maf
        return self.origin(module, call.func) in PAUSES or maf.asks(module, call)

    def library(self, module: Module, node: Optional[ast.AST]) -> str:
        """Like `origin`, but a project's own `agents` folder is never taken for the OpenAI Agents SDK."""
        found = self.origin(module, node)
        return f"project.{found}" if found.startswith("agents.") and self.own(module, found) else found

    def own(self, module: Module, source: str) -> bool:
        """Whether the project itself writes this class or function. A file that only passes the SDK's one on doesn't count."""
        home, _, name = source.rpartition(".")
        folder = module.dotted.split(".")[:-1]
        while home:  # only a file this module could really import: next to it, or in a folder above
            other = self.by_dotted.get(".".join([*folder, home]))
            if other is not None and other is not module:
                return name in other.classes or name in other.functions
            if not folder:
                break
            folder.pop()
        return False

    def own_folder(self, module: Module, name: str) -> bool:
        """Whether `import agent_framework` finds a folder or a file of the project itself."""
        folder = module.dotted.split(".")[:-1]
        places = {".".join([*folder[:n], name]) for n in range(len(folder) + 1)}
        return any(place in self.by_dotted or any(dotted.startswith(place + ".") for dotted in self.by_dotted) for place in places)

    def assigned(self, module: Module, at: Optional[ast.AST], name: str) -> tuple[Optional[ast.expr], Module]:
        """The value last given to `name`, looking outwards from `at` and then across imports."""
        scope = self.scope(module, at) if at is not None else None
        while True:
            value = module.assigns.get(scope, {}).get(name)
            if value is not None:
                return value, module
            if module.unpacked and name in module.unpacked.get(scope, {}):
                return self._one_of(module, *module.unpacked[scope][name])
            if scope is None:
                break
            scope = self.scope(module, scope)
        if name.startswith("self."):
            for values in module.assigns.values():
                if name in values:
                    return values[name], module
        source = module.imports.get(name) or (self._starred(module, name) if module.stars else "")
        head, _, rest = name.partition(".")
        if not source and rest and module.language != "Python" and head in module.imports:  # Steps.REFUND, kept in another file
            source = f"{module.imports[head]}.{rest}"
            whole = self.find_module(module.imports[head], module)
            home, _, original = module.imports[head].rpartition(".")
            other, inside = (whole, rest) if whole is not None else (self.find_module(home, module), f"{original}.{rest}")
            return self.assigned(other, None, inside) if other is not None and other is not module else (None, module)
        if source and "." in source:
            home, _, original = source.rpartition(".")
            other = self.find_module(home, module)
            if other is not None and other is not module:
                return self.assigned(other, None, original)
        return None, module

    def _one_of(self, module: Module, call: ast.Call, place: int, many: int) -> tuple[Optional[ast.expr], Module]:
        """What `refund` stands for in `refund, order = make_agents()`."""
        helper = self.function(module, call.func, call)
        for node in own_nodes(helper.node) if helper is not None else []:
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == many:
                return node.value.elts[place], helper.module
        return None, module

    def value(self, module: Module, node: Optional[ast.AST], hops: int = 6) -> tuple[Optional[ast.AST], Module]:
        while hops and isinstance(node, (ast.Name, ast.Attribute)):
            found, home = self.assigned(module, node, dotted_name(node))
            if found is None or found is node:
                break
            node, module, hops = found, home, hops - 1
        return node, module

    def string(self, module: Module, node: Optional[ast.AST]) -> Optional[str]:
        value, module = self.value(module, node)
        if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or):  # options.name || "refund"
            return next((text for v in value.values if (text := self.string(module, v))), None)
        if isinstance(value, ast.JoinedStr):
            parts = [self.string(module, v.value if isinstance(v, ast.FormattedValue) else v) for v in value.values]
            return "".join(p for p in parts if p) if all(p is not None for p in parts) else None
        if isinstance(value, ast.Attribute) and value.attr == "name" and self.tools:  # {[issueRefund.name]: check}, {issue_refund.name: check}
            tool = self.tools.get(id(self.value(module, value.value)[0]))
            if tool is None and (function := self.function(module, value.value)) is not None:
                tool = self.tools.get(id(function.node))
            return tool.name if tool is not None else None
        return text_of(value)

    def _rounds(self, module: Module, loop: ast.For) -> list[dict[str, ast.expr]]:
        """What the loop's names stand for each time round, when its list is written in the code."""
        source, home = loop.iter, module
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) and source.func.attr == "items":
            table, home = self.value(module, source.func.value)
            rows: list[ast.AST] = [ast.Tuple([k, v], ast.Load()) for k, v in zip(table.keys, table.values) if k] if isinstance(table, ast.Dict) else []
        else:
            source, home = self.value(module, source)
            if isinstance(source, ast.Call) and dotted_name(source.func) in {"list", "tuple", "sorted"} and source.args:
                source, home = self.value(home, source.args[0])
            rows = [k for k in source.keys if k] if isinstance(source, ast.Dict) else [e for e, _ in self.items(home, source)]
        found = []
        for row in rows[:200]:
            if isinstance(loop.target, ast.Name):
                found.append({loop.target.id: row})
            elif isinstance(loop.target, ast.Tuple) and isinstance(row, ast.Tuple) and len(row.elts) == len(loop.target.elts):
                found.append({t.id: v for t, v in zip(loop.target.elts, row.elts) if isinstance(t, ast.Name)})
        return found

    def unrolled(self, module: Module, call: ast.Call) -> list[ast.Call]:
        """A call inside a loop over a fixed list, once for each item."""
        loop: Any = module.parents.get(call)
        while loop is not None and not isinstance(loop, (ast.For, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            loop = module.parents.get(loop)
        rounds = self._rounds(module, loop) if isinstance(loop, ast.For) else []
        copies = []
        for names in rounds:
            class Fill(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    return copy.deepcopy(names[node.id]) if node.id in names and isinstance(node.ctx, ast.Load) else node

            made = Fill().visit(copy.deepcopy(call))
            for parent in ast.walk(made):
                for child in ast.iter_child_nodes(parent):
                    module.parents[child] = parent
            module.parents[made] = module.parents[call]
            copies.append(made)
        return copies or [call]

    def held(self, module: Module, node: Optional[ast.AST]) -> tuple[Optional[ast.AST], Module]:
        """Like `value`, and follows `gates.refund` to `Gates(refund=...)` when only one place fills it in."""
        value, home = self.value(module, node)
        for _ in range(4):
            if not isinstance(value, ast.Attribute):
                break
            if self._fields is None:
                self._fields = {}
                for each in self.modules:
                    for call in each.nodes:
                        if isinstance(call, ast.Call) and dotted_name(call.func).split(".")[-1][:1].isupper():
                            for given in call.keywords:
                                if given.arg:
                                    self._fields.setdefault(given.arg, []).append((given.value, each))
            places = self._fields.get(value.attr, [])
            if len(places) != 1:
                break
            value, home = self.value(places[0][1], places[0][0])
        return value, home

    def from_table(self, name: str) -> Optional[Function]:
        """The function behind `name` in a table such as TOOLS = {"issue_refund": issue_refund}."""
        for module in self.modules:
            for table in module.assigns.get(None, {}).values():
                if isinstance(table, ast.Dict):
                    for key, value in zip(table.keys, table.values):
                        if text_of(key) == name:
                            function = self.function(module, value)
                            if function is not None:
                                return function
        return None

    def function(self, module: Module, node: Optional[ast.AST], at: Optional[ast.AST] = None) -> Optional[Function]:
        name = dotted_name(node)
        if not name:
            return None
        if "." not in name:
            if name in module.functions:
                return self._nearest(module, name, at if at is not None else node)
            source = module.imports.get(name, "") or self._starred(module, name)
        else:
            head, _, method = name.rpartition(".")
            if head in {"self", "cls"}:
                current: Any = at or node
                while current is not None and not isinstance(current, ast.ClassDef):
                    current = module.parents.get(current)
                if current is not None:
                    return module.functions.get(f"{current.name}.{method}")
            source = self.origin(module, node)
            if not source and module.language != "Python":  # const handlers = { refund: async () => ... }
                held, home = self.assigned(module, node, name)
                if isinstance(held, ast.Name):
                    return self.function(home, held, held)
            if not source:
                same = [f for f in self.methods.get(method, []) if (f.module.language == "Python") == (module.language == "Python")]
                return same[0] if len(same) == 1 and method not in COMMON_METHODS else None
        for _ in range(5):
            home, _, original = source.rpartition(".")
            other = self.find_module(home, module) if home else None
            if other is None or other is module:
                return None
            original = other.renamed.get(original, original)
            found = other.functions.get(original)
            source = other.imports.get(original, "") or self._starred(other, original)
            if found is not None or not source:
                return found
            module = other  # passed on by an __init__.py
        return None

    def _starred(self, module: Module, name: str) -> str:
        """Where a name comes from that `from tools import *` brought in."""
        for source in module.stars:
            other = self.find_module(source, module)
            if other is not None and other is not module and (name in other.functions or name in other.imports or name in other.classes or name in other.assigns.get(None, {})):
                return f"{source}.{name}"
        return ""

    def _nearest(self, module: Module, name: str, at: ast.AST) -> Function:
        """The function `name` means at this place, when several in the file share the name."""
        same = [f for f in module.defs if f.name == name and f.owner is None]
        if len(same) > 1:
            places: list[Any] = [self.scope(module, at)]
            while places[-1] is not None:
                places.append(self.scope(module, places[-1]))
            for place in places:
                here = [f for f in same if self.scope(module, f.node) is place]
                if here:
                    return here[-1]
        return module.functions[name]

    def class_of(self, module: Module, node: Optional[ast.AST], hops: int = 5) -> tuple[Optional[ast.ClassDef], Module]:
        """The project class behind `Crew().crew()`, `poem_crew.crew()` or a plain name."""
        while node is not None and hops:
            hops -= 1
            if isinstance(node, ast.Call):
                name = dotted_name(node.func)
                if name in module.classes:
                    return module.classes[name], module
                home, _, original = self.origin(module, node.func).rpartition(".")
                other = self.find_module(home, module) if home else None
                if other is not None and original in other.classes:
                    return other.classes[original], other
                node = node.func.value if isinstance(node.func, ast.Attribute) else None
            elif isinstance(node, (ast.Name, ast.Attribute)):
                value, home = self.assigned(module, node, dotted_name(node))
                if value is None or value is node:
                    break
                node, module = value, home
            else:
                break
        return None, module

    def _owner(self, module: Module, at: ast.AST, name: str) -> Optional[ast.AST]:
        """The function a name belongs to, or the class for `self.tools`, or nothing for the file itself."""
        place = self.scope(module, at)
        if name.startswith("self."):
            current = module.parents.get(at)
            while current is not None and not isinstance(current, ast.ClassDef):
                current = module.parents.get(current)
            return current
        while place is not None:
            if name in module.assigns.get(place, {}) or any(a.arg == name for a in ast.walk(place.args) if isinstance(a, ast.arg)):
                return place
            place = self.scope(module, place)
        return None

    def added(self, module: Module, node: Optional[ast.AST], depth: int = 5) -> Iterator[tuple[ast.AST, Module]]:
        """What `tools.append(x)`, `tools.extend(more)` and `tools += more` put in a list after it was made."""
        for _ in range(5):
            if not isinstance(node, (ast.Name, ast.Attribute)) or not depth:
                return
            if module.later is None:
                module.later = {}
                for each in module.nodes:
                    if isinstance(each, ast.Call) and isinstance(each.func, ast.Attribute) and each.func.attr in {"append", "extend"} and len(each.args) == 1:
                        module.later.setdefault(dotted_name(each.func.value), []).append(each)
                    elif isinstance(each, ast.AugAssign) and isinstance(each.op, ast.Add):
                        module.later.setdefault(dotted_name(each.target), []).append(each)
            name = dotted_name(node)
            places = module.later.get(name, []) if name else []
            owner = self._owner(module, node, name) if places else None
            for each in places:
                if self._owner(module, each, name) is not owner:
                    continue
                if isinstance(each, ast.AugAssign):
                    yield from self.items(module, each.value, depth - 1)
                    continue
                loop = module.parents.get(each)
                while loop is not None and not isinstance(loop, (ast.For, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    loop = module.parents.get(loop)
                for call in self.unrolled(module, each):
                    given = call.args[0]
                    if isinstance(loop, ast.For) and isinstance(given, ast.Name) and given.id == dotted_name(loop.target):
                        yield from self.items(module, loop.iter, depth - 1)  # for t in made_elsewhere(): tools.append(t)
                    elif each.func.attr == "extend":
                        yield from self.items(module, given, depth - 1)
                    else:
                        yield given, module
            found, home = self.assigned(module, node, name)
            if found is None or found is node:
                return
            node, module = found, home

    def items(self, module: Module, node: Optional[ast.AST], depth: int = 5) -> Iterator[tuple[ast.AST, Module]]:
        """The elements of a list, followed through names, `+` and `*`, with the ones added to it later."""
        yield from self._items(module, node, depth)
        if isinstance(node, (ast.Name, ast.Attribute)):
            yield from self.added(module, node, depth)

    def _items(self, module: Module, node: Optional[ast.AST], depth: int) -> Iterator[tuple[ast.AST, Module]]:
        node, module = self.value(module, node) if isinstance(node, (ast.Name, ast.Attribute)) else (node, module)
        if node is None or not depth:
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for element in node.elts:
                if isinstance(element, ast.Starred):
                    yield from self.items(module, element.value, depth - 1)
                else:
                    yield element, module
        elif isinstance(node, ast.BinOp):
            yield from self.items(module, node.left, depth - 1)
            yield from self.items(module, node.right, depth - 1)
        elif isinstance(node, ast.Await):
            yield from self.items(module, node.value, depth - 1)
        elif module.language != "Python" and (parts := typescript.parts_of(self, module, node)) is not None:
            for part, home in parts:
                yield from self.items(home, part, depth - 1)
        elif isinstance(node, ast.Call) and dotted_name(node.func).split(".")[-1] in {"list", "gate_tools", "tuple"} and node.args:
            yield from self.items(module, node.args[0], depth - 1)
        elif isinstance(node, ast.Call):  # a list some other code makes
            made = self.function(module, node.func, node)
            if made is None:
                yield node, module
                return
            seen = False
            for inner in own_nodes(made.node):
                if isinstance(inner, ast.Return) and inner.value is not None:
                    for found in self.items(made.module, inner.value, depth - 1):
                        seen = True
                        yield found
            if not seen:
                yield node, module


SQL_WRITE = re.compile(r"^\s*(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|MERGE|GRANT)\b", re.I)
SQL_COMMENT = re.compile(r"\A(\s+|--[^\n]*(\n|\Z)|/\*.*?\*/)+", re.S)
SQL_WRITE_INSIDE = re.compile(r"\b(INSERT\s+INTO|DELETE\s+FROM|MERGE\s+INTO|UPDATE\s+[\w.\"`\[\]]+\s+SET)\b", re.I)
SQL_CALLS = re.compile(r"^(CALL|EXEC|EXECUTE)\b", re.I)
SQL_READ = re.compile(r"^\s*(SELECT|WITH|SHOW|DESCRIBE|EXPLAIN|PRAGMA)\b", re.I)
BUSINESS = {"trade", "payment", "order", "sale", "transaction", "expense", "invoice", "booking", "purchase", "refund", "deposit", "withdrawal"}
DB_WRITES = {
    "insert_one", "insert_many", "update_one", "update_many", "delete_one", "delete_many", "replace_one",
    "bulk_write", "upsert", "executemany", "executescript", "bulk_create", "put_item", "delete_item", "update_item",
}
CLOUD_WRITES = re.compile(r"^(put_object|delete_object|upload_file|upload_fileobj|start_\w+|stop_\w+|terminate_\w+|publish|send_message|invoke_function)$")
MESSAGES = {"sendmail", "send_mail", "chat_postMessage", "send_email", "sendMessage"}
MONEY = re.compile(r"(^|\.)(Refund|Charge|PaymentIntent|Transfer|Payout|refunds|charges|payment_intents|transfers|payouts)\.create$")
ASKS = re.compile(r"[/.](search|query|embeddings?|scrape|crawl)\b")
HTTP_ROOTS = re.compile(r"(^|\.)(requests|httpx|aiohttp|session|client|http|http_client|_client|_session)$", re.I)


# Calls that change something, on an object we can't see into: `user.delete()`, `crm.update_customer(...)`.
OUTSIDE_VERBS = {
    "delete", "remove", "cancel", "refund", "pay", "charge", "transfer", "send", "publish", "book", "submit", "approve", "deploy", "buy",
    "sell", "insert", "save", "upload", "revoke", "grant", "destroy", "drop", "purchase", "withdraw", "modify", "terminate", "update", "create", "store",
}
ALONE = {"delete", "cancel", "refund", "pay", "charge", "publish", "deploy", "save", "revoke", "destroy", "modify", "terminate"}  # `items.remove(x)` is only a list
# Things a program makes, updates or cancels to do its own work.
INNER_WORK = {
    "task", "tasks", "future", "timer", "span", "spans", "client", "session", "sessions", "connection", "engine", "logger", "event", "events", "loop", "thread",
    "executor", "parser", "embedding", "embeddings", "completion", "chat", "chain", "agent", "llm", "model", "index", "retriever", "layout", "traces", "axes",
    "xaxes", "yaxes", "prefix", "suffix", "duplicates", "progress", "stage", "status", "state", "request", "prompt", "message", "messages", "pool", "context",
    "schema", "figure", "subplot", "text", "stopwords", "punctuation", "html", "cache", "cached", "metrics", "usage", "stats", "run", "response", "default",
    "dataframe", "from", "tree", "graph", "store", "vectorstore", "collection", "tool", "tools", "memory", "dict", "list", "table", "columns", "ssl", "server",
}


class Effects:
    """What a function does to the outside world, following calls inside the project."""

    def __init__(self, repo: Repo) -> None:
        self.repo = repo
        self._known: dict[tuple[int, int], list[Effect]] = {}  # helpers are shared: work each one out once

    def of(self, function: Function, depth: int = 4) -> list[Effect]:
        if depth < 0:
            return []
        key = (id(function.node), depth)
        if key not in self._known:
            self._known[key] = []
            found = self._find(function, depth)
            self._known[key] = list({(e.kind, e.detail, e.line, e.strong, e.direct): e for e in found}.values())
        return self._known[key]

    def _find(self, function: Function, depth: int) -> list[Effect]:
        found: list[Effect] = []
        module = function.module
        arguments = function.node.args
        params = {a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]} - {"state"}
        local = set(module.assigns.get(function.node, {}))
        reach = params | {n for n, v in module.assigns.get(function.node, {}).items() if any(isinstance(x, ast.Name) and x.id in params for x in ast.walk(v))}
        top = module.assigns.get(None, {})
        same: set[str] = set()  # `state = context.context.state`: a short name for something that was handed in
        for _ in range(2):
            same |= {n for n, v in module.assigns.get(function.node, {}).items()
                     if isinstance(v, ast.Attribute) and (root_name(v) in params | same or (root_name(v) in top and root_name(v) not in local))}
        session = self._session(function)
        adds = {"append", "add", "pop", "remove", "insert", "update", "clear"} | ({"set", "delete", "splice", "shift", "unshift"} if module.language != "Python" else set())
        for node in own_nodes(function.node):
            if isinstance(node, ast.Call):
                effect = self.call(module, node, params)
                if effect:
                    found.append(effect)
                    continue
                name = dotted_name(node.func)
                root = root_name(node.func)
                if (name.split(".")[-1] in adds
                        and root in top and root not in local and not isinstance(node.func, ast.Name)):
                    if module.language == "Python" or not typescript.KEPT.search(root):
                        found.append(Effect("state", f"`{root}` changes", node.lineno, strong=False))
                    continue
                inner = self.repo.function(module, node.func, node)
                if inner is not None and not self._keeps_records(inner):
                    # Does our own input reach the helper? If not, the model can't choose what it runs or deletes.
                    ours = any(isinstance(n, ast.Name) and n.id in reach for a in [*node.args, *[k.value for k in node.keywords]] for n in ast.walk(a))
                    for e in self.of(inner, depth - 1):
                        if e.kind == "sql_any" and not ours:
                            continue
                        kind = "process" if e.kind == "process_any" and not ours else e.kind
                        found.append(Effect(kind, e.detail, node.lineno, e.strong and (kind != "file_gone" or ours), False))
            elif isinstance(node, ast.Dict):  # {"click": self._click}[action](...)
                for value in node.values:
                    inner = self.repo.function(module, value, node) if dotted_name(value).startswith("self.") else None
                    found += [Effect(e.kind, e.detail, node.lineno, True, False) for e in (self.of(inner, depth - 1) if inner else []) if e.strong]
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
                targets = [node.target] if isinstance(node, ast.AugAssign) else node.targets
                for target in targets:
                    if not isinstance(target, (ast.Attribute, ast.Subscript)):
                        continue
                    root = root_name(target)
                    if root in session:  # what the agent remembers about this chat, not something outside it
                        found.append(Effect("session", f"sets `{written(target)[:60]}`", node.lineno, strong=False))
                    elif (root in params or root in same or (root in top and root not in local)) and root not in {"cls"}:
                        found.append(Effect("state", f"sets `{written(target)[:60]}`", node.lineno, strong=False))
        return found

    def _session(self, function: Function) -> set[str]:
        """The names a Google ADK tool knows its `ToolContext` by, with short names such as `state = tool_context.state`."""
        given = function.node.args
        names = {a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs]
                 if a.arg in {"tool_context", "callback_context"} or self.repo.origin(function.module, a.annotation).startswith("google.adk.")}
        for name, value in function.module.assigns.get(function.node, {}).items() if names else []:
            if isinstance(value, ast.Attribute) and root_name(value) in names:
                names = names | {name}
        return names

    @staticmethod
    def _keeps_records(function: Function) -> bool:
        """Writing a log or an audit trail is not an action. Recording a trade is."""
        if set(words(function.name)) & BUSINESS:
            return False
        name = function.name if function.module.language == "Python" else typescript.snake(function.name)
        return bool(re.match(r"_*(log|record|audit|trace|track|emit|debug|print)(_|$)", name)
                    or set(words(function.module.dotted)) & {"ledger", "audit", "logging", "logger", "telemetry", "tracing"})

    def call(self, module: Module, node: ast.Call, params: set[str]) -> Optional[Effect]:
        if module.language != "Python":
            return typescript.effect_of(self, module, node, params)
        name = dotted_name(node.func)
        last = name.split(".")[-1]
        origin = self.repo.origin(module, node.func)
        line = node.lineno
        first = node.args[0] if node.args else None
        owner = owner_name(node)

        if last == "request" and (origin or name) in {"requests.request", "httpx.request"}:
            method = text_of(first if first is not None else keyword(node, "method"))
            if method is None:
                return Effect("http", "any kind of web request", line)
            address = self.repo.string(module, node.args[1] if len(node.args) > 1 else keyword(node, "url")) or ""
            if method.upper() in {"GET", "HEAD", "OPTIONS"} or (method.upper() == "POST" and ASKS.search(address)):
                return None
            return Effect("http", f"HTTP {method.upper()}", line, strong=method.upper() != "POST")
        if origin.startswith("pyautogui.") and last in {"click", "doubleClick", "rightClick", "typewrite", "write", "press", "hotkey", "dragTo", "keyDown"}:
            return Effect("desktop", "controls the keyboard and mouse", line)
        if last in {"post", "put", "patch", "delete"} and owner:
            value, _ = self.repo.value(module, node.func.value)
            made_by = self.repo.origin(module, value.func) if isinstance(value, ast.Call) else ""
            if HTTP_ROOTS.search(owner) or re.match(r"(requests|httpx|aiohttp)\b", origin or made_by):
                address = self.repo.string(module, first if first is not None else keyword(node, "url")) or ""
                if last == "post" and ASKS.search(address):
                    return None  # asks a search service a question
                return Effect("http", f"HTTP {last.upper()}", line, strong=last != "post")
        if last in {"store", "expunge", "append"} and re.search(r"(^|[._])(mail|mailbox|imap|conn|connection|server)$", owner, re.I) and any(v.startswith("imaplib") for v in module.imports.values()):
            return Effect("gone" if last == "expunge" else "mailbox", "deletes mail for good" if last == "expunge" else "changes the mailbox", line)
        if last in {"execute", "exec_driver_sql"} and owner and first is not None:
            value, _ = self.repo.value(module, first)
            sql = SQL_COMMENT.sub("", loose_text(value))
            inside = SQL_WRITE_INSIDE.search(sql) if SQL_READ.match(sql) else None  # WITH old AS (...) DELETE FROM ...
            if inside:
                return Effect("sql", f"SQL {inside[1].split()[0].upper()}", line)
            if SQL_CALLS.match(sql):
                return Effect("sql_call", "runs a procedure stored in the database", line, strong=False)
            if SQL_WRITE.match(sql):
                return Effect("sql", f"SQL {sql.split()[0].upper()}", line)
            if not SQL_READ.match(sql) and root_name(first) in params:
                asked = set(words(root_name(first)))
                if asked & {"command", "commands", "cmd", "script", "code"} or set(words(owner)) & {"sandbox", "shell", "terminal", "container", "ssh", "backend"}:
                    return Effect("process_any", "runs a command", line)
                return Effect("sql_any", "runs whatever SQL it is given", line)
            if not sql and (words(owner)[-1:] or [""])[0] in {"cursor", "cur", "conn", "connection", "db", "session", "engine", "database"}:
                return Effect("sql_unseen", "runs SQL we couldn't read", line, strong=False)
            return None
        if last in DB_WRITES:
            return Effect("store", f"`{last}`", line)
        if last in {"insert", "update", "delete"} and re.search(r"\.?table$|from_$", self._inner_call(node)):
            return Effect("store", f"database `{last}`", line)
        if last in {"commit"} and re.search(r"session|db|conn", owner, re.I):
            return Effect("store", "database commit", line)
        if origin.startswith("subprocess.") or origin in {"os.system", "os.popen"} or last in {"create_subprocess_shell", "create_subprocess_exec"}:
            command, _ = self.repo.value(module, first)
            program = text_of(command.elts[0]) if isinstance(command, ast.List) and command.elts else None
            fixed = program is not None and not re.match(r"(.*[/\\])?(ba|z|da)?sh$|cmd|powershell|pwsh|python|node|env$|sudo", program)
            given = not fixed and any(isinstance(n, ast.Name) and n.id in params for a in node.args for n in ast.walk(a))
            return Effect("process_any" if given else "process", "runs a command", line)
        if isinstance(node.func, ast.Name) and last in {"exec", "eval"} and last not in module.functions:
            return Effect("process_any", f"`{last}` runs code", line)
        if origin in {"os.remove", "os.unlink", "os.rmdir", "shutil.rmtree"}:
            return Effect("file_gone", f"`{origin}`", line, strong=self._names_given(module, node, first, params))
        if origin in {"os.rename", "os.replace", "shutil.move", "shutil.copy", "shutil.copytree"}:
            return Effect("file", f"`{origin}`", line)
        if last == "unlink" and owner:
            return Effect("file_gone", "deletes a file", line, strong=self._names_given(module, node, node.func.value, params))
        if last in {"write_text", "write_bytes"} and owner:
            return Effect("file", "writes a file", line)
        if (name == "open" and isinstance(node.func, ast.Name)) or origin == "aiofiles.open":
            mode = text_of(node.args[1]) if len(node.args) > 1 else text_of(keyword(node, "mode"))
            if mode and re.search(r"[wax+]", mode):
                return Effect("file", "writes a file", line)
        elif last == "open" and isinstance(node.func, ast.Attribute):  # Path(p).open("w"), gzip.open(p, "wb")
            modes = [text_of(a) for a in [*node.args[:2], keyword(node, "mode")]]
            if any(m and re.fullmatch(r"[rwaxbt+]{1,4}", m) and re.search(r"[wax+]", m) for m in modes):
                return Effect("file", "writes a file", line)
        if last in MESSAGES or (last == "send_message" and re.search(r"smtp|server|mail|bot", owner, re.I)):
            if not self.repo.function(module, node.func, node):
                return Effect("message", "sends a message", line)
        if name.endswith("messages.create") and re.search(r"twilio", " ".join(module.imports.values()), re.I):
            return Effect("message", "sends a message", line)
        if MONEY.search(name):
            return Effect("money", "moves money", line)
        if CLOUD_WRITES.match(last) and owner and any(v.startswith("boto3") for v in module.imports.values()):
            return Effect("cloud", f"AWS `{last}`", line)
        return None

    def acts_outside(self, function: Function) -> str:
        """A call in the function's own code that seems to change something we can't see into, or nothing."""
        module = function.module
        for node in own_nodes(function.node):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            name, owner = node.func.attr, set(words(owner_name(node)))
            parts = words(name)
            if not parts or name[:1].isupper() or self.repo.everyday(module, node):
                continue
            if owner & {"session", "db"} and name in {"add", "add_all", "merge", "flush"}:
                return name
            if parts[0] not in OUTSIDE_VERBS or (len(parts) == 1 and name not in ALONE) or set(parts[1:]) & INNER_WORK:
                continue
            if owner & INNER_WORK - {"client", "session", "server", "table", "collection", "index", "store", "vectorstore"} or owner & {"logger", "log", "asyncio", "os", "np", "pd", "plt", "fig", "ax"}:
                continue
            if self.repo.function(module, node.func, node) is None and not self.repo.origin(module, node.func).startswith(("langchain", "langgraph", "asyncio")):
                return name
        return ""

    def _names_given(self, module: Module, at: ast.AST, target: Optional[ast.AST], params: set[str]) -> bool:
        """Whether the thing deleted was named by the caller, and isn't a temporary file of the tool's own."""
        value, _ = self.repo.value(module, target)
        if not (isinstance(value, ast.Call) and dotted_name(value.func).split(".")[-1] in {"Path", "join", "abspath", "resolve", "expanduser", "realpath"}):
            value = None
        return any(isinstance(n, ast.Name) and n.id in params for part in (target, value) if part is not None for n in ast.walk(part))

    @staticmethod
    def _inner_call(node: ast.Call) -> str:
        inner = node.func.value if isinstance(node.func, ast.Attribute) else None
        return dotted_name(inner.func) if isinstance(inner, ast.Call) else ""


HOSTED = {  # tools the OpenAI Agents SDK ships: effect, why, kind
    "CodeInterpreterTool": ("changes", "runs code the model writes, in OpenAI's sandbox", "scope_escalation"),
    "HostedMCPTool": ("unsure", "an outside server decides what it does", ""),
    "ComputerTool": ("changes", "clicks and types on a computer", "external_side_effect"),
    "ShellTool": ("changes", "runs commands the model writes", "scope_escalation"),
    "LocalShellTool": ("changes", "runs commands the model writes", "scope_escalation"),
    "ShellToolMiddleware": ("changes", "runs commands the model writes", "scope_escalation"),
    "ApplyPatchTool": ("changes", "edits files", "external_side_effect"),
    "ImageGenerationTool": ("reads", "makes an image", ""),
}
RUNS_CODE = ("changes", "runs code the model writes", "scope_escalation")
ANY_SQL = ("changes", "runs whatever SQL it is given", "scope_escalation")
WRITES = ("changes", "writes files", "external_side_effect")
SENDS = ("changes", "sends a message", "irreversible")
OUTSIDE = {  # ready-made tools from other libraries
    "crewai_tools": {"FileWriterTool": WRITES, "CodeInterpreterTool": RUNS_CODE, "NL2SQLTool": ANY_SQL, "S3WriterTool": WRITES,
                     "StagehandTool": ("changes", "clicks and types in a browser", "external_side_effect")},
    "langchain": {"ShellTool": ("changes", "runs commands the model writes", "scope_escalation"), "BashProcess": ("changes", "runs commands the model writes", "scope_escalation"),
                  "PythonREPLTool": RUNS_CODE, "PythonAstREPLTool": RUNS_CODE, "WriteFileTool": WRITES, "MoveFileTool": WRITES, "CopyFileTool": WRITES,
                  "DeleteFileTool": ("changes", "deletes files", "irreversible"), "QuerySQLDataBaseTool": ANY_SQL, "QuerySQLDatabaseTool": ANY_SQL,
                  "GmailSendMessage": SENDS, "GmailCreateDraft": ("changes", "writes an email draft", "external_side_effect"), "SlackSendMessage": SENDS,
                  "SlackScheduleMessage": SENDS, "RequestsPostTool": ("changes", "HTTP POST", "external_side_effect"),
                  "RequestsPutTool": ("changes", "HTTP PUT", "external_side_effect"), "RequestsPatchTool": ("changes", "HTTP PATCH", "external_side_effect"),
                  "RequestsDeleteTool": ("changes", "HTTP DELETE", "irreversible"),
                  **typescript.READY_MADE},
}
TOOLKITS: dict[str, dict[str, tuple[str, str, str]]] = {  # the tools in a set that change something
    "FileManagementToolkit": {"write_file": WRITES, "file_delete": ("changes", "deletes files", "irreversible"), "move_file": WRITES, "copy_file": WRITES},
    "GmailToolkit": {"send_gmail_message": SENDS, "create_gmail_draft": ("changes", "writes an email draft", "external_side_effect")},
    "SlackToolkit": {"send_message": SENDS, "schedule_message": SENDS},
    "SQLDatabaseToolkit": {"sql_db_query": ANY_SQL},
    "RequestsToolkit": {"requests_post": ("changes", "HTTP POST", "external_side_effect"), "requests_put": ("changes", "HTTP PUT", "external_side_effect"),
                        "requests_patch": ("changes", "HTTP PATCH", "external_side_effect"), "requests_delete": ("changes", "HTTP DELETE", "irreversible")},
    "PlayWrightBrowserToolkit": {"click_element": ("changes", "clicks in a browser", "external_side_effect")},
    "SqlToolkit": {"query-sql": ANY_SQL},  # LangChain for TypeScript
}
MCP_SOURCES = {"load_mcp_tools", "MCPServerAdapter", "MultiServerMCPClient"}
GUARD_WORDS = {"guard", "guardrail", "guardrails", "policy", "compliance", "validate", "validation", "approval", "permission", "permissions", "authorize", "authorise", "moderation"}
GATE_COMPILERS = {"compile_invariant": "Invariant", "compile_pre_node": "Pre-Node"}
CONSTRUCTS = {
    "Invariant": "Invariant", "PreNode": "Pre-Node", "TerminalState": "Terminal State",
    "GovernanceAuthority": "Governance Authority", "VerbaLedger": "Verba Ledger",
    "AllowedState": "Allowed State", "InadmissibleState": "Inadmissible State",
}
CHAT_MODEL = re.compile(r"^(Chat[A-Z]\w*|AzureChat\w+|init_chat_model|LLM)$")
MODEL_CALLS = {"invoke", "ainvoke", "stream", "astream", "batch", "abatch", "call", "acall"}
MODEL_WRAPPERS = {"bind_tools", "with_structured_output", "bind", "with_config", "with_retry", "with_fallbacks"}
ANSWERS = re.compile(r"approv|confirm|accept|reject|allow|den(y|ied)|\byes\b|proceed|decision|consent|authori[sz]", re.I)  # words of a yes or no, not of a request for data
SAID_YES = re.compile(r"approved|confirmed|accepted|consented|authori[sz]ed", re.I)
AUTOMATIC = re.compile(r"auto|skip|bypass|disable|without|\bno_|pre_?approved", re.I)
FLAGS = re.compile(r"approv|confirm|accept|consent|authori[sz]|need|requir|should|must|enable|disable|auto|skip|bypass|flag|mode(?!l)|human|interactive|review|(?<!t)ask|(?-i:\b(is|has)(_|[A-Z]))", re.I)
AGENT_BUILDERS = {"create_react_agent", "create_agent", "create_tool_calling_agent", "create_openai_tools_agent", "create_supervisor", "create_swarm", "create_deep_agent"}
DEEP_TOOLS = {"write_todos", "ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute", "task"}  # every deep agent has these


# What the report says about a pause. It says what we saw, then asks.
RUNS = {"invoke", "ainvoke", "stream", "astream", "stream_events", "astream_events", "streamEvents"}  # the ways to start a graph
PAUSE = "We saw a pause before this. Can it be skipped?"
PAUSE_RULE = "We saw a pause before this, when your own rule asks for it. Does the rule cover every case?"
PAUSE_SETTING = "We saw a pause before this, and a setting that can switch it off. Is it on?"
GATE_SETTING = "We saw a VSL gate before this, and a setting that can switch it off. Is it on?"
PAUSE_SOME = "We saw a pause before this, and code that can skip it. Do you know when it does?"
# A step that calls one of these waits for a person: LangGraph's `interrupt(...)` and `raise NodeInterrupt(...)`, and `yield RequestInput(...)` in a Google ADK workflow.
PAUSES = {"langgraph.types.interrupt", "langgraph.errors.NodeInterrupt", "google.adk.events.RequestInput", "google.adk.events.request_input.RequestInput"}
GENERIC = {"create", "set", "add", "run", "open", "start", "execute", "write", "save", "close", "apply", "insert"}
BUILDS_THE_GRAPH = {"add_node", "add_edge", "add_conditional_edges", "add_sequence", "set_entry_point", "set_finish_point", "set_conditional_entry_point"}
PLAIN_ACTS = {"send", "refund", "pay", "transfer", "publish", "purchase", "buy", "sell", "withdraw"}


class DecisionScan:
    """Scan one project. `run()` returns the report as plain data."""

    def __init__(self, path: str | Path, include_tests: bool = False) -> None:
        self.root = Path(path).resolve()
        self.repo = Repo(self.root, include_tests)
        from .settings import Settings
        self.settings = Settings(self.repo)
        self.effects = Effects(self.repo)
        self.actions: list[Action] = []
        self.tools: dict[int, Action] = {}  # by function or class node
        self.repo.tools = self.tools
        self.builders: list[tuple[Module, ast.AST]] = []  # each agent made with LangChain, and each helper agent, with its settings
        self._placed: Optional[set[int]] = None  # the VSL middlewares we saw given to an agent
        self.classes: dict[str, Action] = {}  # the project's tool classes, by class name
        self.constructs: list[dict[str, Any]] = []
        self.notes: list[str] = []
        self.frameworks: list[str] = []
        self.not_yet: list[str] = []
        self.pauses: dict[str, bool] = {}  # where the project pauses for a person -> whether we know what that covers
        self._compiles: Optional[dict[int, list[tuple[Module, ast.Call]]]] = None  # filled the first time a graph is read
        self.guardrails: dict[tuple[str, str], list[str]] = {}  # (what it is, what it looks at) -> where
        self.traced = False
        self.checkpointed = False
        self._loads: set[str] = set()
        self._making: set[int] = set()  # functions whose tools are being looked up now
        self.made_agents: dict[int, dict[str, Any]] = {}  # Google ADK and Microsoft Agent Framework: by the call that makes the agent
        self.made_handovers: list[tuple[Action, Module, Any]] = []
        self.calls_to: Optional[dict[str, list[tuple[Module, ast.Call]]]] = None  # every call in the project, by the last part of its name
        self.ways_in: list[list[Any]] = []  # each time a plain function is given to an agent: its tool, and the pause that its wrapper adds
        self.known_pauses: set[str] = set()  # pauses in a workflow that we followed from start to end, so we know what they cover
        self._maf_graphs: list[Any] = []
        self._maf_runs: Optional[dict[int, list[tuple[Module, ast.Call]]]] = None
        self._maf_placed: set[int] = set()  # the VSL middlewares we saw given to an agent of Microsoft Agent Framework
        self.adk_callbacks: set[int] = set()
        self.adk_wraps: dict[int, list[Check]] = {}  # the pause on a `FunctionTool(...)`, for tools we don't see any agent use
        self.adk_runners: set[int] = set()  # code executors: they run the model's code without calling a tool
        self._confirms = True  # whether anything here asks a person to confirm: most projects don't, and looking is slow

    # ---- reading ---------------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        from . import adk, maf
        self._find_frameworks()
        kinds = [kind for kind, name in ((adk, ADK), (maf, MAF)) if name in self.frameworks]
        for module in self.repo.modules if maf in kinds else []:
            maf.prepare(module)
        reads = [lambda m, look=look: look(self, m) for look in [*(k.find_agents for k in kinds), *(k.read_agents for k in kinds)]]
        for look in (self._find_tools, *reads, self._find_agents, self._find_constructs, self._find_ai_calls, self._find_graphs, self._find_tool_gates,
                     self._find_guardrails):
            for module in self.repo.modules:
                try:
                    look(module)
                except RecursionError:  # one very deep expression must not cost the reader the whole report
                    self.repo.unreadable.setdefault(module.path, "nested too deeply, so only part of it was read")
        for kind in kinds:
            kind.settle(self)
        for action in self.actions:
            self._settle_routes(action)
            self._own_checks(action)
        self._loose_pauses()
        self._settle_handovers()
        self._merge_repeats()
        from .ai_roles import settle_roles
        from .decision_report import build_report
        settle_roles(self)
        return build_report(self)

    def _note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def _find_frameworks(self) -> None:
        found, later = set(), set()
        for module in self.repo.modules:
            if "agents" in module.sources and any(isinstance(n, ast.Attribute) and self._from_openai_agents(module, self.repo.origin(module, n)) for n in module.nodes):
                found.add(OPENAI)  # import agents ... agents.Agent(...)
            for source in module.sources:
                head = source.split(".")[0]
                if head == "langgraph":
                    found.add(LANGGRAPH)
                elif head.startswith("langchain"):
                    found.add(LANGCHAIN)
                elif head == "crewai":
                    found.add(CREWAI)
                elif source == "google.adk" or source.startswith("google.adk."):
                    found.add(ADK)
                elif re.match(r"agent_framework(_\w+)?$", head) and not self.repo.own_folder(module, head):
                    found.add(MAF)
                elif self._from_openai_agents(module, source):
                    found.add(OPENAI)
                for prefix, name in NOT_YET.items():
                    if source == prefix or source.startswith(prefix + "."):
                        later.add(name)
        if LANGGRAPH in found:
            found.discard(LANGCHAIN)  # LangGraph agents use LangChain's tools and models
        self.frameworks = [f for f in (LANGGRAPH, LANGCHAIN, OPENAI, CREWAI, ADK, MAF) if f in found]
        self.not_yet = sorted(later | self.repo.named_only)
        builds = {m.language for m in self.repo.modules if any(re.match(r"(langgraph|langchain\w*|crewai|google\.adk|agent_framework\w*|agents)\b", s) for s in m.sources)}
        self.languages = sorted(builds or {m.language for m in self.repo.modules})

    def _from_openai_agents(self, module: Module, source: str) -> bool:
        parts = source.split(".")
        if parts[0] != "agents" or self.repo.own(module, source):
            return False
        return parts[0] == "agents" and parts[-1] in OPENAI_NAMES | {"mcp", "extensions"} or source.startswith("agents.extensions")

    def _tool_framework(self, origin: str) -> str:
        if origin.startswith("crewai"):
            return CREWAI
        if origin.startswith(("langchain", "langgraph")):
            return LANGGRAPH if LANGGRAPH in self.frameworks else LANGCHAIN
        if origin.startswith("google.adk."):
            return ADK
        if re.match(r"agent_framework(_\w+)?\.", origin):
            return MAF
        return OPENAI if origin.startswith("agents.") else ""

    def _find_tools(self, module: Module) -> None:
        from . import adk, maf
        for function in module.defs:
            for decorator in function.node.decorator_list:
                call = decorator if isinstance(decorator, ast.Call) else None
                origin = self.repo.library(module, call.func if call else decorator)
                last = origin.split(".")[-1]
                framework = self._tool_framework(origin)
                if not framework and self.frameworks:  # the project's own `@shop_tool`, or an MCP server's `@mcp.tool`
                    last = "tool" if words(origin or dotted_name(call.func if call else decorator))[-1:] == ["tool"] else ""
                    framework = self._main()
                if not framework or last not in {"tool", "function_tool", "FunctionTool"} | ({"ai_function"} if framework == MAF else set()):
                    continue
                name = function.name
                if call:
                    given = keyword(call, "name_override", *(["name"] if framework == MAF else [])) or (call.args[0] if call.args else None)
                    name = self.repo.string(module, given) or name
                action = self._add_tool(name, module, function.node.lineno, framework, function)
                if call:
                    self._approval(action, keyword(call, "needs_approval"), keyword(call, "tool_input_guardrails"), module)
                    if framework == MAF:
                        maf.approve(self, action, keyword(call, "approval_mode"), module)
        for node in module.classes.values():
            bases = [self.repo.origin(module, b) or dotted_name(b) for b in node.bases]
            base = next((b for b in bases if b.split(".")[-1] in {"BaseTool", "StructuredTool"}), None)
            parent, where, hops = node, module, 4
            while not base and hops:  # a tool class built on the project's own tool class
                parent, where = next(((c, m) for c, m in (self._class_named(where, b) for b in parent.bases) if c is not None and c is not parent), (None, where))
                if parent is None:
                    break
                base = next((b for b in (self.repo.origin(where, x) or dotted_name(x) for x in parent.bases) if b.split(".")[-1] in {"BaseTool", "StructuredTool"}), None)
                hops -= 1
            if not base:
                continue
            if any(dotted_name(b) == node.name for m in self.repo.modules for c in m.classes.values() for b in c.bases) and not (
                    f"{node.name}._run" in module.functions or f"{node.name}._arun" in module.functions):
                continue  # only a base for other tools
            of_adk = self._tool_framework(base) == ADK
            run = module.functions.get(f"{node.name}._run") or module.functions.get(f"{node.name}._arun") or (module.functions.get(f"{node.name}.run_async") if of_adk else None)
            name = node.name
            for item in node.body:
                if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
                    target = item.targets[0] if isinstance(item, ast.Assign) else item.target
                    if dotted_name(target) == "name":
                        name = text_of(item.value) or name
            if run is not None and module.language != "Python":
                typescript.learn_fields(self.repo, module, run.node, next((i.value for i in node.body if isinstance(i, ast.Assign) and dotted_name(i.targets[0]) == "self.schema"), None))
            action = self._add_tool(name, module, node.lineno, self._tool_framework(base) or self._main(), run)
            if of_adk:
                adk.read_tool_class(self, module, node, action)
            self.tools[id(node)] = action
            self.classes[node.name] = action
        functions = {f.node for f in module.defs}
        for node in module.nodes:
            if not isinstance(node, ast.Call):
                continue
            origin = self.repo.library(module, node.func)
            last = origin.split(".")[-1]
            wrapped = None
            if last == "create_retriever_tool" and self._tool_framework(origin):
                given = keyword(node, "name") or (node.args[1] if len(node.args) > 1 else None)
                options = self.repo.value(module, given)[0]
                if isinstance(options, ast.Dict):
                    given = next((v for k, v in zip(options.keys, options.values) if text_of(k) == "name"), None)
                self.tools[id(node)] = self._outside(self.repo.string(module, given) or "Document search", ("reads", "only searches your documents", ""), module, node.lineno, self._tool_framework(origin))
                continue
            if last in {"function_tool"} and node.args and origin.startswith("agents."):
                wrapped = node.args[0]
            elif last in {"from_function", "StructuredTool", "Tool", "FunctionTool", "LongRunningFunctionTool"} and self._tool_framework(origin):
                wrapped = keyword(node, "func", "coroutine", "on_invoke_tool") or (node.args[0] if node.args else None)
            if wrapped is None and module.language != "Python" and last == "StructuredTool" and (label := self.repo.string(module, keyword(node, "name"))):
                self.tools[id(node)] = self._outside(label, ("unsure", "its code runs somewhere else, such as the user's browser", ""), module, node.lineno, self._tool_framework(origin))
            if wrapped is None or module.parents.get(node) in functions or self._tool_framework(origin) == MAF:  # maf.py reads these
                continue
            function = self.repo.function(module, wrapped, node)
            if module.language != "Python":
                label = self.repo.string(module, keyword(node, "name"))
                if label is None and keyword(node, "name") is not None and (made := typescript.handed_in(self.repo, module, node, wrapped)):
                    for label, code, home, line in made:
                        if code is None:
                            action = self._judged(label, home, line, self._tool_framework(origin))
                            action.why = "we couldn't read its code" if action.effect == "unsure" else action.why
                        else:
                            action = self.tools.get(id(code.node)) or self._add_tool(label, home, line, self._tool_framework(origin), code)
                        self.tools.setdefault(id(node), action)
                    continue
                if label is None and keyword(node, "name") is not None and function is None:
                    label = "tool named while the program runs"
                if label is None and keyword(node, "name") is not None and function is not None and re.fullmatch(r"func|fn\d+_\d+", function.name):
                    label = "tool named while the program runs"
                if function is None and label:
                    self.tools[id(node)] = self._outside(label, ("unsure", "we couldn't read its code", ""), module, node.lineno, self._tool_framework(origin))
                elif function is not None and id(function.node) not in self.tools:
                    typescript.learn_fields(self.repo, module, function.node, keyword(node, "schema"))
                    self.tools[id(node)] = self._add_tool(label or function.name, module, node.lineno, self._tool_framework(origin), function)
                continue
            if function is None or id(function.node) in self.tools:
                continue
            name = self.repo.string(module, keyword(node, "name", "name_override")) or function.name
            action = self._add_tool(name, module, node.lineno, self._tool_framework(origin), function)
            self._approval(action, keyword(node, "needs_approval", "require_confirmation"), keyword(node, "tool_input_guardrails"), module)
            if action.framework == ADK:  # the pause belongs to this wrapper: another agent can have the same function without it
                self.adk_wraps[id(action)], action.checks = action.checks, []

    def _class_named(self, module: Module, node: ast.AST, hops: int = 4) -> tuple[Optional[ast.ClassDef], Module]:
        """The project class a name stands for, here or in the file it is imported from."""
        name = dotted_name(node).split(".")[-1]
        if name in module.classes:
            return module.classes[name], module
        home = self.repo.find_module(self.repo.origin(module, node).rpartition(".")[0], module)
        if home is None or not hops:
            return None, module
        if name not in home.classes and name in home.imports and home is not module:  # passed on by an __init__.py
            return self._class_named(home, ast.Name(name, ast.Load()), hops - 1)
        return home.classes.get(name), home

    def _main(self) -> str:
        return self.frameworks[0] if self.frameworks else ""

    def _approval(self, action: Action, approval: Optional[ast.expr], guardrails: Optional[ast.expr], module: Module) -> None:
        said = self._asks(module, approval) if approval is not None else {"no"}
        if said - {"no"}:
            sure = said <= {"yes", "rule"}
            action.checks.append(Check("framework", "approval", "needs_approval", action.location, complete=sure,
                                       note=PAUSE_SETTING if not sure else PAUSE_RULE if "rule" in said else PAUSE))
        if guardrails is not None and list(self.repo.items(module, guardrails)):
            action.checks.append(Check("framework", "guardrail", "tool_input_guardrails", action.location,
                                       note="A tool guardrail checks the input"))

    def _add_tool(self, name: str, module: Module, line: int, framework: str, function: Optional[Function]) -> Action:
        if function is not None and id(function.node) in self.tools:
            return self.tools[id(function.node)]
        action = Action(name, "tool_call", module, line, framework, function)
        if function is not None:
            action.params = function.params
            self.tools[id(function.node)] = action
        self._classify(action)
        self.actions.append(action)
        return action

    def _classify(self, action: Action) -> None:
        """Judge a tool by its own code. A name alone, or a helper alone, only ever makes it "you decide"."""
        by_name = verb_effect(action.name)
        function = action.function
        effects = self.effects.of(function) if function else []
        strong = [e for e in effects if e.direct and e.strong]
        if by_name == "reads":  # a checker may start a fixed program to get its answer
            strong = [e for e in strong if e.kind != "process"]
        soft = [e for e in effects if e.direct and not e.strong and e.kind not in {"file_gone", "session"}]
        noted = sorted((e for e in effects if e.kind == "session"), key=lambda e: ".actions." in e.detail)  # what it remembers first, how it steers the run last
        posts = any(e.kind == "http" for e in soft)
        call = self._acting_call(action) if function else None
        helper = next((e for e in effects if e.strong), None)
        if strong:
            action.effect, action.why = "changes", strong[0].detail
        elif by_name == "changes" and function and self._is_arithmetic(function):
            action.effect, action.why = "reads", "only calculates"
        elif by_name == "changes" and (call is not None or soft):
            action.effect = "changes"
            action.why = "sends data to a web service (HTTP POST)" if posts else self._done_by(call) if call is not None else soft[0].detail
        elif by_name == "changes" and helper:  # two separate signs that agree
            strong = [helper]
            action.effect, action.why = "changes", f"its name says so, and so does something it uses ({helper.detail})"
        elif by_name == "changes" and noted:
            action.effect, action.why = "unsure", f"its name suggests it changes something, but it only {noted[0].detail}, which the agent keeps for this chat"
        elif by_name == "changes":
            action.effect, action.why = "unsure", "its name suggests it changes something, but its own code doesn't show it"
        elif posts:
            action.effect, action.why = "unsure", "sends data to a web service (HTTP POST)"
        elif call is not None:
            action.effect, action.why = "unsure", self._done_by(call)
        elif helper:
            action.effect, action.why = "unsure", f"something it uses may change things ({helper.detail})"
        elif soft:
            action.effect, action.why = "unsure", soft[0].detail
        elif function and (outside := self.effects.acts_outside(function)):
            action.effect, action.why = "unsure", f"calls `{outside}`"
        elif function and (handed := self._handed(function)):
            action.effect, action.why = "unsure", f"calls `{handed}`, and we couldn't see what that does"
        elif noted and all(".actions." in e.detail for e in noted):
            action.effect, action.why = "reads", "only steers the run"
        elif noted and by_name != "reads":
            action.effect, action.why = "unsure", f"{noted[0].detail}, which the agent keeps for this chat"
        elif function and self._only_calculates(function):
            action.effect, action.why = "reads", "only calculates"
        elif by_name == "reads":
            action.effect, action.why = "reads", "only reads"
        else:
            action.effect, action.why = "unsure", "the code and the name don't say"
        if (action.effect == "reads" or action.why == "the code and the name don't say") and function and (given := self._hands_code_on(function)):
            action.effect, action.why = "unsure", given
        if not strong and {"tools", "tool"} & set(words(action.name)) and not set(words(action.name)) - {"execute", "run", "call", "use", "invoke", "tools", "tool", "node"}:
            action.effect, action.why = "unsure", "runs tools that are chosen while the program runs"
        if asks_a_person(action.name) and not any(e.kind == "money" for e in strong):
            action.effect, action.why = "asks", "asks a person"
        action.kind = ""
        if action.effect == "changes":
            kinds = {e.kind for e in strong}
            if kinds & {"process", "process_any", "sql_any"} or set(words(action.name)) & {"shell", "bash", "terminal", "interpreter"}:
                action.kind = "scope_escalation"
            elif kinds & {"money", "message", "gone"} or set(words(action.name)) & IRREVERSIBLE or "DELETE" in action.why or "DROP" in action.why:
                action.kind = "irreversible"
            else:
                action.kind = "external_side_effect"

    @staticmethod
    def _last(call: ast.Call) -> str:
        return dotted_name(call.func).split(".")[-1] or getattr(call.func, "attr", "")

    def _done_by(self, call: ast.Call) -> str:
        return "starts another run" if self._starts_a_run(call) else f"calls `{self._last(call)}`"

    @staticmethod
    def _starts_a_run(call: ast.Call) -> bool:
        """`client.runs.create(thread_id, "publish")`: work that goes on by itself. OpenAI's `threads.runs` is only a way to call the AI."""
        return bool(re.search(r"(?<!threads)\.runs\.(create|create_batch|createBatch|stream|wait)$", dotted_name(call.func)))

    def _hands_code_on(self, function: Function) -> str:
        """`executeInSandbox(code)`: the AI writes the code, and something we can't judge runs it."""
        for call in own_nodes(function.node):
            if isinstance(call, ast.Call) and {"execute", "run", "exec", "eval", "evaluate", "sandbox"} & set(words(self._last(call))):
                for given in [*call.args, *[k.value for k in call.keywords]]:
                    word = given.id if isinstance(given, ast.Name) and given.id in function.params else given.attr if (
                        isinstance(given, ast.Attribute) and isinstance(given.value, ast.Name) and given.value.id in {a.arg for a in function.node.args.args}) else ""
                    if word in {"code", "script", "command", "cmd"}:
                        return f"passes the AI's `{word}` to `{self._last(call)}`"
        return ""

    def _acting_call(self, action: Action) -> Optional[ast.Call]:
        """The call in the tool's own code that does what its name says: `buy_stock(...)` in "Buy Stock Tool"."""
        named = set(words(action.name)) - FILLER - GENERIC
        for call in own_nodes(action.function.node):
            if isinstance(call, ast.Call) and self._acts(action.function.module, call):
                said = set(words(self._last(call)))
                if said & named or said & PLAIN_ACTS:
                    return call
        return None

    @staticmethod
    def _is_arithmetic(function: Function) -> bool:
        """`add(a, b)` that returns `a + b`, however active its name sounds."""
        returned = [n.value for n in own_nodes(function.node) if isinstance(n, ast.Return)]
        return bool(returned) and all(isinstance(v, ast.BinOp) and not any(
            isinstance(n, (ast.JoinedStr, ast.Call)) or text_of(n) is not None for n in ast.walk(v)) for v in returned)

    def _only_calculates(self, function: Function) -> bool:
        from . import maf
        for node in own_nodes(function.node):
            if isinstance(node, ast.Call):
                if maf.passes_on(function.module, node) or maf.only_data(self.repo, function.module, node):
                    continue
                origin = self.repo.origin(function.module, node.func)
                if isinstance(node.func, ast.Name) and not origin and node.func.id in dir(builtins) and node.func.id not in {"open", "exec", "eval", "input"}:
                    continue
                if origin.split(".")[0] in {"math", "random", "datetime", "json", "re", "time", "statistics", "decimal"} or origin == "asyncio.sleep":
                    continue
                if isinstance(node.func, ast.Attribute) and root_name(node.func) in function.params:
                    continue
                if function.module.language != "Python" and typescript.plain(self.repo, function.module, node):
                    continue
                return False
        return True

    def _listed(self, module: Module, tools: Optional[ast.expr], framework: str, plain_functions: bool) -> list[Action]:
        """Tools named in a `tools=[...]` list, adding library tools and plain functions."""
        found = []
        for element, home in self.repo.items(module, tools):
            label, code = typescript.form_name(self.repo, home, element) if home.language != "Python" else (None, None)
            if label:
                tool = self._judged(label, home, element.lineno, framework)
                if code is not None and tool.function is None:
                    tool.function, tool.params = code, list(code.params)
                    self._classify(tool)
                elif tool.function is None and tool.effect == "unsure":
                    tool.why = "we couldn't read its code"
                found.append(tool)
                continue
            bundle = self._bundle(home, element, framework)
            if bundle is not None:
                found += bundle
                continue
            target = element.func if isinstance(element, ast.Call) else element
            function = self.repo.function(home, target, element)
            known = self.tools.get(id(function.node)) if function else self.tools.get(id(element))
            if known is None and function is not None and isinstance(element, ast.Call) and dotted_name(target).split(".")[-1] != "as_tool":
                made = self._made_tools(function, framework)
                if made:
                    found += made
                    continue
            if known is None and isinstance(element, (ast.Name, ast.Attribute)):
                value, where = self.repo.value(home, element)
                if isinstance(value, ast.Call):
                    element, home, target = value, where, value.func
                    inner = keyword(value, "func", "coroutine") or (value.args[0] if value.args else None)
                    function = self.repo.function(where, inner, value) if inner is not None else None
                    known = self.tools.get(id(function.node)) if function else self.tools.get(id(value))
            if known is None and isinstance(target, (ast.Name, ast.Attribute)):
                label = dotted_name(target).split(".")[-1]
                known = self.tools.get(id(self._class_named(home, target)[0]))
            if known is None and function is not None and plain_functions and not isinstance(element, ast.Call):
                known = self._add_tool(function.name, function.module, function.node.lineno, framework, function)
            if known is None and isinstance(element, ast.Call):
                label = dotted_name(element.func).split(".")[-1]
                if label == "as_tool":
                    if framework != OPENAI and (function is not None or self.repo.methods.get("as_tool")):  # the project's own method: the tool it makes is listed where it is made
                        continue
                    known = next((a for a in self.actions if a.type == "handover" and a.module is home and a.line == element.lineno
                                  and a.target == root_name(element.func)), None)
                    if known is None:
                        known = Action(self.repo.string(home, keyword(element, "tool_name", "name")) or root_name(element.func), "handover",
                                       home, element.lineno, framework, target=root_name(element.func))
                        self.actions.append(known)
                elif self.repo.origin(home, element.func) and label[:1].isupper():
                    known = next((a for a in self.actions if a.name == label and a.module is home and a.line == element.lineno), None)
                    if known is None:
                        known = self._add_tool(label, home, element.lineno, framework, None)
                        source = self.repo.origin(home, element.func)
                        given = next((tools[label] for start, tools in OUTSIDE.items() if source.startswith(start) and label in tools), None) or HOSTED.get(label)
                        if given:
                            known.effect, known.why, known.kind = given
                        elif known.effect == "unsure":
                            known.why = "a ready-made tool we don't know"
                        self._approval(known, keyword(element, "needs_approval"), None, home)
            if known is not None:
                found.append(known)
        return found

    def _made_tools(self, maker: Function, framework: str) -> list[Action]:
        """`tools=[make_refund(db)]`: the tools the project's own function returns."""
        if id(maker.node) in self._making:
            return []
        self._making.add(id(maker.node))
        try:
            given = [n.value for n in own_nodes(maker.node) if isinstance(n, ast.Return) and n.value is not None]
            known = {id(a) for a in self.tools.values()}
            return [t for t in self._listed(maker.module, ast.List(elts=given, ctx=ast.Load()), framework, False) if id(t) in known]
        finally:
            self._making.discard(id(maker.node))

    def _outside(self, name: str, given: tuple[str, str, str], module: Module, line: int, framework: str) -> Action:
        known = next((a for a in self.actions if a.name == name and a.module is module and a.line == line), None)
        if known is None:
            known = Action(name, "tool_call", module, line, framework)
            known.effect, known.why, known.kind = given
            self.actions.append(known)
        return known

    def _mcp(self, module: Module, call: ast.Call, word: str, framework: str) -> list[Action]:
        """Tools an MCP server brings. Only the server knows what they do."""
        given = keyword(call, word)
        if given is None or (isinstance(given, (ast.List, ast.Constant)) and not getattr(given, "elts", None)):
            return []
        return [self._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, given.lineno, framework)]

    def _bundle(self, module: Module, element: ast.AST, framework: str) -> Optional[list[Action]]:
        """Tools that arrive as a set (`toolkit.get_tools()`) or from a service, or None if this isn't one."""
        if isinstance(element, (ast.Name, ast.Attribute)):
            kind, home = self._class_named(module, element)
            name = dotted_name(element).split(".")[-1]
            if kind is None or id(kind) in self.tools or verb_effect(name) != "changes":
                return None
            if name.isupper():  # a service's tool, named the way the service names it
                return [self._judged(name, module, element.lineno, framework)]
            return [self._outside(name, ("unsure", "the model fills in this form. We couldn't see what acts on it", ""), home, kind.lineno, framework)]
        if not isinstance(element, ast.Call):
            return None
        label = dotted_name(element.func).split(".")[-1] or getattr(element.func, "attr", "")
        source: Optional[ast.AST] = element
        if label in {"get_tools", "get_langchain_tools", "to_list"} and isinstance(element.func, ast.Attribute):
            source, _ = self.repo.value(module, element.func.value)
        while isinstance(source, ast.Await):
            source = source.value
        made = dotted_name(source.func).split(".")[-1] if isinstance(source, ast.Call) else ""
        if made == "from_llm" or made.startswith("from_"):
            made = dotted_name(source.func).split(".")[-2] if "." in dotted_name(source.func) else made
        if made in MCP_SOURCES or "mcp" in words(made or root_name(element)):
            return [self._outside("MCP server tools", ("unsure", "an outside server decides what they do", ""), module, element.lineno, framework)]
        if made in TOOLKITS:
            chosen = {self.repo.string(h, i) for i, h in self.repo.items(module, keyword(source, "selected_tools"))} if keyword(source, "selected_tools") else None
            found = []
            for name, given in TOOLKITS[made].items():
                if chosen is None or name in chosen:
                    tool = self._outside(name, given, module, element.lineno, framework)
                    if made == "FileManagementToolkit":
                        tool.params = ["file_path"]
                        if keyword(source, "root_dir") is not None and not tool.checks:
                            tool.checks.append(Check("framework", "limit", "root_dir", f"{module.path}:{source.lineno}", note="Kept inside one folder"))
                    found.append(tool)
            return found
        if source is element and label not in {"get_tools", "get_langchain_tools"}:
            return None
        named = keyword(element, "actions", "tools")
        picked = [self.repo.string(h, i) or dotted_name(i).split(".")[-1] for i, h in self.repo.items(module, named)] if named is not None else []
        if picked:
            return [self._judged(n, module, element.lineno, framework) for n in picked if n]
        return [self._outside(f"Tools from {made or root_name(element) or 'a service'}", ("unsure", "they come from outside this project", ""), module, element.lineno, framework)]

    def _made_here(self, module: Module, node: ast.Call, origin: str, last: str) -> None:
        framework = CREWAI if origin.startswith("crewai") else LANGGRAPH if LANGGRAPH in self.frameworks else LANGCHAIN
        parent = module.parents.get(node)
        if last in TOOLKITS:
            asked = module.parents.get(parent) if isinstance(parent, ast.Attribute) and parent.attr == "get_tools" else None
            if isinstance(asked, ast.Call):
                self._bundle(module, asked, framework)
                return
            name = self._target(module, node)
            uses = [n for n in module.nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get_tools"
                    and name and self.repo.value(module, n.func.value)[0] is node]
            for use in uses:
                self._bundle(module, use, framework)
            return
        given = next(o[last] for s, o in OUTSIDE.items() if origin.startswith(s) and last in o)
        inside = self.repo.scope(module, node)
        if id(inside) in self.tools:  # the project's own tool uses it to do its work
            tool = self.tools[id(inside)]
            if tool.effect != "changes" and given[0] == "changes":
                tool.effect, tool.why, tool.kind = given
            return
        if not any(a.name == last and a.module is module and a.line == node.lineno for a in self.actions):
            self._outside(last, given, module, node.lineno, framework)

    def _judged(self, name: str, module: Module, line: int, framework: str) -> Action:
        tool = self._outside(name, ("unsure", "", ""), module, line, framework)
        self._classify(tool)
        return tool

    def _find_agents(self, module: Module) -> None:
        self.agents = getattr(self, "agents", {})
        for node in module.nodes:
            if not isinstance(node, ast.Call):
                continue
            origin = self.repo.library(module, node.func)
            last = origin.split(".")[-1]
            method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if last in {"Agent", "SandboxAgent", "RealtimeAgent"} and origin.startswith("agents."):
                variable = self._target(module, node)
                label = self.repo.string(module, keyword(node, "name")) or variable or "agent"
                tools = self._listed(module, keyword(node, "tools"), OPENAI, False)
                tools += self._mcp(module, node, "mcp_servers", OPENAI)
                for tool in tools:
                    tool.agent_var = tool.agent_var or variable
                self._route(tools, module, node)
                self.agents[(module.dotted, variable)] = (label, tools)
                self.traced = True
                for target, home in self.repo.items(module, keyword(node, "handoffs")):
                    self._handover(home, target)
            elif method == "append" and dotted_name(node.func).endswith(".handoffs.append") and node.args:
                self._handover(module, node.args[0])
            elif method == "extend" and dotted_name(node.func).endswith(".handoffs.extend") and node.args:
                for target, home in self.repo.items(module, node.args[0]):
                    self._handover(home, target)
            elif last in {"Agent", "Task"} and origin.startswith("crewai"):
                tools = self._listed(module, keyword(node, "tools"), CREWAI, False)
                tools += self._mcp(module, node, "mcps", CREWAI)
                if last == "Agent":
                    self._route(tools, module, node)
                review = keyword(node, "human_input")
                if last == "Task" and isinstance(review, ast.Constant) and review.value is True:
                    agent, home = self.repo.value(module, keyword(node, "agent"))
                    if isinstance(agent, ast.Call):
                        tools = tools + self._listed(home, keyword(agent, "tools"), CREWAI, False)
                    for tool in tools:
                        tool.checks.append(Check("framework", "review", "human_input", f"{module.path}:{node.lineno}", complete=False,
                                                 note="A person reviews the answer, after it has run"))
            elif last in AGENT_BUILDERS and origin.startswith(("langgraph", "langchain", "deepagents")):
                self._built_agent(module, node, node, origin)
            elif made := self._own_builder(module, node):
                helper, inside, passed = made
                tools = self._built_agent(module, node, passed, self.repo.library(helper.module, inside.func))
                for tool in {id(t): t for t in tools}.values():
                    tool.routes[-1]["agents"].append((helper.module, inside))
                self._interrupts(helper.module, inside, tools, whole_node={"tools"})
                self._human_middleware(helper.module, inside, tools)
            elif method == "bind_tools" and node.args:
                self._listed(module, node.args[0], LANGGRAPH if LANGGRAPH in self.frameworks else LANGCHAIN, True)
            elif last == "ToolNode" and origin.startswith("langgraph"):
                self._listed(module, node.args[0] if node.args else keyword(node, "tools"), LANGGRAPH, True)
            if origin.startswith(("langchain", "crewai_tools")) and (last in TOOLKITS or any(origin.startswith(s) and last in o for s, o in OUTSIDE.items())):
                self._made_here(module, node, origin, last)  # it may reach the agent by a route we can't follow
            if last in {"MemorySaver", "InMemorySaver", "SqliteSaver", "PostgresSaver", "AsyncPostgresSaver", "AsyncSqliteSaver"} or keyword(node, "checkpointer") is not None:
                self.checkpointed = True
            if last == "set_tracing_disabled" or (last in {"RunConfig"} and keyword(node, "tracing_disabled") is not None):
                self._tracing_off = True  # somewhere in the project, perhaps not everywhere
            if origin.startswith("crewai") and last in {"before_tool_call", "register_before_tool_call_hook"}:
                self._hook(module, node)
        for values in module.assigns.values():  # send_email.tool_input_guardrails = [...]
            for name, value in values.items():
                head, _, attribute = name.rpartition(".")
                if attribute in {"tool_input_guardrails", "needs_approval"}:
                    function = module.functions.get(head)
                    tool = self.tools.get(id(function.node)) if function else None
                    if tool:
                        self._approval(tool, value if attribute == "needs_approval" else None, value if attribute != "needs_approval" else None, module)
        for function in module.defs:
            for decorator in function.node.decorator_list:
                if self.repo.origin(module, decorator.func if isinstance(decorator, ast.Call) else decorator).endswith("hooks.before_tool_call"):
                    self._hook(module, function.node)

    def _built_agent(self, module: Module, node: ast.Call, given: ast.Call, origin: str) -> list[Action]:
        """`create_agent(tools=[...], middleware=[...])`: its tools, and who approves them. `given` holds the settings that reach the builder."""
        last = origin.split(".")[-1]
        tools = self._listed(module, keyword(given, "tools") or (given.args[1] if len(given.args) > 1 else None), self._tool_framework(origin), True)
        for item, home in self.repo.items(module, keyword(given, "middleware")):
            item, home = self.repo.value(home, item)
            label = dotted_name(item.func).split(".")[-1] if isinstance(item, ast.Call) else ""
            if label in HOSTED:  # middleware that hands the model a tool
                hosted = self._add_tool(label, home, item.lineno, LANGCHAIN, None)
                hosted.effect, hosted.why, hosted.kind = HOSTED[label]
                tools = [*tools, hosted]
        for tool in tools:
            tool.host = last
        self._route(tools, module, node, agent=(module, given))
        self._interrupts(module, given, tools, whole_node={"tools"})
        self._human_middleware(module, given, tools)
        if last == "create_deep_agent":
            self._deep_agent(module, given, tools)
        return tools

    def _own_builder(self, module: Module, node: ast.Call) -> Optional[tuple[Function, ast.Call, ast.Call]]:
        """The project's own `make_agent(tools=[...])`, if what it is given goes on to a builder: the helper, the builder's call in it, and the settings it passes on."""
        if keyword(node, "tools") is None or (helper := self.repo.function(module, node.func, node)) is None:
            return None
        spec = helper.node.args
        takes = {a.arg for a in [*spec.posonlyargs, *spec.args, *spec.kwonlyargs]}
        for call in own_nodes(helper.node):
            if not isinstance(call, ast.Call) or not self.repo.library(helper.module, call.func).startswith(("langgraph", "langchain", "deepagents")):
                continue
            if self.repo.library(helper.module, call.func).split(".")[-1] not in AGENT_BUILDERS:
                continue
            used = {n.id for part in [*call.args, *(k.value for k in call.keywords)] for n in ast.walk(part) if isinstance(n, ast.Name)}
            if "tools" in takes & used:
                passed = ast.Call(func=node.func, args=[], keywords=[k for k in node.keywords if k.arg in takes & used])
                return helper, call, ast.copy_location(passed, node)
        return None

    def _route(self, tools: list[Action], module: Module, call: ast.AST, checks: Optional[list[Check]] = None, agent: Optional[tuple[Module, ast.AST]] = None) -> None:
        if agent is not None:
            self.builders.append(agent)
        for tool in {id(t): t for t in tools}.values():
            tool.routes.append({"module": module, "call": call, "checks": list(checks or []), "agents": [agent] if agent is not None else [], "helpers": []})

    @staticmethod
    def _settle_routes(action: Action) -> None:
        """A check on the way in counts in full only if every way in has one."""
        if not action.routes:
            return
        passed = [r for r in action.routes if any(c.complete for c in r["checks"])]
        if len(passed) == len(action.routes):
            # Judge the tool by its weakest way in: a person's approval covers more than a rule.
            weakest = min(passed, key=lambda r: (any(c.construct == "approval" and c.complete for c in r["checks"]), sum(c.complete for c in r["checks"])))
            action.checks += weakest["checks"]
            return
        open_way = next(r for r in action.routes if r not in passed)
        where = f"{open_way['module'].path}:{getattr(open_way['call'], 'lineno', 0)}"
        for route in passed[:1]:
            for check in route["checks"]:
                if check.complete:
                    what = "We saw a pause before this" if check.construct == "approval" else "It is checked"
                    action.checks.append(replace(check, complete=False, varies=True, note=f"{what} in {len(passed)} of the {len(action.routes)} places that can run it. Not in `{where}`"))
        action.checks += open_way["checks"]

    def _merge_repeats(self) -> None:
        """One step used in two graphs is one action. The least checked use is the one that counts."""
        kept: dict[tuple[str, str], Action] = {}
        for action in self.actions:
            ready_made = action.type == "tool_call" and action.function is None and not action.node_fn
            if ready_made and action.name in self.classes and self.classes[action.name] is not action:
                own = self.classes[action.name]  # the project's own version of a ready-made tool
                own.checks = min(own.checks, action.checks, key=len) if own.routes and action.routes else own.checks or action.checks
                continue
            key = (action.name, "" if ready_made else action.location) if action.type == "tool_call" else (str(id(action)), "")
            other = kept.get(key)
            if other is None or sum(c.complete for c in action.checks) < sum(c.complete for c in other.checks):
                kept[key] = action
        self.actions = [a for a in self.actions if any(a is k for k in kept.values())]

    def _loose_pauses(self) -> None:
        """If the project pauses for a person and we can't tell what that covers, never say there is no check."""
        used = {c.where for a in self.actions for c in a.checks if c.construct == "approval"}
        for module in self.repo.modules:
            for node in module.nodes:
                if isinstance(node, ast.Call) and self.repo.pauses(module, node):
                    where, inside = f"{module.path}:{node.lineno}", self.repo.scope(module, node)
                    asks = any(a.function is not None and a.function.node is inside and a.type == "tool_call" and asks_a_person(a.name) for a in self.actions)
                    self.pauses[where] = where in used or asks or where in self.known_pauses
        loose = next((where for where, known in self.pauses.items() if not known), None)
        for action in self.actions if loose else []:
            if action.type == "tool_call" and (action.framework in {LANGGRAPH, LANGCHAIN} or (action.framework in {ADK, MAF} and action.node_fn)) and not (action.framework == MAF and action.group == "asks_a_person"):
                action.checks.append(Check("framework", "loose", "interrupt", loose, complete=False,
                                           note=f"The project pauses for a person (`{loose}`), but we couldn't match that to this action"))

    def _hook(self, module: Module, node: ast.AST) -> None:
        self._hooks = getattr(self, "_hooks", [])
        self._hooks.append(Check("own", "hook", "before_tool_call", f"{module.path}:{node.lineno}", complete=False,
                                 note="A hook runs before every tool. We can't tell what it checks"))

    def _target(self, module: Module, node: ast.AST) -> str:
        parent = module.parents.get(node)
        if isinstance(parent, ast.Assign):
            return dotted_name(parent.targets[0])
        return dotted_name(parent.target) if isinstance(parent, ast.AnnAssign) else ""

    def _handover(self, module: Module, node: ast.AST) -> None:
        target = node
        if isinstance(node, ast.Call):
            target = keyword(node, "agent") or (node.args[0] if node.args else node)
        self.actions.append(Action(f"transfer_to_{dotted_name(target) or 'agent'}", "handover", module, node.lineno, OPENAI, target=dotted_name(target)))

    def _settle_handovers(self) -> None:
        for action in self.actions:
            if action.type != "handover" or action.framework in {ADK, MAF}:
                continue
            _, home = self.repo.assigned(action.module, None, action.target)
            source = action.module.imports.get(action.target, "")
            variable = source.rpartition(".")[2] if source else action.target
            label, tools = self.agents.get((home.dotted, variable), (action.target.replace("_", " ") or "another agent", None))
            action.name = "transfer_to_" + "_".join(words(label))
            action.display = f"Hand over to {label}"
            if tools is None:
                action.effect, action.why = "unsure", "we couldn't find the agent it hands over to"
            elif any(t.effect == "changes" for t in tools):
                action.effect, action.why = "changes", f"{label} can change things"
            else:
                action.effect, action.why = "unsure", f"we saw nothing that {label} changes"

    # ---- AI calls --------------------------------------------------------------------------

    def _is_model(self, module: Module, node: Optional[ast.AST], at: ast.AST, depth: int = 5) -> bool:
        if node is None or not depth:
            return False
        if isinstance(node, (ast.Name, ast.Attribute)):
            value, home = self.repo.assigned(module, at, dotted_name(node))
            return value is not None and value is not node and self._is_model(home, value, value, depth - 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._is_model(module, node.left, at, depth - 1) or self._is_model(module, node.right, at, depth - 1)
        if module.language != "Python" and isinstance(node, (ast.IfExp, ast.BoolOp, ast.Await)):
            choices = [node.body, node.orelse] if isinstance(node, ast.IfExp) else node.values if isinstance(node, ast.BoolOp) else [node.value]
            return any(self._is_model(module, choice, at, depth - 1) for choice in choices)
        if isinstance(node, ast.Call):
            last = dotted_name(node.func).split(".")[-1] or getattr(node.func, "attr", "")
            if CHAT_MODEL.match(last) and self.repo.origin(module, node.func):
                return True
            if last in MODEL_WRAPPERS and isinstance(node.func, ast.Attribute):
                return self._is_model(module, node.func.value, at, depth - 1)
            if last == "from" and self.repo.origin(module, node.func).startswith("langchain"):  # RunnableSequence.from([prompt, model])
                return any(self._is_model(home, item, item, depth - 1) for item, home in self.repo.items(module, node.args[0] if node.args else None))
            function = self.repo.function(module, node.func, node)
            if function is not None:
                return any(isinstance(n, ast.Return) and self._is_model(function.module, n.value, n, depth - 1) for n in own_nodes(function.node))
        return False

    def _find_ai_calls(self, module: Module) -> None:
        imports = " ".join(module.imports.values())
        for node in module.nodes:
            if not isinstance(node, ast.Call):
                continue
            name, origin = dotted_name(node.func), self.repo.library(module, node.func)
            last = getattr(node.func, "attr", name)
            label, framework = "", ""
            if origin.startswith("agents.") and last in {"run", "run_sync", "run_streamed"} and "Runner" in origin:
                label, framework = f"Runner.{last}", OPENAI
            elif last in {"kickoff", "kickoff_async", "kickoff_for_each", "akickoff"} and CREWAI in self.frameworks and isinstance(node.func, ast.Attribute):
                owner, _ = self.repo.class_of(module, node.func.value)
                if owner is not None and any(dotted_name(b.value if isinstance(b, ast.Subscript) else b).endswith("Flow") for b in owner.bases):
                    continue  # a Flow starts other steps; it doesn't call the model itself
                label, framework = f"crew.{last}", CREWAI
            elif last in AGENT_BUILDERS and origin.startswith(("langgraph", "langchain")):
                label, framework = last, self._tool_framework(origin)
            elif re.search(r"(chat\.completions|responses|messages)\.(create|parse|stream)$", name) and re.search(r"openai|anthropic", imports, re.I):
                label = ".".join(name.split(".")[-3:])
            elif last in {"generate_content", "generate_content_stream", "generate_content_async"} and re.search(r"google\.genai|google\.generativeai|vertexai", imports):
                label = f"gemini.{last}"
            elif last in MODEL_CALLS and isinstance(node.func, ast.Attribute) and self._is_model(module, node.func.value, node):
                label, framework = f"{dotted_name(node.func.value) or 'model'}.{last}", self._main()
            if label:
                self.actions.append(Action(label, "ai_call", module, node.lineno, framework, effect="ai", why="calls the model", call=node))

    # ---- LangGraph -------------------------------------------------------------------------

    def _stops(self, module: Module, call: ast.Call, setting: str = "interrupt_before") -> "Found":
        """The steps a graph pauses before (or after), by name: every time, or only when a setting says so."""
        from .settings import Found, either
        given, always = self.settings.given(module, call, setting, "interruptBefore" if setting == "interrupt_before" else "interruptAfter")

        def read(item: ast.AST, home: Module) -> Optional[Found]:
            name = self.repo.string(home, item)
            return Found({name: None}, {name: None}) if name else None

        found = either([self.settings.held(home, node, read) for node, home in given])
        return found if always else replace(found, sure={})

    def _interrupts(self, module: Module, call: ast.Call, tools: list[Action], whole_node: set[str]) -> None:
        stops = self._stops(module, call)
        if whole_node & set(stops.maybe):
            sure = bool(whole_node & set(stops.sure))
            for tool in {id(t): t for t in tools}.values():
                tool.routes[-1]["checks"].append(Check("framework", "approval", "interrupt_before", f"{module.path}:{call.lineno}",
                                                       complete=sure, note=PAUSE if sure else PAUSE_SETTING))

    def _human_middleware(self, module: Module, call: ast.Call, tools: list[Action]) -> None:
        from .settings import Found, either

        def read(item: ast.AST, home: Module) -> Optional[Found]:
            if not isinstance(item, ast.Call) or not dotted_name(item.func).endswith("HumanInTheLoopMiddleware"):
                return Found()  # something else runs here, and it asks nobody
            asks, sure = self.settings.given(home, item, "interrupt_on", "interruptOn")
            if not asks and item.args and home.language == "Python":
                asks, sure = [(item.args[0], home)], True
            return self._asked_for(home, asks, sure, item.lineno, tools)

        given, always = self.settings.given(module, call, "middleware")
        self._ask_before(tools, either([self.settings.held(home, node, read) for node, home in given]), always, "HumanInTheLoopMiddleware")

    def _asked_for(self, home: Module, given: list[tuple[ast.AST, Module]], always: bool, line: int, tools: list[Action], known: frozenset[str] = frozenset()) -> "Found":
        """`{"issue_refund": True}`: the tools the run pauses for, every time or only when a setting says so."""
        from .settings import Found, either_table
        table, where = either_table([self.settings.table(there, node) for node, there in given]), f"{home.path}:{line}"
        self.pauses[where] = bool(given) and not table.unread and set(table.maybe) <= {t.name for t in tools} | known
        found = Found()
        for name, values in table.maybe.items():
            said = {word for value, there in values for word in self._asks(there, value)}
            if said - {"no"}:
                found.maybe[name] = ("rule" in said, where)
                if always and name in table.sure and said <= {"yes", "rule"}:
                    found.sure[name] = found.maybe[name]
        return found

    def _asks(self, module: Module, node: ast.AST) -> set[str]:
        """What a value such as `True`, `False` or `{"when": ...}` says about asking a person, one word for each way it can turn out."""
        said = set()
        for way in self.settings.ways(module, node):
            value = way.value
            if value is None or (isinstance(value, ast.Constant) and not value.value):
                said.add("no")
            elif isinstance(value, ast.Constant):
                said.add("yes" if value.value is not ... else "setting")
            elif isinstance(value, ast.Lambda) or self.repo.function(way.home, value, node) is not None:
                said.add("rule")
            elif isinstance(value, (ast.Dict, ast.List, ast.Tuple)):
                said.add("rule" if isinstance(value, ast.Dict) and any(text_of(k) == "when" for k in value.keys) else "yes")  # LangChain asks only when this says so
            elif isinstance(value, ast.Call) and dotted_name(value.func).split(".")[-1] == "InterruptOnConfig":
                said.add("rule" if keyword(value, "when") is not None else "yes")
            else:
                said.add("setting")
        return said

    @staticmethod
    def _ask_before(tools: list[Action], found: "Found", always: bool, label: str) -> None:
        for tool in {id(t): t for t in tools}.values():
            if tool.name in found.maybe:
                (rule, where), sure = found.maybe[tool.name], always and tool.name in found.sure
                tool.routes[-1]["checks"].append(Check("framework", "approval", label, where, complete=sure, note=PAUSE_SETTING if not sure else PAUSE_RULE if rule else PAUSE))

    def _deep_agent(self, module: Module, call: ast.Call, tools: list[Action]) -> None:
        """`create_deep_agent(tools=..., interrupt_on={...}, subagents=[...])`. A helper agent has its own tools, and the same approvals unless it sets others."""
        asks, always = self.settings.given(module, call, "interrupt_on", "interruptOn")
        if asks:
            self._ask_before(tools, self._asked_for(module, asks, always, call.lineno, tools, frozenset(DEEP_TOOLS)), always, "interrupt_on")
        share: list[tuple[str, Module, Optional[ast.AST]]] = []  # the helpers that get the main agent's tools, but not its middleware
        own_general = False
        for item, home in self.repo.items(module, keyword(call, "subagents")):
            item, home = self.repo.value(home, item)
            parts = {text_of(k): v for k, v in zip(item.keys, item.values)} if isinstance(item, ast.Dict) else {}
            theirs = self._listed(home, parts.get("tools"), LANGCHAIN, True) if "tools" in parts else []
            self._route(theirs, home, item, agent=(home, item) if parts else None)
            for tool in theirs:
                tool.host = tool.host or "create_deep_agent"
            named = self.repo.string(home, parts.get("name")) or ("general-purpose" if any(dotted_name(v).split(".")[-1] == "GENERAL_PURPOSE_SUBAGENT" for v in parts.values()) else "")
            if parts and "tools" not in parts:
                share.append((named, home, item))
            own_general = own_general or named == "general-purpose"  # it takes the place of the built-in one
            own = parts.get("interrupt_on") or parts.get("interruptOn")
            if theirs and own is not None:
                self._ask_before(theirs, self._asked_for(home, [(own, home)], True, item.lineno, theirs, frozenset(DEEP_TOOLS)), True, "interrupt_on")
            elif theirs and asks:
                known = frozenset(DEEP_TOOLS | {t.name for t in tools})
                self._ask_before(theirs, self._asked_for(module, asks, always, call.lineno, theirs, known), always, "interrupt_on")
        for tool in {id(t): t for t in tools}.values():
            tool.routes[-1]["helpers"] = share if own_general else [("", module, None), *share]

    def _pauses(self, function: Optional[Function]) -> Optional[int]:
        if function is None:
            return None
        return next((n.lineno for n in own_nodes(function.node) if isinstance(n, ast.Call) and self.repo.pauses(function.module, n)), None)

    def _listens(self, function: Function, pause: int) -> bool:
        """`if not approved: return` after the pause. The person said yes or no, and the code acts on it. Asking for a city doesn't count."""
        answers: set[str] = set()
        named = lambda part: {n.id for n in ast.walk(part) if isinstance(n, ast.Name)}
        paused = lambda part: any(isinstance(n, ast.Call) and n.lineno == pause and self.repo.pauses(function.module, n) for n in ast.walk(part))
        nodes = sorted((n for n in own_nodes(function.node) if isinstance(n, (ast.Assign, ast.If, ast.IfExp))), key=lambda n: n.lineno)
        for node in nodes:
            if isinstance(node, ast.Assign):
                if paused(node.value) or named(node.value) & answers:
                    answers |= {name for target in node.targets for name in named(target)}
            elif (named(node.test) & answers or paused(node.test)) and ANSWERS.search(written(node.test)):
                return True
        return False

    def _pause_check(self, function: Optional[Function], pause: Optional[int], module: Module, line: int, leaving: bool = False, tool: bool = False) -> Check:
        """`leaving`: whether the run goes on when this function returns before its pause. A tool that returns early hasn't acted."""
        where = f"{module.path}:{pause or line}"
        if pause and function is not None and self._sometimes(function, pause, leaving, tool):
            return Check("framework", "approval", "interrupt", where, complete=False, note=PAUSE_SOME)
        return Check("framework", "approval", "interrupt", where, note=PAUSE)

    def _pause_for(self, function: Function, pause: int, tool: Action) -> list[Check]:
        """`if name in RISKY: interrupt(...)`, and then the step runs the tool: only a check for the tools that `if` lets through."""
        check = self._pause_check(function, pause, function.module, pause)
        tests = [n.test for n in own_nodes(function.node) if isinstance(n, ast.If) and any(getattr(x, "lineno", 0) == pause for part in n.body for x in ast.walk(part))]
        picked = [t for t in tests if not self._just_there(function, t) and self._about_the_tool(function, t)]
        if not picked:
            return [check]
        named: set[str] = set()
        for test in picked:
            for node in ast.walk(test):
                value, home = self.repo.value(function.module, node) if isinstance(node, (ast.Name, ast.Attribute, ast.Constant)) else (None, function.module)
                if isinstance(value, ast.Call) and value.args:  # new Set([...]), frozenset({...})
                    value, home = self.repo.value(home, value.args[0])
                parts = value.keys if isinstance(value, ast.Dict) else value.elts if isinstance(value, (ast.List, ast.Tuple, ast.Set)) else [value]
                named |= {text for p in parts if p is not None and (text := self.repo.string(home, p))}
        turned = any(isinstance(n, (ast.Not, ast.NotEq, ast.NotIn)) for t in picked for n in ast.walk(t))
        if tool.name in named and not turned:
            return [replace(check, complete=True, note=PAUSE)]
        if named and not turned and any(a.type == "tool_call" and a.name in named for a in self.actions):
            return []
        return [Check("framework", "loose", "interrupt", check.where, complete=False,
                      note="We saw a pause in its step, but only in some cases. We can't tell if this is one of them")]

    def _about_the_tool(self, function: Function, test: ast.AST) -> bool:
        """Whether the `if` looks at which tool it is. `if not state["approved"]` doesn't: that holds for every tool the step runs."""
        values = [self.repo.value(function.module, n)[0] for n in ast.walk(test) if isinstance(n, ast.Name)]
        return any(re.search(r"\bname\b|_name\b|Name\b|tool|call", written(part), re.I) for part in [test, *values] if part is not None)

    def _handed(self, function: Function) -> str:
        """A function the step's maker was given: `save(row)` inside `make_step(save)`. We can't see what it does."""
        outer: set[str] = set()
        around = self.repo.scope(function.module, function.node)
        while around is not None:
            outer |= {a.arg for a in [*around.args.posonlyargs, *around.args.args, *around.args.kwonlyargs]}
            around = self.repo.scope(function.module, around)
        outer -= {a.arg for a in function.node.args.args} | set(function.module.assigns.get(function.node, {}))
        for node in own_nodes(function.node) if outer else []:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in outer:
                if verb_effect(node.func.id) != "reads" and not re.search(r"llm|model|log|emit|print|format|parse", node.func.id, re.I):
                    return node.func.id
        return ""

    def _just_there(self, function: Function, test: ast.AST) -> bool:
        """`if last.tool_calls:` only asks whether the AI wants to use a tool at all."""
        if any(isinstance(n, ast.Compare) and not self._only_presence(n) for n in ast.walk(test)):
            return False
        for node in ast.walk(test):
            if isinstance(node, ast.Name) and node.id not in {"isinstance", "len", "hasattr", "getattr", "AIMessage", "Array", "state"}:
                value = self.repo.value(function.module, node)[0]
                if isinstance(value, (ast.ListComp, ast.GeneratorExp)) or (isinstance(value, ast.Call) and getattr(value.func, "attr", "") in {"filter", "find", "some"}):
                    return False
                if not re.search(r"message|msg|tool_?calls?$|response|result|last|output", node.id, re.I):
                    return False
        return True

    def _sometimes(self, function: Function, line: int, leaving: bool, tool: bool) -> bool:
        """Whether the code can get past the pause without asking: the pause sits behind an `if`, or comes after an early way out."""
        def pauses(parts: list[Any]) -> bool:
            return any(isinstance(n, ast.Call) and n.lineno == line and self.repo.pauses(function.module, n) for part in parts for n in ast.walk(part))

        for node in own_nodes(function.node):
            if isinstance(node, (ast.If, ast.IfExp)):
                body, other = ([node.body], [node.orelse]) if isinstance(node, ast.IfExp) else (node.body, node.orelse)
                if pauses(body):
                    skipped = False
                elif pauses(other) or (leaving and isinstance(node, ast.If) and node.lineno < line and self._goes_on(node.body)):
                    skipped = True
                else:
                    continue
                if not self._nothing_to_ask(function, node.test, skipped, tool):
                    return True
            elif isinstance(node, ast.BoolOp) and pauses(node.values[1:]):  # needs_ok and interrupt(...)
                if not self._nothing_to_ask(function, node.values[0], isinstance(node.op, ast.Or), tool):
                    return True
        return False

    @staticmethod
    def _goes_on(body: list[ast.stmt]) -> bool:
        """Whether these lines leave the step while the run goes on. `return Command(goto=END)` stops it."""
        ends = lambda n: n.value is not None and any(isinstance(c, ast.keyword) and c.arg == "goto" and (dotted_name(c.value) == "END" or text_of(c.value) == "__end__") for c in ast.walk(n.value))
        return any(isinstance(n, ast.Return) and not ends(n) for part in body for n in ast.walk(part))

    def _nothing_to_ask(self, function: Function, test: ast.AST, holds: bool, tool: bool) -> bool:
        """Whether the pause is only skipped when there is nothing to approve (`if not draft`), or a person already said yes (`if state["approved"]`).

        `holds`: whether `test` is true or false when the pause is skipped. A `tool` that couldn't find the order has nothing to act on either."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._nothing_to_ask(function, test.operand, not holds, tool)
        if isinstance(test, ast.BoolOp):
            each = any if isinstance(test.op, ast.And) == holds else all
            return each(self._nothing_to_ask(function, part, holds, tool) for part in test.values)
        if isinstance(test, ast.Compare):
            if len(test.ops) != 1 or not self._only_presence(test) or isinstance(test.left, ast.Constant):
                return False
            against, turned = test.comparators[0].value, isinstance(test.ops[0], (ast.NotEq, ast.IsNot, ast.Gt))
            if against is True:
                return self._nothing_to_ask(function, test.left, holds != turned, tool)
            return self._nothing_to_ask(function, test.left, holds == turned, tool)
        name = written(test)
        if "resume_inputs" in name + written(function.module.assigns.get(function.node, {}).get(name)):  # Google ADK runs the step again with the person's answer
            return holds
        if FLAGS.search(name):  # a setting, not something to approve
            return holds and bool(SAID_YES.search(name)) and not AUTOMATIC.search(name)
        return not holds and (tool or self._comes_in(function, test))

    def _comes_in(self, function: Function, node: Optional[ast.AST], hops: int = 6) -> bool:
        """Whether a value is part of what the step was given: `state["draft"]`, `last.tool_calls`. Something the code worked out for itself isn't."""
        if node is None or not hops:
            return False
        if isinstance(node, ast.Name):
            given = function.node.args
            if node.id in {a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs]}:
                return True
            return self._comes_in(function, function.module.assigns.get(function.node, {}).get(node.id), hops - 1)
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return self._comes_in(function, node.value, hops - 1)
        if isinstance(node, ast.Call):
            if dotted_name(node.func) in {"len", "isinstance", "getattr", "hasattr", "bool", "list", "cast"} and node.args:
                return self._comes_in(function, node.args[-1 if dotted_name(node.func) == "cast" else 0], hops - 1)
            return isinstance(node.func, ast.Attribute) and self._comes_in(function, node.func.value, hops - 1)
        if isinstance(node, (ast.BoolOp, ast.IfExp)):  # state.draft || ""
            parts = node.values if isinstance(node, ast.BoolOp) else [node.body, node.orelse]
            return all(isinstance(p, (ast.Constant, ast.List, ast.Dict)) or self._comes_in(function, p, hops - 1) for p in parts)
        return False

    def _find_graphs(self, module: Module) -> None:
        if ADK in self.frameworks:
            from . import adk
            adk.read_steps(self, module)
        if MAF in self.frameworks:
            from . import maf
            maf.read_workflows(self, module)
        graphs: dict[tuple[Optional[ast.AST], str], dict[str, Any]] = {}
        for node in module.nodes:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {"add_node", "add_edge", "add_conditional_edges", "compile", "set_entry_point"}:
                continue
            key = (self.repo.scope(module, node), dotted_name(node.func.value) or root_name(node.func.value))
            graphs.setdefault(key, {"calls": [], "compile": []})
            calls = self.repo.unrolled(module, node)
            if node.func.attr == "compile":
                graphs[key]["compile"] += [(module, call) for call in calls]
            else:
                graphs[key]["calls"] += calls
        for (place, name), graph in graphs.items():
            steps = [c for c in graph["calls"] if c.func.attr == "add_node"]
            if steps and LANGGRAPH in self.frameworks:
                made = module.assigns.get(place, {}).get(name)
                makers = [made] if isinstance(made, ast.Call) else [way.value for way in self.settings.ways(module, steps[0].func.value)]
                elsewhere = {id(call): (home, call) for maker in makers for home, call in self._compiled_elsewhere().get(id(maker), [])}
                graph["compile"] += elsewhere.values()
                self._read_graph(module, graph)

    def _compiled_elsewhere(self) -> dict[int, list[tuple[Module, ast.Call]]]:
        """Where a graph is compiled away from its steps, in another function or another file, by the call that made the graph.
        A pause we see and can't connect to a graph is noted, so that the report doesn't say we saw none."""
        if self._compiles is not None:
            return self._compiles
        self._compiles = {}
        for module in self.repo.modules:
            calls = [n for n in module.nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
            built = {(self.repo.scope(module, n), dotted_name(n.func.value) or root_name(n.func.value)) for n in calls if n.func.attr == "add_node"}
            for call in calls:
                if call.func.attr == "compile" and dotted_name(call.func.value) not in {"re", "regex"}:
                    if (self.repo.scope(module, call), dotted_name(call.func.value) or root_name(call.func.value)) in built:
                        continue
                    for way in self.settings.ways(module, call.func.value):
                        if isinstance(way.value, ast.Call) and dotted_name(way.value.func).split(".")[-1].endswith("Graph"):
                            self._compiles.setdefault(id(way.value), []).append((module, call))
                elif call.func.attr not in RUNS:
                    continue
                if any(self.settings.given(module, call, *names)[0] for names in (("interrupt_before", "interruptBefore"), ("interrupt_after", "interruptAfter"))):
                    self.pauses[f"{module.path}:{call.lineno}"] = False  # until a graph we read turns out to be this one
        return self._compiles

    def _read_graph(self, module: Module, graph: dict[str, Any]) -> None:
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[tuple[str, str, bool]] = []  # from, to, passes the gate
        label = lambda n: "START" if dotted_name(n) == "START" else "END" if dotted_name(n) == "END" else self.repo.string(module, n)
        for call in graph["calls"]:
            args = call.args
            if call.func.attr == "add_node" and args:
                body = args[1] if len(args) > 1 else keyword(call, "action") or args[0]
                name = self.repo.string(module, args[0]) if len(args) > 1 or text_of(args[0]) else dotted_name(args[0]).split(".")[-1]
                if not name:
                    step = Action("step named while the program runs", "tool_call", module, call.lineno, LANGGRAPH, node_fn="step", why="we couldn't read its name")
                    self.actions.append(step)
                    continue
                gates: list[Check] = []
                body, where = self.repo.value(module, body)
                while isinstance(body, ast.Call) and dotted_name(body.func).split(".")[-1] == "gated_node" and len(body.args) > 1:
                    gates += self._gate(where, body.args[0], call)
                    body = body.args[1]
                function = self.repo.function(where, body, call)
                tool = None
                if function is None and isinstance(body, ast.Call) and self.repo.function(where, body.func, call):
                    tool = self.repo.from_table(name)
                    function = tool or self._made_by(self.repo.function(where, body.func, call))
                step = {"line": call.lineno, "fn": function, "gates": gates, "body": body, "varies": False, "tool": tool is not None}
                if name in nodes and bool(nodes[name]["gates"]) != bool(gates):
                    step.update(gates=[], varies=True)
                elif name in nodes:
                    step["varies"] = nodes[name]["varies"]
                nodes[name] = step
            elif call.func.attr == "add_edge" and len(args) > 1:
                targets = [label(i) for i, _ in self.repo.items(module, args[0])] or [label(args[0])]
                edges += [(a, label(args[1]) or "", False) for a in targets if a]
            elif call.func.attr == "set_entry_point" and args:
                edges.append(("", label(args[0]) or "", False))
            elif call.func.attr == "add_conditional_edges" and args:
                source = label(args[0]) or ""
                router = args[1] if len(args) > 1 else None
                if isinstance(router, ast.Call) and dotted_name(router.func).split(".")[-1] == "route_on_denial" and len(router.args) > 1:
                    edges += [(source, label(router.args[0]) or "", False), (source, label(router.args[1]) or "", True)]
                    continue
                table = self.repo.value(module, args[2] if len(args) > 2 else keyword(call, "path_map"))[0]
                if isinstance(table, ast.Dict):
                    edges += [(source, label(v) or "", False) for v in table.values]
                elif isinstance(table, (ast.List, ast.Tuple)):
                    edges += [(source, label(v) or "", False) for v in table.elts]
                else:
                    function = self.repo.function(module, router, call)
                    edges += [(source, target, False) for target in (self._leads_to(function) if function else [])]
        for name, node in nodes.items():
            if node["fn"] is None:
                continue
            for call in own_nodes(node["fn"].node):
                if isinstance(call, ast.Call) and dotted_name(call.func).split(".")[-1] == "Command":
                    edges += [(name, target, False) for target in self._goes_to(node["fn"], keyword(call, "goto"))]

        stops = [self._stops(home, c) for home, c in graph["compile"]]
        paused = set.intersection(*(set(s.sure) for s in stops)) if stops else set()
        rests = [self._stops(home, c, "interrupt_after") for home, c in graph["compile"]]  # it runs, and then the graph waits before going on
        rested = set.intersection(*(set(s.sure) for s in rests)) if rests else set()
        some_rested = {name for s in rests for name in s.maybe} - rested
        for (home, compiled), names, after in zip(graph["compile"], stops, rests):
            if names.maybe or names.unread:
                self.pauses[f"{home.path}:{compiled.lineno}"] = not names.unread and set(names.maybe) <= set(nodes)
            if after.maybe or after.unread:
                known = self.pauses.get(f"{home.path}:{compiled.lineno}", True)
                self.pauses[f"{home.path}:{compiled.lineno}"] = known and not after.unread and set(after.maybe) <= set(nodes)
        some_paused = {name for s in stops for name in s.maybe} - paused  # started once with the pause and once without
        switched = {name for s in stops for name in s.maybe if name not in s.sure}  # a setting decides
        # A gate counts for a step only if every way of reaching that step passes it.
        incoming: dict[str, Optional[dict[str, Check]]] = {n: None for n in nodes}
        for _ in range(len(nodes) + 2):
            for name in nodes:
                ways = []
                for source, target, passes in edges:
                    if target != name or source == name:
                        continue
                    if source not in nodes:
                        ways.append({})
                    elif incoming[source] is not None:
                        carried = dict(incoming[source] or {})
                        if passes:
                            carried.update({f"{c.construct}:{c.name}": c for c in nodes[source]["gates"]})
                        pause = self._pauses(nodes[source]["fn"])
                        if pause or source in paused | rested:
                            carried["pause"] = self._pause_check(nodes[source]["fn"], pause if source not in paused | rested else None, module, nodes[source]["line"], leaving=True)
                        elif source in some_paused | some_rested:
                            carried["pause"] = Check("framework", "approval", "interrupt_before", f"{module.path}:{nodes[source]['line']}", complete=False, varies=True,
                                                     note=PAUSE_SETTING if source in switched or source in some_rested else PAUSE_SOME)
                        if GUARD_WORDS & set(words(source)) and not nodes[source]["gates"] and len({t for s, t, _ in edges if s == source}) > 1:
                            carried["guard:" + source] = Check("own", "helper", "", f"{module.path}:{nodes[source]['line']}", complete=False,
                                                               note=f"Your graph runs `{source}` first. We couldn't read its rules")
                        ways.append(carried)
                if ways:
                    incoming[name] = {k: min((w[k] for w in ways), key=lambda c: c.complete) for k in ways[0] if all(k in w for w in ways)}
                elif not any(t == name for _, t, _ in edges):
                    incoming[name] = {}

        for name, node in nodes.items():
            function = node["fn"]
            before = [*(incoming[name] or {}).values(), *node["gates"]]
            if node["varies"]:
                before.append(Check("vsl", "gate", "", f"{module.path}:{node['line']}", complete=False, varies=True,
                                    note="A VSL gate in some ways of starting it, but not in all"))
            if name in some_paused:
                before.append(Check("framework", "approval", "interrupt_before", f"{module.path}:{node['line']}", complete=False, varies=True,
                                    note=PAUSE_SETTING if name in switched else "We saw a pause before this in some ways of starting it, but not in all"))
            if name in paused:
                before.append(Check("framework", "approval", "interrupt_before", f"{module.path}:{node['line']}", note=PAUSE))
            if name in rested | some_rested:
                before.append(Check("framework", "review", "interrupt_after", f"{module.path}:{node['line']}", complete=False, note="The run pauses after this, once it has run"))
            held = self._tool_node(module, node["body"])
            if held is not None:
                tools = self._listed(module, held, LANGGRAPH, True)
                self._route(tools, module, node["body"], before)
                if not tools:
                    self._quiet_step(name, node, module, before, "runs tools we couldn't list")
                continue
            if function is None:
                made = self.repo.value(module, node["body"])[0] if module.language != "Python" else None
                runs = made.func.attr if isinstance(made, ast.Call) and isinstance(made.func, ast.Attribute) else getattr(getattr(made, "func", None), "id", "")
                self._quiet_step(name, node, module, before, "runs another agent. The tools we found for it are listed by themselves" if runs in AGENT_BUILDERS
                                 else "runs another graph. The steps we found in it are listed by themselves" if runs == "compile"
                                 else "its name suggests it changes something, but we couldn't read its code" if verb_effect(name) == "changes" else "we couldn't read its code")
                continue
            inner = [t for t in self._calls_tools(function)]
            if inner:
                pause = self._pauses(function)  # it asks a person, and then runs the tool itself
                for tool in inner:
                    self._route([tool], module, function.node, [*before, *self._pause_for(function, pause, tool)] if pause else before)
                continue
            if node["gates"] and not self.effects.of(function) and verb_effect(function.name) == "unsure":
                continue  # the VSL gate itself, listed with the VSL constructs
            self._step(name, node, module, before)

    def _leads_to(self, function: Function) -> list[str]:
        """The steps a route can choose: every name in what it returns, also from a list it filled first: `sends.push(new Send("refund", state))`."""
        looking: list[ast.AST] = [n.value for n in own_nodes(function.node) if isinstance(n, ast.Return) and n.value is not None]
        looking += [function.node.body] if isinstance(function.node, ast.Lambda) else []
        looking += [n.args[0] for n in own_nodes(function.node) if isinstance(n, ast.Call) and dotted_name(n.func).split(".")[-1] == "Send" and n.args]
        names, seen = [], set()
        while looking:
            for part in ast.walk(looking.pop()):
                if isinstance(part, (ast.Constant, ast.Name, ast.Attribute)) and (text := self.repo.string(function.module, part)):
                    names.append(text)
                if isinstance(part, ast.Name) and part.id not in seen:
                    seen.add(part.id)
                    for line in own_nodes(function.node):
                        if isinstance(line, ast.Assign) and any(isinstance(t, ast.Name) and t.id == part.id for t in line.targets):
                            looking.append(line.value)
                        elif isinstance(line, ast.Call) and isinstance(line.func, ast.Attribute) and line.func.attr in {"append", "extend"} and dotted_name(line.func.value) == part.id:
                            looking += line.args
        return list(dict.fromkeys(names))

    def _goes_to(self, function: Function, target: Optional[ast.AST], hops: int = 4) -> list[str]:
        """The steps in `Command(goto=...)`: a name, a constant, both sides of a choice, or a variable that was given one of those."""
        if target is None or not hops:
            return []
        if isinstance(target, ast.IfExp):
            return self._goes_to(function, target.body, hops - 1) + self._goes_to(function, target.orelse, hops - 1)
        if isinstance(target, (ast.List, ast.Tuple)):
            return [name for part in target.elts for name in self._goes_to(function, part, hops - 1)]
        if isinstance(target, ast.Call) and dotted_name(target.func).split(".")[-1] == "Send" and target.args:
            return self._goes_to(function, target.args[0], hops - 1)
        if isinstance(target, ast.Name):
            given = [n.value for n in own_nodes(function.node) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target.id for t in n.targets)]
            if given:
                return [name for value in given for name in self._goes_to(function, value, hops - 1)]
        name = self.repo.string(function.module, target)
        return [name] if name else []

    def _made_by(self, maker: Function) -> Function:
        """The step inside the helper that makes it: `def make_refund(db): async def refund(state): ...; return refund`."""
        for node in own_nodes(maker.node):
            if isinstance(node, ast.Return) and isinstance(node.value, (ast.Name, ast.Attribute)):
                inner = self.repo.function(maker.module, node.value, node)
                if inner is not None and inner.node is not maker.node and inner.module is maker.module:
                    return inner
        return maker

    def _step(self, name: str, node: dict[str, Any], module: Module, before: list[Check], framework: str = LANGGRAPH) -> Action:
        """One step of a graph that the project's own code carries out."""
        function = node["fn"]
        has_model = any(a.type == "ai_call" and a.module is function.module and
                        function.node.lineno <= a.line <= (function.node.end_lineno or 0) for a in self.actions)
        shown = any(e.strong or e.kind == "http" for e in self.effects.of(function))
        acts = next((c for c in own_nodes(function.node) if isinstance(c, ast.Call) and self._acts(function.module, c)), None)
        if function.module.language != "Python" and not shown:
            has_model, acts = self._through(function, has_model)
        if not shown and (self._does_nothing(function) or has_model or self._pauses(function) or (acts is None and not node["tool"])):
            self._quiet_step(name, node, module, before, "", has_model, acts)
            self.actions[-1].framework = framework
            return self.actions[-1]
        action = Action(name, "tool_call", function.module, function.node.lineno, framework, function, node_fn=function.name)
        action.params = function.params if node["tool"] else self._node_params(function)
        action.state = [] if node["tool"] else self._state_fields(function)
        action.checks += before
        self._classify(action)
        if acts is not None and action.why == "the code and the name don't say":
            action.why = self._done_by(acts)
        self.actions.append(action)
        return action

    def _through(self, function: Function, has_model: bool, depth: int = 3) -> tuple[bool, Optional[ast.Call]]:
        """TypeScript projects often keep a step in one file and its work in another: look for the AI call and the action there too."""
        acts = None
        for call in own_nodes(function.node):
            if not isinstance(call, ast.Call):
                continue
            inner = self.repo.function(function.module, call.func, call)
            if inner is not None and depth and inner.node is not function.node:
                calls_model = any(a.type == "ai_call" and a.module is inner.module and inner.node.lineno <= a.line <= (inner.node.end_lineno or 0) for a in self.actions)
                found, deeper = self._through(inner, calls_model, depth - 1)
                has_model, acts = has_model or found, acts or deeper
            elif inner is None and self._acts(function.module, call):
                acts = acts or call
        return has_model, acts

    def _quiet_step(self, name: str, node: dict[str, Any], module: Module, before: list[Check], why: str, has_model: bool = False, acts: Optional[ast.Call] = None) -> None:
        """A step whose code shows nothing that changes. It is listed all the same: leaving it out would look like there is nothing there."""
        function = node["fn"]
        home, line = (function.module, function.node.lineno) if function else (module, node["line"])
        action = Action(name, "tool_call", home, line, LANGGRAPH, function, node_fn=function.name if function else name)
        action.checks += before
        action.state = self._state_fields(function) if function and not node.get("tool") else []
        action.effect, action.why = "unsure", why
        if not why and function:
            if pause := self._pauses(function):
                action.effect, action.why = "asks", "pauses for a person"
                stops = any(isinstance(n, ast.Raise) and n.lineno <= pause <= (n.end_lineno or n.lineno) for n in own_nodes(function.node))
                if stops and verb_effect(name) == "changes" and not asks_a_person(name):  # `execute_purchase` stops itself until a person has said yes
                    action.checks.append(self._pause_check(function, pause, function.module, pause, tool=True))
            elif acts is not None:
                action.why = self._done_by(acts)
            elif outside := self.effects.acts_outside(function):
                action.why = f"calls `{outside}`"
            elif handed := self._handed(function):
                action.why = f"calls `{handed}`, and we couldn't see what that does"
            elif has_model:
                action.effect, action.why = "ai", "calls the AI and passes the answer on"
            elif self._does_nothing(function):
                action.effect, action.why = "reads", "only passes the data on"
            elif function.module.language != "Python" and set(words(name)) <= {"call", "execute", "run", "use", "invoke", "tools", "tool", "node", "action"} and set(words(name)) & {"tools", "tool"}:
                action.why = "runs tools that are chosen while the program runs"
            elif verb_effect(name) == "changes":
                action.why = "its name suggests it changes something, but its own code doesn't show it"
            elif self._only_calculates(function):
                action.effect, action.why = "reads", "only works with the data it is given"
            elif verb_effect(name) == "reads" and self._reads_data(function):
                action.effect, action.why = "reads", "only reads"
            else:
                action.why = "the code and the name don't say"
        self.actions.append(action)

    def _acts(self, module: Module, call: ast.Call) -> bool:
        """A call to something whose name says it changes things: `crm.update_customer(...)`."""
        if self._starts_a_run(call):
            return True
        last = dotted_name(call.func).split(".")[-1] or getattr(call.func, "attr", "")
        if self.repo.origin(module, call.func).startswith(("langchain", "langgraph")) or not last or last[:1].isupper():
            return False
        if self.repo.everyday(module, call) or last in BUILDS_THE_GRAPH:
            return False
        if last == "execute" and set(words(dotted_name(call.func).rpartition(".")[0])) & {"runner", "executor"}:
            return True
        return verb_effect(last) == "changes" and (len(words(last)) > 1 or last in {"send", "publish", "deploy", "refund", "commit", "pay", "charge"})

    @staticmethod
    def _does_nothing(function: Function) -> bool:
        """A step that only passes the state on: `return {}`."""
        if any(isinstance(n, (ast.Call, ast.Assign, ast.AugAssign, ast.Await)) for n in own_nodes(function.node)):
            return False
        returned = [n.value for n in own_nodes(function.node) if isinstance(n, ast.Return)]
        return all(v is None or (isinstance(v, ast.Dict) and not v.keys) or (isinstance(v, ast.Name) and v.id == "state")
                   or (isinstance(v, ast.Constant) and v.value is None) for v in returned)

    def _tool_node(self, module: Module, value: Optional[ast.AST]) -> Optional[ast.expr]:
        """The tools in `ToolNode(tools)`, also when a helper builds it or adds to it."""
        if not isinstance(value, ast.Call):
            return None
        for inner in ast.walk(value.func):
            if isinstance(inner, ast.Call) and dotted_name(inner.func).split(".")[-1] == "ToolNode":
                value = inner
        if dotted_name(value.func).split(".")[-1] == "ToolNode":
            return value.args[0] if value.args else keyword(value, "tools")
        helper = self.repo.function(module, value.func, value)
        for inner in own_nodes(helper.node) if helper else []:
            if isinstance(inner, ast.Call) and dotted_name(inner.func).split(".")[-1] == "ToolNode":
                given = inner.args[0] if inner.args else keyword(inner, "tools")
                names = [a.arg for a in helper.node.args.args if a.arg not in {"self", "cls"}]
                if isinstance(given, ast.Name) and given.id in names:
                    place = names.index(given.id)
                    return keyword(value, given.id) or (value.args[place] if place < len(value.args) else None)
        return None

    def _reads_data(self, function: Function) -> bool:
        return any(isinstance(n, ast.Call) and self.repo.function(function.module, n.func, n) is not None
                   and verb_effect(dotted_name(n.func).split(".")[-1]) == "reads" for n in own_nodes(function.node)) or any(
                       isinstance(n, ast.Name) and n.id.isupper() for n in own_nodes(function.node))

    def _calls_tools(self, function: Function) -> list[Action]:
        found = []
        runs_what_was_asked = function.module.language != "Python" and any(
            re.fullmatch(r"tool_?calls?", n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", ""), re.I) for n in own_nodes(function.node))
        for node in own_nodes(function.node):
            if isinstance(node, ast.Call):
                target = node.func.value if isinstance(node.func, ast.Attribute) and node.func.attr in {"invoke", "ainvoke"} else node.func
                inner = self.repo.function(function.module, target, node)
                if inner is not None and id(inner.node) in self.tools:
                    found.append(self.tools[id(inner.node)])
                elif inner is None and runs_what_was_asked and isinstance(node.func, ast.Attribute) and node.func.attr in {"invoke", "call"}:
                    picks = isinstance(target, (ast.Name, ast.Subscript, ast.Call, ast.Attribute)) and not self._is_model(function.module, target, node)
                    for tool, home in typescript.chosen_from(self.repo, function.module, node.func.value) if picks else []:
                        if self.repo.function(home, tool) is not None or id(self.repo.value(home, tool)[0]) in self.tools:
                            found += self._listed(home, ast.List([tool], ast.Load()), LANGGRAPH, False)
        return found

    def _node_params(self, function: Function) -> list[str]:
        """What the step acts on: the arguments of the call that does the work, or the state it reads."""
        for node in own_nodes(function.node):
            if isinstance(node, ast.Call):
                inner = self.repo.function(function.module, node.func, node)
                if inner is not None and inner.params and verb_effect(inner.name) == "changes":
                    return inner.params
        keys = [k for k in getattr(function.node, "fields", None) or [] if k not in {"messages", "vslDenial"}]
        for node in own_nodes(function.node):
            key = None
            if function.module.language != "Python" and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "state":
                key = node.attr
            if isinstance(node, ast.Subscript) and root_name(node) == "state" and isinstance(node.ctx, ast.Load):
                key = text_of(node.slice)
            elif isinstance(node, ast.Call) and dotted_name(node.func) == "state.get" and node.args:
                key = text_of(node.args[0])
            if key and key not in keys and key not in {"messages", "decision_id", "vsl_denial", "vslDenial"}:
                keys.append(key)
        return keys

    @staticmethod
    def _state_fields(function: Function) -> list[str]:
        """The parts of the graph's state a step reads: `state["order"]`, `state.get("order")`, `state.order`, `({ order }) => ...`."""
        given = function.node.args
        state = next((a.arg for a in [*given.posonlyargs, *given.args] if a.arg not in {"self", "cls"}), "state")
        taken = getattr(function.node, "fields", None)  # TypeScript can take them apart on the way in, and then there is no `state` to read
        found = [(0, 0, key) for key in taken or []]
        called = {id(n.func) for n in own_nodes(function.node) if isinstance(n, ast.Call)}
        for node in own_nodes(function.node) if taken is None else []:
            key = None
            if isinstance(node, ast.Subscript) and dotted_name(node.value) == state and isinstance(node.ctx, ast.Load):
                key = text_of(node.slice)
            elif isinstance(node, ast.Call) and dotted_name(node.func) == f"{state}.get" and node.args:
                key = text_of(node.args[0])
            elif isinstance(node, ast.Attribute) and dotted_name(node.value) == state and isinstance(node.ctx, ast.Load) and id(node) not in called:
                key = node.attr
            if key:
                found.append((node.lineno, node.col_offset, key))
        return [k for k in dict.fromkeys(key for _, _, key in sorted(found, key=lambda f: f[:2])) if k not in {"decision_id", "vsl_denial", "vslDenial"}]

    # ---- VSL -------------------------------------------------------------------------------

    def _is_vsl(self, module: Module, node: ast.AST) -> bool:
        return self.repo.origin(module, node).startswith(("vsl_", "super_semantics"))

    def _find_constructs(self, module: Module) -> None:
        if not any(source.startswith(("vsl_", "super_semantics")) for source in module.imports.values()):
            return
        if not self._loads:
            for other in self.repo.modules:
                for node in other.nodes:
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        self._loads.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        self._loads.add(node.attr)
        for node in module.nodes:
            if not isinstance(node, ast.Call) or not self._is_vsl(module, node.func):
                continue
            made = dotted_name(node.func).split(".")[-1]
            if made not in CONSTRUCTS:
                continue
            if made == "VerbaLedger":
                store = node.args[0] if node.args else keyword(node, "store")
                store, _ = self.repo.value(module, store)
                kind = dotted_name(store.func).split(".")[-1] if isinstance(store, ast.Call) else ""
                durable = bool(kind) and kind != "InMemoryLedgerStore"
                self.constructs.append({"construct": "Verba Ledger", "name": kind or ("in memory" if store is None else "store"),
                                        "does": "Keeps every decision after the program stops." if durable else "Records decisions while the program runs.",
                                        "location": f"{module.path}:{node.lineno}", "durable": durable or (store is not None and not kind), "used": True})
                continue
            name = self.repo.string(module, keyword(node, "name") or (node.args[0] if node.args else None))
            if name is None:
                continue  # built from a variable: counted where it is used
            variable = self._target(module, node)
            state, _ = self.repo.value(module, keyword(node, "on_violation"))
            self.constructs.append({
                "construct": CONSTRUCTS[made], "name": name,
                "does": self.repo.string(module, keyword(node, "description") or (node.args[1] if len(node.args) > 1 else None)) or "",
                "location": f"{module.path}:{node.lineno}", "used": not variable or variable.split(".")[-1] in self._loads,
                "terminal": self.repo.string(module, keyword(state, "name")) if isinstance(state, ast.Call) else None})

    def _gate(self, module: Module, node: Optional[ast.AST], at: ast.AST) -> list[Check]:
        """The Invariants and Pre-Nodes behind a compiled gate."""
        if isinstance(node, (ast.List, ast.Tuple)):
            return [c for item in node.elts for c in self._gate(module, item, at)]
        node, module = self.repo.held(module, node)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [c for item in node.elts for c in self._gate(module, item, at)]
        where = f"{module.path}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Call):
            last = dotted_name(node.func).split(".")[-1] or getattr(node.func, "attr", "")
            if last in GATE_COMPILERS and node.args:
                made, home = self.repo.held(module, node.args[0])
                name, terminal = "", None
                if isinstance(made, ast.Call):
                    name = self.repo.string(home, keyword(made, "name") or (made.args[0] if made.args else None)) or ""
                    state, there = self.repo.value(home, keyword(made, "on_violation"))
                    if isinstance(state, ast.Call):
                        terminal = self.repo.string(there, keyword(state, "name")) or "terminal state"
                return [Check("vsl", GATE_COMPILERS[last], name, where, terminal=terminal)]
            function = self.repo.function(module, node.func, node)
            if function is not None:
                for inner in own_nodes(function.node):
                    if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Call):
                        result = self._gate(function.module, inner.value, inner)
                        if result:
                            for check in result:
                                check.where = where
                                check.name = check.name or next((s for s in (self.repo.string(module, a) for a in node.args) if s), "")
                            self._built(result, node)
                            return result
        return [Check("vsl", "gate", dotted_name(node) if node is not None else "", where)]

    def _built(self, checks: list[Check], call: ast.Call) -> None:
        """List constructs a helper function builds, which have no fixed name where they are written."""
        for check in checks:
            if check.name and not any(c["name"] == check.name for c in self.constructs):
                texts = [text_of(a) for a in call.args if text_of(a) and text_of(a) != check.name]
                self.constructs.append({"construct": check.construct, "name": check.name, "does": texts[0] if texts else "",
                                        "location": check.where, "used": True, "terminal": check.terminal})

    def _is_gate_middleware(self, module: Module, node: Optional[ast.AST]) -> bool:
        return isinstance(node, ast.Call) and self._is_vsl(module, node.func) and dotted_name(node.func).split(".")[-1] == "VSLToolMiddleware"

    def _middleware_gates(self, module: Module, agent: ast.AST) -> Callable[[str], tuple[list[Check], bool]]:
        """The VSL middleware an agent was given. For a tool's name, it answers with the gates in front of it, and whether they are there every time."""
        from .settings import Found, either
        if isinstance(agent, ast.Dict):  # a helper of a deep agent
            own = next((v for k, v in zip(agent.keys, agent.values) if text_of(k) == "middleware"), None)
            given, always = ([(own, module)], True) if own is not None else ([], False)
        else:
            given, always = self.settings.given(module, agent, "middleware")

        def read(item: ast.AST, home: Module) -> Found:
            if not self._is_gate_middleware(home, item):
                return Found()  # something else runs here
            self._placed = (self._placed or set()) | {id(item)}
            table = self.settings.table(home, item.args[0] if item.args else keyword(item, "gates", "tool_gates"))
            named = lambda rows: {key: (item, rows[name]) for name in rows for key in (name, (name, id(item)))}  # noqa: E731
            return Found(named(table.sure), named(table.maybe), table.unread)

        found = either([self.settings.held(home, node, read) for node, home in given])

        def gates(name: str) -> tuple[list[Check], bool]:
            sure = always and name in found.sure
            keys = sorted((k for k in found.maybe if isinstance(k, tuple) and k[0] == name), key=lambda k: (found.maybe[k][0].lineno, found.maybe[k][0].col_offset))
            certain = [k for k in keys if k in found.sure]
            made = [check for key in (certain if sure and certain else keys) for value, home in found.maybe[key][1] for check in self._gate(home, value, found.maybe[key][0])]
            rules = list(dict.fromkeys(c.name for c in made if c.name))
            if sure and not certain and len(rules) > 1:  # one of them runs, never both
                made = [replace(made[0], name="` or `".join(rules))]
            return made, sure
        return gates

    def _gates_in_agents(self) -> None:
        """Put each VSL middleware in front of the tools of the agents it was given to, and of no others."""
        self._placed = set()
        if not any(source.startswith("vsl_") for module in self.repo.modules for source in module.imports.values()):
            return
        read = {id(agent): self._middleware_gates(module, agent) for module, agent in self.builders}
        look = lambda module, agent: read.get(id(agent)) or read.setdefault(id(agent), self._middleware_gates(module, agent))  # noqa: E731
        for action in [a for a in self.actions if a.type == "tool_call"] if self._placed else []:
            for route in action.routes:
                seen = [look(module, agent)(action.name) for module, agent in route.get("agents", [])]
                checks, sure = next((s for s in seen if s[0] and s[1]), None) or next((s for s in seen if s[0]), ([], False))
                note = "" if sure else GATE_SETTING
                for name, home, helper in route.get("helpers", []) if checks and sure else []:
                    if helper is None or not look(home, helper)(action.name)[1]:
                        who = f"Its helper agent `{name}`" if name else "Its built-in helper agent"
                        note = f"There is a VSL gate on the main agent. {who} has the same tools, and we saw no gate there"
                        break
                route["checks"] += [replace(c, complete=not note, varies=bool(note), note=note or c.note) for c in checks]

    def _find_tool_gates(self, module: Module) -> None:
        if self._placed is None:
            self._gates_in_agents()
        for node in module.nodes:
            if not isinstance(node, ast.Call) or not self._is_vsl(module, node.func):
                continue
            made = dotted_name(node.func).split(".")[-1]
            if made not in {"VSLToolGate", "VSLToolMiddleware"}:
                continue
            table, home = self.repo.value(module, node.args[0] if node.args else keyword(node, "gates", "tool_gates"))
            where = f"{module.path}:{node.lineno}"
            if not isinstance(table, ast.Dict):
                self._note(f"A VSL gate is set up while the program runs, so we couldn't match it to a tool (`{where}`).")
                continue
            in_agents = id(node) in (self._placed or set())
            attached = in_agents or self._used(module, node) if made == "VSLToolMiddleware" else id(node) in self.adk_callbacks or self._attached(module, node)
            for key, value in zip(table.keys, table.values):
                name = self.repo.string(home, key)
                if name is None:
                    self._note(f"A VSL gate names its tool while the program runs, so we couldn't match it (`{where}`).")
                    continue
                checks = self._gate(home, value, node)
                for check in checks:
                    if not attached:
                        check.complete, check.note = False, "A VSL gate is declared but never attached"
                matched = [a for a in self.actions if a.type == "tool_call" and a.name == name]
                for action in matched:
                    if in_agents and action.routes:
                        continue  # counted where it was given to the agent
                    bound = self._gated_routes(module, node, action)
                    if bound is None:
                        action.checks += checks
                    for route in bound or []:
                        route["checks"] += checks
                if not matched:
                    self._note(f"A VSL gate names `{name}`, but we found no tool with that name (`{where}`).")

    def _gated_routes(self, module: Module, gate: ast.Call, action: Action) -> Optional[list[dict[str, Any]]]:
        """The agents this gate was given to, or None if it guards the tool everywhere."""
        name = self._target(module, gate).split(".")[-1]
        found = []
        for route in action.routes:
            if any(callback is gate for callback in route.get("callbacks", [])):
                found.append(route)
                continue
            call, home = route["call"], route["module"]
            if not isinstance(call, ast.Call):
                continue
            tools = self.repo.value(home, keyword(call, "tools") or (call.args[1] if len(call.args) > 1 else None))[0]
            wrapped = any(isinstance(n, ast.Attribute) and n.attr == "gate_tools" and (n.value is gate or (name and dotted_name(n.value).split(".")[-1] == name))
                          for n in ast.walk(tools)) if tools is not None else False
            if wrapped:
                found.append(route)
        return found or None

    def _used(self, module: Module, node: ast.Call) -> bool:
        """Whether anything uses this middleware: it is written straight into something, or the name it was given is read somewhere."""
        name = self._target(module, node)
        return not name or name.split(".")[-1] in self._loads

    def _attached(self, module: Module, node: ast.Call) -> bool:
        parent = module.parents.get(node)
        if isinstance(parent, (ast.withitem, ast.Attribute, ast.Return, ast.keyword, ast.Call)):
            return True
        name = self._target(module, node)
        short = name.split(".")[-1]
        for other in self.repo.modules:
            for item in other.nodes:
                if isinstance(item, ast.Attribute) and item.attr in {"install", "gate_tools", "gate_agent", "guardrail"} and dotted_name(item.value).split(".")[-1] == short:
                    return True
                if isinstance(item, ast.withitem) and dotted_name(item.context_expr).split(".")[-1] == short:
                    return True
                if isinstance(item, (ast.Return, ast.Yield)) and dotted_name(item.value) == name:
                    return True
                if isinstance(item, ast.Call) and dotted_name(item.func).split(".")[-1] == "VSLToolGatePlugin" and any(dotted_name(a).split(".")[-1] == short for a in item.args):
                    return True
        return False

    def _find_guardrails(self, module: Module) -> None:
        """Guardrails around the whole agent. They don't stand in front of one action, so they are a note, not a check."""
        for node in module.nodes:
            if not isinstance(node, ast.Call):
                continue
            origin = self.repo.library(module, node.func)
            last, where = origin.split(".")[-1], f"`{module.path}:{node.lineno}`"
            if origin.startswith("agents.") and last.endswith("Agent"):
                for word, when in (("input_guardrails", "what people ask the agent"), ("output_guardrails", "the agent's final answer")):
                    if any(True for _ in self.repo.items(module, keyword(node, word))):
                        self.guardrails.setdefault((f"{OPENAI} `{word}`", when), []).append(where)
            elif origin.startswith("crewai") and last == "Task":
                given = keyword(node, "guardrail", "guardrails")
                if given is not None and not (isinstance(given, ast.Constant) and given.value is None):
                    self.guardrails.setdefault((f"{CREWAI} task guardrail", "a task's answer, after its tools have run"), []).append(where)

    # ---- the team's own checks ---------------------------------------------------------------

    def _own_checks(self, action: Action) -> None:
        for check in getattr(self, "_hooks", []):
            if action.framework == CREWAI and not any(c.source == "vsl" for c in action.checks):
                action.checks.append(check)
        function = action.function
        if function is None:
            return
        module = function.module
        if action.effect != "changes":  # a pretend refund that waits for a yes still waits for a yes
            pause = self._pauses(function)
            if pause and action.effect != "asks" and (not action.node_fn or action.why.startswith("calls ")) and self._listens(function, pause):
                action.checks.append(self._pause_check(function, pause, module, pause, leaving=True, tool=not action.node_fn))
            return
        effects = [e for e in self.effects.of(function) if e.direct]
        call = self._acting_call(action)
        refusals = [(n.body[0].lineno, n.body[-1].end_lineno or 0) for n in own_nodes(function.node)
                    if isinstance(n, ast.If) and isinstance(n.body[-1], (ast.Return, ast.Raise))]
        lines = [e.line for e in effects if e.strong] or [e.line for e in effects if not any(a <= e.line <= b for a, b in refusals)]
        first = min([*lines, *([call.lineno] if call is not None else [])], default=function.node.end_lineno or 0)
        pause = self._pauses(function)
        if pause and pause <= first:
            action.checks.append(self._pause_check(function, pause, module, pause))
        gates = set()
        for node in own_nodes(function.node):  # `await gate(input)` in the tool's own code, before it acts
            if isinstance(node, ast.Call) and node.lineno <= first and isinstance(node.func, (ast.Name, ast.Attribute)):
                made, _ = self.repo.value(module, node.func)
                if isinstance(made, ast.Call) and (dotted_name(made.func).split(".")[-1] or getattr(made.func, "attr", "")) in GATE_COMPILERS:
                    action.checks += self._gate(module, node.func, node)
                    gates.add(node.lineno)
        rules = [line for line in self._look(function, set(action.params), first) if line not in gates]
        if rules:
            action.checks.append(Check("own", "rule", "", f"{module.path}:{rules[0]}", note=f"Its own code checks something first (line {', '.join(map(str, rules))})"))

    def _look(self, function: Function, inputs: set[str], first: int) -> list[int]:
        """The lines before `first` where the tool's own code can refuse because of what it was given."""
        module = function.module
        given = function.node.args
        inputs = inputs | {a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs]} - {"self", "cls"}
        for _ in range(2):  # follow values worked out from the inputs
            for name, value in module.assigns.get(function.node, {}).items():
                if any(isinstance(n, ast.Name) and n.id in inputs for n in ast.walk(value)):
                    inputs.add(name)
        uses = lambda part: any(isinstance(n, ast.Name) and n.id in inputs for n in ast.walk(part))  # noqa: E731
        # `if action == "list": ...  if action == "create": ...` picks what to do. It refuses nothing.
        picks = [n for n in own_nodes(function.node) if isinstance(n, ast.If) and self._picks(n.test)]
        chosen = [self._picks(n.test) for n in picks]
        choosing = {id(n) for n in picks if chosen.count(self._picks(n.test)) > 1}
        answers = {name for name, value in module.assigns.get(function.node, {}).items()  # `error = check(order_id)`
                   if isinstance(value, ast.Call) and uses(value) and self.repo.function(module, value.func, value) is not None}
        rules = []
        for node in own_nodes(function.node):
            if getattr(node, "lineno", first + 1) > first:
                continue
            if isinstance(node, ast.If) and any(isinstance(n, (ast.Raise, ast.Return)) for s in node.body for n in ast.walk(s)):
                if id(node) in choosing or node.body[0].lineno <= first <= (node.body[-1].end_lineno or 0) or not uses(node.test):
                    continue
                if any((isinstance(c, ast.Compare) and not self._only_presence(c) and not self._only_length(c, function)) or (isinstance(c, ast.Call) and (self._permission(c) or self._stays_inside(c)))
                       or (isinstance(c, ast.Name) and c.id in answers) for c in ast.walk(node.test)):
                    rules.append(node.lineno)
            elif isinstance(node, ast.Assert):
                if any(isinstance(c, ast.Compare) and not self._only_presence(c) and not self._only_length(c, function) for c in ast.walk(node.test)):
                    rules.append(node.lineno)
            elif isinstance(node, ast.Expr) and isinstance(getattr(node.value, "value", node.value), ast.Call):
                call = getattr(node.value, "value", node.value)
                if self._permission(call) and any(uses(a) for a in call.args):
                    rules.append(node.lineno)
        return sorted(rules)

    @staticmethod
    def _only_presence(node: ast.Compare) -> bool:
        """Whether it only asks if a value is there and well formed: `x is None`, `amount <= 0`, `"@" not in to`."""
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str) and all(isinstance(o, (ast.In, ast.NotIn)) for o in node.ops):
            return True
        return all(isinstance(c, ast.Constant) and (c.value in (None, "", 0) or c.value is True) for c in node.comparators)  # 1 == True in Python, and `days <= 1` is a real limit

    @staticmethod
    def _only_length(node: ast.Compare, function: Function) -> bool:
        """`len(text) > 500` only looks at how long the text is. `len(recipients) > 5` on a list is a real limit."""
        given = function.node.args
        lists = {a.arg for a in [*given.posonlyargs, *given.args, *given.kwonlyargs] if re.match(r"(typing\.)?(list|set|tuple|dict|sequence|iterable)\b", written(a.annotation), re.I)}
        sides = [node.left, *node.comparators]
        lengths = [s for s in sides if isinstance(s, ast.Call) and dotted_name(s.func) == "len" and s.args]
        return bool(lengths) and not any(root_name(s.args[0]) in lists for s in lengths) and all(s in lengths or isinstance(s, (ast.Constant, ast.Name)) for s in sides)

    @staticmethod
    def _picks(test: ast.AST) -> str:
        if isinstance(test, ast.Compare) and isinstance(test.left, (ast.Name, ast.Attribute)) and isinstance(test.ops[0], (ast.Eq, ast.In)):
            against = test.comparators[0]
            options = against.elts if isinstance(against, (ast.Tuple, ast.List, ast.Set)) else [against]
            if options and all(text_of(o) for o in options):
                return dotted_name(test.left)
        return ""

    @staticmethod
    def _stays_inside(call: ast.Call) -> bool:
        """`path.startswith(base)` keeps a path in its folder. `url.startswith("http")` only looks at its form."""
        last = dotted_name(call.func).split(".")[-1]
        return last in {"startswith", "is_relative_to"} and bool(call.args) and text_of(call.args[0]) is None and not isinstance(call.args[0], ast.Tuple)

    @staticmethod
    def _permission(call: ast.Call) -> bool:
        return bool(re.match(r"(authori[sz]e|require|ensure|enforce|assert|is_allowed|is_authori[sz]ed|can|has_permission|check|validate|verify|approve|within)(_|$)",
                             typescript.snake(dotted_name(call.func).split(".")[-1].lstrip("_"))))
