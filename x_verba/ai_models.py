"""Which AI models a project uses, as far as its code says."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING, Any, Iterator, Optional

if TYPE_CHECKING:
    from .decision_scan import DecisionScan, Module

FAMILIES = [
    (r"(gpt|chatgpt|codex|computer-use)-|o\d(-|$)", "OpenAI"), (r"claude", "Anthropic"), (r"gemini", "Google"),
    (r"gemma", "Google"), (r"(meta-)?llama", "Meta"), (r"mistral|mixtral|ministral|codestral|magistral", "Mistral"),
    (r"phi-?\d", "Microsoft"), (r"qwen|qwq", "Alibaba"), (r"deepseek", "DeepSeek"), (r"command-", "Cohere"),
    (r"(amazon\.)?nova-|titan-", "Amazon"), (r"grok", "xAI"), (r"smollm", "Hugging Face"), (r"granite", "IBM"),
]
LOCAL = re.compile(r"ollama|llama[-_]?cpp|huggingfacepipeline|vllm|lm[-_ ]?studio|gpt4all|localhost|127\.0\.0\.1", re.I)
MAKERS = re.compile(r"^(Chat[A-Z]\w*|AzureChat\w+|init_chat_model|LLM|\w*Agent|create_react_agent|create_agent|create_supervisor|\w*Model|OpenAI|Ollama\w*|LiteLlm|Gemini|Claude)$")
CALLS = re.compile(r"(chat\.completions|responses|messages)\.(create|parse|stream)$|models\.generate_content(_stream)?$")


def family(name: str) -> Optional[str]:
    short = re.split(r"[/:]", name.lower())
    for part in [name.lower(), *short]:
        for pattern, maker in FAMILIES:
            if re.match(pattern, part):
                return maker
    return None


def clean_name(raw: str) -> str:
    """`openai:gpt-4.1` and `ollama/phi3:mini` without the service in front."""
    first = re.split(r"[/:]", raw)[0]
    name = raw if first == raw or family(first) else re.split(r"[/:]", raw, maxsplit=1)[1]
    return name.split("/")[-1]


def _names(scan: "DecisionScan", module: "Module", node: Optional[ast.AST], depth: int = 7) -> Iterator[tuple[str, bool]]:
    """Model names an expression can give, and whether a setting can change them."""
    if node is None or not depth:
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if family(node.value) and " " not in node.value.strip():
            yield node.value.strip(), False
    elif isinstance(node, (ast.Name, ast.Attribute)):
        value, home = scan.repo.assigned(module, node, _dotted(node))
        if value is not None and value is not node:
            yield from _names(scan, home, value, depth - 1)
    elif isinstance(node, ast.BoolOp):
        setting = any(re.search(r"getenv|environ", _dotted(v)) for v in node.values)
        for value in node.values:
            yield from ((name, changes or setting) for name, changes in _names(scan, module, value, depth - 1))
    elif isinstance(node, ast.IfExp):
        yield from _names(scan, module, node.body, depth - 1)
        yield from _names(scan, module, node.orelse, depth - 1)
    elif isinstance(node, ast.Call):
        last = node.func.attr if isinstance(node.func, ast.Attribute) else _dotted(node.func)
        if last in {"getenv", "get"} and len(node.args) > 1:
            yield from ((name, True) for name, _ in _names(scan, module, node.args[1], depth - 1))
        elif last in {"strip", "lower"} and isinstance(node.func, ast.Attribute):
            yield from _names(scan, module, node.func.value, depth - 1)
        elif last in {"field", "Field"}:
            default = next((k.value for k in node.keywords if k.arg == "default"), node.args[0] if node.args else None)
            yield from ((name, True) for name, _ in _names(scan, module, default, depth - 1))


def _dotted(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # an unusual node is simply not a name
        return ""


def find_models(scan: "DecisionScan") -> list[dict[str, Any]]:
    from . import maf
    found: dict[str, dict[str, Any]] = {}

    def add(raw: str, changes: bool, where: str, local: bool) -> None:
        name = clean_name(raw)
        item = found.setdefault(name, {
            "name": name, "made_by": family(raw),
            "runs": "locally" if local or LOCAL.search(raw) else "as a service", "can_be_changed_by_a_setting": changes, "location": where, "uses": 0})
        item["uses"] += 1
        item["can_be_changed_by_a_setting"] |= changes

    for module in scan.repo.modules:
        for node in module.nodes:
            where = f"{module.path}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Call):
                func = node.func.value if isinstance(node.func, ast.Subscript) else node.func
                text = _dotted(func)
                last = text.split(".")[-1]
                of_maf = maf.from_maf(scan.repo.origin(module, func)) or (last in maf.MAKES_AGENT and maf.uses_it(module))
                if not (MAKERS.match(last) or CALLS.search(text) or of_maf):
                    continue
                given = [k.value for k in node.keywords if k.arg in {"model", "model_name", "llm", "model_id", "manager_llm", "function_calling_llm", *(maf.MODEL_SETTINGS if of_maf else ())}]
                if not given and node.args and not last.endswith("Agent") and not of_maf:
                    given = [node.args[0]]
                for value in given:
                    for name, changes in _names(scan, module, value):
                        add(name, changes, where, bool(LOCAL.search(_dotted(node)[:400])))
            elif isinstance(node, ast.AnnAssign) and node.value is not None and re.search(r"(^|_)(model|llm)(_|$)", _dotted(node.target)):
                if isinstance(module.parents.get(node), ast.ClassDef):  # a settings class
                    for name, _ in _names(scan, module, node.value):
                        add(name, True, where, False)
    for path, line, name in scan.repo.yaml_models:
        if family(name):
            add(name, False, f"{path}:{line}", False)
    return sorted(found.values(), key=lambda m: -m["uses"])
