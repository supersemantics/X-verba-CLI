"""Turn a scan into a report someone new to VSL can read and act on.

Three parts, in this order: an overview, what the code shows, and how to fix it.
It names patterns: what kind of action each tool is, and what kind of check is
in front of it. It never says whether a check is good enough.

One dictionary holds the whole report. Markdown, JSON, YAML and TOML are four
ways of writing it down, so they can never disagree.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .ai_models import find_models
from .decision_scan import ADK, CREWAI, LANGCHAIN, LANGGRAPH, MAF, OPENAI, words

if TYPE_CHECKING:
    from .decision_scan import Action, DecisionScan

REPORT_VERSION = "4"
FORMATS = ("md", "json", "yaml", "toml")
GITHUB = "https://github.com/supersemantics/"
CORE = GITHUB + "VSL-Core"
CONTACT = "hello@supersemantics.org"
ADAPTER_REPOS = {
    LANGGRAPH: "VSL-Langgraph", LANGCHAIN: "VSL-LangChain", OPENAI: "vsl-openai-agents", CREWAI: "vsl-crewai",
    MAF: "VSL-Microsoft-agent-framework", "AWS Strands": "vsl-strands", "AWS Bedrock AgentCore": "vsl-agentcore",
    "Microsoft Agent Governance Toolkit": "VSL-agent-governance-toolkit", ADK: "vsl-google-adk", "ROS 2": "VSL-ROS2",
}
TYPESCRIPT_REPOS = {LANGGRAPH: "VSL-Langgraphjs", LANGCHAIN: "VSL-LangChainjs", "AWS Strands (TypeScript)": "vsl-strandsjs", "AWS Bedrock AgentCore (TypeScript)": "vsl-agentcorejs"}
GROUPS = {  # group -> (one, many, title)
    "changes_something": ("looks like it changes something", "look like they change something", "Looks like it changes something"),
    "runs_code": ("runs code or commands", "run code or commands", "Runs code or commands"),
    "hands_over": ("hands over to another agent", "hand over to another agent", "Hands over to another agent"),
    "asks_a_person": ("asks a person", "ask a person", "Asks a person"),
    "only_calls_ai": ("only calls the AI", "only call the AI", "Only calls the AI"),
    "only_reads": ("only reads", "only read", "Only reads"),
    "you_decide": ("needs your answer", "need your answer", "You decide"),
}
MATTERS = ("changes_something", "runs_code")
CHECKS = {
    "person_approves": "Pauses for a person", "framework_guardrail": "Framework guardrail", "vsl_gate": "VSL gate",
    "own_rule": "Its own code", "cannot_match": "Can't tell", "not_recognised": "We didn't recognise one",
}
LIMITS = ("We read the code; we didn't run it, so we can miss things or get one wrong. We show checks we recognised, not whether they are good enough. "
          "If we didn't recognise a check, there may still be one: many teams build their own.")
ASK = "What stops this if the AI is wrong?"
CLI_REPO = GITHUB + "X-verba-CLI"
GAP_LAB = GITHUB + "VSL-Agent-Gap-Lab"
MONEY = {"amount", "price", "total", "value", "sum", "cost", "budget", "quantity", "qty", "limit", "shares", "units"}
PEOPLE = {"to", "recipient", "recipients", "email", "emails", "address", "phone", "channel"}
CODE = {"command", "cmd", "code", "script", "sql", "query", "statement", "expression"}
PLACES = {"path", "file", "filename", "filepath", "url", "directory", "folder", "endpoint"}
# Things that belong to somebody, and what to call them in a question.
IDENTITY = {
    "account": "account", "customer": "account", "user": "account", "order": "order", "booking": "booking",
    "confirmation": "booking", "reservation": "booking", "invoice": "invoice", "payment": "payment", "ticket": "ticket",
    "patient": "record", "record": "record", "case": "case", "policy": "policy", "subscription": "subscription", "charge": "payment",
}
# Supplied by the program, never chosen by the AI.
SUPPLIED = {"token", "secret", "password", "credential", "credentials", "config", "client", "session", "api", "db", "conn", "connection", "logger", "sender"}


def _tick(name: str) -> str:
    """A name as `code`, on one line, whatever the project called it."""
    return "`" + " ".join(name.replace("`", "'").split()) + "`"


def _quoted(text: str) -> str:
    """A Python string that is safe to paste, whatever is in the text."""
    return json.dumps(text, ensure_ascii=False)


def plain_name(action: "Action") -> str:
    if action.display:
        return action.display
    parts = [w for w in words(action.name) if w not in {"do", "tool", "node"}] or words(action.name)
    if parts == ["use"] or parts == ["call"]:
        parts = words(action.name)
    return " ".join(parts).capitalize()


def _also(note: str, more: str) -> str:
    return f"{note}{' Also' if note[-1] in '?.' else '; also'}: {more}" if note else f"Also: {more}"


def check_seen(action: "Action") -> dict[str, str]:
    """The kind of check in front of an action. A pattern we recognised, never a verdict on it."""
    def kind(check: Any) -> str:
        if check.source == "vsl":
            return "vsl_gate" if check.complete else ""  # the same goes for a gate
        if check.construct == "approval":
            return "person_approves" if check.complete else ""  # we saw a way round it: the note says so
        if check.construct in {"review", "loose"}:
            return ""  # too late, or not tied to this action
        return "own_rule" if check.source == "own" and check.construct != "hook" else "framework_guardrail"

    order = ["person_approves", "vsl_gate", "framework_guardrail", "own_rule"]
    seen = sorted(((k, c) for c in action.checks if (k := kind(c))), key=lambda pair: (order.index(pair[0]), not pair[1].complete))
    partial = next((c for c in action.checks if c.construct == "approval" and not c.complete), None) or next((c for c in action.checks if c.source == "vsl" and c.varies), None)
    if not seen and (loose := partial or next((c for c in action.checks if c.construct == "loose"), None)):
        return {"kind": "cannot_match", "note": loose.note}
    if not seen:
        return {"kind": "not_recognised", "note": action.checks[0].note if action.checks else ""}
    found, check = seen[0]
    note = check.note
    if found == "vsl_gate" and check.complete:
        rules = list(dict.fromkeys(f"`{c.name}`" for k, c in seen if k == "vsl_gate" and c.complete and c.name))
        note = ", ".join(rules)
    others = list(dict.fromkeys(CHECKS[k] for k, _ in seen if k != found))
    if others:
        note = _also(note, ", ".join(o[0].lower() + o[1:] if not o.startswith("VSL") else o for o in others))
    if partial and found != "person_approves":
        note = _also(note, partial.note[0].lower() + partial.note[1:])
    return {"kind": found, "note": note}


def _questions(actions: list["Action"], scan: "DecisionScan") -> list[dict[str, str]]:
    """What the team should decide. Questions, not findings: the scan can't know the answers."""
    found: dict[str, tuple[int, str, list[str]]] = {}
    matter = [a for a in actions if a.group in MATTERS]

    def ask(rank: int, question: str, lead: str, action: "Action") -> None:
        names = found.setdefault(question, (rank, lead, []))[2]
        if _tick(action.name) not in names:
            names.append(_tick(action.name))

    for action in matter:
        if check_seen(action)["kind"] == "person_approves":
            continue
        who = "This step uses" if action.node_fn else "The AI fills in"
        for param in action.params:
            parts = set(words(param))
            if parts & SUPPLIED or param in {"user_email", "my_email", "from_email"}:
                continue
            if parts & CODE and action.group == "runs_code":
                ask(0, "What is it allowed to run?", f"{who} `{param}` for", action)
            elif parts & MONEY:
                ask(1, "How much is too much?", f"{who} `{param}` for", action)
            elif parts & PEOPLE and "id" not in parts:
                ask(1, "Who can it go to?", f"{who} `{param}` for", action)
            elif parts & PLACES:
                ask(3, "Where can it reach?", f"{who} `{param}` for", action)
            elif parts & set(IDENTITY):
                noun = next(IDENTITY[w] for w in words(param) if w in IDENTITY)
                ask(2, f"Whose {noun} is it?", f"{who} `{param}` for", action)
        if action.kind == "irreversible":
            ask(4, "Can it be undone?", "It looks hard to take back:", action)
    result = []
    for question, (_, lead, names) in sorted(found.items(), key=lambda f: f[1][0])[:4]:
        result.append({"question": question, "detail": f"{lead} {', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}."})
    open_ones = [_tick(a.name) for a in actions if a.group == "you_decide"]
    if open_ones:
        more = f" and {len(open_ones) - 3} more" if len(open_ones) > 3 else ""
        result.insert(0, {"question": "Which of these can change something?" if len(open_ones) > 1 else "Can this change something?",
                          "detail": f"{', '.join(open_ones[:3])}{more}. Each one that can belongs behind a check."})
    if any(a.group == "hands_over" for a in actions):
        result.append({"question": "When may it hand over?", "detail": "The next agent may be able to do things this one can't."})
    has = {c["construct"] for c in scan.constructs}
    if matter and "Governance Authority" not in has:
        result.append({"question": "Who steps in when the answer should be no?", "detail": "Name the person or team who decides."})
    ledgers = [c for c in scan.constructs if c["construct"] == "Verba Ledger"]
    if matter and not ledgers:
        result.append({"question": "Could you explain it next month?", "detail": "Decide where you keep what was allowed, and why."})
    elif ledgers and not any(c["durable"] for c in ledgers):
        result.append({"question": "Will the record still be there tomorrow?", "detail": "The ledger is in memory. `JsonlLedgerStore` keeps it in a file."})
    for item in [c for c in scan.constructs if not c["used"] and c["construct"] in {"Invariant", "Pre-Node"}][:2]:
        result.append({"question": f"Is `{item['name']}` switched on?",
                       "detail": f"This {item['construct']} is written (`{item['location']}`), but we saw no gate that uses it."})
    return result


ADAPTERS = {
    OPENAI: ("OpenAIAgentsAdapter", "vsl_openai_agents", "pip install vsl-openai-agents"),
    CREWAI: ("CrewAIAdapter", "vsl_crewai", "pip install vsl-crewai"),
    ADK: ("GoogleADKAdapter", "vsl_google_adk", "pip install vsl-google-adk"),
    MAF: ("MAFAdapter", "vsl_maf", "pip install vsl-maf"),
    LANGCHAIN: ("LangChainAdapter", "vsl_langchain", "pip install vsl-langchain"),
    LANGGRAPH: ("LangGraphAdapter", "vsl_langgraph", "pip install vsl-langgraph"),
}


def _first_check(matter: list["Action"]) -> Optional[dict[str, str]]:
    """A rule to paste in front of one action that has none, the hardest to undo first."""
    order = {"irreversible": 0, "scope_escalation": 1, "external_side_effect": 2}
    ready = [a for a in matter if check_seen(a)["kind"] in {"not_recognised", "cannot_match"} and a.framework in ADAPTERS and a.function
             and not (a.framework in {ADK, MAF} and a.node_fn)]  # their gates sit in front of tools, and a workflow step isn't one
    if not ready:
        return None
    action = sorted(ready, key=lambda a: order.get(a.kind, 3))[0]
    if action.module.language != "Python":
        return _first_check_in_typescript(action)
    framework = action.framework
    on_graph = framework == LANGGRAPH and bool(action.node_fn)
    if framework == LANGGRAPH and not on_graph:
        framework = LANGCHAIN  # tools the model calls are gated by the LangChain adapter
    adapter, package, install = ADAPTERS[framework]
    slug = re.sub(r"[^a-z0-9]+", "_", action.name.lower()).strip("_") or "action"
    if slug[0].isdigit():
        slug = f"action_{slug}"
    helper = {OPENAI: ", VSLToolGate", CREWAI: ", VSLToolGate", ADK: ", VSLToolGate", LANGCHAIN: ", VSLToolMiddleware", LANGGRAPH: ", gated_node",
              MAF: ", VSLFunctionMiddleware, tool_arguments"}[framework]
    identity = "" if framework in {LANGCHAIN, LANGGRAPH, MAF} else f'identity_key="{(action.agent_var or "my-agent").replace("_", "-")}"'
    given = 'request["args"]' if framework == LANGCHAIN else "request"
    has = _what_a_step_has(action) if on_graph else f"{given} has: {', '.join(action.params) or 'what the model asked for'}"
    code = f"""from vsl_core import Invariant
from {package} import {adapter}{helper}

async def {slug}_allowed({'state' if on_graph else 'request'}):
    # Your rule goes here. {has}
    return False  # stops every call until you write the rule

check = {adapter}({identity}).compile_invariant(Invariant(
    name="{slug.replace('_', '-')}-allowed",
    description={_quoted(plain_name(action) + ": only when the rule allows it.")},
    rule={slug}_allowed,
))
"""
    if framework == OPENAI:
        agent = action.agent_var or "agent"
        code += f'gate = VSLToolGate({{{_quoted(action.name)}: check}})\n{agent}.tools = gate.gate_tools({agent}.tools)'
        where = f"Paste it after `{agent}` is defined"
    elif framework == CREWAI:
        code += f'VSLToolGate({{{_quoted(action.name)}: check}}).install()'
        where = "Paste it before the crew starts"
    elif framework == ADK:
        taken = any(route.get("callbacks") for route in action.routes)
        given = "[your_callback, gate]" if taken else "gate"
        code += f'gate = VSLToolGate({{{_quoted(action.name)}: check}})\n'
        if action.agent_var and not taken:
            code += f"{action.agent_var}.before_tool_callback = gate"
            where = f"Paste it after `{action.agent_var}` is defined"
        else:
            code += f"# then: Agent(..., before_tool_callback={given})"
            where = "Paste it above your agent"
    elif framework == MAF:
        taken = any(route.get("layers") for route in action.routes)
        code += (f'gate = VSLFunctionMiddleware(check, candidate_input_fn=tool_arguments, function_name={_quoted(action.name)})\n'
                 f"# then, on {f'`{action.agent_var}`' if action.agent_var else 'every agent that has this tool'}: middleware=[{'your_middleware, ' if taken else ''}gate]")
        where = "Paste it above your agent"
    elif on_graph:
        code += f'# in place of the line that adds this step now:\ngraph.add_node({_quoted(action.name)}, gated_node(check, {action.node_fn}))'
        where = "Paste it above your graph"
    elif action.host == "create_agent":
        code += f'gate = VSLToolMiddleware({{{_quoted(action.name)}: check}})\n# then: create_agent(..., middleware=[gate])'
        where = "Paste it above your agent"
    elif action.host == "create_deep_agent":
        code = code.replace(f"from {package} import", f"from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT\nfrom {package} import", 1)
        code += (f'gate = VSLToolMiddleware({{{_quoted(action.name)}: check}})\n'
                 "# The built-in helper agent has the same tools, but not your agent's middleware. Give it the gate too:\n"
                 'helper = {**GENERAL_PURPOSE_SUBAGENT, "middleware": [gate]}\n'
                 "# then: create_deep_agent(..., middleware=[gate], subagents=[helper])")
        where = "Paste it above your agent"
    else:
        code = code.replace(f"from {package} import", f"from langgraph.prebuilt import ToolNode\nfrom {package} import", 1)
        code += (f'gate = VSLToolMiddleware({{{_quoted(action.name)}: check}})\n'
                 "tool_node = ToolNode(tools, wrap_tool_call=gate.wrap_tool_call, awrap_tool_call=gate.awrap_tool_call)\n"
                 "# then use tool_node where your agent or graph takes its tools")
        where = "Paste it above your agent"
    return {"action": action.name, "construct": "Invariant", "where": where, "language": "python", "install": install, "example": code}


def _what_a_step_has(action: "Action") -> str:
    """A step of a graph is given the graph's state. We name the parts it reads, and never the inputs of something it calls."""
    return f"state has: {', '.join(action.state)}" if action.state else "state is your graph's state"


def _first_check_in_typescript(action: "Action") -> dict[str, str]:
    on_graph = bool(action.node_fn)
    on_agent = not on_graph and action.host == "create_agent"  # only `createAgent` takes middleware for every way its tools can run
    adapter, helper, package = (("LangChainAdapter", ", vslToolMiddleware", "@supersemantics/vsl-langchain") if on_agent
                                else ("LangGraphAdapter", ", gatedNode" if on_graph else "", "@supersemantics/vsl-langgraph"))
    slug = re.sub(r"[^a-z0-9]+", "-", action.name.lower()).strip("-") or "action"
    given = "state" if on_graph else "input"
    has = _what_a_step_has(action) if on_graph else f"input has: {', '.join(action.params) or 'what the model asked for'}"
    code = f"""import {{ Invariant }} from "@supersemantics/vsl-core";
import {{ {adapter}{helper} }} from "{package}";

const check = new {adapter}().compileInvariant(new Invariant({{
  name: "{slug}-allowed",
  description: {_quoted(plain_name(action) + ": only when the rule allows it.")},
  rule: async ({given}) => {{
    // Your rule goes here. {has}
    return false; // stops every call until you write the rule
  }},
}}));
"""
    if on_graph:
        step = action.node_fn if re.fullmatch(r"[A-Za-z_$][\w$]*", action.node_fn) and not re.fullmatch(r"fn\d+_\d+", action.node_fn) else "yourStep"
        code += f"// in place of the line that adds this step now:\n.addNode({_quoted(action.name)}, gatedNode(check, {step}))"
        where = "Paste it above your graph"
    elif on_agent:
        code += (f"const gate = vslToolMiddleware({{ {_quoted(action.name)}: check }});\n"
                 "// then: createAgent({ ..., middleware: [gate] }), with gate last if there are others")
        where = "Paste it above your agent"
    else:
        code += "// then make this the first line of the tool's own function:\nawait check(input);"
        where = "Paste it above the tool"
    return {"action": action.name, "construct": "Invariant", "where": where, "language": "typescript",
            "install": f"npm install @supersemantics/vsl-core {package}", "example": code}


def _and(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _found(total: int, steps: bool) -> str:
    return "We found at least " + (f"{_many(total, 'action')} this agent can take" if steps else f"{_many(total, 'tool')} your AI can use")


def _headline(frameworks: list[str], counts: dict[str, int], steps: bool, matter: int, recognised: int, unmatched: int, unread: int, partly: int, gated: int, not_yet: list[str]) -> str:
    built = f"Built with {_and(frameworks)}. " if frameworks else ""
    total = sum(counts.values())
    if not total and not_yet and not frameworks:
        return f"This looks like {'an' if not_yet[0][0] in 'AEIO' else 'a'} {_and(not_yet)} project. This version can't read {'it' if len(not_yet) == 1 else 'them'} yet, so we can't tell you what it can do."
    if not total:
        return built + "We didn't find any actions we recognise. That doesn't mean there aren't any."
    parts = [f"{n} {GROUPS[g][n > 1]}" for g, n in counts.items() if n]
    text = f"{built}{_found(total, steps)}: {', '.join(parts)}."
    if unmatched:
        text += " This project pauses for a person, but we couldn't tell which actions that covers."
    elif recognised:
        text += " We recognised a check in front of " + ("the one that matters." if matter == 1 else f"{'all ' if recognised == matter else f'{recognised} of the '}{matter} that matter.")
    if partly and not unmatched:
        text += " We saw a pause before some of it, but it may not cover every case."
    elif gated and not unmatched:
        text += " We saw a VSL gate before " + ("it" if matter == 1 else "some of it") + ", and a way round it."
    elif unread and not unmatched:
        text += " Something runs before each tool, but we couldn't read what it checks."
    return text


def _ask(matter: int, recognised: int, unmatched: int, unread: int, partly: int, gated: int, you_decide: int) -> str:
    """The question to leave the reader with. We ask, because the code can't prove that a check is missing."""
    if unmatched:
        return "Do you know which ones?"
    if partly:
        return "Do you know when nobody is asked?"
    if gated:
        return "Do you know when it is skipped?"
    if unread and recognised + unread >= matter:
        return "Do you know what it checks?"
    if matter > recognised:
        return "Do you know what has to be true before " + ("it runs?" if matter == 1 else "each one runs?")
    if matter:
        return "Is each check the one you would want?" if matter > 1 else "Is it the check you would want?"
    if you_decide:
        return "Do you know whether " + ("it can change something?" if you_decide == 1 else "those can change something?")
    return ""


NOTHING_TO_READ = "We found no code here that we can read. We read Python files, and TypeScript or JavaScript that uses LangGraph or LangChain."


def _links(scan: "DecisionScan", first: Optional[dict[str, str]]) -> list[dict[str, str]]:
    """VSL-Core and the setup guide for each framework, in the languages this project is written in, and for the first check we suggest."""
    python, script = "Python" in scan.languages or not scan.languages, any(name != "Python" for name in scan.languages)
    links = [{"name": "VSL-Core", "url": CORE, "what": "The rules, gates and records. Free and open source."}]
    if script:
        links.append({"name": "VSL-Core for TypeScript", "url": GITHUB + "VSL-Corejs", "what": "The same rules, gates and records, from npm."})
    also = [LANGCHAIN] if first and "vsl-langchain" in first["install"] and LANGCHAIN not in scan.frameworks else []  # it also gates the tools of a LangGraph agent
    for framework in [*scan.frameworks, *also, *scan.not_yet]:
        what = "The setup guide for checking an action before your agent takes it."
        shown = framework.removesuffix(" (TypeScript)")
        if python and framework in ADAPTER_REPOS and not (framework in also and first["language"] != "python"):
            links.append({"name": f"Add checks to {shown}", "url": GITHUB + ADAPTER_REPOS[framework], "what": what})
        if (script or framework != shown) and framework in TYPESCRIPT_REPOS and not (framework in also and first["language"] == "python"):
            links.append({"name": f"Add checks to {shown} in TypeScript", "url": GITHUB + TYPESCRIPT_REPOS[framework], "what": what})
    return links


def _vsl_demo() -> dict[str, Any]:
    """One refund agent with and without VSL. Saved from a real run by scripts/vsl_demo.py."""
    return json.loads((Path(__file__).parent / "data" / "vsl_demo.json").read_text(encoding="utf-8"))


def build_report(scan: "DecisionScan") -> dict[str, Any]:
    order = list(GROUPS)
    calls = [a for a in scan.actions if a.type == "ai_call"]
    actions = sorted((a for a in scan.actions if a.type != "ai_call"),
                     key=lambda a: (order.index(a.group), check_seen(a)["kind"] != "not_recognised", not a.why.startswith("its name suggests")))
    counts = {g: sum(a.group == g for a in actions) for g in GROUPS}
    matter = [a for a in actions if a.group in MATTERS]
    recognised = sum(check_seen(a)["kind"] not in {"not_recognised", "cannot_match"} for a in matter)
    unsure = [a for a in matter or actions if check_seen(a)["kind"] == "cannot_match"]
    partly = sum(any(c.construct == "approval" for c in a.checks) for a in unsure)  # a person approves it, but there is a way round
    gated = sum(any(c.source == "vsl" and c.varies for c in a.checks) and all(c.construct != "approval" for c in a.checks) for a in unsure)  # the same, with a VSL gate
    unread = sum(all(c.name not in {"interrupt", "request_info", "approval_mode"} and c.construct != "approval" and not c.varies for c in a.checks) for a in unsure)  # something runs first, and we couldn't read it
    unmatched = len(unsure) - unread - partly - gated  # it pauses for a person, and we couldn't tell for what
    notes = list(scan.notes)
    if scan.not_yet:
        notes.append(f"This version can't read {', '.join(scan.not_yet)} code yet, so that part is not in this report.")
    for (what, looks_at), places in scan.guardrails.items():
        more = f" and {len(places) - 1} more" if len(places) > 1 else ""
        notes.append(f"This project uses {'an' if what[0] in 'AEIOUaeiou' else 'a'} {what} ({places[0]}{more}). It checks {looks_at}, not each action, so we don't count it as a check in front.")
    others = [_many(count, name if "notebook" in name else f"{name} file") for name, count in sorted(scan.repo.other_languages.items())]
    if others:
        notes.append(f"Only {_and(scan.languages) or 'Python'} files were read. Not read: {', '.join(others)}.")
    if scan.repo.yaml_agents and ADK in scan.frameworks:
        count = len(scan.repo.yaml_agents)
        notes.append(f"{_many(count, 'agent is', 'agents are')} written in YAML (`{scan.repo.yaml_agents[0]}`{f' and {count - 1} more' if count > 1 else ''}). We read Python only, so {'its' if count == 1 else 'their'} tools are not in this report.")
    if scan.repo.left_out:
        folders = ", ".join(f"`{f}` ({_many(n, 'Python file')})" for f, n in list(scan.repo.left_out.items())[:3])
        notes.append(f"Not read, because folders with this name usually hold generated files: {folders}. If yours holds agent code, scan that folder by itself.")
    if scan.repo.skipped_tests:
        notes.append(f"{_many(scan.repo.skipped_tests, 'test file was', 'test files were')} left out.")
    if scan.repo.unreadable:
        notes.append(f"{_many(len(scan.repo.unreadable), 'file')} couldn't be read, so a tool there would be missed: "
                     f"{', '.join(f'`{p}` ({why})' for p, why in list(scan.repo.unreadable.items())[:3])}.")
    likely = [a for a in actions if a.group == "you_decide" and a.why.startswith("its name suggests")]
    first = _first_check(matter) or _first_check([a for a in likely if a.type == "tool_call"])
    fix: dict[str, Any] = {"decide_first": _questions(actions, scan), "links": _links(scan, first), "contact": CONTACT}
    if first:
        fix["first_check"] = first
    report = {
        "report_version": REPORT_VERSION,
        "project": {"name": scan.root.stem if scan.root.is_file() else scan.root.name, "frameworks": scan.frameworks, "language": _and(scan.languages) or "Python", "files_read": len(scan.repo.modules)},
        "overview": {
            "found": _found(len(actions), any(a.node_fn for a in actions)),
            "headline": NOTHING_TO_READ if not scan.repo.modules and not scan.not_yet else _headline(scan.frameworks, counts, any(a.node_fn for a in actions), len(matter), recognised, unmatched, unread, partly, gated, scan.not_yet),
            "question": _ask(len(matter), recognised, unmatched, unread, partly, gated, counts["you_decide"]),
            "ai_models": find_models(scan),
            "actions": len(actions), **counts, "that_matter": len(matter), "that_matter_with_a_check_we_recognised": recognised, "pauses_we_could_not_match": unmatched > 0,
            "ai_calls": len(calls), "ai_calls_that_decide": sum(a.role == "decides" for a in calls),
            "ai_calls_that_only_write": sum(a.role == "output" for a in calls),
        },
        "findings": {
            "actions": [{"name": a.name, "plain": plain_name(a), "group": a.group, "why": a.why, "location": a.location, "check": check_seen(a)} for a in actions],
            "ai_calls": [{"name": a.name, "plain": a.display or a.name, "location": a.location, "role": a.role, "what": a.role_note, "models": a.models} for a in calls],
            "vsl": [{"construct": c["construct"], "name": c["name"], "does": c["does"], "location": c["location"], "used": c["used"]} for c in scan.constructs],
        },
        "how_to_fix": fix,
        "see_vsl_work": _vsl_demo() | {"link": GAP_LAB},
        "limits": LIMITS,
        "notes": notes,
    }
    report["overview"]["ai_model_in_words"] = _model_line(report)
    report["overview"]["ai_calls_in_words"] = _calls_line(report["overview"])
    return _clean(report)


def _clean(value: Any) -> Any:
    """Code can hold characters that no file can (half of an emoji). Swap them for "?" so every format can be saved."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return [_clean(v) for v in value] if isinstance(value, list) else value


def _calls_line(view: dict[str, Any]) -> str:
    decide, write = view["ai_calls_that_decide"], view["ai_calls_that_only_write"]
    roles = [(decide, "makes decisions", "make decisions"), (write, "only writes text", "only write text"), (view["ai_calls"] - decide - write, "we couldn't tell", "we couldn't tell")]
    return " · ".join(f"{_many(n, 'AI call')}: {one if n == 1 else many}" for n, one, many in roles if n)


def _many(count: int, one: str, more: str = "") -> str:
    return f"{count} {one if count == 1 else more or one + 's'}"


def _model_line(report: dict[str, Any]) -> str:
    models = report["overview"]["ai_models"]
    if not models:
        if not report["overview"]["ai_calls"]:
            return "None found"
        default = {OPENAI: "the SDK's default model", CREWAI: "the `MODEL` setting, or CrewAI's default", ADK: "ADK's default model"}
        used = [default[f] for f in report["project"]["frameworks"] if f in default]
        return "Not named in the code" + (f", so it uses {used[0]}" if used else "")
    shown = []
    for model in models[:4]:
        local = ", runs locally" if model["runs"] == "locally" else ""
        shown.append(f"**{model['name']}** ({model['made_by']}{local})")
    more = f" and {len(models) - 4} more" if len(models) > 4 else ""
    change = ". A setting can change this" if any(m["can_be_changed_by_a_setting"] for m in models) else ""
    return ", ".join(shown) + more + change


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _check_cell(check: dict[str, str], ask: bool = True) -> str:
    label = CHECKS[check["kind"]] if check["kind"] != "not_recognised" else f"**{ASK}**<br>We didn't recognise a check" if ask else "Not recognised"
    return label + (f"<br>{_cell(check['note'])}" if check["note"] else "")


def to_markdown(report: dict[str, Any]) -> str:
    project, view, found, fix = report["project"], report["overview"], report["findings"], report["how_to_fix"]
    demo = report["see_vsl_work"]
    out = [f"# Scan report: {project['name']}", "", "## 1. Overview", "", f"**{view['headline']}**", ""]
    if view["question"]:
        out += [f"**{view['question']}**", ""]
    out += ["| At a glance | |", "|---|---|",
            f"| Built with | {', '.join(project['frameworks']) or 'No agent framework we can read'} ({project['language']}) |",
            f"| AI / language model | {view['ai_model_in_words']} |"]
    if view["ai_calls"]:
        out.append(f"| What the AI does | {view['ai_calls_in_words']} |")
    out += [f"| {title} | {view[group]} |" for group, (_, _, title) in GROUPS.items() if view[group]] + [""]

    out += ["## 2. What we found in the code", ""]
    by_group = {g: [a for a in found["actions"] if a["group"] == g] for g in GROUPS}
    matter = [a for g in MATTERS for a in by_group[g]]
    if matter:
        out += ["### The ones that matter", "", "These look like they change something outside the agent, so a check belongs *before* they run. Afterwards is too late.", "",
                "| Action | What kind | What the code shows | Check in front |", "|---|---|---|---|"]
        out += [f"| **{a['plain']}**<br>`{a['location']}` | {GROUPS[a['group']][2]} | {_cell(a['why'])} | {_check_cell(a['check'])} |" for a in matter] + [""]
    if by_group["you_decide"]:
        out += ["### You decide", "", "The code doesn't say clearly enough. **Do any of these change something?**", "",
                "| Action | What we saw | Check in front |", "|---|---|---|"]
        out += [f"| **{a['plain']}**<br>`{a['location']}` | {_cell(a['why'])} | {_check_cell(a['check'], ask=False)} |" for a in by_group["you_decide"]] + [""]
    if by_group["hands_over"]:
        out += ["### Hands over to another agent", ""]
        out += [f"- **{a['plain']}** (`{a['location']}`): {a['why']}" for a in by_group["hands_over"]] + [""]
    for group in ("asks_a_person", "only_calls_ai", "only_reads"):
        if by_group[group]:
            out += [f"### {GROUPS[group][2]}", "", ", ".join(_tick(a["name"]) for a in by_group[group]), ""]
    if found["ai_calls"]:
        out += ["### Does the AI decide, or only write?", "",
                "When the AI **decides**, a wrong answer turns into a wrong action. When it only **writes**, a wrong answer is a wrong text.", "",
                "| AI call | Role | What it does | Model |", "|---|---|---|---|"]
        named = {"decides": "Decides", "output": "Only writes", "unsure": "Couldn't tell"}
        shown = sorted(found["ai_calls"], key=lambda a: list(named).index(a["role"]))
        out += [f"| **{c['plain']}**<br>`{c['location']}` | {named[c['role']]} | {_cell(c['what'])} | {', '.join(c['models']) or 'Not named here'} |" for c in shown[:12]]
        out += ([f"\n...and {len(shown) - 12} more AI calls."] if len(shown) > 12 else []) + [""]
    if found["vsl"]:
        out += ["### VSL in this project", "", "| Construct | Name | What it does |", "|---|---|---|"]
        out += [f"| {c['construct']} | `{c['name']}` | {_cell(c['does']) or '-'}{'' if c['used'] else ' **We saw nothing that uses it.**'} |" for c in found["vsl"]] + [""]
    if not found["actions"] and not found["ai_calls"] and not found["vsl"]:
        out += ["Nothing we recognised.", ""]
    out += [f"*{report['limits']}*", ""] + [f"- {n}" for n in report["notes"]] + ([""] if report["notes"] else [])

    out += ["## 3. How to fix it", ""]
    if fix["decide_first"]:
        out += ["### Decide these first", ""] + [f"{n}. **{q['question']}** {q['detail']}" for n, q in enumerate(fix["decide_first"], 1)] + [""]
    first = fix.get("first_check")
    if first:
        out += ["### Then add your first check", "",
                f"This puts an **Invariant**, a rule that must hold every time, in front of {_tick(first['action'])}, if nothing checks it yet. {first['where']}, then write your rule.", "",
                "```bash", first["install"], "```", "", f"```{first.get('language', 'python')}", first["example"], "```", ""]
    out += ["### Where to get it", ""] + [f"- [{link['name']}]({link['url']}): {link['what']}" for link in fix["links"]]
    out += ["", "## 4. See VSL work", "",
            f"One refund agent, with and without VSL. The rule: **{demo['rule']}**", "",
            "| What the AI asks for | Without VSL | With VSL |", "|---|---|---|"]
    out += [f"| **{c['title']}**<br>{c['story']} | ${c['without_vsl']['paid']:,} paid | {'$' + format(c['with_vsl']['paid'], ',') + ' paid' if c['with_vsl']['paid'] else '**Stopped.** Nothing paid'} |" for c in demo["cases"]]
    out += ["", f"Saved from a real run of VSL-Core {demo['vsl_core_version']}. The [Agent Gap Lab]({demo['link']}) runs a full agent three ways: with nothing in front of it, with hand-written checks, and with VSL.", "",
            "## Help us make this better", "",
            f"- **Did we get something wrong?** [Tell us]({CLI_REPO}/issues/new). A missed action or a check we didn't recognise is the most useful thing you can send.",
            f"- **Want to build with us?** VSL-Core, the adapters and this scanner are open source: [{GITHUB[8:-1]}]({GITHUB[:-1]}).",
            f"- **Questions?** {fix['contact']}"]
    return "\n".join(out) + "\n"


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    # A JSON string is a valid TOML basic string, except for DEL.
    return json.dumps(str(value), ensure_ascii=False).replace("\x7f", "\\u007f")


def to_toml(data: dict[str, Any], prefix: str = "") -> str:
    lines, tables = [], []
    for key, value in data.items():
        if value is None:
            continue
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            tables.append(f"\n[{path}]\n" + to_toml(value, path + "."))
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            tables += [f"\n[[{path}]]\n" + to_toml(item, path + ".") for item in value]
        else:
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + ("\n" if lines else "") + "".join(tables)


def render(report: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if fmt == "yaml":
        import yaml
        return yaml.safe_dump(report, sort_keys=False, allow_unicode=True, width=120)
    if fmt == "toml":
        return to_toml(report)
    return to_markdown(report)
