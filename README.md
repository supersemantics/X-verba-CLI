<p align="center">
  <img src="https://raw.githubusercontent.com/supersemantics/X-verba-CLI/main/assets/super-semantics-logo.png" alt="Super Semantics" width="96"/>
</p>

# X-VERBA CLI

**What can your AI agent do before anyone checks?**

An AI agent doesn't only write text. It can refund an order, delete a file or run a command. X-VERBA reads your agent's code and shows you:

1. **What it can do.** Every action we find, and the ones that look like they change something.
2. **What's in front of each one.** The checks we recognise, such as a person approving it.
3. **How to add your first check.** Code to copy, for the framework you already use.

It reads your code on your own computer and never runs it.

## Try it

```bash
pip install x-verba        # Python 3.10 or later
x-verba scan ./my-agent
```

Don't want to install anything? Paste a public GitHub link at [scan.supersemantics.org](https://scan.supersemantics.org). It runs this same command and shows the same report. Use the CLI for private code, or to scan as you work.

## What you get

This is part of the report for [OpenAI's airline example](https://github.com/openai/openai-agents-python/tree/main/examples/customer_service):

> **Built with OpenAI Agents SDK. We found at least 6 tools your AI can use: 1 looks like it changes something, 4 hand over to another agent, 1 only reads.**
>
> **Do you know what has to be true before it runs?**
>
> | Action | What kind | What the code shows | Check in front |
> |---|---|---|---|
> | **Update seat**<br>`main.py:66` | Looks like it changes something | sets `context.context.seat_number` | **What stops this if the AI is wrong?**<br>We didn't recognise a check |
>
> **Whose booking is it?** The AI fills in `confirmation_number` for `update_seat`.

The full report has four parts: an overview, what we found in the code, how to fix it, and VSL stopping a wrong refund. It also shows which AI model is used, and whether each AI call **decides** something or only **writes** text.

Save it in the format you need:

```bash
x-verba scan ./my-agent -o report.md
x-verba scan ./my-agent --format json -o report.json
x-verba scan ./my-agent --format yaml -o report.yaml
x-verba scan ./my-agent --format toml -o report.toml
```

Already saved one as JSON? Turn it into another format without scanning again: `x-verba scan report.json --format yaml`.

Test files are left out. Add `--include-tests` to read them too.

## What it can read

You don't need VSL to run a scan. Adding checks is a separate step: each link in the last column opens the setup guide for that framework. VSL already works with the ones marked "Not yet"; it's only the scan that can't read them.

| Framework | `x-verba scan` | Add checks with |
|---|---|---|
| LangGraph | Python, TypeScript | [Python](https://github.com/supersemantics/VSL-Langgraph), [TypeScript](https://github.com/supersemantics/VSL-Langgraphjs) |
| LangChain | Python, TypeScript | [Python](https://github.com/supersemantics/VSL-LangChain), [TypeScript](https://github.com/supersemantics/VSL-LangChainjs) |
| OpenAI Agents SDK | Python | [Python](https://github.com/supersemantics/vsl-openai-agents) |
| CrewAI | Python | [Python](https://github.com/supersemantics/vsl-crewai) |
| Google ADK | Python | [Python](https://github.com/supersemantics/vsl-google-adk) |
| Microsoft Agent Framework | Python | [Python](https://github.com/supersemantics/VSL-Microsoft-agent-framework), [.NET](https://github.com/supersemantics/VSL-Microsoft-agent-framework.NET) |
| Microsoft Agent Governance Toolkit | Not yet | [Python](https://github.com/supersemantics/VSL-agent-governance-toolkit) |
| AWS Strands | Not yet | [Python](https://github.com/supersemantics/vsl-strands), [TypeScript](https://github.com/supersemantics/vsl-strandsjs) |
| AWS Bedrock AgentCore | Not yet | [Python](https://github.com/supersemantics/vsl-agentcore), [TypeScript](https://github.com/supersemantics/vsl-agentcorejs) |
| ROS 2 (robots) | Not yet | [Python](https://github.com/supersemantics/VSL-ROS2) |

## Checks it recognises

| In the report | What it means |
|---|---|
| **Pauses for a person** | We saw a pause before this action, and nothing that skips it. Ask your team if it can be skipped |
| **Framework guardrail** | A guardrail from the framework runs first |
| **VSL gate** | A rule written with [VSL-Core](https://github.com/supersemantics/VSL-Core) runs first |
| **Its own code** | The action's own code tests something before it goes ahead |
| **Can't tell** | Something runs first or waits for a person, but we can't tell what it checks or if it covers this action, or we saw a setting or other code that can skip it |
| **We didn't recognise one** | There may still be one. Many teams build their own |

The report names the kind of check. It doesn't grade it.

## What it can't tell you

- **It can miss things.** It says "at least" because an action built in an unusual way may not show up.
- **It often misses home-made approval steps.** That's why it asks "What stops this if the AI is wrong?" and never says a check is missing.
- **It reads Python, and TypeScript or JavaScript that uses LangGraph or LangChain.** Notebooks and other languages are counted in the report, not read. Agents written in YAML (Google ADK, Microsoft Agent Framework) are mentioned in a note.
- **It can get a kind wrong.** Every line links to a place in the code, so look before you act on it.
- **It reads code. It doesn't watch the agent run,** and it isn't a security scan or proof of compliance.

## Why check before the action?

A log tells you what went wrong. By then, the money has moved or the file is gone. A check in front of the action is the last point where a wrong answer from the AI is still only an answer.

[VSL-Core](https://github.com/supersemantics/VSL-Core) lets you write that check as a rule, runs it before the action, and keeps a record. The [Agent Gap Lab](https://github.com/supersemantics/VSL-Agent-Gap-Lab) shows one refund agent with and without it.

## Coming from 0.8.2 or earlier?

`scan` now gives the report described here. The Gamma score is gone, and so are the `qa`, `forensics`, `prompt` and `compile` commands. Go, Rust and C# aren't read for now, and TypeScript and JavaScript are read only when they use LangGraph or LangChain. If you need the old commands, stay on the old version: `pip install "x-verba==0.8.2"`.

## Help us make it better

**Test it on your agent.** A missed action, or a check of yours we didn't recognise, is the most useful thing you can send. [Open an issue](https://github.com/supersemantics/X-verba-CLI/issues/new) with the file and line if the code is public, or a small made-up example if it isn't.

**Improve the scanner.** Teach it a new framework or a new kind of check:

```bash
git clone https://github.com/supersemantics/X-verba-CLI
cd X-verba-CLI
pip install -e ".[test]"
pytest
```

The report is built by `x_verba/decision_scan.py` (reads the code), `x_verba/typescript.py` (turns TypeScript into the same form, so every rule works for both) and `x_verba/decision_report.py` (writes the words). Please add a test with every change.

**Build with us.** VSL-Core, its adapters and the [Free Scan website](https://github.com/supersemantics/X-VERBA-Free-Scan) are open source too: [github.com/supersemantics](https://github.com/supersemantics).

Questions? [hello@supersemantics.org](mailto:hello@supersemantics.org)

## License

Apache License 2.0. See [LICENSE](https://github.com/supersemantics/X-verba-CLI/blob/HEAD/LICENSE).
