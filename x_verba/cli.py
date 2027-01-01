"""The x-verba command."""
import json
import sys
from pathlib import Path

import click

from . import __version__

# Windows consoles often default to a code page that can't show every character in a report.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


@click.group()
@click.version_option(version=__version__, prog_name="x-verba")
def main():
    """
    X-VERBA: see what your AI agent can do, and what is in front of it.

    Start here:  x-verba scan ./my-agent

    The Free Scan website runs this same command: https://scan.supersemantics.org
    """


@main.command()
@click.argument("path", default=".", type=click.Path(exists=True))
@click.option("--format", "output_format", type=click.Choice(["md", "json", "yaml", "toml"], case_sensitive=False),
              default="md", help="Report format. Default: md")
@click.option("--output", "-o", type=click.Path(), default=None, help="Write the report to this file instead of the screen.")
@click.option("--include-tests", is_flag=True, default=False, help="Read test files too.")
def scan(path, output_format, output, include_tests):
    """
    Show what an agent can do, what kind of check is in front, and how to add one.

    Reads Python agents built with LangGraph, LangChain, OpenAI Agents SDK,
    CrewAI, Google ADK and Microsoft Agent Framework, and TypeScript or
    JavaScript agents built with LangGraph and LangChain. Writes nothing into
    the project it reads. Give it a report you saved as JSON to write that
    report in another format.
    """
    from .decision_report import REPORT_VERSION, render
    from .decision_scan import DecisionScan

    if Path(path).is_file() and path.lower().endswith(".json"):
        try:
            found = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError:
            found = None
        not_ours = click.ClickException(f"{path} is not a report saved by this version of x-verba.")
        if not isinstance(found, dict) or found.get("report_version") != REPORT_VERSION:
            raise not_ours
        try:
            render(found, "md")  # reads every part, so an incomplete report shows itself here
        except (KeyError, TypeError, AttributeError, ValueError, IndexError):
            raise not_ours from None
    else:
        found = DecisionScan(path, include_tests=include_tests).run()
    text = render(found, output_format.lower())
    if output:
        if Path(output).is_dir():
            raise click.ClickException(f"{output} is a folder. Add a file name, like {Path(output).as_posix()}/report.{output_format.lower()}")
        try:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(text, encoding="utf-8", newline="\n")  # the same file on every computer
        except OSError as error:
            raise click.ClickException(f"Couldn't write {output}: {error.strerror or error}") from None
        click.echo(f"Report written to {output}")
    else:
        click.echo(text, nl=False)


if __name__ == "__main__":
    main()
