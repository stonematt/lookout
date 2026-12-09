"""Lint the lines an agent just changed in a .py file.

A Claude Code PostToolUse hook for Edit, Write and MultiEdit, run through
``venv-python.sh`` so it always runs on the project's ``.venv`` Python. It reads
the hook payload on stdin, runs flake8 (88-character lines) and pydoclint
(``:param:`` style) on the edited file, and keeps only the problems on changed
lines. Older code fails both tools, so whole-file output would be noise.

Changed lines are those that differ from the merge base with ``origin/dev``, or
from ``HEAD`` when there is no merge base. An untracked file counts as all
changed. pydoclint reports a problem at its function's ``def`` line, so a
pydoclint problem is kept when any changed line falls inside that function.

Problems go to stderr with exit code 2, which Claude Code hands back to the
agent. The hook fails open: a file it does not lint, a missing tool, a tool
that crashes or hangs, or a bad payload ends in exit 0, so it never blocks an
edit. flake8 and pydoclint are taken from the running Python's ``bin``
directory, the ``.venv`` that ``requirements-dev.txt`` installs them into.

Functions: ``git``, ``parse_hunks``, ``changed_lines``, ``function_spans``,
``run_tool``, ``run_flake8``, ``run_pydoclint``, ``lint``, ``main``.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import subprocess
import sys

BASE_REF = "origin/dev"
# The hook makes at most GIT_CALLS git calls and two tool runs. Their worst case
# stays under the 60 s timeout in .claude/settings.json (a test holds this), so
# the hook ends on its own terms instead of being killed mid-run.
GIT_CALLS = 4
GIT_TIMEOUT_S = 5
TOOL_TIMEOUT_S = min(float(os.environ.get("LINT_HOOK_TOOL_TIMEOUT_S", "15")), 15)
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
FLAKE8_ROW = re.compile(r"^(?P<path>.+?):(?P<line>\d+):\d+: ")
PYDOCLINT_ROW = re.compile(r"^\s+(?P<line>\d+): (?P<text>DOC\d+: .*)$")


def git(repo: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    r"""Run a git command in a repository.

    :param repo: the repository's top-level directory
    :param \*args: the git arguments
    :return: the finished process, with text output
    """
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
    )


def parse_hunks(diff: str) -> set[int]:
    """Read the new-side line numbers out of a ``git diff -U0``.

    A pure deletion (count 0) marks the line it left behind, so a removed
    docstring line still counts as a change to its function.

    :param diff: the diff text
    :return: the changed line numbers in the new file
    """
    lines: set[int] = set()
    for row in diff.splitlines():
        match = HUNK.match(row)
        if match:
            start = int(match.group(1))
            count = 1 if match.group(2) is None else int(match.group(2))
            lines.update(range(max(start, 1), start + max(count, 1)))
    return lines


def changed_lines(repo: pathlib.Path, path: pathlib.Path) -> set[int] | None:
    """Find the lines of a file that differ from the merge base with dev.

    :param repo: the repository's top-level directory
    :param path: the file, absolute
    :return: the changed line numbers, or None when the file is untracked and
        every line counts as changed
    """
    tracked = git(repo, "ls-files", "--", str(path))
    if tracked.returncode != 0:
        return set()  # git failed: report nothing rather than the whole file
    if not tracked.stdout.strip():
        return None
    base = git(repo, "merge-base", "HEAD", BASE_REF)
    ref = base.stdout.strip() if base.returncode == 0 else "HEAD"
    diff = git(repo, "diff", "-U0", ref, "--", str(path))
    return parse_hunks(diff.stdout) if diff.returncode == 0 else set()


def function_spans(path: pathlib.Path) -> dict[int, range]:
    """Map each function's ``def`` line to the lines it spans.

    :param path: the Python file
    :return: for each function, its ``def`` line number and its line range,
        decorators included; empty when the file does not parse
    """
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, ValueError):
        return {}
    spans = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            spans[node.lineno] = range(first, (node.end_lineno or node.lineno) + 1)
    return spans


def run_tool(cmd: list[str]) -> str | None:
    """Run a lint tool that exits 0 when clean and 1 on problems.

    :param cmd: the command, executable first
    :return: its stdout and stderr together, or None when the tool is missing,
        hangs, or exits with any other code
    """
    if not pathlib.Path(cmd[0]).exists():
        return None
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=TOOL_TIMEOUT_S
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode not in (0, 1):
        return None
    return result.stdout + result.stderr


def run_flake8(
    bindir: pathlib.Path, path: pathlib.Path, keep: set[int] | None
) -> list[str]:
    """Run flake8 and keep its problems on changed lines.

    :param bindir: the directory holding the flake8 executable
    :param path: the file to lint
    :param keep: the changed line numbers, or None to keep every problem
    :return: flake8's problem rows on kept lines
    """
    output = run_tool([str(bindir / "flake8"), "--max-line-length", "88", str(path)])
    problems = []
    for row in (output or "").splitlines():
        match = FLAKE8_ROW.match(row)
        if match and (keep is None or int(match.group("line")) in keep):
            problems.append(row)
    return problems


def run_pydoclint(
    bindir: pathlib.Path, path: pathlib.Path, keep: set[int] | None
) -> list[str]:
    """Run pydoclint and keep its problems in functions with changed lines.

    :param bindir: the directory holding the pydoclint executable
    :param path: the file to lint
    :param keep: the changed line numbers, or None to keep every problem
    :return: pydoclint's problems, as ``path:line: text`` rows
    """
    output = run_tool(
        [
            str(bindir / "pydoclint"),
            "--style=sphinx",
            "--arg-type-hints-in-docstring=False",
            "--check-return-types=False",
            "--quiet",
            str(path),
        ]
    )
    spans = function_spans(path) if keep is not None else {}
    problems = []
    for row in (output or "").splitlines():
        match = PYDOCLINT_ROW.match(row)
        if not match:
            continue
        line = int(match.group("line"))
        span = spans.get(line, range(line, line + 1))
        if keep is None or keep.intersection(span):
            problems.append(f"{path}:{line}: {match.group('text')}")
    return problems


def lint(payload: dict, bindir: pathlib.Path) -> list[str]:
    """Lint the changed lines of the file a hook payload names.

    :param payload: the PostToolUse payload
    :param bindir: the directory holding flake8 and pydoclint
    :return: the problems on changed lines; empty when there are none or the
        file is not one this hook lints
    """
    tool_input = payload.get("tool_input") or {}
    name = tool_input.get("file_path") or ""
    if not name.endswith(".py"):
        return []
    path = pathlib.Path(name)
    if not path.is_absolute():
        path = pathlib.Path(payload.get("cwd") or ".") / path
    path = path.resolve()
    if not path.is_file():
        return []
    top = git(path.parent, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return []
    repo = pathlib.Path(top.stdout.strip())
    keep = changed_lines(repo, path)
    if keep is not None and not keep:
        return []
    return run_flake8(bindir, path, keep) + run_pydoclint(bindir, path, keep)


def main() -> int:
    """Run the hook: read the payload, lint, report.

    :return: 2 when a changed line has a problem, else 0
    """
    try:
        payload = json.load(sys.stdin)
        problems = lint(payload, pathlib.Path(sys.executable).parent)
    except Exception as exc:  # a hook must never break the agent's edit
        print(f"lint hook skipped: {type(exc).__name__}", file=sys.stderr)
        return 0
    if not problems:
        return 0
    name = pathlib.Path(payload["tool_input"]["file_path"]).name
    print(f"Lint problems on lines you changed in {name}:", file=sys.stderr)
    print("\n".join(problems), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
