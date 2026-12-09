#!/usr/bin/env python3
"""Lint the lines an agent just changed in a .py file.

A Claude Code PostToolUse hook for Edit, Write and MultiEdit. It reads the hook
payload on stdin, runs flake8 (88-character lines) and pydoclint (``:param:``
style) on the edited file, and keeps only the problems on lines changed against
the merge base with ``origin/dev``. Older code fails both tools, so whole-file
output would be noise. Problems go to stderr with exit code 2, which Claude Code
hands back to the agent. Anything that is not a tracked-repo ``.py`` file, or a
checkout without ``.venv``, passes silently.

pydoclint reports a problem at its function's ``def`` line, so a pydoclint
problem is kept when any changed line falls inside that function.

Functions: ``changed_lines``, ``function_spans``, ``run_flake8``,
``run_pydoclint``, ``main``.
"""

import ast
import json
import pathlib
import re
import subprocess
import sys

BASE_REF = "origin/dev"
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
FLAKE8_ROW = re.compile(r"^(?P<path>[^:]+):(?P<line>\d+):")
PYDOCLINT_ROW = re.compile(r"^\s+(?P<line>\d+): (?P<text>DOC\d+: .*)$")


def git(repo: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    r"""Run a git command in a repository.

    :param repo: the repository's top-level directory
    :param \*args: the git arguments
    :return: the finished process, with text output
    """
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )


def changed_lines(repo: pathlib.Path, path: pathlib.Path) -> set[int] | None:
    """Find the lines of a file that differ from the merge base with dev.

    :param repo: the repository's top-level directory
    :param path: the file, absolute
    :return: the changed line numbers, or None when every line counts as
        changed (an untracked file, or no merge base to compare with)
    """
    if git(repo, "ls-files", "--error-unmatch", str(path)).returncode != 0:
        return None
    base = git(repo, "merge-base", "HEAD", BASE_REF)
    if base.returncode != 0:
        return None
    diff = git(repo, "diff", "-U0", base.stdout.strip(), "--", str(path))
    lines: set[int] = set()
    for row in diff.stdout.splitlines():
        match = HUNK.match(row)
        if match:
            start = int(match.group(1))
            count = 1 if match.group(2) is None else int(match.group(2))
            # A pure deletion (count 0) marks the line it left behind, so a
            # removed docstring line still counts as a change to its function.
            lines.update(range(start, start + max(count, 1)))
    return lines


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


def run_flake8(
    flake8: pathlib.Path, path: pathlib.Path, keep: set[int] | None
) -> list[str]:
    """Run flake8 and keep its problems on changed lines.

    :param flake8: the flake8 executable
    :param path: the file to lint
    :param keep: the changed line numbers, or None to keep every problem
    :return: flake8's problem rows on kept lines
    """
    cmd = [str(flake8), "--max-line-length", "88", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    problems = []
    for row in result.stdout.splitlines():
        match = FLAKE8_ROW.match(row)
        if match and (keep is None or int(match.group("line")) in keep):
            problems.append(row)
    return problems


def run_pydoclint(
    pydoclint: pathlib.Path, path: pathlib.Path, keep: set[int] | None
) -> list[str]:
    """Run pydoclint and keep its problems in functions with changed lines.

    :param pydoclint: the pydoclint executable
    :param path: the file to lint
    :param keep: the changed line numbers, or None to keep every problem
    :return: pydoclint's problems, as ``path:line: text`` rows
    """
    cmd = [
        str(pydoclint),
        "--style=sphinx",
        "--arg-type-hints-in-docstring=False",
        "--check-return-types=False",
        "--quiet",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    spans = function_spans(path) if keep is not None else {}
    problems = []
    # pydoclint prints its findings to stderr.
    for row in (result.stdout + result.stderr).splitlines():
        match = PYDOCLINT_ROW.match(row)
        if not match:
            continue
        line = int(match.group("line"))
        span = spans.get(line, range(line, line + 1))
        if keep is None or keep.intersection(span):
            problems.append(f"{path}:{line}: {match.group('text')}")
    return problems


def main() -> int:
    """Lint the edited file named in the hook payload.

    :return: 2 when a changed line has a problem, else 0
    """
    payload = json.load(sys.stdin)
    name = (payload.get("tool_input") or {}).get("file_path") or ""
    path = pathlib.Path(name)
    if path.suffix != ".py" or not path.is_file():
        return 0
    top = subprocess.run(
        ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    )
    if top.returncode != 0:
        return 0
    repo = pathlib.Path(top.stdout.strip())
    venv = repo / ".venv" / "bin"
    keep = changed_lines(repo, path)
    if keep is not None and not keep:
        return 0
    problems = []
    if (venv / "flake8").exists():
        problems += run_flake8(venv / "flake8", path, keep)
    if (venv / "pydoclint").exists():
        problems += run_pydoclint(venv / "pydoclint", path, keep)
    if not problems:
        return 0
    print(
        f"Lint problems on lines you changed in {path.name} "
        f"(compared with {BASE_REF}):",
        file=sys.stderr,
    )
    print("\n".join(problems), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
