"""Tests for the lint hook in ``.claude/hooks``.

The hook runs as Claude Code runs it: a subprocess fed a PostToolUse payload on
stdin, against a throwaway git repository. Fake lint tools in a fake ``bin``
directory stand in for a missing, crashing or hanging flake8. The launcher
``venv-python.sh`` is tested for picking the project's ``.venv`` Python and for
skipping without one, and ``.claude/settings.json`` for wiring them together.

Functions: the ``test_*`` cases and their helpers ``git``, ``make_repo``,
``run_hook``, ``edit_payload``, ``fake_bin`` and ``run_launcher``.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

HOOKS = pathlib.Path(__file__).resolve().parent.parent / ".claude" / "hooks"
HOOK = HOOKS / "lint_changed_lines.py"
LAUNCHER = HOOKS / "venv-python.sh"
LONG = "x = '" + "a" * 90 + "'"

OLD = f'''"""Old module."""

{LONG}


def old(a: int, b: int) -> int:
    """Add.

    :param a: first
    :param b: second
    :return: the sum
    """
    return a + b
'''


def git(repo: pathlib.Path, *args: str) -> None:
    """Run git in a test repository, failing the test on error.

    :param repo: the repository
    :param args: the git arguments
    """
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )


def make_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """Make a git repository holding one committed file with an old problem.

    :param tmp_path: pytest's temporary directory
    :return: the committed file's path
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    path = repo / "mod.py"
    path.write_text(OLD)
    git(repo, "add", "mod.py")
    git(repo, "commit", "-q", "-m", "init")
    return path


def run_hook(
    payload: object, python: str = sys.executable
) -> subprocess.CompletedProcess:
    """Run the hook with a payload on stdin, as Claude Code does.

    :param payload: the payload, JSON-encoded unless already a string
    :param python: the interpreter; the hook takes its lint tools from its
        directory
    :return: the finished process
    """
    data = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [python, str(HOOK)],
        input=data,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "LINT_HOOK_TOOL_TIMEOUT_S": "1"},
    )


def fake_bin(tmp_path: pathlib.Path, tools: dict[str, str]) -> str:
    """Make a ``bin`` directory with this Python and fake lint tools.

    :param tmp_path: pytest's temporary directory
    :param tools: each fake tool's name and its shell body
    :return: the path of the ``python`` in that directory
    """
    bindir = tmp_path / "fakevenv" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "python").symlink_to(sys.executable)
    for name, body in tools.items():
        tool = bindir / name
        tool.write_text(f"#!/bin/sh\n{body}\n")
        tool.chmod(0o755)
    return str(bindir / "python")


def edit_payload(path: pathlib.Path) -> dict:
    """Build an Edit tool's PostToolUse payload.

    :param path: the edited file
    :return: the payload
    """
    return {"tool_name": "Edit", "tool_input": {"file_path": str(path)}}


def test_untouched_old_problem_passes(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path)
    result = run_hook(edit_payload(path))
    assert result.returncode == 0
    assert result.stderr == ""


def test_new_problem_on_changed_line_blocks(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path)
    path.write_text(OLD + "\ny = '" + "b" * 90 + "'\n")
    result = run_hook(edit_payload(path))
    assert result.returncode == 2
    assert ":15:" in result.stderr and "E501" in result.stderr
    assert ":3:" not in result.stderr, "the old long line is not reported"


def test_deleted_docstring_line_reports_its_function(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path)
    path.write_text(OLD.replace("    :param b: second\n", ""))
    result = run_hook(edit_payload(path))
    assert result.returncode == 2
    assert "DOC101" in result.stderr


def test_lines_committed_since_dev_count_as_changed(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path)
    repo = path.parent
    git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    path.write_text(OLD + "\ny = '" + "b" * 90 + "'\n")
    git(repo, "commit", "-q", "-am", "branch work")
    result = run_hook(edit_payload(path))
    assert result.returncode == 2
    assert ":15:" in result.stderr
    assert ":3:" not in result.stderr


@pytest.mark.parametrize(
    "tools",
    [
        {},
        {"flake8": "exit 3", "pydoclint": "exit 3"},
        {"flake8": "sleep 30", "pydoclint": "sleep 30"},
    ],
    ids=["missing", "crash", "hang"],
)
def test_broken_tools_fail_open(tmp_path: pathlib.Path, tools: dict) -> None:
    path = make_repo(tmp_path)
    path.write_text(OLD + "\ny = '" + "b" * 90 + "'\n")
    result = run_hook(edit_payload(path), python=fake_bin(tmp_path, tools))
    assert result.returncode == 0


def test_settings_wire_the_hook_within_its_timeout() -> None:
    settings = json.loads((HOOKS.parent / "settings.json").read_text())
    entries = settings["hooks"]["PostToolUse"]
    entry = next(e for e in entries if "lint_changed_lines.py" in json.dumps(e))
    assert {"Edit", "Write", "MultiEdit"} <= set(entry["matcher"].split("|"))
    hook = entry["hooks"][0]
    assert "venv-python.sh" in hook["command"]
    assert "python3" not in hook["command"], "never the system Python"
    spec = importlib.util.spec_from_file_location("lint_hook", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    worst_case = module.GIT_CALLS * module.GIT_TIMEOUT_S + 2 * module.TOOL_TIMEOUT_S
    assert worst_case < hook["timeout"]


def test_symlinked_path_lints_only_changed_lines(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(path.parent)
    result = run_hook(edit_payload(link / "mod.py"))
    assert result.returncode == 0


def test_untracked_file_counts_as_all_changed(tmp_path: pathlib.Path) -> None:
    path = make_repo(tmp_path).with_name("new.py")
    path.write_text(OLD)
    result = run_hook(edit_payload(path))
    assert result.returncode == 2
    assert ":3:" in result.stderr


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        {},
        {"tool_input": {"file_path": "/nowhere/missing.py"}},
        {"tool_input": {"file_path": "/etc/hosts"}},
    ],
    ids=["bad-json", "no-input", "missing-file", "not-python"],
)
def test_hook_fails_open(payload: object) -> None:
    result = run_hook(payload)
    assert result.returncode == 0


def test_file_outside_a_repo_passes(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "loose.py"
    path.write_text(LONG + "\n")
    assert run_hook(edit_payload(path)).returncode == 0


def run_launcher(project: pathlib.Path, script: pathlib.Path) -> str:
    """Run a script through the launcher with a project directory.

    :param project: the value of ``CLAUDE_PROJECT_DIR``
    :param script: the Python script to run
    :return: the script's stdout
    """
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project)}
    result = subprocess.run(
        ["bash", str(LAUNCHER), str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    return result.stdout


def test_launcher_runs_the_project_venv(tmp_path: pathlib.Path) -> None:
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").symlink_to(sys.executable)
    script = tmp_path / "who.py"
    script.write_text("import sys; print(sys.argv[0])\n")
    assert run_launcher(tmp_path, script).strip() == str(script)


def test_launcher_uses_the_main_checkout_venv_in_a_worktree(
    tmp_path: pathlib.Path,
) -> None:
    main = make_repo(tmp_path).parent
    (main / ".venv" / "bin").mkdir(parents=True)
    (main / ".venv" / "bin" / "python").symlink_to(sys.executable)
    worktree = tmp_path / "wt"
    git(main, "worktree", "add", "-q", str(worktree))
    script = tmp_path / "who.py"
    script.write_text("print('ran')\n")
    assert run_launcher(worktree, script).strip() == "ran"


def test_launcher_skips_without_a_venv(tmp_path: pathlib.Path) -> None:
    script = tmp_path / "who.py"
    script.write_text("print('ran')\n")
    assert run_launcher(tmp_path, script) == ""
