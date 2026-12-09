"""Tests for the lint hook in ``.claude/hooks``.

The hook runs as Claude Code runs it: a subprocess fed a PostToolUse payload on
stdin, against a throwaway git repository. The launcher ``venv-python.sh`` is
tested for picking the project's ``.venv`` Python and for skipping without one.

Functions: the ``test_*`` cases and their helpers ``run_hook``, ``make_repo``.
"""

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


def run_hook(payload: object) -> subprocess.CompletedProcess:
    """Run the hook with a payload on stdin, as Claude Code does.

    :param payload: the payload, JSON-encoded unless already a string
    :return: the finished process
    """
    data = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=data,
        capture_output=True,
        text=True,
        timeout=60,
    )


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
