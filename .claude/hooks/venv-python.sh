#!/usr/bin/env bash
# Run a Claude Code hook script with the project's .venv Python.
#
# Usage: venv-python.sh <script.py> [args...]   (stdin passes through)
#
# Uses $CLAUDE_PROJECT_DIR/.venv. A worktree without its own .venv uses the
# main checkout's. With no .venv at all the hook is skipped (exit 0): a hook
# never runs on the system Python and never blocks work for a missing tool.
set -u

dir="${CLAUDE_PROJECT_DIR:-$PWD}"
py="$dir/.venv/bin/python"
if [ ! -x "$py" ]; then
  # --git-common-dir may be relative to $dir; cd makes it absolute on any git.
  common=$(cd "$dir" 2>/dev/null && cd "$(git rev-parse --git-common-dir 2>/dev/null)" 2>/dev/null && pwd) || exit 0
  py="$(dirname "$common")/.venv/bin/python"
fi
[ -x "$py" ] || exit 0
exec "$py" "$@"
