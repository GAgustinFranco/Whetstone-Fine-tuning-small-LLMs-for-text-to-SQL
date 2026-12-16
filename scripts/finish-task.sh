#!/usr/bin/env bash
# Optional convenience for the maintainer (never run by Claude Code):
# merge the current branch's PR, return to an updated main, delete the local branch.
# The remote branch is kept on purpose (no --delete-branch).
set -euo pipefail

branch="$(git branch --show-current)"
if [[ -z "$branch" || "$branch" == "main" ]]; then
  echo "Refusing to run on '${branch:-detached HEAD}'. Check out the task branch first." >&2
  exit 1
fi

gh pr merge "$branch" --merge
git checkout main
git pull origin main
git branch -d "$branch"
echo "Merged and cleaned up '$branch'. Remote branch kept."
