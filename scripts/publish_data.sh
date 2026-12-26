#!/usr/bin/env bash
# Run in a fresh Actions checkout. If the branch moves, a normal push will
# reject this update and leave the newer commit intact.
set -euo pipefail
branch=$(git symbolic-ref --short HEAD)
if ! git diff --cached --quiet; then
  echo 'Refusing to include existing staged changes.' >&2
  exit 1
fi
git add -- docs/data
if [[ ${1:-} == optimize ]]; then
  for path in config/aggregation.json config/source_weights.json; do
    if [[ -f "$path" ]]; then git add -- "$path"; fi
  done
fi
if ! git diff --cached --quiet; then
  git -c user.name='github-actions[bot]' \
      -c user.email='github-actions[bot]@users.noreply.github.com' \
      commit -m "Refresh published stock news data"
  git push origin "HEAD:refs/heads/$branch"
fi
