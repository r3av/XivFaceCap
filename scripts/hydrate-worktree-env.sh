#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || -z "${1:-}" ]]; then
  echo "Usage: $0 <path-to-worktree>" >&2
  exit 1
fi

target_dir="$1"
if [[ ! -d "$target_dir" ]]; then
  echo "Error: target worktree directory does not exist: $target_dir" >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

# Prefer the common Git repository root so hydration works even from inside a linked worktree.
if command -v git >/dev/null 2>&1; then
  common_git_dir="$(git -C "$repo_root" rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "$common_git_dir" ]]; then
    if [[ "$common_git_dir" != /* ]]; then
      common_git_dir="$repo_root/$common_git_dir"
    fi
    main_root="$(cd "$common_git_dir/.." && pwd)"
    if [[ -d "$main_root" ]]; then
      repo_root="$main_root"
    fi
  fi
fi

source_env="$repo_root/.env"
dest_env="$target_dir/.env"

if [[ ! -f "$source_env" ]]; then
  echo "Info: no local .env found in $repo_root; nothing to hydrate."
  exit 0
fi

if [[ "$source_env" -ef "$dest_env" ]]; then
  echo "Info: target worktree is the source repository; .env already in place."
  exit 0
fi

cp "$source_env" "$dest_env"
echo "Info: hydrated .env into $target_dir."
