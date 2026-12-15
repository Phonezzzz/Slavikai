#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

forbidden_paths=(
  "ui/src/legacy"
  "ui_archive/legacy-ui"
  "ui/src/app/components/ChatArea.tsx"
  "ui/src/app/components/ChatCanvas.tsx"
  "ui/src/app/components/Sidebar.tsx"
  "ui/src/app/components/figma/ImageWithFallback.tsx"
  "ui/src/app/components/ui/dropdown-menu.tsx"
  "ui/src/features/workspace/workspace-context.ts"
)

fail=0

for path in "${forbidden_paths[@]}"; do
  if [[ -e "$path" ]]; then
    echo "Forbidden legacy UI path exists: $path"
    fail=1
  fi
done

tracked="$(git ls-files -- "${forbidden_paths[@]}")"
if [[ -n "$tracked" ]]; then
  echo "Forbidden tracked legacy UI files found:"
  echo "$tracked"
  fail=1
fi

untracked="$(git ls-files --others --exclude-standard -- "${forbidden_paths[@]}")"
if [[ -n "$untracked" ]]; then
  echo "Forbidden untracked legacy UI files found:"
  echo "$untracked"
  fail=1
fi

# The canonical runtime-init route is /ui/api/runtime/init. Keep the removed
# undocumented alias from returning to production UI or route registration.
if grep -RInE "['\"\`]/ui/api/init(['\"\`?]|$)" ui/src server/http/routes.py; then
  echo "Forbidden legacy UI API alias found: /ui/api/init"
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  echo "Remove legacy UI paths before continuing."
  exit 1
fi

echo "OK: no forbidden legacy UI paths or API alias found."
