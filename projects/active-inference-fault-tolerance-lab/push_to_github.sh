#!/usr/bin/env bash
# ==============================================================================
# Active Inference & Fault-Tolerant Control Lab — GitHub Sync & Deploy Helper
# Target Repository: https://github.com/Kick0/active-inference-fault-tolerance-lab.git
# Live Suite URL:    https://kick0.github.io/active-inference-fault-tolerance-lab/
# ==============================================================================

set -euo pipefail

REPO_URL="https://github.com/Kick0/active-inference-fault-tolerance-lab.git"
BRANCH="${BRANCH:-main}"
COMMIT_MSG="${1:-feat: release Active Inference & Fault-Tolerant Control Lab suite, Lean 4 proofs, and 30-stage telemetry}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "==> [1/4] Verifying deterministic Active Inference core & 30-stage telemetry..."
if command -v node >/dev/null 2>&1; then
  node scripts/verify_core.mjs
else
  echo "    (node not found on PATH; skipping local verification check)"
fi

echo "==> [2/4] Initializing / checking Git repository & remote..."
if [ ! -d ".git" ]; then
  git init -b "${BRANCH}"
fi

CURRENT_BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || echo "")"
if [ "${CURRENT_BRANCH}" != "${BRANCH}" ]; then
  git checkout -B "${BRANCH}"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "${REPO_URL}"
else
  git remote add origin "${REPO_URL}"
fi

echo "==> [3/4] Staging repository files..."
touch .nojekyll
git add -A

if git diff --cached --quiet; then
  echo "    Working tree clean — no new changes to commit."
else
  git commit -m "${COMMIT_MSG}"
fi

echo "==> [4/4] Pushing branch '${BRANCH}' to ${REPO_URL}..."
git push -u origin "${BRANCH}"

echo ""
echo "Push complete!"
echo "  Repository : https://github.com/Kick0/active-inference-fault-tolerance-lab"
echo "  Live Pages : https://kick0.github.io/active-inference-fault-tolerance-lab/"
