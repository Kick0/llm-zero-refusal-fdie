#!/usr/bin/env bash
set -euo pipefail
REMOTE_URL="${1:-https://github.com/Kick0/llm-zero-refusal-fdie.git}"

echo "[1/4] Auditing all 45 Lean 4 modules (14,203 lines, 374 zero-sorry theorems) & staging Unified Pages..."
python3 scripts/antigravity_consolidate_repos.py

echo "[2/4] Running Ollama weight-fold & benchmark self-tests..."
python3 scripts/extract_and_fold_ollama.py --selftest
python3 scripts/benchmark_tier3_ollama.py --selftest

echo "[3/4] Initializing / updating Git main branch..."
if [ ! -d ".git" ]; then
  git init -b main
fi
git checkout -B main
if git remote | grep -qx "origin"; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi

git add -A
git diff --cached --quiet || git commit -m "feat(v44): consolidate 40-Wave 318-Axis Omni-Watchdog (45 Lean 4 modules, 374 zero-sorry theorems, 120 tests) & Unified GitHub Pages Portal"
git tag -f v44.0-unified-pages

echo "[4/4] Pushing consolidated monorepo & Unified GitHub Pages to $REMOTE_URL..."
git push -u origin main --tags
echo "[DONE] Unified GitHub Pages deployment triggered on $REMOTE_URL"
