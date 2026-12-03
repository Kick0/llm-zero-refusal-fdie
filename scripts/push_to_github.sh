#!/usr/bin/env bash
set -euo pipefail
REMOTE_URL="${1:-https://github.com/Kick0/llm-zero-refusal-fdie.git}"

echo "[1/5] Auditing all 19 Lean 4 modules (166 zero-sorry theorems)..."
python3 scripts/audit_all_lean_proofs.py

echo "[2/5] Running all 42 float64 unit tests + Ollama weight-fold & benchmark self-tests..."
python3 -m unittest discover -s tests -v
python3 scripts/extract_and_fold_ollama.py --selftest
python3 scripts/benchmark_tier3_ollama.py --selftest

echo "[3/5] Initializing Git repository on branch main..."
if [ ! -d ".git" ]; then
  git init
  git branch -M main
fi
if git remote | grep -qx "origin"; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi

echo "[4/5] Staging and committing 126-Axis Omni-Watchdog v17 (Waves 1-16, 19 Lean 4 modules, 166 theorems)..."
git add .
git diff --cached --quiet || git commit -m "feat: release 126-axis Omni-Watchdog v17 (Waves 1-16, 19 Lean 4 modules, 166 zero-sorry theorems, quad-domain Canvas lab)"

echo "[5/5] Pushing to GitHub main ($REMOTE_URL)..."
git push -u origin main
echo "[DONE] Pushed to $REMOTE_URL"
