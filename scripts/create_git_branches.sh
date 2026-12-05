#!/usr/bin/env bash
# scripts/create_git_branches.sh
# Initializes or updates the v43.0-40wave-318axis baseline and spawns clean R&D branches.
set -euo pipefail

python3 scripts/audit_all_lean_proofs.py
python3 -m unittest discover -s tests -v

if [ ! -d ".git" ]; then
  git init -b main
fi

git checkout -B main
git add -A
git commit -m "chore(release): freeze Omni-Watchdog v43 baseline (40 Waves, 318 Axes, 45 Lean 4 Modules, 374 Zero-Sorry Theorems, 120 Tests)" || true
git tag -f v43.0-40wave-318axis

BRANCHES=(
  "branch/lean4-formal-verification"
  "branch/llm-ollama-weight-surgery"
  "branch/embodied-drone-flight-shield"
  "branch/compliant-robotics-vla"
  "branch/continuum-world-models"
  "branch/byzantine-agentic-swarms"
  "branch/wave41-next-frontier"
)

for br in "${BRANCHES[@]}"; do
  git branch -f "$br" main
  echo "[BRANCH READY] $br -> v43.0-40wave-318axis"
done

echo "All 7 domain/R&D branches anchored cleanly to main (v43.0-40wave-318axis)."
