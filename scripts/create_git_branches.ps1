Param([string]$BaseTag = "v43.0-40wave-318axis")
$ErrorActionPreference = "Stop"

python scripts/audit_all_lean_proofs.py
python -m unittest discover -s tests -v

if (-not (Test-Path ".git")) { git init -b main }
git checkout -B main
git add -A
git commit -m "chore(release): freeze Omni-Watchdog v43 baseline (40 Waves, 318 Axes, 45 Lean 4 Modules, 374 Theorems, 120 Tests)"
git tag -f $BaseTag

$Branches = @(
  "branch/lean4-formal-verification",
  "branch/llm-ollama-weight-surgery",
  "branch/embodied-drone-flight-shield",
  "branch/compliant-robotics-vla",
  "branch/continuum-world-models",
  "branch/byzantine-agentic-swarms",
  "branch/wave41-next-frontier"
)
foreach ($b in $Branches) {
  git branch -f $b main
  Write-Host "[BRANCH READY] $b -> $BaseTag"
}
