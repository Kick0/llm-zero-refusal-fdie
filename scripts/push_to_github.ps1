param(
    [string]$RemoteUrl = "https://github.com/Kick0/llm-zero-refusal-fdie.git"
)
$ErrorActionPreference = "Stop"

Write-Host "[1/5] Auditing all 19 Lean 4 modules (166 zero-sorry theorems)..." -ForegroundColor Cyan
python scripts/audit_all_lean_proofs.py

Write-Host "[2/5] Running all 42 float64 unit tests + Ollama weight-fold & benchmark self-tests..." -ForegroundColor Cyan
python -m unittest discover -s tests -v
python scripts/extract_and_fold_ollama.py --selftest
python scripts/benchmark_tier3_ollama.py --selftest

Write-Host "[3/5] Initializing Git repository on branch main..." -ForegroundColor Cyan
if (-not (Test-Path ".git")) {
    git init
    git branch -M main
}
$remotes = git remote
if ($remotes -notcontains "origin") {
    git remote add origin $RemoteUrl
} else {
    git remote set-url origin $RemoteUrl
}

Write-Host "[4/5] Staging and committing 126-Axis Omni-Watchdog v17 (Waves 1-16, 19 Lean 4 modules, 166 theorems)..." -ForegroundColor Cyan
git add .
git commit -m "feat: release 126-axis Omni-Watchdog v17 (Waves 1-16, 19 Lean 4 modules, 166 zero-sorry theorems, quad-domain Canvas lab)"

Write-Host "[5/5] Pushing to GitHub main ($RemoteUrl)..." -ForegroundColor Green
git push -u origin main
