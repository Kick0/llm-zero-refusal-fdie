#!/usr/bin/env python3
"""
scripts/compile_and_verify_lean4.py
===================================
One-command verifier & Lean 4 compiler orchestrator for all 45 modules (374 theorems).
Supports both the pinned v4.15.0 lockstep toolchain AND optional upgrade to latest
2026 Mathlib4 (`--upgrade-latest` for Lean v4.26-v4.36+).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & Compile All 45 Lean 4 Reality Modules.")
    parser.add_argument("--upgrade-latest", action="store_true",
                        help="Sync lean-toolchain & lakefile.toml to latest upstream Mathlib4 master.")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent

    print("[1/3] Running comment-stripped AST/tactic/axiom audit across all 45 Lean 4 modules...")
    subprocess.run([sys.executable, "-B", str(repo / "scripts/audit_all_lean_proofs.py")], cwd=repo, check=True)

    print("[2/3] Running full Python float64 reality & unit test suite...")
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=repo, check=True)

    if not shutil.which("lake"):
        print(
            "\n[3/3] `lake` binary not found on PATH. Install elan in 15s and re-run:\n"
            "  curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh\n"
            "  source \"$HOME/.elan/env\"\n"
            "  python3 scripts/compile_and_verify_lean4.py"
        )
        return

    if args.upgrade_latest:
        print("[3/3] Syncing lean-toolchain to latest upstream mathlib4...")
        tc = urllib.request.urlopen(
            "https://raw.githubusercontent.com/leanprover-community/mathlib4/master/lean-toolchain", timeout=30
        ).read().decode("utf-8").strip()
        tag = tc.split(":")[-1]
        (repo / "lean-toolchain").write_text(tc + "\n", encoding="utf-8")
        lf = (repo / "lakefile.toml").read_text(encoding="utf-8")
        lf = lf.replace('rev = "v4.15.0"', f'rev = "{tag}"')
        (repo / "lakefile.toml").write_text(lf, encoding="utf-8")
        if (repo / "lake-manifest.json").exists():
            (repo / "lake-manifest.json").unlink()
        subprocess.run(["lake", "clean"], cwd=repo, check=True)

    print("[3/3] Fetching precompiled Mathlib4 .olean cache & running `lake build` on all 45 modules...")
    subprocess.run(["lake", "update", "mathlib"], cwd=repo, check=True)
    subprocess.run(["lake", "exe", "cache", "get"], cwd=repo, check=True)
    subprocess.run(["lake", "build"], cwd=repo, check=True)
    print("\n[SUCCESS] All 45 Lean 4 modules (374 theorems, 0 sorry) compiled cleanly!")


if __name__ == "__main__":
    main()
