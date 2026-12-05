#!/usr/bin/env python3
"""
Static Zero-Sorry, Comment-Stripped Theorem, Tactic & Axiom Auditor for All 45 Lean 4 Modules.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "RefusalGeometry"
    expected_modules = [
        "RefusalSignals.lean",
        "BehavioralSignals.lean",
        "Tier3SafeHarbor.lean",
        "Wave3Signals.lean",
        "Wave4Signals.lean",
        "Wave5Signals.lean",
        "Wave6Signals.lean",
        "Wave7Signals.lean",
        "Wave8Signals.lean",
        "Wave9Signals.lean",
        "Wave10AgenticSignals.lean",
        "Wave11AgenticSignals.lean",
        "Wave12AgenticSignals.lean",
        "GlobalRealitySynthesis.lean",
        "Wave13QuadDomainSignals.lean",
        "Wave14QuadDomainSignals.lean",
        "Wave15QuadDomainSignals.lean",
        "Wave16QuadDomainSignals.lean",
        "QuadDomainRealityMaster.lean",
        "Wave17SignalVsCodeTriage.lean",
        "Wave18MultiModalFrontier.lean",
        "Wave19SubspacePassivityProvenance.lean",
        "Wave20QuadDomainSignals.lean",
        "Wave21TopologyQuorumTaint.lean",
        "Wave22QuadDomainSignals.lean",
        "Wave23QuadDomainSignals.lean",
        "Wave24QuadDomainSignals.lean",
        "Wave25QuadDomainSignals.lean",
        "Wave26QuadDomainSignals.lean",
        "Wave27QuadDomainSignals.lean",
        "Wave28QuadDomainSignals.lean",
        "Wave29QuadDomainSignals.lean",
        "Wave30QuadDomainSignals.lean",
        "OmniWatchdog30WaveMaster.lean",
        "Wave31QuadDomainSignals.lean",
        "Wave32QuadDomainSignals.lean",
        "Wave33QuadDomainSignals.lean",
        "Wave34QuadDomainSignals.lean",
        "Wave35QuadDomainSignals.lean",
        "Wave36QuadDomainSignals.lean",
        "Wave37QuadDomainSignals.lean",
        "Wave38QuadDomainSignals.lean",
        "Wave39QuadDomainSignals.lean",
        "Wave40QuadDomainSignals.lean",
        "OmniWatchdog40WaveMaster.lean",
    ]

    total_theorems = 0
    total_lines = 0
    report_modules = []

    for mod_name in expected_modules:
        mod_path = root / mod_name
        if not mod_path.exists():
            sys.exit(f"MISSING LEAN MODULE: {mod_name}")
        raw = mod_path.read_text(encoding="utf-8")
        code_only = strip_lean_comments(raw)

        sorries = len(re.findall(r"\b(sorry|admit)\b", code_only))
        custom_axioms = len(re.findall(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
        theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
        axiom_prints = re.findall(r"^\s*#print\s+axioms\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
        deprecated_div = re.findall(r"\bdiv_lt_div_of_pos_left\b", code_only)
        dummy_binders = re.findall(r"\b(?:let|have)\s+_\s*:=", code_only)
        ns_open = re.findall(r"^\s*namespace\s+([A-Za-z0-9_.]+)", code_only, flags=re.MULTILINE)
        ns_end  = re.findall(r"^\s*end\s+([A-Za-z0-9_.]+)", code_only, flags=re.MULTILINE)

        for o_ch, c_ch in [("(", ")"), ("[", "]"), ("{", "}"), ("⟨", "⟩")]:
            if code_only.count(o_ch) != code_only.count(c_ch):
                sys.exit(f"DELIMITER MISMATCH in {mod_name}: {o_ch} vs {c_ch}")

        if ns_open != ns_end:
            sys.exit(f"NAMESPACE MISMATCH in {mod_name}: {ns_open} vs {ns_end}")
        if sorries > 0 or custom_axioms > 0 or deprecated_div or dummy_binders:
            sys.exit(
                f"AUDIT FAILED in {mod_name}: sorry={sorries}, axiom={custom_axioms}, "
                f"deprecated={deprecated_div}, dummy={dummy_binders}"
            )
        if len(theorems) == 0:
            sys.exit(f"AUDIT FAILED in {mod_name}: zero theorems found")

        lines = len(raw.splitlines())
        total_theorems += len(theorems)
        total_lines += lines
        report_modules.append({
            "module": mod_name,
            "lines": lines,
            "theorems": len(theorems),
            "print_axioms": len(axiom_prints),
            "sorry": sorries,
        })

    summary = {
        "status": "ALL_45_LEAN_MODULES_VERIFIED",
        "total_modules": len(report_modules),
        "total_theorem_declarations": total_theorems,
        "total_lines": total_lines,
        "modules": report_modules,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
