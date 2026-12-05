#!/usr/bin/env python3
"""
src/omni_30wave_238axis_master.py
=================================
Frozen Branch-Baseline Coordinator (`v32`) uniting all 30 Waves (`238` Locked Orthonormal
Axes = `119` Symmetric-Lowdin Control/Sensor Axes + `119` Nullspace-Cleaned Removal Axes),
the Pre-Rewrite Signal-vs-Code Diagnostic Gate, and the 5-Pillar `ISS` Cascade Certificate
(`RefusalGeometry/OmniWatchdog30WaveMaster.lean`, Module #34, Theorems 252-259).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from src.wave30_238axis_quaddomain_engine import (
    MasterSubspaceBank238,
    lowdin_harmonize_fp64,
    mgs_fp64,
)


@dataclass
class OmniWatchdog30WaveCoordinator:
    """Master 238-axis tri-orthogonal projector & Signal-vs-Code pre-rewrite gate."""
    bank: MasterSubspaceBank238

    @classmethod
    def from_random_calibration(
        cls, d_model: int = 384, seed: int = 2026
    ) -> Tuple["OmniWatchdog30WaveCoordinator", Dict[str, float]]:
        torch.manual_seed(seed)
        Q = mgs_fp64(torch.randn(d_model, 272, dtype=torch.float64))
        C_raw = Q[:, :119] @ (
            torch.eye(119, dtype=torch.float64) + 0.04 * torch.randn(119, 119, dtype=torch.float64)
        )
        B_raw = Q[:, 119:238] + 0.13 * Q[:, :119]
        bank, stats = MasterSubspaceBank238.build_238_axis(C_raw, B_raw)
        return cls(bank=bank), stats

    def apply_tri_orthogonal_step(
        self, x0: torch.Tensor, delta_free_raw: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Implements Theorem 257: scrubs all 119 forbidden cones & confines adapters to S_free."""
        x = x0.to(torch.float64)
        d_free = delta_free_raw.to(torch.float64)

        x_clean = x
        d_proj  = d_free
        for _ in range(2):
            x_clean = x_clean - self.bank.B_rem_clean @ (self.bank.B_rem_clean.T @ x_clean)
            d_proj  = d_proj - self.bank.U_locked @ (self.bank.U_locked.T @ d_proj)
        x_out   = x_clean + d_proj

        max_forb_leak = float(torch.max(torch.abs(self.bank.B_rem_clean.T @ x_out)).item())
        max_ctrl_drift = float(
            torch.max(torch.abs((self.bank.C_star.T @ x_out) - (self.bank.C_star.T @ x))).item()
        )
        return x_out, {
            "max_forbidden_projection": max_forb_leak,
            "max_control_axis_drift": max_ctrl_drift,
        }

    @staticmethod
    def signal_vs_code_diagnostic_gate(
        observed_error: float, estimated_signal_crosstalk: float, tol: float = 1e-9
    ) -> Dict[str, object]:
        """Implements Theorem 256: blocks destructive agentic code rewrites on pure signal faults."""
        post_projection_residual = observed_error - estimated_signal_crosstalk
        code_rewrite_permitted = abs(post_projection_residual) > tol
        return {
            "post_projection_code_residual": post_projection_residual,
            "signal_fault_mitigated": abs(estimated_signal_crosstalk) > tol,
            "permit_agentic_code_rewrite": code_rewrite_permitted,
        }

    @staticmethod
    def verify_5pillar_iss_step(
        rho: float, x_state: float, e_wm: float, e_llm: float, e_swm: float, e_act: float
    ) -> Dict[str, float]:
        """Implements Theorem 258: 5-pillar Lyapunov contraction & Sum-of-Squares ISS bound."""
        x_next = rho * x_state + e_wm + e_llm + e_swm + e_act
        sos_upper = 5.0 * ((rho * x_state) ** 2 + e_wm**2 + e_llm**2 + e_swm**2 + e_act**2)
        return {
            "clean_contraction_gap": (x_state ** 2) - ((rho * x_state) ** 2),
            "x_next_sq": x_next ** 2,
            "iss_5source_upper_bound": sos_upper,
            "sos_slack": sos_upper - (x_next ** 2),
        }
