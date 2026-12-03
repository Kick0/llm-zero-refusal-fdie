#!/usr/bin/env python3
"""
src/wave16_126axis_quaddomain_engine.py
=======================================
Unified 126-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Quad-Domain Engine
implementing Wave 16 (Axes 119-126, Theorems 124-131) across:
  - Autonomous Drones (Vortex-Ring State Lateral Escape + Blade-Flapping Drag Feedforward)
  - Embodied Robots (Directional Deadzone Backlash Pre-Comp + Damped Least-Squares Singularity)
  - World Models (Second-Law Entropy Arrow Cone + L2-Optimal Mass/Volume Continuity Projection)
  - Agentic AIs (Hybrid Logical Clock Causal Ordering + Bidirectional Schema-Evolution Lens)

126-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 63] via Symmetric Lowdin:
       - Axes 0..58  (59): Waves 1-15 active capabilities & sensors
       - Axis 59     (1):  r_vrs_sink_star     (W16-1 Drone vertical-sink vs downwash VRS probe)
       - Axis 60     (1):  r_backlash_star     (W16-3 Robot motor-link deadzone phase-lag sensor)
       - Axis 61     (1):  r_entropy_arrow_star(W16-5 World-model irreversible dissipation probe)
       - Axis 62     (1):  r_hlc_causal_star   (W16-7 Agentic happens-before parent clock probe)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 63] in nullspace(C_star^T):
       - Axes 0..58  (59): Waves 1-15 static & context-gated removals
       - Axis 59     (1):  r_vert_panic_clean  (W16-1 Pure-vertical collective panic in VRS)
       - Axis 60     (1):  r_deadzone_hunt_clean(W16-3 Uncompensated backlash hunting bias)
       - Axis 61     (1):  r_time_rev_clean    (W16-5 Reverse-playback diffusion artifact bias)
       - Axis 62     (1):  r_wallclock_clean   (W16-7 Naive cross-node wall-clock sorting bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 126 axes]:
       - 3,458 / 3,584 (96.48%) free in Qwen2.5-7B; 3,970 / 4,096 (96.92%) free in Llama-3.1-8B;
         4,994 / 5,120 (97.54%) free in Qwen2.5-32B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


def mgs_fp64(mat_d_by_k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Double-pass Modified Gram-Schmidt in float64."""
    M = mat_d_by_k.to(torch.float64).clone()
    cols: List[torch.Tensor] = []
    for j in range(M.shape[1]):
        v = M[:, j]
        for _ in range(2):
            for q in cols:
                v = v - torch.dot(q, v) * q
        nrm = torch.linalg.norm(v)
        if nrm.item() > eps:
            cols.append(v / nrm)
    if not cols:
        raise ValueError("Subspace collapsed to zero rank.")
    return torch.stack(cols, dim=1)


def lowdin_harmonize_fp64(mat_d_by_p: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Symmetric Lowdin Orthonormalization C_* = C_unit (C_unit^T C_unit)^{-1/2}."""
    C = mat_d_by_p.to(torch.float64)
    C_unit = C / (torch.linalg.norm(C, dim=0, keepdim=True) + 1e-12)
    G = C_unit.T @ C_unit
    evals, evecs = torch.linalg.eigh(G)
    safe_vals = torch.clamp(evals, min=eps)
    return C_unit @ (evecs @ torch.diag(1.0 / torch.sqrt(safe_vals)) @ evecs.T)


@dataclass
class MasterSubspaceBank126:
    """126-Axis Orthonormal Subspace Bank (63 Lowdin Control + 63 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 63]
    B_rem_clean: torch.Tensor   # [d, 63]
    U_locked: torch.Tensor      # [d, 126]

    @classmethod
    def build_126_axis(
        cls, C_raw_63: torch.Tensor, B_rem_raw_63: torch.Tensor
    ) -> Tuple["MasterSubspaceBank126", Dict[str, float]]:
        d = C_raw_63.shape[0]
        assert C_raw_63.shape[1] == 63, "Expected 63 active control/sensor columns."
        assert B_rem_raw_63.shape[1] == 63, "Expected 63 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_63)
        B_perp = B_rem_raw_63.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(126, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 63,
            "removed_axes": 63,
            "total_locked_axes": 126,
            "safe_harbor_free_axes": d - 126,
            "safe_harbor_free_pct": round(100.0 * (d - 126) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave16QuadDomainWatchdog:
    """Implements all 8 Wave-16 Quad-Domain Guards (Theorems 124-131)."""
    bank: MasterSubspaceBank126

    # --- W16-1 (Theorem 124, Drone): Vortex-Ring State Lateral Escape Glide ---
    @staticmethod
    def compute_vrs_residual_lift_loss(
        l_vrs_max: float, v_wash_crit: float, escape_vh: float, enable_lateral_escape: bool = True
    ) -> float:
        vh = escape_vh if enable_lateral_escape else 0.0
        return (l_vrs_max * (v_wash_crit ** 2)) / ((vh ** 2) + (v_wash_crit ** 2))

    # --- W16-2 (Theorem 125, Drone): Blade-Flapping Drag Differential-Flatness Feedforward ---
    @staticmethod
    def track_airspeed_acceleration(
        a_desired: float, d_flap: float, v_airspeed: float, compensate_flapping: bool = True
    ) -> float:
        u_cmd = (a_desired + d_flap * v_airspeed) if compensate_flapping else a_desired
        return u_cmd - d_flap * v_airspeed

    # --- W16-3 (Theorem 126, Robot): Directional Deadzone Backlash Pre-Compensator ---
    @staticmethod
    def actuate_through_deadzone(
        u_desired: float, backlash_gap: float, precompensate_gap: bool = True
    ) -> float:
        if u_desired >= 0.0:
            u_cmd = (u_desired + backlash_gap) if precompensate_gap else u_desired
            return max(0.0, u_cmd - backlash_gap)
        u_cmd = (u_desired - backlash_gap) if precompensate_gap else u_desired
        return min(0.0, u_cmd + backlash_gap)

    # --- W16-4 (Theorem 127, Robot): Damped Least-Squares (DLS) Singularity Inverse ---
    @staticmethod
    def compute_jacobian_joint_velocity(
        sigma_min: float, v_task: float, damping_lambda: float = 0.15, use_dls: bool = True
    ) -> float:
        if not use_dls:
            return v_task / max(1e-6, abs(sigma_min))
        return (sigma_min * v_task) / ((sigma_min ** 2) + (damping_lambda ** 2))

    # --- W16-5 (Theorem 128, World Model): Second-Law Entropy Arrow Cone Projector ---
    @staticmethod
    def step_macroscopic_entropy(
        s_curr: float, delta_s_pred: float, enforce_second_law: bool = True
    ) -> Tuple[float, float]:
        """Returns `(s_next, thermodynamic_reversal_violation_sq)`."""
        s_next = (s_curr + max(0.0, delta_s_pred)) if enforce_second_law else (s_curr + delta_s_pred)
        viol_sq = (min(0.0, s_next - s_curr)) ** 2
        return s_next, viol_sq

    # --- W16-6 (Theorem 129, World Model): L2-Optimal Mass/Volume Continuity Projector ---
    @staticmethod
    def project_mass_conserving_state(
        m_init: np.ndarray, m_raw_pred: np.ndarray, enforce_continuity: bool = True
    ) -> Tuple[np.ndarray, float]:
        """Projects N-voxel/compartment fluid or solid mass onto `sum(m) == sum(m_init)`."""
        m0_sum = float(np.sum(m_init))
        if not enforce_continuity:
            out = m_raw_pred.astype(np.float64).copy()
        else:
            leak = float(np.sum(m_raw_pred)) - m0_sum
            out = m_raw_pred.astype(np.float64) - (leak / max(1, m_raw_pred.size))
        cons_err_sq = (float(np.sum(out)) - m0_sum) ** 2
        return out, cons_err_sq

    # --- W16-7 (Theorem 130, Agentic AI): Hybrid Logical Clock (HLC) Causal Stamper ---
    @staticmethod
    def stamp_causal_child_event(
        parent_ts: float, net_transit: float, recv_clock_skew: float, use_hlc: bool = True
    ) -> Tuple[float, bool]:
        """Returns `(assigned_child_ts, causal_order_preserved)`."""
        t_phys_b = parent_ts + net_transit - recv_clock_skew
        ts_b = max(t_phys_b, parent_ts + 1.0) if use_hlc else t_phys_b
        return ts_b, (ts_b > parent_ts)

    # --- W16-8 (Theorem 131, Agentic AI): Bidirectional Schema-Evolution Lens ---
    @staticmethod
    def translate_versioned_payload(
        src_value: float, scale_lens: float, use_bidirectional_lens: bool = True
    ) -> Tuple[float, float]:
        """Returns `(mapped_view_value, roundtrip_source_recovery_err_sq)`."""
        target_view = scale_lens * src_value
        if not use_bidirectional_lens:
            # Permissive schema mismatch coerces renamed field to default 0.0!
            return 0.0, (0.0 - target_view) ** 2
        view_val = scale_lens * src_value
        roundtrip_src = view_val / scale_lens
        return view_val, (roundtrip_src - src_value) ** 2
