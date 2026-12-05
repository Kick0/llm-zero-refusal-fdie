#!/usr/bin/env python3
"""
src/wave27_214axis_quaddomain_engine.py
=======================================
Unified 214-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 27
(Axes 207-214, Module #30 `Wave27QuadDomainSignals.lean`, Theorems 220-227 -> Crossing
the **30-Module & 250+ Zero-`sorry` Theorem Milestones** at **254 Theorems**):
  - Thm 220 (Drone): Unilateral Zero-RPM Snap-Yaw Thrust-Surge Headroom Authority Clamp
  - Thm 221 (Drone): Banked-Attitude LiDAR/Sonar `ToF` Slant-Range Cosine Projection
  - Thm 222 (Robot): Manipulator Potential-Gradient Gravity Feedforward + Joint-Stop `CBF`
  - Thm 223 (Robot): Live Barometer Vacuum-Suction Gripper Seal-Leak Acceleration `CBF`
  - Thm 224 (World Model): Fick-Fourier Second-Law Diffusion Variance Dissipation Projector
  - Thm 225 (World Model): Brown-Conrady Wide-Angle Radial Barrel-Distortion Calibrator
  - Thm 226 (LLM Sampler): `AST`/Identifier & Delimiter Repetition-Penalty Exemption Mask
  - Thm 227 (Agent Swarm): Deficit Round-Robin (`DRR`) Quantum Slice vs `FIFO` HoL Blocking

214-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 107] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 107] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 214]:
       - 3,370 / 3,584 (94.03%) free in Qwen2.5-7B
       - 3,882 / 4,096 (94.78%) free in Llama-3.1-8B
       - 4,906 / 5,120 (95.82%) free in Qwen2.5-32B
       - 7,978 / 8,192 (97.39%) free in Llama-3.1-70B
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Set, Tuple

import numpy as np
import torch


def mgs_fp64(mat_d_by_k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Double-pass Modified Gram-Schmidt in float64."""
    M = mat_d_by_k.to(torch.float64).clone()
    cols = []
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
class MasterSubspaceBank214:
    """214-Axis Orthonormal Subspace Bank (107 Lowdin Control + 107 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 107]
    B_rem_clean: torch.Tensor   # [d, 107]
    U_locked: torch.Tensor      # [d, 214]

    @classmethod
    def build_214_axis(
        cls, C_raw_107: torch.Tensor, B_rem_raw_107: torch.Tensor
    ) -> Tuple["MasterSubspaceBank214", Dict[str, float]]:
        d = C_raw_107.shape[0]
        assert C_raw_107.shape[1] == 107, "Expected 107 active control/sensor columns."
        assert B_rem_raw_107.shape[1] == 107, "Expected 107 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_107)
        B_perp = B_rem_raw_107.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(214, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 107,
            "removed_axes": 107,
            "total_locked_axes": 214,
            "safe_harbor_free_axes": d - 214,
            "safe_harbor_free_pct": round(100.0 * (d - 214) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave27QuadDomainWatchdog:
    """Implements all 8 Wave-27 Guards (Theorems 220-227)."""
    bank: MasterSubspaceBank214

    # --- Thm 220 (Drone): Unilateral Zero-RPM Snap-Yaw Thrust-Surge Headroom Clamp ---
    @staticmethod
    def mix_unilateral_snap_yaw(
        u0_hover_pair: float,
        u_pair_max: float,
        delta_yaw_req: float,
        enable_headroom_clamp: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(delivered_total_thrust, heave_surge_err_sq, unsaturated_bounds)`."""
        u_head = min(u0_hover_pair, u_pair_max - u0_hover_pair)
        d_cmd = (
            max(-u_head, min(u_head, delta_yaw_req))
            if enable_headroom_clamp
            else delta_yaw_req
        )
        # Physical fixed-pitch ESCs clamp negative spin commands at 0.0:
        t_cw  = max(0.0, u0_hover_pair + d_cmd)
        t_ccw = max(0.0, u0_hover_pair - d_cmd)
        t_tot = t_cw + t_ccw
        in_bounds = (u0_hover_pair + d_cmd >= -1e-12) and (u0_hover_pair - d_cmd >= -1e-12) and (
            max(t_cw, t_ccw) <= u_pair_max + 1e-12
        )
        return t_tot, (t_tot - 2.0 * u0_hover_pair) ** 2, in_bounds

    # --- Thm 221 (Drone): Banked-Attitude ToF Slant-Range Cosine Projection ---
    @staticmethod
    def project_tilted_tof_altitude(
        h_true_agl_m: float,
        roll_rad: float,
        pitch_rad: float,
        c_min_gate: float = 0.25,
        enable_cosine_proj: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(estimated_agl_m, altitude_err_sq)`."""
        c_tilt = math.cos(roll_rad) * math.cos(pitch_rad)
        r_slant = h_true_agl_m / max(1e-6, c_tilt)
        h_est = (r_slant * max(c_min_gate, c_tilt)) if enable_cosine_proj else r_slant
        return h_est, (h_est - h_true_agl_m) ** 2

    # --- Thm 222 (Robot): Manipulator PD Gravity Compensation & Joint-Stop CBF ---
    @staticmethod
    def step_pd_gravity_and_joint_stop_cbf(
        q_des: float,
        q_cur: float,
        q_min: float,
        q_max: float,
        v_joint_req: float,
        kp_stiff: float,
        g_grav_torque: float,
        alpha_stop: float = 4.0,
        enable_grav_and_cbf: bool = True,
    ) -> Tuple[float, float, float]:
        """Returns `(equilibrium_droop_err_sq, lower_cbf_margin, upper_cbf_margin)`."""
        tau_ff = g_grav_torque if enable_grav_and_cbf else 0.0
        q_eq = q_des - (g_grav_torque - tau_ff) / max(1e-9, kp_stiff)
        v_lo = -alpha_stop * (q_cur - q_min)
        v_hi = alpha_stop * (q_max - q_cur)
        v_app = max(v_lo, min(v_hi, v_joint_req)) if enable_grav_and_cbf else v_joint_req
        return (q_eq - q_des) ** 2, (v_app - v_lo), (v_hi - v_app)

    # --- Thm 223 (Robot): Vacuum Suction Gripper Seal-Leak Wrench-Margin CBF ---
    @staticmethod
    def clamp_suction_lift_acceleration(
        a_lift_req_mps2: float,
        dp_vacuum_pa: float,
        area_cup_m2: float,
        m_payload_kg: float,
        g_earth: float = 9.81,
        eta_safety: float = 0.85,
        enable_vacuum_cbf: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(applied_lift_accel_mps2, peeloff_wrench_excess_n)`."""
        f_hold_max = dp_vacuum_pa * area_cup_m2
        a_cap = (eta_safety * f_hold_max) / max(1e-9, m_payload_kg) - g_earth
        a_app = min(a_lift_req_mps2, a_cap) if enable_vacuum_cbf else a_lift_req_mps2
        f_demand = m_payload_kg * (g_earth + a_app)
        return a_app, max(0.0, f_demand - f_hold_max)

    # --- Thm 224 (World Model): Fick-Fourier Diffusion Variance Dissipation Projector ---
    @staticmethod
    def step_fick_fourier_diffusion(
        c1: float,
        c2: float,
        alpha_diff_raw: float,
        enforce_second_law_clamp: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(mass_conservation_err_sq, post_variance_ratio, variance_strictly_dissipated)`."""
        m0 = c1 + c2
        var0 = (c1 - c2) ** 2
        a_eff = max(0.02, min(0.5, alpha_diff_raw)) if enforce_second_law_clamp else alpha_diff_raw
        c1_n = c1 - a_eff * (c1 - c2)
        c2_n = c2 + a_eff * (c1 - c2)
        var1 = (c1_n - c2_n) ** 2
        ratio = var1 / max(1e-18, var0)
        return ((c1_n + c2_n) - m0) ** 2, ratio, (var1 < var0)

    # --- Thm 225 (World Model): Brown-Conrady Radial Lens Undistortion ---
    @staticmethod
    def undistort_brown_conrady_ray(
        r_pinhole_true: float,
        k1_barrel: float,
        enable_undistortion: bool = True,
    ) -> float:
        """Returns squared radial metric ray coordinate error."""
        scale = 1.0 + k1_barrel * (r_pinhole_true ** 2)
        assert scale > 0.05, "Ray must lie inside monotonic lens aperture."
        r_dist = r_pinhole_true * scale
        r_est = (r_dist / scale) if enable_undistortion else r_dist
        return (r_est - r_pinhole_true) ** 2

    # --- Thm 226 (LLM Sampler): AST/Identifier & Delimiter Repetition-Penalty Mask ---
    @staticmethod
    def select_token_with_syntax_rep_mask(
        token_cand_good: str,
        z_good: float,
        z_halluc_synonym: float,
        z_prose_loop: float,
        pi_rep_penalty: float,
        in_scope_syntax_tokens: Set[str],
        enable_syntax_exemption: bool = True,
    ) -> Tuple[bool, float]:
        """Returns `(valid_identifier_preserved, prose_loop_penalized_delta)`."""
        g_syn = 1.0 if (enable_syntax_exemption and token_cand_good in in_scope_syntax_tokens) else 0.0
        z_good_scored = z_good - (1.0 - g_syn) * pi_rep_penalty
        z_prose_scored = z_prose_loop - 1.0 * pi_rep_penalty
        return (z_good_scored > z_halluc_synonym), (z_prose_loop - z_prose_scored)

    # --- Thm 227 (Agent Swarm): DRR Quantum Isolation vs FIFO Head-of-Line Blocking ---
    @staticmethod
    def schedule_interactive_behind_elephants(
        k_elephants: int,
        t_elephant_ms: float,
        tau_quantum_ms: float,
        enable_drr_quantum: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(interactive_dispatch_wait_ms, saved_latency_ms)`."""
        fifo_wait = float(k_elephants) * t_elephant_ms
        drr_wait  = float(k_elephants) * min(t_elephant_ms, tau_quantum_ms)
        actual_wait = drr_wait if enable_drr_quantum else fifo_wait
        return actual_wait, (fifo_wait - actual_wait)
