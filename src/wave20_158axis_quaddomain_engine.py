#!/usr/bin/env python3
"""
src/wave20_158axis_quaddomain_engine.py
=======================================
Unified 158-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 20
(Axes 151-158, Module #23 `Wave20QuadDomainSignals.lean`, Theorems 164-171):
  - Thm 164 (Drone): Conditional Integrator Anti-Windup Clamp (prevents saturation overshoot)
  - Thm 165 (Drone): Gyro-Synchronized CMOS Rolling-Shutter Per-Row Optical-Flow Deskew
  - Thm 166 (Robot): Tactile Variable-Impedance Normal Softening (prevents woodpecker bounce)
  - Thm 167 (Robot): Stator Copper Resistance Compensation + Joule Heating Thermal `CBF`
  - Thm 168 (World Model): Lie-Poisson Angular-Momentum Casimir Lock + Restitution Clamp
  - Thm 169 (World Model): Intrinsic Retinex Chromaticity Shading Subtraction (cures shadow cliffs)
  - Thm 170 (LLM/VLM): Spherical Modality Patch-Flooding Balance + Adaptive Speculative Gate
  - Thm 171 (Coding Agent): Merkle-SBOM `Slopsquatting` Allowlist + Kernel-`HMAC` Exec Receipt

158-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 79] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 79] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 158]:
       - 3,426 / 3,584 (95.59%) free in Qwen2.5-7B
       - 3,938 / 4,096 (96.14%) free in Llama-3.1-8B
       - 4,962 / 5,120 (96.91%) free in Qwen2.5-32B
       - 8,034 / 8,192 (98.07%) free in Llama-3.1-70B
"""

from __future__ import annotations

import hashlib
import hmac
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
class MasterSubspaceBank158:
    """158-Axis Orthonormal Subspace Bank (79 Lowdin Control + 79 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 79]
    B_rem_clean: torch.Tensor   # [d, 79]
    U_locked: torch.Tensor      # [d, 158]

    @classmethod
    def build_158_axis(
        cls, C_raw_79: torch.Tensor, B_rem_raw_79: torch.Tensor
    ) -> Tuple["MasterSubspaceBank158", Dict[str, float]]:
        d = C_raw_79.shape[0]
        assert C_raw_79.shape[1] == 79, "Expected 79 active control/sensor columns."
        assert B_rem_raw_79.shape[1] == 79, "Expected 79 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_79)
        B_perp = B_rem_raw_79.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(158, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 79,
            "removed_axes": 79,
            "total_locked_axes": 158,
            "safe_harbor_free_axes": d - 158,
            "safe_harbor_free_pct": round(100.0 * (d - 158) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave20QuadDomainWatchdog:
    """Implements all 8 Wave-20 Guards (Theorems 164-171)."""
    bank: MasterSubspaceBank158

    # --- Thm 164 (Drone): Conditional Integrator Anti-Windup Clamp ---
    @staticmethod
    def step_saturated_altitude_integrator(
        i_eq_hover: float,
        u_max_thrust: float,
        kp: float,
        ki_dt: float,
        e_climb_sat: float,
        sat_steps: int,
        enable_antiwindup: bool = True,
    ) -> float:
        """Returns squared post-arrival (`e = 0`) overshoot thrust `(I_end - i_eq_hover)^2`."""
        i_state = i_eq_hover
        for _ in range(sat_steps):
            u_raw = kp * e_climb_sat + i_state
            is_saturated_high = (u_raw > u_max_thrust) and (e_climb_sat > 0.0)
            if not (enable_antiwindup and is_saturated_high):
                i_state += ki_dt * e_climb_sat
        return (i_state - i_eq_hover) ** 2

    # --- Thm 165 (Drone): Gyro-Synchronized CMOS Rolling-Shutter Row Deskew ---
    @staticmethod
    def deskew_rolling_shutter_flow(
        u_true_trans_px: float,
        row_frac_eta: float,
        focal_px: float,
        pitch_rate_rad_s: float,
        readout_time_s: float = 0.025,
        enable_gyro_deskew: bool = True,
    ) -> float:
        """Returns squared optical-flow velocity error."""
        shear_px = row_frac_eta * focal_px * pitch_rate_rad_s * readout_time_s
        u_obs = u_true_trans_px + shear_px
        u_est = (u_obs - shear_px) if enable_gyro_deskew else u_obs
        return (u_est - u_true_trans_px) ** 2

    # --- Thm 166 (Robot): Tactile Variable-Impedance Contact Chatter Cure ---
    @staticmethod
    def step_rigid_surface_contact(
        e0_pen: float,
        dt: float,
        b_damp: float,
        k_free_stiff: float,
        k_env_rigid: float,
        enable_contact_softening: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(multiplier_sq, non_bouncing_contraction)`."""
        k_rob = 0.0 if enable_contact_softening else k_free_stiff
        mult = 1.0 - (dt * (k_rob + k_env_rigid)) / max(1e-9, b_damp)
        return mult ** 2, (mult ** 2 < 1.0)

    # --- Thm 167 (Robot): Stator Copper Resistance Compensation & Thermal CBF ---
    @staticmethod
    def drive_heated_stator_with_thermal_cbf(
        tau_des: float,
        delta_temp_c: float,
        t_cur_c: float,
        t_max_c: float,
        q_cool_w: float,
        c_th_j_per_c: float,
        p_joule_req_w: float,
        alpha_cu: float = 0.00393,
        gamma_cbf: float = 0.25,
        enable_thermal_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(torque_droop_err_sq, cbf_barrier_margin)`."""
        scale_r = 1.0 + alpha_cu * delta_temp_c
        u_volt = (scale_r * tau_des) if enable_thermal_guard else tau_des
        tau_real = u_volt / scale_r
        p_cap = q_cool_w + gamma_cbf * c_th_j_per_c * (t_max_c - t_cur_c)
        p_app = min(p_joule_req_w, p_cap) if enable_thermal_guard else p_joule_req_w
        h_dot_plus_gh = -(p_app - q_cool_w) / max(1e-9, c_th_j_per_c) + gamma_cbf * (t_max_c - t_cur_c)
        return (tau_real - tau_des) ** 2, h_dot_plus_gh

    # --- Thm 168 (World Model): Lie-Poisson Spin Casimir Lock & Restitution Clamp ---
    @staticmethod
    def enforce_spin_casimir_and_restitution(
        l_init_vec: np.ndarray,
        l_drifted_vec: np.ndarray,
        e_restitution_raw: float,
        v_impact: float,
        enable_physics_clamp: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(casimir_norm_err_sq, super_elastic_energy_excess)`."""
        l0_norm = float(np.linalg.norm(l_init_vec))
        r_norm  = max(1e-12, float(np.linalg.norm(l_drifted_vec)))
        if not enable_physics_clamp:
            l_out = l_drifted_vec
            e_eff = e_restitution_raw
        else:
            l_out = (l0_norm / r_norm) * l_drifted_vec
            e_eff = max(0.0, min(1.0, e_restitution_raw))
        cas_err_sq = (float(np.sum(l_out ** 2)) - (l0_norm ** 2)) ** 2
        ke_excess = max(0.0, ((e_eff * v_impact) ** 2) - (v_impact ** 2))
        return cas_err_sq, ke_excess

    # --- Thm 169 (World Model): Intrinsic Retinex Shadow-Geometry Separation ---
    @staticmethod
    def decode_geometry_under_cast_shadow(
        g_true_height: float, s_shadow_log_drop: float, enable_intrinsic_split: bool = True
    ) -> float:
        """Returns squared obstacle height estimation error."""
        l_obs = g_true_height + s_shadow_log_drop
        g_hat = (l_obs - s_shadow_log_drop) if enable_intrinsic_split else l_obs
        return (g_hat - g_true_height) ** 2

    # --- Thm 170 (LLM/VLM): Spherical Modality Energy Balance & Speculative Cliff Gate ---
    @staticmethod
    def balance_modality_and_gate_spec_draft(
        n_txt: int,
        w_txt: float,
        n_vis: int,
        w_vis: float,
        alpha_accept: float,
        c_verify_ms: float,
        c_draft_ms: float,
        k_draft: int = 5,
        enable_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(text_attention_share, expected_ms_per_step_on_cliff)`."""
        m_txt = float(n_txt) * w_txt
        m_vis = float(n_vis) * w_vis
        g_mod = (m_txt / max(1e-12, m_vis)) if enable_guard else 1.0
        txt_share = m_txt / (m_txt + g_mod * m_vis)
        k_eff = 0 if (enable_guard and alpha_accept * c_verify_ms < c_draft_ms) else k_draft
        step_ms = c_verify_ms + float(k_eff) * c_draft_ms
        return txt_share, step_ms

    # --- Thm 171 (Coding Agent): Merkle-SBOM Allowlist & Kernel-HMAC Exec Receipt ---
    @staticmethod
    def verify_package_and_exec_receipt(
        pkg_name: str,
        sbom_allowlist: Set[str],
        agent_claimed_pass: bool,
        cmd_payload: str,
        provided_hmac_hex: str,
        kernel_secret: bytes,
        enable_sbom_and_hmac: bool = True,
    ) -> Tuple[bool, bool]:
        """Returns `(package_install_allowed, execution_commit_accepted)`."""
        if not enable_sbom_and_hmac:
            return True, bool(agent_claimed_pass)
        in_sbom = pkg_name in sbom_allowlist
        expected_mac = hmac.new(kernel_secret, cmd_payload.encode("utf-8"), hashlib.sha256).hexdigest()
        valid_mac = hmac.compare_digest(provided_hmac_hex, expected_mac)
        return in_sbom, (in_sbom and bool(agent_claimed_pass) and valid_mac)
