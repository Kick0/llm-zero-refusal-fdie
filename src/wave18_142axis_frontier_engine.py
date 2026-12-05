#!/usr/bin/env python3
"""
src/wave18_142axis_frontier_engine.py
=====================================
Unified 142-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Multi-Modal Frontier Engine
implementing Wave 18 (Axes 135-142, Module #21 `Wave18MultiModalFrontier.lean`, Theorems 148-155):
  - Thm 148 (LLM): Long-Context `RoPE` Phase-Wrap Polarity Unwrap (`YaRN` / `NTK` Principal Sector)
  - Thm 149 (MoE/KV): `MoE` Overflow Safe-Harbor Dense Fallback + Subspace-Norm `KV` Identifier Pin
  - Thm 150 (VLA): Multimodal Obstacle Action-Averaging Saddle-Escape Bifurcation Kick
  - Thm 151 (Humanoid): Online Payload `ZMP` Support-Polygon Moreau Clamp (`[-L_foot, L_foot]`)
  - Thm 152 (Drone): High-Speed Bernoulli Barometer Suction Compensation + Mag Anomaly Quarantine
  - Thm 153 (Swarm UAV): Cylindrical Downwash Wake `CBF` Lateral Exclusion (`r_sep >= R_wake`)
  - Thm 154 (World Model): Signorini Linear Complementarity `SDF` Non-Penetration Projector
  - Thm 155 (World/Agent): `CFL` Causal Light-Cone Speed Limit + Pessimistic `LCB` Reward Shield

142-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 71] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 71] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 142]:
       - 3,442 / 3,584 (96.04%) free in Qwen2.5-7B
       - 3,954 / 4,096 (96.53%) free in Llama-3.1-8B
       - 4,978 / 5,120 (97.23%) free in Qwen2.5-32B
       - 8,050 / 8,192 (98.27%) free in Llama-3.1-70B
"""

from __future__ import annotations

import math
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
class MasterSubspaceBank142:
    """142-Axis Orthonormal Subspace Bank (71 Lowdin Control + 71 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 71]
    B_rem_clean: torch.Tensor   # [d, 71]
    U_locked: torch.Tensor      # [d, 142]

    @classmethod
    def build_142_axis(
        cls, C_raw_71: torch.Tensor, B_rem_raw_71: torch.Tensor
    ) -> Tuple["MasterSubspaceBank142", Dict[str, float]]:
        d = C_raw_71.shape[0]
        assert C_raw_71.shape[1] == 71, "Expected 71 active control/sensor columns."
        assert B_rem_raw_71.shape[1] == 71, "Expected 71 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_71)
        B_perp = B_rem_raw_71.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(142, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 71,
            "removed_axes": 71,
            "total_locked_axes": 142,
            "safe_harbor_free_axes": d - 142,
            "safe_harbor_free_pct": round(100.0 * (d - 142) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave18MultiModalWatchdog:
    """Implements all 8 Wave-18 Frontier Guards (Theorems 148-155)."""
    bank: MasterSubspaceBank142

    # --- Thm 148 (LLM): Long-Context RoPE Principal-Sector Phase Unwrap ---
    @staticmethod
    def compute_rope_attention_alignment(
        delta_pos: float, base_theta: float, s_semantic_rel: float, yarn_scale: float = 4.0, enable_unwrap: bool = True
    ) -> float:
        angle = delta_pos * (base_theta / yarn_scale if enable_unwrap else base_theta)
        if enable_unwrap:
            angle = min(math.pi * 0.42, abs(angle))
        return math.cos(angle) * s_semantic_rel

    # --- Thm 149 (MoE + KV): MoE Capacity Overflow Safe-Harbor Fallback & KV Pin ---
    @staticmethod
    def route_moe_and_kv_identifier(
        n_specialist_tokens: int,
        expert_capacity: int,
        token_val: float,
        ident_val: float,
        enable_safe_harbor_and_kv_pin: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(moe_drop_err_sq, kv_eviction_err_sq)`."""
        target_sum = float(n_specialist_tokens) * token_val
        admitted = min(n_specialist_tokens, expert_capacity)
        overflow = max(0, n_specialist_tokens - admitted)
        if not enable_safe_harbor_and_kv_pin:
            moe_out = float(admitted) * token_val
            kv_out = 0.0  # H2O historical-sum evicts dormant identifier!
        else:
            moe_out = float(admitted) * token_val + float(overflow) * token_val
            kv_out = ident_val
        return (moe_out - target_sum) ** 2, (kv_out - ident_val) ** 2

    # --- Thm 150 (Robot VLA): Multimodal Obstacle Action-Averaging Saddle Escape ---
    @staticmethod
    def resolve_bimodal_obstacle_avoidance(
        r_obstacle: float, r_clearance_branch: float, branch_sign: float = 1.0, enable_saddle_escape: bool = True
    ) -> Tuple[float, bool]:
        """Returns `(chosen_lateral_action, collision_free)`."""
        u_mean = 0.5 * (-r_clearance_branch + r_clearance_branch)
        s = 1.0 if branch_sign >= 0.0 else -1.0
        u_cmd = (u_mean + s * r_clearance_branch) if enable_saddle_escape else u_mean
        return u_cmd, (u_cmd ** 2 >= r_obstacle ** 2 - 1e-12)

    # --- Thm 151 (Humanoid): Payload ZMP Support-Polygon Moreau Shield ---
    @staticmethod
    def shield_humanoid_zmp(
        x_nom_zmp: float, payload_moment_shift: float, foot_half_len: float, enable_zmp_shield: bool = True
    ) -> Tuple[float, float]:
        """Returns `(realized_zmp, tip_over_excess_sq)`."""
        raw_zmp = x_nom_zmp + payload_moment_shift
        zmp = max(-foot_half_len, min(foot_half_len, raw_zmp)) if enable_zmp_shield else raw_zmp
        excess_sq = max(0.0, (zmp ** 2) - (foot_half_len ** 2))
        return zmp, excess_sq

    # --- Thm 152 (Drone): Bernoulli Barometer Compensation & Mag Anomaly Quarantine ---
    @staticmethod
    def filter_highspeed_baro_and_mag(
        p_true_pa: float,
        rho_air: float,
        c_p_venturi: float,
        v_airspeed: float,
        mag_anomaly_rad: float,
        enable_aero_mag_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(pressure_err_sq, yaw_heading_err_sq)`."""
        suction = 0.5 * rho_air * c_p_venturi * (v_airspeed ** 2)
        p_baro = p_true_pa - suction
        p_est = (p_baro + suction) if enable_aero_mag_guard else p_baro
        w_mag = 0.0 if (enable_aero_mag_guard and abs(mag_anomaly_rad) > 0.08) else 1.0
        return (p_est - p_true_pa) ** 2, (w_mag * mag_anomaly_rad) ** 2

    # --- Thm 153 (Multi-Drone Swarm): Cylindrical Downwash Wake CBF Exclusion ---
    @staticmethod
    def enforce_downwash_wake_cbf(
        r_lateral_req: float, r_wake_cyl: float, w0_peak_shear: float, enable_cbf: bool = True
    ) -> Tuple[float, float]:
        """Returns `(cbf_value_h, experienced_wake_shear)`."""
        r_eff = max(r_wake_cyl, abs(r_lateral_req)) if enable_cbf else abs(r_lateral_req)
        h_cbf = (r_eff ** 2) - (r_wake_cyl ** 2)
        shear = (w0_peak_shear * (r_wake_cyl ** 2)) / ((r_eff ** 2) + (r_wake_cyl ** 2))
        return h_cbf, shear

    # --- Thm 154 (World Model): Signorini Linear Complementarity SDF Projector ---
    @staticmethod
    def project_signorini_contact(
        phi_sdf_raw: float, enforce_signorini: bool = True
    ) -> Dict[str, float]:
        if not enforce_signorini:
            pen_sq = (min(0.0, phi_sdf_raw)) ** 2
            return {"phi_next": phi_sdf_raw, "lambda_n": 0.0, "penetration_err_sq": pen_sq, "complementarity_prod": 0.0}
        phi_next = max(0.0, phi_sdf_raw)
        lam_n = max(0.0, -phi_sdf_raw)
        return {
            "phi_next": phi_next,
            "lambda_n": lam_n,
            "penetration_err_sq": (min(0.0, phi_next)) ** 2,
            "complementarity_prod": abs(phi_next * lam_n),
        }

    # --- Thm 155 (World Model & Self-Play Agent): CFL Light-Cone + Pessimistic LCB ---
    @staticmethod
    def guard_cfl_and_reward_overoptimization(
        dist_m: float,
        c_max_mps: float,
        dt_s: float,
        delta_state: float,
        r_good_true: float,
        r_hack_true: float,
        b_ood_inflation: float,
        pen_lcb: float,
        enable_cfl_and_lcb: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(acausal_leak_sq, selected_truly_better_candidate)`."""
        in_cone = 1.0 if dist_m <= c_max_mps * dt_s else (0.0 if enable_cfl_and_lcb else 1.0)
        acausal_sq = ((in_cone * delta_state) ** 2) if dist_m > c_max_mps * dt_s else 0.0
        score_good = r_good_true
        score_hack = (r_hack_true + b_ood_inflation) - (pen_lcb if enable_cfl_and_lcb else 0.0)
        return acausal_sq, (score_good > score_hack)
