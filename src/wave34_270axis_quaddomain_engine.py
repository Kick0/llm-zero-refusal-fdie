#!/usr/bin/env python3
"""
src/wave34_270axis_quaddomain_engine.py
=======================================
Unified 270-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 34
(Axes 263-270, Module #38 `Wave34QuadDomainSignals.lean`, Theorems 284-291 -> **318 Total
Zero-`sorry` Lean 4 Theorems** across **38 Modules**):
  - Thm 284 (Drone): MEMS Gyroscope Linear-`g` Acceleration Sensitivity Feedforward
  - Thm 285 (Drone): Forward-Flight Propeller Axial-Inflow Advance-Ratio `RPM^2` Boost
  - Thm 286 (Robot): Regenerative Braking DC-Bus Overvoltage Shunt & Current `CBF`
  - Thm 287 (Robot): Lead-Screw / Worm-Gear Reverse Self-Locking Quadrant Drive
  - Thm 288 (World Model): Wavelength-Selective Rayleigh/Underwater Color-Cast Inversion
  - Thm 289 (World Model): Shallow-Water Dry-Bed Depth Positivity & Celerity Projector
  - Thm 290 (LLM MoE): Zero-Mean `MoE` Router Logit `Z-Loss` Drift Centering
  - Thm 291 (Agent Swarm): Commutative Sharded Aggregation vs Amdahl/USL Merge Collapse

270-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 135] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 135] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 270]:
       - 3,314 / 3,584 (92.47%) free in Qwen2.5-7B
       - 3,826 / 4,096 (93.41%) free in Llama-3.1-8B
       - 4,850 / 5,120 (94.73%) free in Qwen2.5-32B
       - 7,922 / 8,192 (96.70%) free in Llama-3.1-70B
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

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
class MasterSubspaceBank270:
    """270-Axis Orthonormal Subspace Bank (135 Lowdin Control + 135 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 135]
    B_rem_clean: torch.Tensor   # [d, 135]
    U_locked: torch.Tensor      # [d, 270]

    @classmethod
    def build_270_axis(
        cls, C_raw_135: torch.Tensor, B_rem_135: torch.Tensor
    ) -> Tuple["MasterSubspaceBank270", Dict[str, float]]:
        d = C_raw_135.shape[0]
        assert d > 270, "Model dimension d must exceed 270 locked axes."
        assert C_raw_135.shape[1] == 135, "Expected 135 active control/sensor columns."
        assert B_rem_135.shape[1] == 135, "Expected 135 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_135)
        B_perp = B_rem_135.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(270, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 135,
            "removed_axes": 135,
            "total_locked_axes": 270,
            "safe_harbor_free_axes": d - 270,
            "safe_harbor_free_pct": round(100.0 * (d - 270) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave34QuadDomainWatchdog:
    """Implements all 8 Wave-34 Guards (Theorems 284-291)."""
    bank: MasterSubspaceBank270

    # --- Thm 284 (Drone): MEMS Gyroscope Linear-g Acceleration Sensitivity FF ---
    @staticmethod
    def compensate_gyro_linear_g_sensitivity(
        omega_true_rads: float,
        k_g_rads_per_mps2: float,
        f_specific_mps2: float,
        maneuver_time_s: float,
        enable_g_comp: bool = True,
    ) -> float:
        """Returns squared attitude drift `(theta_est - theta_true)^2`."""
        om_meas = omega_true_rads + k_g_rads_per_mps2 * f_specific_mps2
        om_est = (om_meas - k_g_rads_per_mps2 * f_specific_mps2) if enable_g_comp else om_meas
        return ((om_est - omega_true_rads) * maneuver_time_s) ** 2

    # --- Thm 285 (Drone): Propeller Axial-Inflow Advance-Ratio RPM^2 Boost ---
    @staticmethod
    def boost_propeller_advance_inflow_rpm(
        t_thrust_des_n: float,
        c_thrust_n_s2: float,
        k_advance_ns_m: float,
        v_axial_inflow_mps: float,
        enable_advance_boost: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(delivered_thrust_n, thrust_shortfall_err_sq)`."""
        om_sq = (
            (t_thrust_des_n + k_advance_ns_m * v_axial_inflow_mps) / max(1e-12, c_thrust_n_s2)
            if enable_advance_boost
            else (t_thrust_des_n / max(1e-12, c_thrust_n_s2))
        )
        t_real = c_thrust_n_s2 * om_sq - k_advance_ns_m * v_axial_inflow_mps
        return t_real, (t_real - t_thrust_des_n) ** 2

    # --- Thm 286 (Robot): Regenerative Braking DC-Bus Overvoltage CBF ---
    @staticmethod
    def clamp_regenerative_braking_overvoltage(
        i_regen_req_amps: float,
        v_bus_nom_v: float,
        v_ovp_limit_v: float,
        r_bus_ohm: float,
        eps_ovp_margin_v: float = 1.5,
        enable_regen_cbf: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(realized_bus_voltage_v, safe_below_ovp)`."""
        i_cap = (v_ovp_limit_v - eps_ovp_margin_v - v_bus_nom_v) / max(1e-9, r_bus_ohm)
        i_app = min(i_regen_req_amps, i_cap) if enable_regen_cbf else i_regen_req_amps
        v_bus = v_bus_nom_v + i_app * r_bus_ohm
        return v_bus, (v_bus <= v_ovp_limit_v - eps_ovp_margin_v + 1e-12)

    # --- Thm 287 (Robot): Lead-Screw / Worm-Gear Self-Locking Quadrant Drive ---
    @staticmethod
    def drive_self_locking_leadscrew(
        f_load_n: float,
        r_lead_m: float,
        eta_forward: float,
        tau_self_lock_nm: float,
        tau_unjam_margin_nm: float,
        is_lowering: bool = False,
        enable_quadrant_drive: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(lift_force_err_sq, lowering_motion_unstalled)`."""
        if not is_lowering:
            tau_cmd = (
                (r_lead_m * f_load_n) / max(1e-9, eta_forward)
                if enable_quadrant_drive
                else (r_lead_m * f_load_n)
            )
            f_deliv = eta_forward * (tau_cmd / max(1e-9, r_lead_m))
            return (f_deliv - f_load_n) ** 2, True
        # Self-locked lowering quadrant: passive gravity cannot back-drive!
        tau_down = (tau_self_lock_nm + tau_unjam_margin_nm) if enable_quadrant_drive else 0.0
        return 0.0, (tau_down > tau_self_lock_nm)

    # --- Thm 288 (World Model): Wavelength-Selective Rayleigh/Underwater Color Restoration ---
    @staticmethod
    def restore_wavelength_selective_cast(
        j_neutral_albedo: float,
        t_red: float,
        t_green: float,
        t_blue: float,
        t_min_floor: float = 0.05,
        enable_spectral_restore: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(rgb_color_cast_imbalance_sq, albedo_mse)`."""
        i_r, i_g, i_b = t_red * j_neutral_albedo, t_green * j_neutral_albedo, t_blue * j_neutral_albedo
        if not enable_spectral_restore:
            jr, jg, jb = i_r, i_g, i_b
        else:
            jr = i_r / max(t_min_floor, t_red)
            jg = i_g / max(t_min_floor, t_green)
            jb = i_b / max(t_min_floor, t_blue)
        cast_sq = ((jr - jb) ** 2) + ((jr - jg) ** 2)
        mse = (((jr - j_neutral_albedo) ** 2) + ((jg - j_neutral_albedo) ** 2) + ((jb - j_neutral_albedo) ** 2)) / 3.0
        return cast_sq, mse

    # --- Thm 289 (World Model): Shallow-Water Dry-Bed Depth Positivity & Celerity ---
    @staticmethod
    def project_shallow_water_drybed(
        h_raw_m: float,
        rho_water: float = 1000.0,
        g_earth: float = 9.81,
        enforce_drybed_clamp: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(celerity_sq_gh, hydrostatic_thrust_n_m, real_hyperbolic_eigenvalues)`."""
        h = max(0.0, h_raw_m) if enforce_drybed_clamp else h_raw_m
        cel_sq = g_earth * h
        p_hydro = 0.5 * rho_water * g_earth * (h ** 2) if h >= 0.0 else -1.0
        return cel_sq, p_hydro, (h >= 0.0 and cel_sq >= 0.0)

    # --- Thm 290 (LLM MoE): Zero-Mean MoE Router Logit Z-Loss Drift Centering ---
    @staticmethod
    def center_moe_router_logits(
        router_logits_raw: np.ndarray,
        enable_zloss_centering: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(router_zloss_sq, max_routing_prob_drift)`."""
        def softmax(z: np.ndarray) -> np.ndarray:
            zs = z - np.max(z)
            ez = np.exp(zs)
            return ez / np.sum(ez)

        p_exact = softmax(router_logits_raw)
        r_used = (router_logits_raw - float(np.mean(router_logits_raw))) if enable_zloss_centering else router_logits_raw
        p_used = softmax(r_used)
        # Stable LogSumExp for Z-Loss = (ln sum_e exp(r_e))^2
        m_val = float(np.max(r_used))
        lse = m_val + math.log(float(np.sum(np.exp(r_used - m_val))))
        z_loss = lse ** 2
        return z_loss, float(np.max(np.abs(p_used - p_exact)))

    # --- Thm 291 (Agent Swarm): Commutative Sharded Merge vs Amdahl/USL Collapse ---
    @staticmethod
    def evaluate_parallel_swarm_merge_latency(
        t_seq_ms: float,
        w_parallel_ms: float,
        p_agents: int,
        c_merge_per_item_ms: float,
        enable_sharded_merge: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(wall_clock_latency_ms, beat_single_agent_baseline)`."""
        t_single = t_seq_ms + w_parallel_ms + 1.0 * c_merge_per_item_ms
        merge_cost = (1.0 * c_merge_per_item_ms) if enable_sharded_merge else (float(p_agents) * c_merge_per_item_ms)
        t_par = t_seq_ms + (w_parallel_ms / max(1, p_agents)) + merge_cost
        return t_par, (t_par < t_single)
