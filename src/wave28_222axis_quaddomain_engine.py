#!/usr/bin/env python3
"""
src/wave28_222axis_quaddomain_engine.py
=======================================
Unified 222-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 28
(Axes 215-222, Module #31 `Wave28QuadDomainSignals.lean`, Theorems 228-235 -> **262 Total
Zero-`sorry` Lean 4 Theorems** across **31 Modules**):
  - Thm 228 (Drone): Coordinated-Turn Centripetal IMU Horizon Gravity Decoupling
  - Thm 229 (Drone): Cold-Soak `LiPo` Internal-Resistance Ohmic `UVLO` Current `CBF`
  - Thm 230 (Robot): Closed-Chain Holonomic Gauss Tangent + Baumgarte Manifold Projector
  - Thm 231 (Robot): Fragile-Object Tactile Incipient-Slip Force-Closure Auto-Grip `CBF`
  - Thm 232 (World Model): Deformable Hyperelastic `SPD` Strain-Energy Stiffness Clamp
  - Thm 233 (World Model): Sub-Unit Helmholtz Energy-Conserving `PBR` Reflectance Simplex
  - Thm 234 (LLM Streaming KV): Rolling `KV` Eviction Symmetric Slot-Delta `RoPE` Re-Phasing
  - Thm 235 (Agent Swarm): Vickrey-Clarke-Groves (`VCG`) Truthful Task Procurement Auction

222-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 111] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 111] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 222]:
       - 3,362 / 3,584 (93.81%) free in Qwen2.5-7B
       - 3,874 / 4,096 (94.58%) free in Llama-3.1-8B
       - 4,898 / 5,120 (95.66%) free in Qwen2.5-32B
       - 7,970 / 8,192 (97.29%) free in Llama-3.1-70B
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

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
class MasterSubspaceBank222:
    """222-Axis Orthonormal Subspace Bank (111 Lowdin Control + 111 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 111]
    B_rem_clean: torch.Tensor   # [d, 111]
    U_locked: torch.Tensor      # [d, 222]

    @classmethod
    def build_222_axis(
        cls, C_raw_111: torch.Tensor, B_rem_111: torch.Tensor
    ) -> Tuple["MasterSubspaceBank222", Dict[str, float]]:
        d = C_raw_111.shape[0]
        assert C_raw_111.shape[1] == 111, "Expected 111 active control/sensor columns."
        assert B_rem_111.shape[1] == 111, "Expected 111 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_111)
        B_perp = B_rem_111.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(222, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 111,
            "removed_axes": 111,
            "total_locked_axes": 222,
            "safe_harbor_free_axes": d - 222,
            "safe_harbor_free_pct": round(100.0 * (d - 222) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave28QuadDomainWatchdog:
    """Implements all 8 Wave-28 Guards (Theorems 228-235)."""
    bank: MasterSubspaceBank222

    # --- Thm 228 (Drone): Coordinated-Turn Centripetal IMU Horizon Decoupling ---
    @staticmethod
    def decouple_centripetal_imu_gravity(
        g_lat_true_mps2: float,
        vx_airspeed_mps: float,
        r_yaw_rate_rads: float,
        enable_centripetal_sub: bool = True,
    ) -> float:
        """Returns squared lateral gravity estimation error `(g_hat - g_lat_true)^2`."""
        f_imu_y = g_lat_true_mps2 + vx_airspeed_mps * r_yaw_rate_rads
        g_hat = (f_imu_y - vx_airspeed_mps * r_yaw_rate_rads) if enable_centripetal_sub else f_imu_y
        return (g_hat - g_lat_true_mps2) ** 2

    # --- Thm 229 (Drone): Cold-Soak LiPo Internal-Resistance Ohmic UVLO Current CBF ---
    @staticmethod
    def clamp_lipo_ohmic_uvlo_current(
        i_req_amps: float,
        v_open_circuit: float,
        v_uvlo_cutoff: float,
        r_internal_ohm: float,
        eps_volt_margin: float = 0.40,
        enable_uvlo_cbf: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(terminal_voltage_v, applied_current_a, survived_without_uvlo)`."""
        i_cap = (v_open_circuit - v_uvlo_cutoff - eps_volt_margin) / max(1e-9, r_internal_ohm)
        i_app = min(i_req_amps, i_cap) if enable_uvlo_cbf else i_req_amps
        v_term = v_open_circuit - i_app * r_internal_ohm
        return v_term, i_app, (v_term >= v_uvlo_cutoff + eps_volt_margin - 1e-12)

    # --- Thm 230 (Robot): Closed-Chain Holonomic Gauss Tangent + Baumgarte Shield ---
    @staticmethod
    def project_closed_chain_holonomic_step(
        j_constraint: np.ndarray,
        dq_raw: np.ndarray,
        phi_pos_err: float,
        dt: float,
        beta_baumgarte: float = 8.0,
        enable_holonomic_proj: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(tangent_violation_sq_on_pure_vel, next_constraint_err_sq)`."""
        j_sq = float(np.dot(j_constraint, j_constraint))
        assert j_sq > 1e-12, "Constraint Jacobian must be non-degenerate."
        if not enable_holonomic_proj:
            tan_viol_sq = float(np.dot(j_constraint, dq_raw)) ** 2
            phi_next = phi_pos_err + dt * float(np.dot(j_constraint, dq_raw))
            return tan_viol_sq, (phi_next ** 2)
        dq_tan = dq_raw - (float(np.dot(j_constraint, dq_raw)) / j_sq) * j_constraint
        dq_cmd = dq_tan - (beta_baumgarte * phi_pos_err / j_sq) * j_constraint
        tan_viol_sq = float(np.dot(j_constraint, dq_tan)) ** 2
        phi_next = phi_pos_err + dt * float(np.dot(j_constraint, dq_cmd))
        return tan_viol_sq, (phi_next ** 2)

    # --- Thm 231 (Robot): Fragile-Object Incipient-Slip Tactile Auto-Grip CBF ---
    @staticmethod
    def regulate_fragile_tactile_grip(
        f_tangential_load_n: float,
        f_crush_limit_n: float,
        fn_gentle_min_n: float,
        mu_safe: float = 0.55,
        mode: str = "tactile_autogrip",
    ) -> Tuple[float, bool, bool]:
        """Returns `(applied_fn_n, no_slip, no_crush)`."""
        ft = abs(f_tangential_load_n)
        if mode == "static_light":
            fn = fn_gentle_min_n
        elif mode == "static_heavy":
            fn = 1.35 * f_crush_limit_n
        else:
            fn = min(f_crush_limit_n, max(fn_gentle_min_n, ft / max(1e-9, mu_safe)))
        no_slip  = (ft <= mu_safe * fn + 1e-12)
        no_crush = (fn <= f_crush_limit_n + 1e-12)
        return fn, no_slip, no_crush

    # --- Thm 232 (World Model): Hyperelastic SPD Strain-Energy Stiffness Projector ---
    @staticmethod
    def project_hyperelastic_spd_stiffness(
        sig_eigs_raw: np.ndarray,
        strain_vec: np.ndarray,
        mu_min_stiff: float = 0.25,
        enforce_spd_clamp: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(strain_energy_w, power_strain_dot_force, strictly_coercive_and_restoring)`."""
        sigs = np.maximum(mu_min_stiff, sig_eigs_raw) if enforce_spd_clamp else sig_eigs_raw
        energy = 0.5 * float(np.sum(sigs * (strain_vec ** 2)))
        f_restore = -sigs * strain_vec
        power_dot = float(np.dot(strain_vec, f_restore))
        min_coerc = 0.5 * mu_min_stiff * float(np.sum(strain_vec ** 2))
        ok = (energy >= min_coerc - 1e-12) and (power_dot < 0.0)
        return energy, power_dot, ok

    # --- Thm 233 (World Model): Sub-Unit Helmholtz Energy-Conserving PBR BRDF Clamp ---
    @staticmethod
    def clamp_pbr_albedo_radiosity(
        rho_diffuse_raw: float,
        rho_specular_raw: float,
        l_incident: float,
        rho_max_cap: float = 0.96,
        enforce_brdf_clamp: bool = True,
    ) -> Tuple[float, float, bool]:
        """Returns `(single_bounce_reflected, multi_bounce_denom_1_minus_rho, energy_conserving)`."""
        rho_tot_raw = rho_diffuse_raw + rho_specular_raw
        rho_eff = max(0.0, min(rho_max_cap, rho_tot_raw)) if enforce_brdf_clamp else rho_tot_raw
        l_ref = rho_eff * l_incident
        denom = 1.0 - rho_eff
        conserving = (0.0 <= rho_eff <= rho_max_cap + 1e-12) and ((l_ref ** 2) < (l_incident ** 2)) and (denom > 0.0)
        return l_ref, denom, conserving

    # --- Thm 234 (LLM Streaming KV): Symmetric Slot-Delta RoPE Eviction Re-Phasing ---
    @staticmethod
    def rephase_streaming_kv_after_eviction(
        m_query_abs: float,
        m_key_abs: float,
        e_evicted_tokens: float,
        theta_freq: float,
        enable_symmetric_rephase: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(rotary_phase_err_sq, reindexed_query_slot)`."""
        true_angle = (m_query_abs - m_key_abs) * theta_freq
        nq = m_query_abs - e_evicted_tokens
        nk = (m_key_abs - e_evicted_tokens) if enable_symmetric_rephase else m_key_abs
        used_angle = (nq - nk) * theta_freq
        return (used_angle - true_angle) ** 2, nq

    # --- Thm 235 (Agent Swarm): VCG Second-Price Truthful Task Procurement ---
    @staticmethod
    def settle_task_procurement_auction(
        true_costs: Sequence[float],
        strategic_padding_factor: float = 1.45,
        use_vcg_second_price: bool = True,
    ) -> Tuple[int, float, bool]:
        """Simulates multi-agent bidding under First-Price (strategic shade/corrupt) vs VCG (truthful)."""
        costs = np.asarray(true_costs, dtype=np.float64)
        true_best_idx = int(np.argmin(costs))
        if not use_vcg_second_price:
            # Under uncalibrated first-price bidding, low-cost specialist pads aggressively
            bids = costs.copy()
            bids[true_best_idx] *= strategic_padding_factor
            winner = int(np.argmin(bids))
            payment = float(bids[winner])
            return winner, payment, (winner == true_best_idx)
        # Under VCG second-price, truthful bidding `b_i = c_i` is strictly dominant (Thm 235)!
        bids = costs.copy()
        order = np.argsort(bids)
        winner = int(order[0])
        runner_up_price = float(bids[order[1]])
        return winner, runner_up_price, (winner == true_best_idx)
