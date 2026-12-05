#!/usr/bin/env python3
"""
src/wave24_190axis_quaddomain_engine.py
=======================================
Unified 190-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 24
(Axes 183-190, Module #27 `Wave24QuadDomainSignals.lean`, Theorems 196-203 -> 230 Total
Zero-`sorry` Lean 4 Theorems):
  - Thm 196 (Drone): Dynamic-Inflow Pitch-Up Moment Feedforward + `ETL` Collective Trim
  - Thm 197 (Drone): Microburst Wind-Shear Downdraft `TECS` Specific-Energy Barrier
  - Thm 198 (Robot): Bipedal Capture-Point (`DCM`) Push-Recovery Reactive Stepping Shield
  - Thm 199 (Robot): Articulated Multi-Limb Self-Collision Swept-Capsule Separation `CBF`
  - Thm 200 (World Model): Snell's Law Air-Water Refractive Apparent-Depth Calibrator
  - Thm 201 (World Model): Positivity-Preserving `TVD` Mass-Conserving Density Flux Limiter
  - Thm 202 (LLM Decoding): Deep-Layer JSD/Cauchy Stability Early-Exit Gate
  - Thm 203 (Agent Swarm): Resource/Stake-Attested Sybil-Invariant Quorum Weighting

190-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 95] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 95] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 190]:
       - 3,394 / 3,584 (94.70%) free in Qwen2.5-7B
       - 3,906 / 4,096 (95.36%) free in Llama-3.1-8B
       - 4,930 / 5,120 (96.29%) free in Qwen2.5-32B
       - 8,002 / 8,192 (97.68%) free in Llama-3.1-70B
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
class MasterSubspaceBank190:
    """190-Axis Orthonormal Subspace Bank (95 Lowdin Control + 95 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 95]
    B_rem_clean: torch.Tensor   # [d, 95]
    U_locked: torch.Tensor      # [d, 190]

    @classmethod
    def build_190_axis(
        cls, C_raw_95: torch.Tensor, B_rem_raw_95: torch.Tensor
    ) -> Tuple["MasterSubspaceBank190", Dict[str, float]]:
        d = C_raw_95.shape[0]
        assert C_raw_95.shape[1] == 95, "Expected 95 active control/sensor columns."
        assert B_rem_raw_95.shape[1] == 95, "Expected 95 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_95)
        B_perp = B_rem_raw_95.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(190, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 95,
            "removed_axes": 95,
            "total_locked_axes": 190,
            "safe_harbor_free_axes": d - 190,
            "safe_harbor_free_pct": round(100.0 * (d - 190) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave24QuadDomainWatchdog:
    """Implements all 8 Wave-24 Guards (Theorems 196-203)."""
    bank: MasterSubspaceBank190

    # --- Thm 196 (Drone): Dynamic-Inflow Pitch-Up Feedforward & ETL Collective Trim ---
    @staticmethod
    def trim_inflow_pitchup_and_etl(
        m_pitch_des: float,
        c_pitchup: float,
        v_airspeed: float,
        mg_weight: float,
        eta_etl: float,
        enable_inflow_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(pitch_moment_err_sq, vertical_lift_err_sq)`."""
        u_coll = (mg_weight / (1.0 + eta_etl)) if enable_inflow_guard else mg_weight
        t_delivered = (1.0 + eta_etl) * u_coll
        m_inflow = c_pitchup * v_airspeed * t_delivered
        m_cmd = (m_pitch_des - m_inflow) if enable_inflow_guard else m_pitch_des
        m_real = m_cmd + m_inflow
        return (m_real - m_pitch_des) ** 2, (t_delivered - mg_weight) ** 2

    # --- Thm 197 (Drone): Microburst Wind-Shear TECS Specific-Energy Barrier ---
    @staticmethod
    def step_windshear_tecs_barrier(
        p_cruise: float,
        w_downdraft: float,
        e_spec_cur: float,
        e_spec_min: float,
        gamma_tecs: float = 0.8,
        enable_tecs_barrier: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(specific_energy_rate, tecs_cbf_margin)`."""
        p_floor = w_downdraft + gamma_tecs * (e_spec_min - e_spec_cur)
        p_cmd = max(p_cruise, p_floor) if enable_tecs_barrier else p_cruise
        e_dot = p_cmd - w_downdraft
        margin = e_dot + gamma_tecs * (e_spec_cur - e_spec_min)
        return e_dot, margin

    # --- Thm 198 (Robot): Bipedal Capture-Point (DCM) Push-Recovery Stepping Shield ---
    @staticmethod
    def step_capture_point_push_recovery(
        xi0_dcm: float,
        dt: float,
        omega0_lipm: float,
        k_cp_gain: float = 1.2,
        enable_reactive_step: bool = True,
    ) -> Tuple[float, bool]:
        """Returns `(xi_next_sq, strictly_contracted)`."""
        p_foot = ((1.0 + k_cp_gain) * xi0_dcm) if enable_reactive_step else 0.0
        xi_next = xi0_dcm + dt * omega0_lipm * (xi0_dcm - p_foot)
        return xi_next ** 2, ((xi_next ** 2) < (xi0_dcm ** 2))

    # --- Thm 199 (Robot): Articulated Multi-Limb Self-Collision Swept-Capsule CBF ---
    @staticmethod
    def enforce_self_collision_capsule_cbf(
        d_links_m: float,
        r_sum_capsules_m: float,
        v_normal_req: float,
        alpha_sc: float = 3.0,
        enable_sc_cbf: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(applied_v_normal, sc_cbf_margin)`."""
        h_sc = (d_links_m ** 2) - (r_sum_capsules_m ** 2)
        vn_floor = -(alpha_sc * h_sc) / max(1e-9, 2.0 * d_links_m)
        vn_app = max(v_normal_req, vn_floor) if enable_sc_cbf else v_normal_req
        margin = 2.0 * d_links_m * vn_app + alpha_sc * h_sc
        return vn_app, margin

    # --- Thm 200 (World Model): Snell's Law Dielectric Refraction Depth Calibrator ---
    @staticmethod
    def calibrate_snell_refracted_depth(
        d_true_submerged_m: float,
        n_medium: float = 1.333,
        sin_theta_air: float = 0.5,
        enable_snell_cal: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(depth_err_sq, snell_law_residual_abs)`."""
        d_apparent = d_true_submerged_m / n_medium
        d_est = (n_medium * d_apparent) if enable_snell_cal else d_apparent
        sin_theta_med = sin_theta_air / n_medium
        snell_res = abs(1.0 * sin_theta_air - n_medium * sin_theta_med)
        return (d_est - d_true_submerged_m) ** 2, snell_res

    # --- Thm 201 (World Model): Positivity-Preserving TVD Density Flux Limiter ---
    @staticmethod
    def step_tvd_two_cell_advection(
        rho1: float,
        rho2: float,
        df_raw_high_order: float,
        enable_tvd_limiter: bool = True,
    ) -> Tuple[float, float, float]:
        """Returns `(negativity_violation_sq, mass_conservation_err_sq, rho1_next)`."""
        m_init = rho1 + rho2
        df = max(-rho2, min(rho1, df_raw_high_order)) if enable_tvd_limiter else df_raw_high_order
        r1_n, r2_n = rho1 - df, rho2 + df
        neg_viol = (min(0.0, r1_n) ** 2) + (min(0.0, r2_n) ** 2)
        mass_err = ((r1_n + r2_n) - m_init) ** 2
        return neg_viol, mass_err, r1_n

    # --- Thm 202 (LLM Decoding): Deep-Layer JSD/Cauchy Stability Early-Exit Gate ---
    @staticmethod
    def evaluate_early_exit_stability_gate(
        p_shallow_heur: float,
        delta_deep_negation: float,
        tau_jsd_thresh: float = 0.02,
        enable_stability_gate: bool = True,
    ) -> float:
        """Returns squared probability error relative to full-depth inference."""
        p_full = p_shallow_heur - delta_deep_negation
        unstable = abs(delta_deep_negation) > tau_jsd_thresh
        g_full = 1.0 if (enable_stability_gate and unstable) else 0.0
        p_out = p_shallow_heur - g_full * delta_deep_negation
        return (p_out - p_full) ** 2

    # --- Thm 203 (Agent Swarm): Stake-Attested Sybil-Invariant Quorum Weighting ---
    @staticmethod
    def tally_sybil_resistant_quorum(
        n_honest_agents: int,
        w_honest_total: float,
        n_sybil_clones: int,
        w_adv_total_stake: float,
        enable_stake_attestation: bool = True,
    ) -> Tuple[bool, float]:
        """Returns `(honest_majority_preserved, adv_minus_honest_margin)`."""
        if not enable_stake_attestation:
            # 1-ID-1-Vote allows S zero-cost Sybils to outvote H honest nodes!
            adv_votes = float(n_sybil_clones)
            hon_votes = float(n_honest_agents)
        else:
            per_clone = w_adv_total_stake / max(1, n_sybil_clones)
            adv_votes = float(n_sybil_clones) * per_clone
            hon_votes = w_honest_total
        return (hon_votes > adv_votes), (adv_votes - hon_votes)
