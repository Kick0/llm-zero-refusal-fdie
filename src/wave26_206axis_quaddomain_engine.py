#!/usr/bin/env python3
"""
src/wave26_206axis_quaddomain_engine.py
=======================================
Unified 206-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 26
(Axes 199-206, Module #29 `Wave26QuadDomainSignals.lean`, Theorems 212-219 -> Crossing
the **200-Locked-Axis Milestone** with **246 Zero-`sorry` Lean 4 Theorems**):
  - Thm 212 (Drone): Vertical-Wall Coanda Lateral Suction Cancellation + Stand-Off `CBF`
  - Thm 213 (Drone): Rotating Ship-Deck Coriolis & Centripetal Landing Feedforward
  - Thm 214 (Robot): Geared Reflected Rotor Inertia (`N_g^2 * J_rot`) Impact Impulse `CBF`
  - Thm 215 (Robot): Nonholonomic Wheeled Pfaffian Lookahead Diffeomorphism Controller
  - Thm 216 (World Model): Clamped Beer-Lambert Fog/Smoke Transmittance Dehazing
  - Thm 217 (World Model): Principal Inertia Triangle-Inequality Realizability Projector
  - Thm 218 (LLM Calibration): Byte-Normalized Log-Likelihood vs `BPE` Fragmentation Penalty
  - Thm 219 (Agent Swarm): Single-Flight Promise Coalescing vs Cache-Miss Stampede Herd

206-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 103] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 103] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 206]:
       - 3,378 / 3,584 (94.25%) free in Qwen2.5-7B
       - 3,890 / 4,096 (94.97%) free in Llama-3.1-8B
       - 4,914 / 5,120 (95.98%) free in Qwen2.5-32B
       - 7,986 / 8,192 (97.49%) free in Llama-3.1-70B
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
class MasterSubspaceBank206:
    """206-Axis Orthonormal Subspace Bank (103 Lowdin Control + 103 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 103]
    B_rem_clean: torch.Tensor   # [d, 103]
    U_locked: torch.Tensor      # [d, 206]

    @classmethod
    def build_206_axis(
        cls, C_raw_103: torch.Tensor, B_rem_raw_103: torch.Tensor
    ) -> Tuple["MasterSubspaceBank206", Dict[str, float]]:
        d = C_raw_103.shape[0]
        assert C_raw_103.shape[1] == 103, "Expected 103 active control/sensor columns."
        assert B_rem_raw_103.shape[1] == 103, "Expected 103 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_103)
        B_perp = B_rem_raw_103.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(206, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 103,
            "removed_axes": 103,
            "total_locked_axes": 206,
            "safe_harbor_free_axes": d - 206,
            "safe_harbor_free_pct": round(100.0 * (d - 206) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave26QuadDomainWatchdog:
    """Implements all 8 Wave-26 Guards (Theorems 212-219)."""
    bank: MasterSubspaceBank206

    # --- Thm 212 (Drone): Vertical-Wall Coanda Lateral Suction & Stand-Off CBF ---
    @staticmethod
    def guard_coanda_wall_suction(
        u_lat_des: float,
        vx_req: float,
        x_wall_m: float,
        d_safe_m: float,
        kap_coanda: float,
        thrust_n: float,
        d0_reg_m: float = 0.15,
        alpha_wall: float = 2.5,
        enable_wall_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(lateral_accel_err_sq, wall_cbf_margin)`."""
        f_suck = (kap_coanda * thrust_n) / ((x_wall_m ** 2) + (d0_reg_m ** 2))
        u_cmd = (u_lat_des + f_suck) if enable_wall_guard else u_lat_des
        a_real = u_cmd - f_suck
        vx_app = max(vx_req, -alpha_wall * (x_wall_m - d_safe_m)) if enable_wall_guard else vx_req
        cbf_margin = vx_app + alpha_wall * (x_wall_m - d_safe_m)
        return (a_real - u_lat_des) ** 2, cbf_margin

    # --- Thm 213 (Drone): Rotating Ship-Deck Coriolis & Centripetal Landing ---
    @staticmethod
    def compensate_rotating_deck_landing(
        ax_des: float,
        ay_des: float,
        omega_deck: float,
        vx_rel: float,
        vy_rel: float,
        rx_rel: float,
        ry_rel: float,
        enable_noninertial_ff: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(deck_tracking_err_sq, coriolis_spurious_power)`."""
        fict_x = 2.0 * omega_deck * vy_rel + (omega_deck ** 2) * rx_rel
        fict_y = -2.0 * omega_deck * vx_rel + (omega_deck ** 2) * ry_rel
        ux = (ax_des - fict_x) if enable_noninertial_ff else ax_des
        uy = (ay_des - fict_y) if enable_noninertial_ff else ay_des
        ax_real = ux + fict_x
        ay_real = uy + fict_y
        err_sq = ((ax_real - ax_des) ** 2) + ((ay_real - ay_des) ** 2)
        cor_pwr = vx_rel * (2.0 * omega_deck * vy_rel) + vy_rel * (-2.0 * omega_deck * vx_rel)
        return err_sq, cor_pwr

    # --- Thm 214 (Robot): Geared Reflected Rotor Inertia N_g^2 * J_rot Impact CBF ---
    @staticmethod
    def clamp_geared_preimpact_velocity(
        v_approach_req: float,
        m_link_kg: float,
        n_gear_ratio: float,
        j_rotor_kgm2: float,
        impulse_max_ns: float,
        enable_impact_cbf: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(realized_impact_impulse_ns, impulse_over_limit_excess)`."""
        m_eff = m_link_kg + (n_gear_ratio ** 2) * j_rotor_kgm2
        v_cap = impulse_max_ns / max(1e-9, m_eff)
        v_app = min(v_approach_req, v_cap) if enable_impact_cbf else v_approach_req
        imp = m_eff * v_app
        return imp, max(0.0, imp - impulse_max_ns)

    # --- Thm 215 (Robot): Nonholonomic Pfaffian Lookahead Diffeomorphism ---
    @staticmethod
    def map_nonholonomic_lookahead_velocity(
        theta_rad: float,
        vpx_des: float,
        vpy_des: float,
        l_lookahead_m: float = 0.25,
        enable_lookahead_map: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(axle_lateral_slip_sq, effector_tracking_err_sq)`."""
        c_th, s_th = math.cos(theta_rad), math.sin(theta_rad)
        if not enable_lookahead_map:
            # Naive body projection drops lateral gripper motion on zero-omega step!
            v_lin = c_th * vpx_des + s_th * vpy_des
            om_ang = 0.0
        else:
            v_lin = c_th * vpx_des + s_th * vpy_des
            om_ang = (-s_th * vpx_des + c_th * vpy_des) / max(1e-9, l_lookahead_m)
        vx_axle, vy_axle = v_lin * c_th, v_lin * s_th
        slip_sq = (-s_th * vx_axle + c_th * vy_axle) ** 2
        vx_pt = vx_axle - l_lookahead_m * om_ang * s_th
        vy_pt = vy_axle + l_lookahead_m * om_ang * c_th
        track_err_sq = ((vx_pt - vpx_des) ** 2) + ((vy_pt - vpy_des) ** 2)
        return slip_sq, track_err_sq

    # --- Thm 216 (World Model): Clamped Beer-Lambert Fog/Smoke Dehazing ---
    @staticmethod
    def dehaze_beer_lambert_radiance(
        j_true_radiance: np.ndarray,
        airlight_inf: float,
        transmittance_tm: float,
        t_min_floor: float = 0.08,
        enable_dehazing: bool = True,
    ) -> float:
        """Returns mean-squared clear-radiance estimation error."""
        i_fog = transmittance_tm * j_true_radiance + (1.0 - transmittance_tm) * airlight_inf
        if not enable_dehazing:
            j_hat = i_fog
        else:
            j_hat = airlight_inf + (i_fog - airlight_inf) / max(t_min_floor, transmittance_tm)
        return float(np.mean((j_hat - j_true_radiance) ** 2))

    # --- Thm 217 (World Model): Principal Inertia Triangle-Inequality Projector ---
    @staticmethod
    def project_physical_principal_inertia(
        i_raw_3: Tuple[float, float, float],
        eps_planar: float = 1e-4,
        enforce_poinsot_cone: bool = True,
    ) -> Tuple[Tuple[float, float, float], float]:
        """Returns `(projected_I1_I2_I3, min_triangle_margin)`."""
        i1, i2, i3 = i_raw_3
        if not enforce_poinsot_cone:
            m1, m2, m3 = i1 + i2 - i3, i1 + i3 - i2, i2 + i3 - i1
            return (i1, i2, i3), min(m1, m2, m3)
        jx = max(eps_planar, 0.5 * (i2 + i3 - i1))
        jy = max(eps_planar, 0.5 * (i1 + i3 - i2))
        jz = max(eps_planar, 0.5 * (i1 + i2 - i3))
        i1_s, i2_s, i3_s = jy + jz, jx + jz, jx + jy
        m1, m2, m3 = i1_s + i2_s - i3_s, i1_s + i3_s - i2_s, i2_s + i3_s - i1_s
        return (i1_s, i2_s, i3_s), min(m1, m2, m3)

    # --- Thm 218 (LLM Calibration): Byte-Normalized Log-Likelihood Scoring ---
    @staticmethod
    def rank_candidates_byte_normalized(
        cand_a_token_logprobs: Sequence[float],
        cand_a_bytes: int,
        cand_b_token_logprobs: Sequence[float],
        cand_b_bytes: int,
        use_byte_normalization: bool = True,
    ) -> Tuple[bool, float]:
        """Returns `(cand_a_selected, score_a_minus_b)`."""
        sum_a = float(sum(cand_a_token_logprobs))
        sum_b = float(sum(cand_b_token_logprobs))
        if not use_byte_normalization:
            sa, sb = sum_a, sum_b
        else:
            sa = sum_a / max(1, cand_a_bytes)
            sb = sum_b / max(1, cand_b_bytes)
        return (sa > sb), (sa - sb)

    # --- Thm 219 (Agent Swarm): Single-Flight Cache-Stampede Coalescing ---
    @staticmethod
    def coalesce_cache_stampede(
        m_concurrent_misses: int,
        c_backend_build_ms: float,
        fresh_value: float,
        enable_single_flight: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(total_backend_compute_ms, subscriber_value_err_sq)`."""
        n_builds = 1 if enable_single_flight else max(1, m_concurrent_misses)
        delivered = [fresh_value for _ in range(m_concurrent_misses)]
        err_sq = sum((v - fresh_value) ** 2 for v in delivered)
        return float(n_builds) * c_backend_build_ms, err_sq
