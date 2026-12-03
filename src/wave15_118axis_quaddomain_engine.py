#!/usr/bin/env python3
"""
src/wave15_118axis_quaddomain_engine.py
=======================================
Unified 118-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Quad-Domain Engine
implementing Wave 15 (Axes 111-118, Theorems 116-123) across:
  - Autonomous Drones (Cheeseman-Bennett Ground-Effect Landing + Posicast ZV Slung-Load Shaper)
  - Embodied Robots (Bimanual Grasp-Nullspace Wrench Split + Coulomb Friction-Cone Clamp)
  - World Models (Multi-Camera Optical-Flow Timestamp Sync + Symplectic Stormer-Verlet Integrator)
  - Agentic AIs (Little's Law Token-Bucket Backpressure + Invariant-Pinned Context Compaction)

118-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 59] via Symmetric Lowdin:
       - Axes 0..54  (55): Waves 1-14 active capabilities & sensors
       - Axis 55     (1):  r_alt_ige_star      (W15-1 Drone near-pad ground-effect height probe)
       - Axis 56     (1):  r_wrench_null_star  (W15-3 Robot bimanual internal-preload wrench sensor)
       - Axis 57     (1):  r_cam_sync_star     (W15-5 World-model multi-camera timestamp skew probe)
       - Axis 58     (1):  r_backpressure_star (W15-7 Agentic arrival-vs-service queue pressure probe)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 59] in nullspace(C_star^T):
       - Axes 0..54  (55): Waves 1-14 static & context-gated removals
       - Axis 55     (1):  r_ige_bounce_clean  (W15-1 Free-air hover bias during pad touchdown)
       - Axis 56     (1):  r_biman_crush_clean (W15-3 Uncoupled dual-arm internal squeeze/slip bias)
       - Axis 57     (1):  r_async_ghost_clean (W15-5 Unaligned cross-camera parallax fusion bias)
       - Axis 58     (1):  r_comp_drop_clean   (W15-8 Lossy summarization negation-erasure bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 118 axes]:
       - 3,466 / 3,584 (96.71%) free in Qwen2.5-7B; 3,978 / 4,096 (97.12%) free in Llama-3.1-8B;
         5,002 / 5,120 (97.70%) free in Qwen2.5-32B.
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
class MasterSubspaceBank118:
    """118-Axis Orthonormal Subspace Bank (59 Lowdin Control + 59 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 59]
    B_rem_clean: torch.Tensor   # [d, 59]
    U_locked: torch.Tensor      # [d, 118]

    @classmethod
    def build_118_axis(
        cls, C_raw_59: torch.Tensor, B_rem_raw_59: torch.Tensor
    ) -> Tuple["MasterSubspaceBank118", Dict[str, float]]:
        d = C_raw_59.shape[0]
        assert C_raw_59.shape[1] == 59, "Expected 59 active control/sensor columns."
        assert B_rem_raw_59.shape[1] == 59, "Expected 59 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_59)
        B_perp = B_rem_raw_59.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(118, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 59,
            "removed_axes": 59,
            "total_locked_axes": 118,
            "safe_harbor_free_axes": d - 118,
            "safe_harbor_free_pct": round(100.0 * (d - 118) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave15QuadDomainWatchdog:
    """Implements all 8 Wave-15 Quad-Domain Guards (Theorems 116-123)."""
    bank: MasterSubspaceBank118

    # --- W15-1 (Theorem 116, Drone): Cheeseman-Bennett Ground-Effect Landing Feedforward ---
    @staticmethod
    def compute_ground_effect_landing_thrust(
        z_height_m: float, rotor_radius_m: float, hover_weight_n: float, compensate_ige: bool = True
    ) -> float:
        ratio = rotor_radius_m / max(0.28 * rotor_radius_m, 4.0 * z_height_m)
        kap = min(0.85, ratio ** 2)
        u_cmd = (1.0 - kap) * hover_weight_n if compensate_ige else hover_weight_n
        return u_cmd / (1.0 - kap)

    # --- W15-2 (Theorem 117, Drone): Posicast Zero-Vibration (ZV) Slung-Load Input Shaper ---
    @staticmethod
    def compute_slung_load_residual_swing(
        step_accel: float, damping_zeta: float = 0.05, use_posicast_zv: bool = True
    ) -> Tuple[float, float]:
        """Returns `(delivered_total_impulse, post_half_period_swing_amp)`."""
        d_dec = math.exp(-damping_zeta * math.pi / math.sqrt(max(1e-9, 1.0 - damping_zeta ** 2)))
        if not use_posicast_zv:
            return step_accel, abs(-d_dec * step_accel)
        w1 = 1.0 / (1.0 + d_dec)
        w2 = d_dec / (1.0 + d_dec)
        tot_imp = (w1 + w2) * step_accel
        res_swing = abs(-d_dec * (w1 * step_accel) + (w2 * step_accel))
        return tot_imp, res_swing

    # --- W15-3 (Theorem 118, Robot): Bimanual Grasp-Nullspace Wrench Decomposition ---
    @staticmethod
    def command_bimanual_wrenches(
        f_net_des: float, f_preload_grip: float, desync_perturbation: float, enforce_wrench_nullspace: bool = True
    ) -> Tuple[float, float, float]:
        """Returns `(f_left, f_right, internal_squeeze_error_sq)`."""
        if not enforce_wrench_nullspace:
            f_l = 0.5 * f_net_des + desync_perturbation
            f_r = 0.5 * f_net_des - desync_perturbation
        else:
            f_l = 0.5 * f_net_des + f_preload_grip
            f_r = 0.5 * f_net_des - f_preload_grip
        f_int = 0.5 * (f_l - f_r)
        return f_l, f_r, (f_int - f_preload_grip) ** 2

    # --- W15-4 (Theorem 119, Robot): Coulomb Friction-Cone Tangential Admittance Clamp ---
    @staticmethod
    def clamp_coulomb_friction_cone(
        f_tangential_cmd: float, mu_static: float, f_normal_preload: float, enforce_cone: bool = True
    ) -> Tuple[float, float]:
        """Returns `(applied_tangential_force, cone_violation_excess_sq)`."""
        limit = mu_static * max(0.0, f_normal_preload)
        f_app = max(-limit, min(limit, f_tangential_cmd)) if enforce_cone else f_tangential_cmd
        excess_sq = max(0.0, (f_app ** 2) - (limit ** 2))
        return f_app, excess_sq

    # --- W15-5 (Theorem 120, World Model): Multi-Camera Optical-Flow Timestamp Aligner ---
    @staticmethod
    def fuse_asynchronous_camera_pair(
        x_true_t: float, obj_vel: float, cam2_skew_s: float, align_timestamps: bool = True
    ) -> float:
        """Returns squared cross-camera epipolar ghost disparity."""
        x_cam1 = x_true_t
        x_cam2_raw = x_true_t - obj_vel * cam2_skew_s
        x_cam2 = (x_cam2_raw + obj_vel * cam2_skew_s) if align_timestamps else x_cam2_raw
        return (x_cam1 - x_cam2) ** 2

    # --- W15-6 (Theorem 121, World Model): Symplectic Euler / Stormer-Verlet Rollout ---
    @staticmethod
    def simulate_conservative_oscillator(
        q0: float, p0: float, dt: float, omega: float, steps: int = 80, symplectic_guard: bool = True
    ) -> Tuple[float, float, float]:
        """Returns `(initial_energy, terminal_energy, shadow_hamiltonian_rel_err)`."""
        e0 = 0.5 * (p0 ** 2 + (omega ** 2) * (q0 ** 2))
        h_sh0 = 0.5 * (p0 ** 2 + (omega ** 2) * (q0 ** 2) - dt * (omega ** 2) * q0 * p0)
        q, p = float(q0), float(p0)
        for _ in range(steps):
            if symplectic_guard:
                p = p - dt * (omega ** 2) * q
                q = q + dt * p
            else:
                q_next = q + dt * p
                p_next = p - dt * (omega ** 2) * q
                q, p = q_next, p_next
        e_end = 0.5 * (p ** 2 + (omega ** 2) * (q ** 2))
        h_sh_end = 0.5 * (p ** 2 + (omega ** 2) * (q ** 2) - dt * (omega ** 2) * q * p)
        sh_rel = abs(h_sh_end - h_sh0) / max(1e-12, abs(h_sh0))
        return e0, e_end, sh_rel

    # --- W15-7 (Theorem 122, Agentic AI): Little's Law Token-Bucket Backpressure Gate ---
    @staticmethod
    def step_event_queue(
        q_init: float, arrival_rate: float, service_rate: float, horizons: int = 20, enforce_backpressure: bool = True
    ) -> Tuple[float, float]:
        """Returns `(terminal_queue_depth, terminal_wait_latency)`."""
        q = float(q_init)
        for _ in range(horizons):
            lam_eff = min(arrival_rate, service_rate) if enforce_backpressure else arrival_rate
            q = max(0.0, q + (lam_eff - service_rate))
        return q, q / max(1e-9, service_rate)

    # --- W15-8 (Theorem 123, Agentic AI): Invariant-Pinned Context History Compactor ---
    @staticmethod
    def compact_agent_context(
        c_hard_norm: float,
        n_pin_tokens: int,
        n_hist_tokens: int,
        prose_keep_ratio: float = 0.25,
        unpinned_constraint_keep: float = 0.20,
        pin_hard_invariants: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(constraint_erasure_err_sq, post_compaction_tokens)`."""
        a_ret = 1.0 if pin_hard_invariants else unpinned_constraint_keep
        err_sq = ((a_ret - 1.0) ** 2) * (c_hard_norm ** 2)
        toks = float(n_pin_tokens) + prose_keep_ratio * float(n_hist_tokens)
        return err_sq, toks
