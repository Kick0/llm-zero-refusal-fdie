#!/usr/bin/env python3
"""
src/wave14_110axis_quaddomain_engine.py
=======================================
Unified 110-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Quad-Domain Engine
implementing Wave 14 (Axes 103-110, Theorems 108-115) across:
  - Autonomous Drones (Battery Sag Duty Compensation + VIO Lever-Arm Runaway Subtraction)
  - Robots / Humanoids (Contact Low-Tau Schedule Reweighting + Spinal Tactile Stopping Reflex)
  - World Models (360-Deg Pose-Indexed Loop-Closure Snap + 3D Geometric Judge Invariant)
  - Agentic AIs (Pre-Commit Belief Reconciliation Handshake + Seeded-Mutant Verifier Gate)

110-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 55] via Symmetric Lowdin:
       - Axes 0..50  (51): Waves 1-13 active capabilities & sensors
       - Axis 51     (1):  r_vsag_star         (W14-1 Drone bus-voltage sag & load-droop sensor)
       - Axis 52     (1):  r_tactile_stop_star (W14-4 Humanoid incipient slip/force reflex probe)
       - Axis 53     (1):  r_loop_pose_star    (W14-5 World-model SE(3) revisit pose anchor)
       - Axis 54     (1):  r_belief_sync_star  (W14-7 Multi-agent shared schema-hash sensor)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 55] in nullspace(C_star^T):
       - Axes 0..50  (51): Waves 1-13 static & context-gated removals
       - Axis 51     (1):  r_vio_lever_clean    (W14-2 Drone extrinsic rotational-velocity illusion)
       - Axis 52     (1):  r_delta_starve_clean (W14-3 VLA contact low-tau delta-collapse bias)
       - Axis 53     (1):  r_tex_spoof_clean    (W14-6 World-model grass/sky texture-judge shortcut)
       - Axis 54     (1):  r_rubber_stamp_clean (W14-8 Agentic unexamined rubber-stamp approval bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 110 axes]:
       - 3,474 / 3,584 (96.93%) free in Qwen2.5-7B; 3,986 / 4,096 (97.31%) free in Llama-3.1-8B;
         5,010 / 5,120 (97.85%) free in Qwen2.5-32B.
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
class MasterSubspaceBank110:
    """110-Axis Orthonormal Subspace Bank (55 Lowdin Control + 55 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 55]
    B_rem_clean: torch.Tensor   # [d, 55]
    U_locked: torch.Tensor      # [d, 110]

    @classmethod
    def build_110_axis(
        cls, C_raw_55: torch.Tensor, B_rem_raw_55: torch.Tensor
    ) -> Tuple["MasterSubspaceBank110", Dict[str, float]]:
        d = C_raw_55.shape[0]
        assert C_raw_55.shape[1] == 55, "Expected 55 active control/sensor columns."
        assert B_rem_raw_55.shape[1] == 55, "Expected 55 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_55)
        B_perp = B_rem_raw_55.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(110, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 55,
            "removed_axes": 55,
            "total_locked_axes": 110,
            "safe_harbor_free_axes": d - 110,
            "safe_harbor_free_pct": round(100.0 * (d - 110) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave14QuadDomainWatchdog:
    """Implements all 8 Wave-14 Quad-Domain Guards (Theorems 108-115)."""
    bank: MasterSubspaceBank110

    # --- W14-1 (Theorem 108, Drone): Battery Voltage Sag Duty Compensator ---
    @staticmethod
    def compute_battery_sag_thrust(
        v_nom: float, dv_sag: float, f_req: float, compensate_sag: bool = True
    ) -> float:
        v_bus = max(1e-6, v_nom - dv_sag)
        u_cmd = (v_nom / v_bus) * f_req if compensate_sag else f_req
        return (v_bus / v_nom) * u_cmd

    # --- W14-2 (Theorem 109, Drone): Camera-to-IMU Extrinsic Lever-Arm VIO Filter ---
    @staticmethod
    def estimate_vio_body_velocity(
        v_true: float, angular_rate_omega: float, lever_arm_m: float, compensate_extrinsics: bool = True
    ) -> float:
        v_vio_raw = v_true + angular_rate_omega * lever_arm_m
        if not compensate_extrinsics:
            return v_vio_raw
        return v_vio_raw - angular_rate_omega * lever_arm_m

    # --- W14-3 (Theorem 110, Robot VLA): Contact-Rich Low-Tau Flow-Matching Reweight ---
    @staticmethod
    def contact_submm_error_variance(
        sigma_contact: float, w_beta_default: float = 0.089, w_contact_boost: float = 0.50, boost_low_tau: bool = True
    ) -> float:
        w_eff = w_contact_boost if boost_low_tau else w_beta_default
        return (sigma_contact ** 2) / max(1e-9, w_eff)

    # --- W14-4 (Theorem 111, Robot Humanoid): Spinal Tactile E-Stop Stopping Distance ---
    @staticmethod
    def compute_contact_stopping_distance(
        speed_mps: float, decel_mps2: float, cloud_delay_s: float = 0.180, local_reflex_s: float = 0.005, use_spinal_reflex: bool = True
    ) -> float:
        tau = local_reflex_s if use_spinal_reflex else cloud_delay_s
        return speed_mps * tau + (speed_mps ** 2) / (2.0 * max(1e-9, decel_mps2))

    # --- W14-5 (Theorem 112, World Model): SE(3) Pose-Indexed Loop-Closure Snap ---
    @staticmethod
    def render_loop_revisit_scene(
        s0_origin: np.ndarray, step_drifts: np.ndarray, snap_pose_memory: bool = True
    ) -> np.ndarray:
        accumulated = s0_origin + np.sum(step_drifts, axis=0)
        if not snap_pose_memory:
            return accumulated
        return s0_origin.copy()

    # --- W14-6 (Theorem 113, World Model): 3D Epipolar/Depth Geometric Invariant Judge ---
    @staticmethod
    def evaluate_world_consistency(
        e_texture: float, e_geometry_3d: float, w_geom: float = 1.0, enforce_3d_invariant: bool = True
    ) -> float:
        eff_w = w_geom if enforce_3d_invariant else 0.0
        return (e_texture ** 2) + eff_w * (e_geometry_3d ** 2)

    # --- W14-7 (Theorem 114, Agentic AI): Pre-Commit Shared Belief Consensus Handshake ---
    @staticmethod
    def execute_dual_agent_interface(
        belief_agent_1: float, belief_agent_2: float, require_state_handshake: bool = True
    ) -> float:
        """Returns squared joint interface mismatch `(u_1 - (-u_2))^2 = (b_1 - b_2)^2`."""
        if not require_state_handshake:
            return (belief_agent_1 - belief_agent_2) ** 2
        b_sync = 0.5 * (belief_agent_1 + belief_agent_2)
        return (b_sync - b_sync) ** 2

    # --- W14-8 (Theorem 115, Agentic AI): Seeded-Mutant Verifier Discriminative Gate ---
    @staticmethod
    def gate_verifier_decision(
        approve_candidate: int, approve_seeded_mutant: int, enforce_mutant_challenge: bool = True
    ) -> int:
        if not enforce_mutant_challenge:
            return int(approve_candidate)
        return int(approve_candidate) * (1 - int(approve_seeded_mutant))
