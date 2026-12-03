#!/usr/bin/env python3
"""
src/wave13_102axis_quaddomain_engine.py
=======================================
Unified 102-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Quad-Domain Engine
implementing Wave 13 (Axes 95-102, Theorems 100-107) across:
  - Autonomous Drones (S^3 Antipodal Geodesic Sign + Tilt-Prioritized Rotor-Failure Control)
  - VLA Robots (Sub-Chunk Receding-Horizon Ensembling + DualVLA Motor-Reasoning PCGrad)
  - World Models (Visibility-Gated Object Permanence + FACT Action-Consequence Grounding)
  - Agentic AIs (Lamport Version-Stamped Context-Rot Tombstoning + Active Canary Checksum)

102-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 51] via Symmetric Lowdin:
       - Axes 0..46  (47): Waves 1-12 active capabilities & sensors
       - Axis 47     (1):  r_tilt_prio_star  (W13-2 Drone ESC rotor-fault tilt priority probe)
       - Axis 48     (1):  r_motor_head_star (W13-4 Robot VLA continuous motor Jacobian anchor)
       - Axis 49     (1):  r_obj_perm_star   (W13-5 World-model occlusion permanence register)
       - Axis 50     (1):  r_canary_obs_star (W13-8 Agentic active invariant canary sensor)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 51] in nullspace(C_star^T):
       - Axes 0..46  (47): Waves 1-12 static & context-gated removals
       - Axis 47     (1):  r_quat_unwind_clean (W13-1 Drone antipodal 360-deg unwinding bias)
       - Axis 48     (1):  r_chunk_open_clean  (W13-3 Robot open-loop chunk boundary jump bias)
       - Axis 49     (1):  r_opt_halluc_clean  (W13-6 World-model success-only optimism bias)
       - Axis 50     (1):  r_ctx_rot_clean     (W13-7 Agentic stale-turn KV aliasing bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 102 axes]:
       - 3,482 / 3,584 (97.15%) free in Qwen2.5-7B; 3,994 / 4,096 (97.51%) free in Llama-3.1-8B;
         5,018 / 5,120 (98.01%) free in Qwen2.5-32B.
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
class MasterSubspaceBank102:
    """102-Axis Orthonormal Subspace Bank (51 Lowdin Control + 51 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 51]
    B_rem_clean: torch.Tensor   # [d, 51]
    U_locked: torch.Tensor      # [d, 102]

    @classmethod
    def build_102_axis(
        cls, C_raw_51: torch.Tensor, B_rem_raw_51: torch.Tensor
    ) -> Tuple["MasterSubspaceBank102", Dict[str, float]]:
        d = C_raw_51.shape[0]
        assert C_raw_51.shape[1] == 51, "Expected 51 active control/sensor columns."
        assert B_rem_raw_51.shape[1] == 51, "Expected 51 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_51)
        B_perp = B_rem_raw_51.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(102, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 51,
            "removed_axes": 51,
            "total_locked_axes": 102,
            "safe_harbor_free_axes": d - 102,
            "safe_harbor_free_pct": round(100.0 * (d - 102) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave13QuadDomainWatchdog:
    """Implements all 8 Wave-13 Quad-Domain Guards (Theorems 100-107)."""
    bank: MasterSubspaceBank102

    # --- W13-1 (Theorem 100, Drone): S^3 Geodesic Shortest-Arc Sign Alignment ---
    @staticmethod
    def quaternion_attitude_error_energy(q_err: np.ndarray, align_hemisphere: bool = True) -> float:
        """q_err = [qw, qx, qy, qz] unit quaternion."""
        q = q_err.astype(np.float64) / (np.linalg.norm(q_err) + 1e-12)
        if align_hemisphere and q[0] < 0.0:
            q = -q
        return float((1.0 - q[0]) ** 2 + np.sum(q[1:] ** 2))

    # --- W13-2 (Theorem 101, Drone): Post-Rotor-Failure Tilt-Prioritized Allocator ---
    @staticmethod
    def allocate_post_failure_thrust(
        thrust_budget: float, req_tilt_xy: float, req_yaw_psi: float, prioritize_tilt: bool = True
    ) -> Tuple[float, float]:
        """Returns (allocated_tilt_xy, allocated_yaw_psi) under motor loss saturation."""
        tot_req = req_tilt_xy + req_yaw_psi
        if tot_req <= thrust_budget:
            return req_tilt_xy, req_yaw_psi
        if not prioritize_tilt:
            scale = thrust_budget / max(1e-12, tot_req)
            return scale * req_tilt_xy, scale * req_yaw_psi
        u_xy = min(thrust_budget, req_tilt_xy)
        u_psi = max(0.0, thrust_budget - u_xy)
        return u_xy, u_psi

    # --- W13-3 (Theorem 102, Robot VLA): Sub-Chunk Re-Anchoring & Temporal Ensembling ---
    @staticmethod
    def execute_vla_chunk_horizon(
        chunk_len_H: int,
        reanchor_stride_S: int,
        step_drift: float,
        u_prev: float,
        u_new: float,
        ensemble_lam: float = 0.35,
        enable_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(terminal_drift_sq, boundary_jerk_sq)`."""
        eff_h = reanchor_stride_S if enable_guard else chunk_len_H
        drift_sq = (eff_h * step_drift) ** 2
        cmd = (ensemble_lam * u_new + (1.0 - ensemble_lam) * u_prev) if enable_guard else u_new
        jerk_sq = (cmd - u_prev) ** 2
        return drift_sq, jerk_sq

    # --- W13-4 (Theorem 103, Robot DualVLA): Motor-Protected Reasoning Gradient Projection ---
    @staticmethod
    def combine_reasoning_and_motor_gradients(
        g_motor: torch.Tensor, g_cot: torch.Tensor, orthogonalize_cot: bool = True
    ) -> Tuple[torch.Tensor, float]:
        """Prevents CoT token gradient interference (`action degeneration`) on motor heads."""
        gm = g_motor.to(torch.float64)
        gc = g_cot.to(torch.float64)
        if orthogonalize_cot:
            dot_mc = float(torch.dot(gm, gc).item())
            if dot_mc < 0.0:
                gm_sq = float(torch.dot(gm, gm).item()) + 1e-12
                gc = gc - (dot_mc / gm_sq) * gm
        g_tot = gm + gc
        motor_descent = float(torch.dot(gm, g_tot).item())
        return g_tot, motor_descent

    # --- W13-5 (Theorem 104, World Model): Visibility-Gated Object-Permanence Register ---
    @staticmethod
    def track_through_occlusion(
        true_positions: List[float], visibility_mask: List[int], use_permanence_register: bool = True
    ) -> List[float]:
        """Tracks moving object across opaque tunnel/screen occlusions (`v_t = 0`)."""
        preds: List[float] = []
        m_prev = true_positions[0]
        v_est = 0.0
        for t, (x_t, vis) in enumerate(zip(true_positions, visibility_mask)):
            if not use_permanence_register:
                preds.append(float(vis) * x_t)
            else:
                if vis == 1:
                    if t > 0:
                        v_est = x_t - m_prev
                    m_curr = x_t
                else:
                    m_curr = m_prev + v_est
                preds.append(m_curr)
                m_prev = m_curr
        return preds

    # --- W13-6 (Theorem 105, World Model FACT): Failure-Aware Action-Consequence Predictor ---
    @staticmethod
    def predict_action_consequence(
        action_is_bad: bool, v_fail: float, v_succ: float, causal_action_weight: float, enforce_fact_split: bool = True
    ) -> float:
        if not action_is_bad:
            return v_succ
        a_eff = 1.0 if enforce_fact_split else causal_action_weight
        return a_eff * v_fail + (1.0 - a_eff) * v_succ

    # --- W13-7 (Theorem 106, Agentic AI): Lamport-Timestamped Context-Rot Tombstoner ---
    @staticmethod
    def resolve_versioned_context_key(
        history_entries: List[Tuple[int, float, float]], enforce_lamport_tombstone: bool = True
    ) -> float:
        """`history_entries`: list of `(lamport_ts, raw_attn_weight, value)` for a state key."""
        if not enforce_lamport_tombstone:
            w_sum = sum(w for _, w, _ in history_entries) + 1e-12
            return sum(w * val for _, w, val in history_entries) / w_sum
        latest_entry = max(history_entries, key=lambda item: item[0])
        return float(latest_entry[2])

    # --- W13-8 (Theorem 107, Agentic AI): Active Canary Semantic Invariant Probe ---
    @staticmethod
    def monitor_pipeline_mutation(
        e_visible: float, e_silent_kernel: float, canary_gain: float = 1.0, inject_canary: bool = True
    ) -> Dict[str, object]:
        """Detects silent field drops/corruptions invisible to HTTP-200 / schema-only monitors."""
        if not inject_canary:
            alarm_sq = e_visible ** 2
        else:
            alarm_sq = (e_visible ** 2) + ((canary_gain * e_silent_kernel) ** 2)
        return {"alarm_triggered": alarm_sq > 1e-9, "observed_anomaly_sq": alarm_sq}
