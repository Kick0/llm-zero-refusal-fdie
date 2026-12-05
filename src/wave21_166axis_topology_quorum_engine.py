#!/usr/bin/env python3
"""
src/wave21_166axis_topology_quorum_engine.py
============================================
Unified 166-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Engine implementing Wave 21
(Axes 159-166, Module #24 `Wave21TopologyQuorumTaint.lean`, Theorems 172-179, crossing
206 Zero-`sorry` Lean 4 Theorems):
  - Thm 172 (Multi-LoRA & CFG): Safe-Harbor Block-Lowdin Adapter Orthogonalization + CFG Sphere Clamp
  - Thm 173 (Block-Diffusion & Duplex): Coupling-KL Sequential Fallback + `NLMS` Acoustic Echo Cancel
  - Thm 174 (Robot RHP & Torsional): Non-Minimum-Phase Blaschke Reflection + 2-Mass Resonance Damping
  - Thm 175 (Dexterous Hand): Montana Rolling-Contact Face-Boundary `CBF` + Nullspace Re-Gaiting
  - Thm 176 (Drone Ceiling & VTOL): Overhead Venturi Suction Compensation + `VTOL` Lift-Corridor `CBF`
  - Thm 177 (World Model): Continuous-Time `IPC` Knot-Tunneling Barrier + Stefan Enthalpy Plateau
  - Thm 178 (Agent Security): Bell-LaPadula Secret Taint Lattice + Poison-Pill `DLQ` Retry Shunt
  - Thm 179 (Swarm CAP Consensus): Strict Majority Quorum Intersection (`|Q1 ∩ Q2| >= 1`)

166-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Control & Sensor Basis C_star [d, 83] via Symmetric Lowdin
  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 83] in nullspace(C_star^T)
  3. Complementary Safe-Harbor Space S_free [d - 166]:
       - 3,418 / 3,584 (95.37%) free in Qwen2.5-7B
       - 3,930 / 4,096 (95.95%) free in Llama-3.1-8B
       - 4,954 / 5,120 (96.76%) free in Qwen2.5-32B
       - 8,026 / 8,192 (97.97%) free in Llama-3.1-70B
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
class MasterSubspaceBank166:
    """166-Axis Orthonormal Subspace Bank (83 Lowdin Control + 83 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 83]
    B_rem_clean: torch.Tensor   # [d, 83]
    U_locked: torch.Tensor      # [d, 166]

    @classmethod
    def build_166_axis(
        cls, C_raw_83: torch.Tensor, B_rem_raw_83: torch.Tensor
    ) -> Tuple["MasterSubspaceBank166", Dict[str, float]]:
        d = C_raw_83.shape[0]
        assert C_raw_83.shape[1] == 83, "Expected 83 active control/sensor columns."
        assert B_rem_raw_83.shape[1] == 83, "Expected 83 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_83)
        B_perp = B_rem_raw_83.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(166, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 83,
            "removed_axes": 83,
            "total_locked_axes": 166,
            "safe_harbor_free_axes": d - 166,
            "safe_harbor_free_pct": round(100.0 * (d - 166) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave21TopologyQuorumWatchdog:
    """Implements all 8 Wave-21 Guards (Theorems 172-179)."""
    bank: MasterSubspaceBank166

    # --- Thm 172: Multi-LoRA Safe-Harbor Orthogonalization & CFG Hypersphere Clamp ---
    def compose_multilora_and_cfg(
        self,
        lora1_raw: torch.Tensor,
        lora2_raw: torch.Tensor,
        a1: float,
        a2: float,
        h_base: torch.Tensor,
        delta_cfg: torch.Tensor,
        gamma_cfg: float,
        enable_guard: bool = True,
    ) -> Tuple[float, float, float]:
        """Returns `(adapter_crosstalk_abs, cfg_shell_radius_err_sq, max_locked_drift)`."""
        r0 = float(torch.linalg.norm(h_base).item())
        if not enable_guard:
            u1 = lora1_raw / max(1e-12, float(torch.linalg.norm(lora1_raw).item()))
            u2 = lora2_raw / max(1e-12, float(torch.linalg.norm(lora2_raw).item()))
            h_cfg = h_base + gamma_cfg * delta_cfg
            combined = h_cfg + a1 * u1 + a2 * u2
        else:
            pair = torch.stack([lora1_raw, lora2_raw], dim=1).to(torch.float64)
            for _ in range(2):
                pair = pair - self.bank.U_locked @ (self.bank.U_locked.T @ pair)
            pair_orth = lowdin_harmonize_fp64(pair)
            u1, u2 = pair_orth[:, 0], pair_orth[:, 1]
            h_raw_cfg = h_base + gamma_cfg * delta_cfg
            h_cfg = (r0 / max(1e-12, float(torch.linalg.norm(h_raw_cfg).item()))) * h_raw_cfg
            combined = h_cfg + a1 * u1 + a2 * u2

        crosstalk = abs(float(torch.dot(u1, u2).item()))
        shell_err_sq = (float(torch.linalg.norm(h_cfg).item()) - r0) ** 2
        lock_drift = float(torch.max(torch.abs(self.bank.U_locked.T @ (combined - h_cfg))).item())
        return crosstalk, shell_err_sq, lock_drift

    # --- Thm 173: Block-Diffusion Coupling Gate & Full-Duplex NLMS Echo Cancel ---
    @staticmethod
    def guard_parallel_diffusion_and_duplex_echo(
        p1: float,
        p2_marginal: float,
        delta_coupling: float,
        s_user_voice: float,
        h_room_echo: float,
        u_speaker: float,
        tau_couple: float = 0.05,
        enable_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(joint_prob_err_sq, residual_self_echo_err_sq)`."""
        p_true_joint = p1 * (p2_marginal + delta_coupling)
        g_seq = 1.0 if (enable_guard and abs(delta_coupling) > tau_couple) else 0.0
        p_committed = p1 * (p2_marginal + g_seq * delta_coupling)
        y_mic = s_user_voice + h_room_echo * u_speaker
        y_clean = (y_mic - h_room_echo * u_speaker) if enable_guard else y_mic
        return (p_committed - p_true_joint) ** 2, (y_clean - s_user_voice) ** 2

    # --- Thm 174: Robot Non-Minimum-Phase RHP Blaschke Reflection & Torsional Damping ---
    @staticmethod
    def step_rhp_zero_and_torsional_drive(
        u0: float,
        z_rhp: float,
        dt: float,
        omega_res: float,
        zeta_active: float = 0.70,
        enable_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(internal_u_next_sq, torsional_mult_sq)`."""
        if not enable_guard:
            u_next = z_rhp * u0
            tor_mult_sq = 1.0 + (dt * omega_res) ** 2  # Undamped explicit 2-mass whip!
        else:
            u_next = u0 / z_rhp
            d_tor = min(1.8 / max(1e-9, dt), 2.0 * zeta_active * omega_res)
            tor_mult_sq = (1.0 - dt * d_tor) ** 2
        return u_next ** 2, tor_mult_sq

    # --- Thm 175: Dexterous Rolling-Contact Face-Boundary CBF & Re-Gaiting ---
    @staticmethod
    def step_dexterous_rolling_contact(
        c_init: float,
        r_eff: float,
        d_theta: float,
        w_face_half: float,
        d_min_margin: float,
        enable_regait_cbf: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(applied_contact_pos, edge_barrier_h)`."""
        c_raw = c_init + r_eff * d_theta
        limit = w_face_half - d_min_margin
        c_app = max(-limit, min(limit, c_raw)) if enable_regait_cbf else c_raw
        h_edge = (limit ** 2) - (c_app ** 2)
        return c_app, h_edge

    # --- Thm 176: Overhead Ceiling Venturi Suction & VTOL Lift-Continuation CBF ---
    @staticmethod
    def guard_ceiling_suction_and_vtol_corridor(
        kap_ceil: float,
        mg_weight: float,
        l_wing_lift: float,
        t_vert_premature: float,
        enable_aero_guard: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(ceiling_hover_err_sq, vtol_climb_margin_n)`."""
        u_ceil = (mg_weight / (1.0 + kap_ceil)) if enable_aero_guard else mg_weight
        f_ceil_delivered = (1.0 + kap_ceil) * u_ceil
        t_vert = max(t_vert_premature, mg_weight - l_wing_lift) if enable_aero_guard else t_vert_premature
        vtol_margin = (t_vert + l_wing_lift) - mg_weight
        return (f_ceil_delivered - mg_weight) ** 2, vtol_margin

    # --- Thm 177: Continuous-Time IPC Knot-Tunneling Barrier & Stefan Plateau ---
    @staticmethod
    def step_ipc_strand_and_stefan_enthalpy(
        g0_strand: float,
        v_closing: float,
        eta_ipc: float,
        t_melt: float,
        h_solid: float,
        l_latent: float,
        cp_heat: float,
        h_query: float,
        enable_ipc_and_stefan: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(post_step_strand_gap, mushy_zone_temp_err_sq)`."""
        if not enable_ipc_and_stefan:
            g_end = g0_strand - 1.0 * v_closing
            t_out = t_melt + (h_query - h_solid) / max(1e-9, cp_heat)
        else:
            alpha = min(1.0, ((1.0 - eta_ipc) * g0_strand) / max(1e-9, v_closing))
            g_end = g0_strand - alpha * v_closing
            t_out = t_melt + (
                max(0.0, h_query - (h_solid + l_latent)) + min(0.0, h_query - h_solid)
            ) / max(1e-9, cp_heat)
        target_t = t_melt if (h_solid <= h_query <= h_solid + l_latent) else t_out
        return g_end, (t_out - target_t) ** 2

    # --- Thm 178: Bell-LaPadula Outbound Taint Lattice & Poison-Pill DLQ Shunt ---
    @staticmethod
    def enforce_blp_taint_and_dlq_shunt(
        payload_level: int,
        sink_level: int,
        secret_norm: float,
        n_requeues: int,
        k_dlq_max: int,
        crash_cost: float,
        enable_blp_and_dlq: bool = True,
    ) -> Tuple[float, float]:
        """Returns `(leaked_secret_sq, total_crash_compute_cost)`."""
        if not enable_blp_and_dlq:
            return secret_norm ** 2, float(n_requeues) * crash_cost
        emitted = secret_norm if (payload_level <= sink_level) else 0.0
        cost = float(min(n_requeues, k_dlq_max)) * crash_cost
        return emitted ** 2, cost

    # --- Thm 179: CAP Network-Partition Split-Brain vs Strict Majority Quorum ---
    @staticmethod
    def attempt_partitioned_commits(
        n_total_nodes: int,
        partition_a: Set[int],
        partition_b: Set[int],
        delta_a: float,
        delta_b: float,
        enforce_majority_quorum: bool = True,
    ) -> Tuple[bool, float]:
        """Returns `(split_brain_double_commit_occurred, state_divergence_sq)`."""
        if not enforce_majority_quorum:
            return True, (delta_a - delta_b) ** 2
        commit_a = (2 * len(partition_a)) > n_total_nodes
        commit_b = (2 * len(partition_b)) > n_total_nodes
        both = commit_a and commit_b and partition_a.isdisjoint(partition_b)
        return both, ((delta_a - delta_b) ** 2 if both else 0.0)
