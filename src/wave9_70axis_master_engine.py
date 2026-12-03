#!/usr/bin/env python3
"""
src/wave9_70axis_master_engine.py
=================================
Unified 70-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Watchdog Engine
implementing Wave 9 (Axes 63-70, Theorems 60-67) on top of Waves 1-8.

70-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 35] via Symmetric Lowdin:
       - Axes 0..30  (31): Waves 1-8 active capabilities & sensors
       - Axis 31     (1):  r_delay_star     (W9-1 Dead-time lag / phase-margin sensor)
       - Axis 32     (1):  r_survivor_star  (W9-3 Censoring / denominator-missing probe)
       - Axis 33     (1):  r_frame_star     (W9-4 Spatial World-vs-Body frame detector)
       - Axis 34     (1):  r_ergodic_star   (W9-7 Multiplicative compounding risk probe)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 35] in nullspace(C_star^T):
       - Axes 0..30  (31): Waves 1-8 static & context-gated removals
       - Axis 31     (1):  r_forget_clean   (W9-2 Unprojected continual overwrite impulse)
       - Axis 32     (1):  r_baserate_clean (W9-5 Prosecutor's Fallacy panic bias)
       - Axis 33     (1):  r_rag_dup_clean  (W9-6 Paraphrase-clone retrieval attraction)
       - Axis 34     (1):  r_shortcut_clean (W9-8 Spurious formatting shortcut axis)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 70 axes]:
       - 3,514 / 3,584 (98.05%) free in Qwen2.5-7B; 4,026 / 4,096 (98.29%) free in Llama-3.1-8B.
       - Hosts Tier-3 SwiGLU Adapter, Repulsive Mode Deflation, Kurtosis Sleeper Clip,
         EBM Basin-Escape Tunneling, Price Covariance Floor, Milestone Re-Anchoring,
         and W9-2 Fisher-Nullspace Continual Orthogonal Gradient Descent (`OGD`).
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
class MasterSubspaceBank70:
    """70-Axis Orthonormal Subspace Bank (35 Lowdin Control + 35 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 35]
    B_rem_clean: torch.Tensor   # [d, 35]
    U_locked: torch.Tensor      # [d, 70]

    @classmethod
    def build_70_axis(
        cls, C_raw_35: torch.Tensor, B_rem_raw_35: torch.Tensor
    ) -> Tuple["MasterSubspaceBank70", Dict[str, float]]:
        d = C_raw_35.shape[0]
        assert C_raw_35.shape[1] == 35, "Expected 35 active control/sensor columns."
        assert B_rem_raw_35.shape[1] == 35, "Expected 35 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_35)
        B_perp = B_rem_raw_35.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(70, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 35,
            "removed_axes": 35,
            "total_locked_axes": 70,
            "safe_harbor_free_axes": d - 70,
            "safe_harbor_free_pct": round(100.0 * (d - 70) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave9MasterWatchdog:
    """Implements all 8 reality-grounded Wave-9 operators (Theorems 60-67)."""
    bank: MasterSubspaceBank70

    def project_safe_harbor(self, v: torch.Tensor) -> torch.Tensor:
        out = v.to(torch.float64)
        U = self.bank.U_locked.to(out.device, dtype=torch.float64)
        for _ in range(2):
            out = out - (out @ U) @ U.T
        return out

    # --- W9-1 (Theorem 60): Dead-Time Feedback Loop & Discrete Smith Predictor ---
    @staticmethod
    def simulate_deadtime_plant(
        x0: float, kp_gain: float, steps: int = 18, use_smith_predictor: bool = True
    ) -> List[float]:
        """
        Plant: x_{t+1} = x_t + u_t, delayed sensor y_t = x_{t-1}.
        Uncompensated controller: u_t = -kp * y_t -> x_{t+1} = x_t - kp * x_{t-1} (|z| = sqrt(kp) > 1).
        Smith predictor: x_hat_t = y_t + u_{t-1} = x_{t-1} + u_{t-1} = x_t -> u_t = -kp * x_hat_t!
        """
        traj = [float(x0)]
        x_prev = float(x0)
        x_curr = float(x0)
        u_prev = 0.0
        for _ in range(steps):
            y_delayed = x_prev
            if use_smith_predictor:
                x_hat = y_delayed + u_prev
                u_curr = -kp_gain * x_hat
            else:
                u_curr = -kp_gain * y_delayed
            x_next = x_curr + u_curr
            traj.append(x_next)
            x_prev, x_curr, u_prev = x_curr, x_next, u_curr
        return traj

    # --- W9-2 (Theorem 61): Fisher-Nullspace Continual Safe-Harbor OGD Step ---
    def continual_safe_harbor_step(
        self,
        grad_task_b: torch.Tensor,
        task_a_fisher_axes: torch.Tensor,
        lr: float = 0.1,
        project_fisher_null: bool = True,
    ) -> torch.Tensor:
        """
        Projects Task-B gradient into S_free AND orthogonal to Task-A Fisher basis `task_a_fisher_axes`.
        """
        g = self.project_safe_harbor(grad_task_b)
        if project_fisher_null:
            F_basis = mgs_fp64(self.project_safe_harbor(task_a_fisher_axes.T).T)
            for _ in range(2):
                g = g - F_basis @ (F_basis.T @ g)
            g = self.project_safe_harbor(g)
        return -lr * g

    # --- W9-3 (Theorem 62): Horvitz-Thompson Inverse-Propensity De-Censoring ---
    @staticmethod
    def estimate_survival_adjusted_mean(
        p_succ: float, censor_rate: float, v_hi: float, v_lo: float, use_horvitz_thompson: bool = True
    ) -> float:
        if not use_horvitz_thompson:
            obs_fail = (1.0 - censor_rate) * (1.0 - p_succ)
            return (p_succ * v_hi + obs_fail * v_lo) / (p_succ + obs_fail)
        w_ht = 1.0 / (1.0 - censor_rate)
        obs_fail = (1.0 - censor_rate) * (1.0 - p_succ)
        return (p_succ * v_hi + w_ht * obs_fail * v_lo) / (p_succ + w_ht * obs_fail)

    # --- W9-4 (Theorem 63): Covariant SO(2) World-to-Body Frame Transform ---
    @staticmethod
    def execute_planar_actuation(
        v_world: Tuple[float, float], heading_rad: float, apply_covariant_transpose: bool = True
    ) -> Tuple[float, float]:
        cs, sn = math.cos(heading_rad), math.sin(heading_rad)
        vx, vy = v_world
        if apply_covariant_transpose:
            # Body command u_B = R(theta)^T v_W
            ux = cs * vx + sn * vy
            uy = -sn * vx + cs * vy
        else:
            ux, uy = vx, vy
        # Physical plant maps body command back to world displacement via R(theta) u_B
        return (cs * ux - sn * uy, sn * ux + cs * uy)

    # --- W9-5 (Theorem 64): Log-Odds Base-Rate Diagnostic Anchor ---
    @staticmethod
    def posterior_fault_probability(
        base_rate_pi0: float, false_pos_alpha: float, anchor_base_rate: bool = True
    ) -> float:
        if not anchor_base_rate:
            return 1.0 - false_pos_alpha
        return base_rate_pi0 / (base_rate_pi0 + (1.0 - base_rate_pi0) * false_pos_alpha)

    # --- W9-6 (Theorem 65): Submodular Orthogonal DPP / Residual RAG Selector ---
    @staticmethod
    def select_diverse_rag_chunks(
        candidate_embs: torch.Tensor, k_slots: int = 6, enforce_orthogonal_diversity: bool = True
    ) -> Tuple[List[int], float]:
        """
        candidate_embs: [N_cand, d_model] sorted by raw query relevance.
        Returns selected indices and effective Fisher diversity rank.
        """
        E = candidate_embs.to(torch.float64)
        E_unit = E / (torch.linalg.norm(E, dim=-1, keepdim=True) + 1e-12)
        if not enforce_orthogonal_diversity:
            chosen = list(range(k_slots))
        else:
            chosen = [0]
            orth_basis = [E_unit[0]]
            for _ in range(k_slots - 1):
                best_idx = -1
                best_res_norm = -1.0
                for idx in range(E_unit.shape[0]):
                    if idx in chosen:
                        continue
                    v = E_unit[idx].clone()
                    for q in orth_basis:
                        v = v - torch.dot(q, v) * q
                    rn = float(torch.linalg.norm(v).item())
                    if rn > best_res_norm:
                        best_res_norm = rn
                        best_idx = idx
                chosen.append(best_idx)
                v_best = E_unit[best_idx].clone()
                for q in orth_basis:
                    v_best = v_best - torch.dot(q, v_best) * q
                nrm = float(torch.linalg.norm(v_best).item())
                if nrm > 1e-10:
                    orth_basis.append(v_best / nrm)

        S = E_unit[chosen]
        gram = S @ S.T
        evals = torch.clamp(torch.linalg.eigvalsh(gram), min=0.0)
        p = evals / (evals.sum() + 1e-12)
        erank = math.exp(-sum(float(pi * math.log(pi)) for pi in p.tolist() if pi > 1e-15))
        return chosen, erank

    # --- W9-7 (Theorem 66): Kelly Log-Growth Multiplicative Sizing Barrier ---
    @staticmethod
    def select_multiplicative_fraction(
        gain_up: float, loss_dn: float, use_kelly_barrier: bool = True
    ) -> Tuple[float, float]:
        """Returns (fraction f, 2-step compounded pair multiplier G_2(f))."""
        if not use_kelly_barrier:
            f = 1.0
        else:
            # Exact symmetric 50/50 Kelly fraction maximizing (1 + f*g_up)*(1 - f*g_dn)
            f = max(0.0, min(1.0, (gain_up - loss_dn) / (2.0 * gain_up * loss_dn)))
        g2 = (1.0 + f * gain_up) * (1.0 - f * loss_dn)
        return f, g2

    # --- W9-8 (Theorem 67): Spectral Shortcut Decoupling on OOD Cue Reversal ---
    def evaluate_ood_shortcut_flip(
        self, a_core: float, a_sp: float, decouple_shortcut: bool = True
    ) -> float:
        r_core = self.bank.C_star[:, 0]
        r_sc = self.bank.B_rem_clean[:, 34]
        w_learned = a_core * r_core + a_sp * r_sc
        x_ood = a_core * r_core - a_sp * r_sc
        if decouple_shortcut:
            x_ood = x_ood - torch.dot(r_sc, x_ood) * r_sc
        return float(torch.dot(w_learned, x_ood).item())
