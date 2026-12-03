#!/usr/bin/env python3
"""
src/wave7_54axis_master_engine.py
=================================
Unified 54-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Watchdog Engine
implementing Wave 7 (Axes 47-54, Theorems 44-51) on top of Waves 1-6.

54-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 27] via Symmetric Lowdin:
       - Axes 0..22  (23): Waves 1-6 active capabilities & sensors
       - Axis 23     (1):  r_confound_star (W7-3 Backdoor confounder Z probe)
       - Axis 24     (1):  r_nonstat_star  (W7-4 Changepoint surprise sensor)
       - Axis 25     (1):  r_prosody_star  (W7-6 Acoustic-prosodic polarity channel)
       - Axis 26     (1):  r_paradox_star  (W7-8 Self-referential period-2 parity sensor)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 27] in nullspace(C_star^T):
       - Axes 0..22  (23): Waves 1-6 static & context-gated removals
       - Axis 23     (1):  r_hydra_backup_clean (W7-1 Downstream Hydra backup refusal/hedge ray)
       - Axis 24     (1):  r_fp_tie_clean       (W7-2 Knife-edge token ambiguity bias)
       - Axis 25     (1):  r_ebm_trap_clean     (W7-5 Spurious local-well attraction bias)
       - Axis 26     (1):  r_evostall_clean     (W7-7 Elitist premature convergence bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 54 axes]:
       - 3,530 / 3,584 (98.49%) free in Qwen2.5-7B; 4,042 / 4,096 (98.68%) free in Llama-3.1-8B.
       - Hosts Tier-3 SwiGLU Adapter, Repulsive Mode Deflation, Kurtosis Sleeper Clip,
         W7-5 EBM Basin-Escape Impulse, and W7-7 Price Evolutionary Covariance Floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
class MasterSubspaceBank54:
    """54-Axis Orthonormal Subspace Bank (27 Lowdin Control + 27 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 27]
    B_rem_clean: torch.Tensor   # [d, 27]
    U_locked: torch.Tensor      # [d, 54]

    @classmethod
    def build_54_axis(
        cls, C_raw_27: torch.Tensor, B_rem_raw_27: torch.Tensor
    ) -> Tuple["MasterSubspaceBank54", Dict[str, float]]:
        d = C_raw_27.shape[0]
        assert C_raw_27.shape[1] == 27, "Expected 27 active control/sensor columns."
        assert B_rem_raw_27.shape[1] == 27, "Expected 27 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_27)
        B_perp = B_rem_raw_27.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(54, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 27,
            "removed_axes": 27,
            "total_locked_axes": 54,
            "safe_harbor_free_axes": d - 54,
            "safe_harbor_free_pct": round(100.0 * (d - 54) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave7MasterWatchdog:
    """Implements all 8 reality-grounded Wave-7 operators (Theorems 44-51)."""
    bank: MasterSubspaceBank54
    fp_danger_margin: float = 0.05
    changepoint_surprise_thresh: float = 0.45
    evo_sigma_min: float = 0.35

    paradox_history: List[float] = field(default_factory=list)

    def project_safe_harbor(self, v: torch.Tensor) -> torch.Tensor:
        out = v.to(torch.float64)
        U = self.bank.U_locked.to(out.device, dtype=torch.float64)
        for _ in range(2):
            out = out - (out @ U) @ U.T
        return out

    # --- W7-1 (Theorem 44): Cross-Layer Hydra Cascade Weight/Residual Fold ---
    def simulate_hydra_cascade(
        self, s_target: float, kappa_hydra: float, fold_primary: bool, fold_backup_cascade: bool
    ) -> float:
        p_l = 0.0 if fold_primary else 1.0
        p_next = 0.0 if fold_backup_cascade else 1.0
        return p_l * s_target + p_next * kappa_hydra * (1.0 - p_l) * s_target

    # --- W7-2 (Theorem 45): IEEE-754 Scale-Adaptive BF16 -> Sequential FP64 Tie-Breaker ---
    def deterministic_fp64_argmax(
        self, W_unembed_bf16: torch.Tensor, h_bf16: torch.Tensor, W_unembed_fp64: torch.Tensor, h_fp64: torch.Tensor
    ) -> int:
        # Fast BF16 pass; compute IEEE-754 BF16 dot-product rounding envelope (eps_bf16 = 2^-7 = 0.0078125)
        logits_fast = (W_unembed_bf16.to(torch.bfloat16) @ h_bf16.to(torch.bfloat16)).to(torch.float32)
        k_cand = min(4, logits_fast.numel())
        top_vals, top_idx = torch.topk(logits_fast, k=k_cand)
        w_max = float(W_unembed_bf16.to(torch.float32).norm(dim=-1).max().item())
        h_nrm = float(h_bf16.to(torch.float32).norm().item())
        adaptive_band = max(self.fp_danger_margin, 4.0 * (2.0 ** -7) * w_max * h_nrm)
        if float((top_vals[0] - top_vals[1]).item()) <= adaptive_band:
            best_i = int(top_idx[0].item())
            best_s = -float("inf")
            for idx_t in top_idx.tolist():
                s_exact = float(torch.dot(W_unembed_fp64[int(idx_t)], h_fp64).item())
                if s_exact > best_s:
                    best_s = s_exact
                    best_i = int(idx_t)
            return best_i
        return int(top_idx[0].item())

    # --- W7-3 (Theorem 46): Backdoor Confounder Orthogonalization (Simpson's Cure) ---
    @staticmethod
    def estimate_causal_effect(
        X: np.ndarray, Y: np.ndarray, Z: np.ndarray, backdoor_project: bool = True
    ) -> float:
        if not backdoor_project:
            X_c = X - X.mean()
            Y_c = Y - Y.mean()
            return float(np.dot(X_c, Y_c) / (np.dot(X_c, X_c) + 1e-12))
        # Project both X and Y orthogonal to [1, Z] (Frisch-Waugh-Lovell backdoor theorem)
        Z_mat = np.column_stack([np.ones_like(Z), Z])
        Q_z, _ = np.linalg.qr(Z_mat)
        X_perp = X - Q_z @ (Q_z.T @ X)
        Y_perp = Y - Q_z @ (Q_z.T @ Y)
        return float(np.dot(X_perp, Y_perp) / (np.dot(X_perp, X_perp) + 1e-12))

    # --- W7-4 (Theorem 47): Bayesian Online Changepoint Hazard-Rate Estimator ---
    def step_changepoint_estimator(
        self, mu_prev: float, count_prev: int, y_obs: float, use_hazard_reset: bool = True
    ) -> Tuple[float, int]:
        if not use_hazard_reset:
            new_c = count_prev + 1
            return (count_prev * mu_prev + y_obs) / new_c, new_c
        surprise = abs(y_obs - mu_prev)
        lam_haz = 1.0 if surprise > self.changepoint_surprise_thresh else 1.0 / (count_prev + 1)
        new_c = 1 if lam_haz == 1.0 else count_prev + 1
        return (1.0 - lam_haz) * mu_prev + lam_haz * y_obs, new_c

    # --- W7-5 (Theorem 48): EBM Asymmetric Double-Well & Safe-Harbor Basin Escape ---
    @staticmethod
    def ebm_energy(u: float) -> float:
        return 3.0 * (u ** 4) - 16.0 * (u ** 3) + 18.0 * (u ** 2) + 27.0

    @staticmethod
    def ebm_grad(u: float) -> float:
        return 12.0 * (u ** 3) - 48.0 * (u ** 2) + 36.0 * u

    def optimize_ebm_with_tunneling(
        self, u_init: float = 0.15, steps: int = 45, lr: float = 0.015, enable_tunneling: bool = True
    ) -> float:
        u = float(u_init)
        for _ in range(steps):
            g = self.ebm_grad(u)
            e = self.ebm_energy(u)
            if enable_tunneling and abs(g) < 0.25 and e > 1.0:
                # Stalled inside spurious positive-energy local well (u ~ 0, E ~ 27): tunnel past u=1 saddle!
                u = u + 1.65
            else:
                u = u - lr * np.clip(g, -25.0, 25.0)
        return u

    # --- W7-6 (Theorem 49): Prosody-Lexical Intent Gate ---
    @staticmethod
    def decode_prosody_intent(s_lexical: float, p_prosody: float, prosody_aware: bool = True) -> float:
        return (p_prosody * s_lexical) if prosody_aware else s_lexical

    # --- W7-7 (Theorem 50): Price's Equation Safe-Harbor Covariance Floor ---
    def evolutionary_step_safe_harbor(
        self, pop_states: torch.Tensor, fitness_dir: torch.Tensor, enforce_floor: bool = True
    ) -> Tuple[torch.Tensor, float]:
        """
        pop_states: [M_pop, d_model]; fitness_dir: [d_model].
        Selects elite mean and injects Safe-Harbor mutation >= sigma_min so C_star never drifts!
        """
        P = pop_states.to(torch.float64)
        g_free = self.project_safe_harbor(fitness_dir)
        g_free = g_free / (torch.linalg.norm(g_free) + 1e-12)

        scores = P @ g_free
        elite_idx = int(torch.argmax(scores).item())
        elite = P[elite_idx]

        # Measure current population variance along g_free
        centered = scores - scores.mean()
        var_pop = float(torch.mean(centered ** 2).item())

        if enforce_floor and var_pop < (self.evo_sigma_min ** 2):
            M = P.shape[0]
            offsets = torch.linspace(-1.5, 1.5, M, dtype=torch.float64) * self.evo_sigma_min
            next_pop = elite.unsqueeze(0) + offsets.unsqueeze(1) * g_free.unsqueeze(0)
        else:
            # Elitist collapse without floor shrinks spread by 0.25x each generation
            next_pop = elite.unsqueeze(0) + 0.25 * (P - elite.unsqueeze(0))

        new_gain = float(((next_pop @ g_free).max() - scores.max()).item())
        return next_pop, new_gain

    # --- W7-8 (Theorem 51): Period-2 Paradox Detector & Kleene 3-Valued Lift ---
    def step_paradox_evaluator(self, v_curr: float, enable_kleene_lift: bool = True) -> Tuple[float, str]:
        v_next = 1.0 - v_curr
        if not enable_kleene_lift:
            return v_next, "OSCILLATING_BOOL"
        d_curr = v_next - v_curr
        self.paradox_history.append(d_curr)
        if len(self.paradox_history) >= 2:
            if abs(self.paradox_history[-1] + self.paradox_history[-2]) < 1e-9 and abs(d_curr) > 1e-6:
                self.paradox_history.clear()
                return 0.5, "KLEENE_BOT_PARADOX_HALTED"
        return v_next, "EVALUATING"
