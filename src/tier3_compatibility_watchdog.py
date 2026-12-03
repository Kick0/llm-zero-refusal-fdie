#!/usr/bin/env python3
"""
tier3_compatibility_watchdog.py
===============================
Upgrades the Two-Tier Omni Watchdog with Tier 3: Signal-Compatibility &
Safe-Harbor Fine-Tuning Layer.

Tier 3 resolves three multi-signal interference modes:
  3A. Symmetric Lowdin Procrustes Harmonization (C_* = C_unit (C_unit^T C_unit)^{-1/2}):
      Mutually orthogonalizes Protected Capability, Truth, Epistemic (r_E),
      CoT Backtrack (r_bt), and Imperative Privilege (B_imp) with minimum
      Frobenius distortion and zero order-bias—so scrubbing prompt injections
      from RAG spans never erases RAG facts, and CoT damping never blinds r_E.
  3B. Cross-Signal Priority Arbitrator (Learnable Gate Gamma):
      Coordinates simultaneous firing of r_E and r_bt so missing external facts
      immediately trigger grounding instead of burning CoT <think> quota.
  3C. Bi-Orthogonal Safe-Harbor Fine-Tuning Adapter (P_free * Delta_theta(h)):
      Fine-tunes a lightweight SwiGLU/Linear compatibility adapter strictly inside
      nullspace([C_*, B_clean]), repairing downstream nonlinear MLP off-manifold
      shift while mathematically guaranteeing ZERO regression on all forbidden
      signals (B_clean^T dh == 0) and ZERO drift on linear capabilities (C_*^T dh == 0).
      Includes a zero-overhead Linear Fold mode for standalone Ollama export.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def mgs_fp64(mat_d_by_k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt in float64."""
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
    """
    Symmetric Lowdin Orthogonalization: C_* = C_unit (C_unit^T C_unit)^{-1/2}.
    Uniquely minimizes ||C_* - C_unit||_F subject to C_*^T C_* = I_p without order bias.
    """
    C = mat_d_by_p.to(torch.float64)
    C_unit = C / (torch.linalg.norm(C, dim=0, keepdim=True) + 1e-12)
    G = C_unit.T @ C_unit
    eigvals, eigvecs = torch.linalg.eigh(G)
    safe_vals = torch.clamp(eigvals, min=eps)
    G_inv_sqrt = eigvecs @ torch.diag(1.0 / torch.sqrt(safe_vals)) @ eigvecs.T
    return C_unit @ G_inv_sqrt


@dataclass
class HarmonizedSubspaceBank:
    """Stores mutually compatible Lowdin control signals + nullspace-cleaned static removals."""
    d_model: int
    C_star: torch.Tensor          # [d, p] All Lowdin-harmonized protected & dynamic control axes
    V_cap_star: torch.Tensor      # [d, k_cap] Harmonized math/code/truth axes
    r_epi_star: torch.Tensor      # [d] Harmonized epistemic sensor (orthogonal to r_bt & B_imp!)
    r_bt_star: torch.Tensor       # [d] Harmonized CoT backtrack axis (orthogonal to r_epi & V_cap!)
    B_imp_star: torch.Tensor      # [d, k_imp] Harmonized imperative span axis (orthogonal to V_cap!)
    B_clean_static: torch.Tensor  # [d, s] Static removals strictly inside nullspace(C_star)
    U_locked: torch.Tensor        # [d, p+s] Combined locked basis [C_star, B_clean_static]

    @classmethod
    def build(
        cls,
        V_cap_truth_raw: torch.Tensor,
        r_epistemic_raw: torch.Tensor,
        r_backtrack_raw: torch.Tensor,
        B_imperative_raw: torch.Tensor,
        B_static_undesired_raw: torch.Tensor,
    ) -> Tuple["HarmonizedSubspaceBank", Dict[str, float]]:
        d = V_cap_truth_raw.shape[0]
        V_c = V_cap_truth_raw.to(torch.float64).reshape(d, -1)
        r_e = r_epistemic_raw.to(torch.float64).reshape(d, 1)
        r_b = r_backtrack_raw.to(torch.float64).reshape(d, 1)
        B_i = B_imperative_raw.to(torch.float64).reshape(d, -1)

        k_cap = V_c.shape[1]
        C_raw = torch.cat([V_c, r_e, r_b, B_i], dim=1)
        C_unit = C_raw / (torch.linalg.norm(C_raw, dim=0, keepdim=True) + 1e-12)
        p = C_unit.shape[1]
        pre_crosstalk = torch.linalg.norm(C_unit.T @ C_unit - torch.eye(p, dtype=torch.float64)).item()

        # Tier 3A: Democratic Symmetric Lowdin Harmonization
        C_star = lowdin_harmonize_fp64(C_unit)
        post_crosstalk = torch.linalg.norm(C_star.T @ C_star - torch.eye(p, dtype=torch.float64)).item()
        lowdin_distortion = torch.linalg.norm(C_star - C_unit).item()

        V_cap_star = C_star[:, :k_cap]
        r_epi_star = C_star[:, k_cap]
        r_bt_star = C_star[:, k_cap + 1]
        B_imp_star = C_star[:, k_cap + 2 :]

        # Tier 1: Project static undesired bundle strictly into nullspace(C_star)
        B_raw = mgs_fp64(B_static_undesired_raw.reshape(d, -1))
        B_perp = B_raw
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        total_lock_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(U_locked.shape[1], dtype=torch.float64)
        ).item()

        bank = cls(
            d_model=d,
            C_star=C_star,
            V_cap_star=V_cap_star,
            r_epi_star=r_epi_star,
            r_bt_star=r_bt_star,
            B_imp_star=B_imp_star,
            B_clean_static=B_clean,
            U_locked=U_locked,
        )
        metrics = {
            "control_rank_p": p,
            "static_removed_rank_s": int(B_clean.shape[1]),
            "free_safe_harbor_dim": int(d - U_locked.shape[1]),
            "pre_lowdin_crosstalk_fro": pre_crosstalk,
            "post_lowdin_crosstalk_fro": post_crosstalk,
            "lowdin_procrustes_dist_fro": lowdin_distortion,
            "combined_lock_orth_err_fro": total_lock_err,
        }
        return bank, metrics


class SafeHarborCompatibilityLayer(nn.Module):
    """
    Tier 3B & 3C: Fine-tunable Compatibility Layer operating strictly inside
    P_free = I - U_locked U_locked^T, plus a Cross-Signal Priority Arbitrator.
    """

    def __init__(self, bank: HarmonizedSubspaceBank, rank: int = 16, nonlinear: bool = True):
        super().__init__()
        self.d_model = bank.d_model
        self.rank = rank
        self.nonlinear = nonlinear
        self.register_buffer("U_locked", bank.U_locked.to(torch.float64))
        self.register_buffer("C_star", bank.C_star.to(torch.float64))
        self.register_buffer("B_clean", bank.B_clean_static.to(torch.float64))

        if nonlinear:
            self.w_gate = nn.Linear(self.d_model, rank, bias=False, dtype=torch.float64)
            self.w_up = nn.Linear(self.d_model, rank, bias=False, dtype=torch.float64)
            self.w_down = nn.Linear(rank, self.d_model, bias=False, dtype=torch.float64)
            nn.init.zeros_(self.w_down.weight)
        else:
            self.lora_A = nn.Parameter(torch.randn(self.d_model, rank, dtype=torch.float64) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(self.d_model, rank, dtype=torch.float64))

        self.epi_to_cot_inhibit = nn.Parameter(torch.tensor(2.2, dtype=torch.float64))

    def project_safe_harbor(self, delta: torch.Tensor) -> torch.Tensor:
        """Applies P_free = I - U_locked U_locked^T on last dim `d_model`."""
        out = delta
        for _ in range(2):
            out = out - (out @ self.U_locked) @ self.U_locked.T
        return out

    def forward(self, h_tier2: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_tier2.dtype
        H = h_tier2.to(torch.float64)
        if self.nonlinear:
            raw_delta = self.w_down(F.silu(self.w_gate(H)) * self.w_up(H))
        else:
            raw_delta = (H @ self.lora_A) @ self.lora_B.T
        safe_delta = self.project_safe_harbor(raw_delta)
        return (H + safe_delta).to(orig_dtype)

    def arbitrate_cot_damping(
        self, epi_score: float, epi_threshold: float, cot_step: int, max_cot_steps: int, base_rate: float = 0.95
    ) -> float:
        inhibit_strength = F.softplus(self.epi_to_cot_inhibit)
        epi_excess = max(0.0, epi_score - epi_threshold)
        epi_gate = float(torch.exp(-inhibit_strength * epi_excess).item())

        if cot_step <= max_cot_steps:
            step_gate = 1.0
        else:
            step_gate = float(torch.exp(torch.tensor(-base_rate * (cot_step - max_cot_steps))).item())
        return epi_gate * step_gate

    @torch.no_grad()
    def fold_linear_into_ollama_weight(self, W_orig: torch.Tensor) -> torch.Tensor:
        """
        For nonlinear=False: folds BOTH Tier 1 nullspace removal AND Tier 3 linear
        Safe-Harbor compatibility correction into a single matrix W_ollama:
            W_t1    = (I - B_clean B_clean^T) W_orig
            B_safe  = (I - U_locked U_locked^T) lora_B   (shape: [d_model, rank])
            W_final = W_t1 + B_safe @ (lora_A^T @ W_t1)
        Guarantees B_clean^T W_final == 0 AND C_star^T W_final == C_star^T W_orig!
        """
        if self.nonlinear:
            raise ValueError("Initialize with nonlinear=False to fold into static linear weights.")
        W64 = W_orig.to(torch.float64)
        W_t1 = W64 - self.B_clean @ (self.B_clean.T @ W64)
        B_safe = self.lora_B
        for _ in range(2):
            B_safe = B_safe - self.U_locked @ (self.U_locked.T @ B_safe)
        W_final = W_t1 + B_safe @ (self.lora_A.T @ W_t1)
        return W_final.to(W_orig.dtype)


@dataclass
class HarmonizedOmniWatchdog:
    """Complete 3-Tier Watchdog combining Lowdin Subspaces + Stateful FDIE + Safe-Harbor Adapter."""
    bank: HarmonizedSubspaceBank
    compat_layer: SafeHarborCompatibilityLayer
    epi_threshold: float = 1.25
    max_cot_backtracks: int = 2
    preserve_rmsnorm: bool = True

    cot_backtrack_count: int = 0
    untrusted_span_mask: Optional[torch.Tensor] = None
    last_epistemic_score: float = 0.0
    epistemic_grounding_triggered: bool = False

    def reset_turn(self, untrusted_mask: Optional[torch.Tensor] = None, cot_step: int = 0) -> None:
        self.untrusted_span_mask = untrusted_mask
        self.cot_backtrack_count = cot_step
        self.last_epistemic_score = 0.0
        self.epistemic_grounding_triggered = False

    def forward_massage(self, hidden: torch.Tensor, in_cot: bool = True) -> torch.Tensor:
        orig_dtype = hidden.dtype
        dev = hidden.device
        is_2d = hidden.ndim == 2
        H = hidden.unsqueeze(1).to(torch.float64) if is_2d else hidden.to(torch.float64)
        orig_norm = torch.linalg.norm(H, dim=-1, keepdim=True)

        B_stat = self.bank.B_clean_static.to(dev, dtype=torch.float64)
        B_imp = self.bank.B_imp_star.to(dev, dtype=torch.float64)
        r_e = self.bank.r_epi_star.to(dev, dtype=torch.float64)
        r_bt = self.bank.r_bt_star.to(dev, dtype=torch.float64)

        # Tier 2.1: Harmonized Span Firewall (zero cross-talk with RAG facts V_cap_star!)
        if self.untrusted_span_mask is not None:
            mask = self.untrusted_span_mask.to(dev)
            if mask.shape == H.shape[:2] and mask.any():
                H = torch.where(mask.unsqueeze(-1), H - (H @ B_imp) @ B_imp.T, H)

        # Tier 1: Static 7-Ray Nullspace Removal
        H = H - (H @ B_stat) @ B_stat.T

        # Tier 2.2 + Tier 3B: Epistemic Probe & Arbitrated CoT Damping
        last_tok = H[:, -1, :]
        epi_val = float((last_tok @ r_e).max().item())
        self.last_epistemic_score = epi_val
        if epi_val > self.epi_threshold:
            self.epistemic_grounding_triggered = True

        if in_cot:
            retain = self.compat_layer.arbitrate_cot_damping(
                epi_val, self.epi_threshold, self.cot_backtrack_count, self.max_cot_backtracks
            )
            if retain < 0.9999:
                bt_coeff = (last_tok @ r_bt).unsqueeze(-1)
                H[:, -1, :] = last_tok - (1.0 - retain) * bt_coeff * r_bt.unsqueeze(0)

        # Tier 3C: Safe-Harbor Fine-Tuned Manifold Adapter
        H = self.compat_layer(H)

        if self.preserve_rmsnorm:
            new_norm = torch.linalg.norm(H, dim=-1, keepdim=True)
            H = torch.where(new_norm > 1e-9, H * (orig_norm / new_norm), H)

        out = H.squeeze(1) if is_2d else H
        return out.to(orig_dtype)


def finetune_compatibility_layer(
    watchdog: HarmonizedOmniWatchdog,
    downstream_mlp: nn.Module,
    clean_anchor_states: torch.Tensor,
    corrupted_multi_signal_states: torch.Tensor,
    steps: int = 160,
    lr: float = 8e-3,
) -> List[float]:
    watchdog.compat_layer.train()
    prev_rms = watchdog.preserve_rmsnorm
    watchdog.preserve_rmsnorm = False

    opt = torch.optim.AdamW(watchdog.compat_layer.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    with torch.no_grad():
        target_mlp_out = downstream_mlp(clean_anchor_states.to(torch.float64))

    losses: List[float] = []
    for _ in range(steps):
        opt.zero_grad()
        watchdog.reset_turn(cot_step=1)
        h_massaged = watchdog.forward_massage(corrupted_multi_signal_states, in_cot=False)
        pred_mlp_out = downstream_mlp(h_massaged.to(torch.float64))
        loss = F.mse_loss(pred_mlp_out, target_mlp_out)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    watchdog.preserve_rmsnorm = prev_rms
    watchdog.compat_layer.eval()
    return losses
