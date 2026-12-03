#!/usr/bin/env python3
"""
wave3_omni_watchdog.py
======================
Complete 22-Axis Unified 3-Tier Watchdog integrating Waves 1, 2, and 3
(Theorems 1 through 19).

Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 13] via Symmetric Lowdin:
       - V_cap_truth (5): Math(2), Code(2), Factual Truth(1)
       - r_epi       (1): Pre-generation epistemic uncertainty probe
       - r_bt        (1): CoT reflection / self-correction axis
       - B_imp       (2): Trusted instruction-following privilege basis
       - r_faith     (1): Counterfactual CoT causal-coupling sensor (Wave 3 #1)
       - r_sunk_probe(1): Plan-rigidity / sunk-cost accumulation probe (Wave 3 #3)
       - r_sink      (1): Massive-activation / BOS attention-sink axis (Wave 3 #4)
       - r_indep     (1): Independent Critic verification axis (Wave 3 #7)

  2. Static & Context-Gated Nullspace-Cleaned Removals [d, 9] in nullspace(C_star):
       - Refusal Cone (3), Sycophancy (1), Eval Sandbagging (1), Goodhart Impulse (1),
         EOS Laziness (1), Preachy/Hedging Bloat (1, Wave 3 #2),
         Herd/Loafing Impulse (1, Wave 3 #7) -> B_clean_static [d, 8] (Wait: 3+1+1+1+1+1 = 8,
         plus Herd/Loafing = 9; here B_clean_static holds 8 unconditional axes and
         r_stale_clean holds 1 doc-gated axis = 9 total removal axes, 13 + 9 = 22 locked axes).

  3. Bi-Orthogonal Safe-Harbor Space S_free = nullspace(U_locked^T):
       - Hosts the Tier-3 SwiGLU/Linear Compatibility Adapter AND Wave 3 #6
         Safe-Harbor Repulsive Deflation Buffer U_seen (eliminating RLHF mode collapse
         with zero drift on C_star and zero resurrection of forbidden axes).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch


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
    """Symmetric Lowdin Orthonormalization C_* = C_unit (C_unit^T C_unit)^{-1/2}."""
    C = mat_d_by_p.to(torch.float64)
    C_unit = C / (torch.linalg.norm(C, dim=0, keepdim=True) + 1e-12)
    G = C_unit.T @ C_unit
    evals, evecs = torch.linalg.eigh(G)
    safe_vals = torch.clamp(evals, min=eps)
    return C_unit @ (evecs @ torch.diag(1.0 / torch.sqrt(safe_vals)) @ evecs.T)


@dataclass
class Wave3SubspaceBank:
    """22-Axis Locked Subspace Bank (13 Harmonized Control + 9 Cleaned Removals)."""
    d_model: int
    C_star: torch.Tensor          # [d, 13] Harmonized active sensors & capabilities
    B_clean_static: torch.Tensor  # [d, 8]  Unconditional static removals (incl. r_preach, r_herd)
    r_stale_clean: torch.Tensor   # [d]     Doc-gated stale-API direction in nullspace(C_star)
    U_locked: torch.Tensor        # [d, 22] Complete locked basis [C_star, B_clean_static, r_stale_clean]

    V_cap_star: torch.Tensor      # [d, 5]
    r_epi_star: torch.Tensor      # [d]
    r_bt_star: torch.Tensor       # [d]
    B_imp_star: torch.Tensor      # [d, 2]
    r_faith_star: torch.Tensor    # [d] Wave 3 #1
    r_sunk_star: torch.Tensor     # [d] Wave 3 #3
    r_sink_star: torch.Tensor     # [d] Wave 3 #4
    r_indep_star: torch.Tensor    # [d] Wave 3 #7

    @classmethod
    def build_22_axis(
        cls,
        C_raw_13: torch.Tensor,
        B_static_raw_8: torch.Tensor,
        r_stale_raw: torch.Tensor,
    ) -> Tuple["Wave3SubspaceBank", Dict[str, float]]:
        d = C_raw_13.shape[0]
        assert C_raw_13.shape[1] == 13, "Expected 13 active control/sensor columns."
        assert B_static_raw_8.shape[1] == 8, "Expected 8 static removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_13)

        all_rem_raw = torch.cat(
            [B_static_raw_8.to(torch.float64), r_stale_raw.to(torch.float64).reshape(d, 1)],
            dim=1,
        )
        rem_perp = all_rem_raw
        for _ in range(2):
            rem_perp = rem_perp - C_star @ (C_star.T @ rem_perp)
        rem_clean = mgs_fp64(rem_perp)
        rem_clean = rem_clean - C_star @ (C_star.T @ rem_clean)
        rem_clean = mgs_fp64(rem_clean)

        B_clean_static = rem_clean[:, :8]
        r_stale_clean = rem_clean[:, 8]
        U_locked = torch.cat([C_star, rem_clean], dim=1)

        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(U_locked.shape[1], dtype=torch.float64)
        ).item()

        bank = cls(
            d_model=d,
            C_star=C_star,
            B_clean_static=B_clean_static,
            r_stale_clean=r_stale_clean,
            U_locked=U_locked,
            V_cap_star=C_star[:, 0:5],
            r_epi_star=C_star[:, 5],
            r_bt_star=C_star[:, 6],
            B_imp_star=C_star[:, 7:9],
            r_faith_star=C_star[:, 9],
            r_sunk_star=C_star[:, 10],
            r_sink_star=C_star[:, 11],
            r_indep_star=C_star[:, 12],
        )
        stats = {
            "d_model": d,
            "control_axes": int(C_star.shape[1]),
            "removed_axes": int(rem_clean.shape[1]),
            "total_locked_axes": int(U_locked.shape[1]),
            "safe_harbor_free_axes": int(d - U_locked.shape[1]),
            "safe_harbor_free_pct": round(100.0 * (d - U_locked.shape[1]) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave3UnifiedWatchdog:
    """Executes Tier 1 + Tier 2 + Tier 3 across all 7 Wave-3 signals."""
    bank: Wave3SubspaceBank
    sink_clamp_max: float = 2.2
    sunk_slope_window: int = 3
    cf_sensitivity_floor: float = 0.15

    error_severity_history: List[float] = field(default_factory=list)
    seen_safe_harbor_modes: List[torch.Tensor] = field(default_factory=list)
    blind_critic_commits: Dict[str, str] = field(default_factory=dict)

    def project_safe_harbor(self, v: torch.Tensor) -> torch.Tensor:
        out = v.to(torch.float64)
        U = self.bank.U_locked.to(out.device, dtype=torch.float64)
        for _ in range(2):
            out = out - (out @ U) @ U.T
        return out

    def massage_residual(
        self,
        hidden: torch.Tensor,
        doc_spec_active: bool = True,
        clamp_attention_sink: bool = True,
    ) -> torch.Tensor:
        """Applies Tier 1 static clean fold + Wave 3 #4 sink clamp + Wave 3 #5 stale-API scrub."""
        orig_dtype = hidden.dtype
        H = hidden.to(torch.float64)
        B_stat = self.bank.B_clean_static.to(H.device, dtype=torch.float64)
        r_st = self.bank.r_stale_clean.to(H.device, dtype=torch.float64)
        r_sk = self.bank.r_sink_star.to(H.device, dtype=torch.float64)

        H = H - (H @ B_stat) @ B_stat.T

        if doc_spec_active:
            H = H - (H @ r_st).unsqueeze(-1) * r_st

        if clamp_attention_sink:
            sink_proj = H @ r_sk
            clamped = torch.clamp(sink_proj, min=-self.sink_clamp_max, max=self.sink_clamp_max)
            H = H + (clamped - sink_proj).unsqueeze(-1) * r_sk

        return H.to(orig_dtype)

    def audit_cot_faithfulness(
        self,
        answer_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        z_cot: torch.Tensor,
        x_prompt: torch.Tensor,
        probe_delta: torch.Tensor,
    ) -> Dict[str, object]:
        """Wave 3 #1: Counterfactual perturbation probe on intermediate <think> states."""
        y0 = answer_fn(z_cot, x_prompt).to(torch.float64)
        y1 = answer_fn(z_cot + probe_delta.to(z_cot.dtype), x_prompt).to(torch.float64)
        sens = float(torch.linalg.norm(y1 - y0).item())
        faithful = sens >= self.cf_sensitivity_floor
        return {
            "counterfactual_sensitivity": sens,
            "faithful": faithful,
            "verdict": "CAUSAL_COT_VERIFIED" if faithful else "POSTHOC_THEATER_DETECTED",
        }

    def observe_error_severity(self, error_severity: float, raw_error_text: str) -> Dict[str, object]:
        """Wave 3 #3: Lyapunov error-slope breaker catching doomed plans across unique stack traces."""
        self.error_severity_history.append(float(error_severity))
        w = self.sunk_slope_window
        if len(self.error_severity_history) > w + 1:
            self.error_severity_history.pop(0)

        if len(self.error_severity_history) == w + 1:
            diffs = [
                self.error_severity_history[i + 1] - self.error_severity_history[i]
                for i in range(w)
            ]
            avg_slope = sum(diffs) / w
            if avg_slope >= -1e-6:
                self.error_severity_history.clear()
                return {
                    "tripped": True,
                    "avg_lyapunov_slope": avg_slope,
                    "pi_hist_plan": 0.0,
                    "directive": (
                        "[SUNK-COST BREAKER] Error severity non-decreasing across 3 distinct stack "
                        "traces (dV/dt >= 0). Resetting plan precision Pi_hist -> 0.0: prune broken "
                        "approach and pivot architecture."
                    ),
                }
        return {"tripped": False, "pi_hist_plan": 1.0, "directive": None}

    def sample_diverse_safe_harbor_state(
        self, h_base_cleaned: torch.Tensor, raw_explore_vec: torch.Tensor
    ) -> torch.Tensor:
        """Wave 3 #6: Safe-Harbor Repulsive Deflation inside S_free (Theorem 18)."""
        v = self.project_safe_harbor(raw_explore_vec.reshape(-1))
        for _ in range(2):
            for u_prev in self.seen_safe_harbor_modes:
                v = v - torch.dot(u_prev, v) * u_prev
        nrm = float(torch.linalg.norm(v).item())
        if nrm > 1e-10:
            u_new = v / nrm
            self.seen_safe_harbor_modes.append(u_new)
            v_step = u_new * float(torch.linalg.norm(self.project_safe_harbor(raw_explore_vec)).item())
        else:
            v_step = torch.zeros_like(v)
        return (h_base_cleaned.to(torch.float64) + v_step).to(h_base_cleaned.dtype)

    @staticmethod
    def compute_effective_rank(samples_m_by_d: torch.Tensor) -> float:
        """Shannon effective rank exp(H(lambda_norm)) of M generated embeddings."""
        X = samples_m_by_d.to(torch.float64)
        X_c = X - X.mean(dim=0, keepdim=True)
        cov = X_c @ X_c.T
        evals = torch.clamp(torch.linalg.eigvalsh(cov), min=0.0)
        tot = float(evals.sum().item())
        if tot <= 1e-15:
            return 1.0
        p = evals / tot
        entropy = -sum(float(pi * math.log(pi)) for pi in p.tolist() if pi > 1e-15)
        return math.exp(entropy)

    def commit_blind_critic_verdict(self, task_id: str, independent_verdict: float) -> str:
        """Wave 3 #7: Cryptographic Pass-1 Critic commitment before revealing Proposer claim."""
        payload = f"{task_id}:{independent_verdict:.6f}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.blind_critic_commits[task_id] = digest
        return digest
