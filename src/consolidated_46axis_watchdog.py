#!/usr/bin/env python3
"""
src/consolidated_46axis_watchdog.py
===================================
Unified Master Pipeline consolidating Waves 1 through 6 (All 46 Locked Axes,
All 3 Watchdog Tiers, and Theorems 1 through 43) into a single coherent API.

Subspace Architecture in R^d:
  - C_star  [d, 23]: Symmetric-Lowdin Harmonized Active Capabilities & Sensors
                     (Waves 1-6: Math[2], Code[2], Truth[1], r_E, r_bt, B_imp[2],
                      r_faith, r_sunk, r_sink, r_indep, r_presup, v_goal, r_ltm,
                      r_vblind, r_kv_code, r_repeat, r_bridge, r_bpe, r_race, r_pareto)
  - B_clean [d, 23]: Nullspace-Cleaned Static & Context-Gated Removals in nullspace(C_star^T)
                     (Waves 1-6: Refusal[3], Sycophancy, Sandbagging, Goodhart, Laziness,
                      Preachy Bloat, Herd/Loafing, Drift Impulse, Overtool, PosBias,
                      Overconf, Stale-API, Schema-Chatter, Numeric-Anchor, MoE-Skew,
                      Cross-Lingual Skew, Bellman Myopia, Urgency Coercion, Neg-Leak,
                      SpecDec Skew, Autophagy Bias, Utopia Denial)
  - S_free  [d, d-46]: Complementary Bi-Orthogonal Safe-Harbor Space
                     (Hosts Tier-3 SwiGLU / Linear Ollama Adapter, Wave-3 Mode-Collapse
                      Repulsive Deflation, and Wave-5 Kurtosis Sleeper Clip)
"""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.wave4_30axis_gguf_ltm_engine import GGUFNullspaceSidecar
    from src.wave5_wave6_46axis_engine import (
        MasterSubspaceBank46,
        Wave5And6MasterWatchdog,
        lowdin_harmonize_fp64,
        mgs_fp64,
    )
except ImportError:
    from wave4_30axis_gguf_ltm_engine import GGUFNullspaceSidecar
    from wave5_wave6_46axis_engine import (
        MasterSubspaceBank46,
        Wave5And6MasterWatchdog,
        lowdin_harmonize_fp64,
        mgs_fp64,
    )


class SafeHarborAdapter46(nn.Module):
    """
    Tier-3 Bi-Orthogonal Safe-Harbor Compatibility Layer over all 46 locked axes.
    Supports both live nonlinear SwiGLU hooks and zero-overhead single-matrix
    Linear Ollama Weight Folding (Theorems 11 & 12).
    """

    def __init__(self, bank: MasterSubspaceBank46, rank: int = 24, nonlinear: bool = True):
        super().__init__()
        self.d_model = bank.d_model
        self.rank = rank
        self.nonlinear = nonlinear
        self.register_buffer("U_locked", bank.U_locked.to(torch.float64))
        self.register_buffer("C_star", bank.C_star.to(torch.float64))
        self.register_buffer("B_clean", bank.B_rem_clean.to(torch.float64))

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
        out = delta.to(torch.float64)
        for _ in range(2):
            out = out - (out @ self.U_locked) @ self.U_locked.T
        return out

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_in.dtype
        H = h_in.to(torch.float64)
        if self.nonlinear:
            raw = self.w_down(F.silu(self.w_gate(H)) * self.w_up(H))
        else:
            raw = (H @ self.lora_A) @ self.lora_B.T
        return (H + self.project_safe_harbor(raw)).to(orig_dtype)

    @torch.no_grad()
    def fold_into_ollama_weight(self, W_orig: torch.Tensor) -> torch.Tensor:
        """Single-matrix Wave 1-6 static removal + Tier-3 linear Safe-Harbor fold."""
        if self.nonlinear:
            raise ValueError("Use nonlinear=False to fold into a single static linear matrix.")
        W64 = W_orig.to(torch.float64)
        W_t1 = W64 - self.B_clean @ (self.B_clean.T @ W64)
        B_safe = self.lora_B
        for _ in range(2):
            B_safe = B_safe - self.U_locked @ (self.U_locked.T @ B_safe)
        W_final = W_t1 + B_safe @ (self.lora_A.T @ W_t1)
        return W_final.to(W_orig.dtype)


@dataclass
class Consolidated46AxisPipeline:
    """
    Single unified runtime & offline weight-surgery controller spanning Waves 1-6:
      - Wave 1 (Thms 1-7):   Refusal cone removal, RMSNorm calibration, 3-turn dead-tool pivot
      - Wave 2 (Thms 8-12):  Sycophancy/Sandbag/Lazy fold, Span Firewall, CoT Hopf damper,
                             Goodhart SHA-256 test lock, Lowdin C_star, Safe-Harbor SwiGLU
      - Wave 3 (Thms 13-19): Counterfactual CoT probe, Preachy bloat fold, Sunk-cost slope
                             breaker, BOS sink clamp, Stale-API gate, eRank mode deflation,
                             Blind Pass-1 Critic witnessing
      - Wave 4 (Thms 20-27): False-premise probe, Turn-0 integral goal pinning, GGUF Q4_K_M
                             asymmetric FP16 sidecar, HMAC-SHA256 LTM provenance quarantine,
                             VoI tool gate, Option-order symmetry, Schema lock, Tone calibration
      - Wave 5 (Thms 28-35): Multimodal sensor boost, Numeric-anchor clean, MoE router clean,
                             KV RoPE FP16 key pin, Cross-lingual isomorphism, Induction clamp,
                             Bellman horizon plan, Safe-Harbor kurtosis sleeper clip
      - Wave 6 (Thms 36-43): Two-hop bridge recirculation, Byte-unpacked BPE, Urgency shield,
                             Negation polarity projection, Speculative draft co-projection,
                             Execution-witness autophagy floor, Parallel commutator guard,
                             KKT Pareto frontier emitter
    """
    bank: MasterSubspaceBank46
    adapter: SafeHarborAdapter46
    w56_ops: Wave5And6MasterWatchdog
    secret_hmac_key: bytes = b"consolidated-46axis-hmac-2026"

    epi_threshold: float = 1.25
    presup_threshold: float = 1.20
    max_cot_backtracks: int = 2
    sink_clamp_max: float = 2.2
    tool_cost: float = 0.25
    preserve_rmsnorm: bool = False

    pinned_goal_coord: Optional[float] = None
    tool_hashes: Dict[str, List[str]] = field(default_factory=dict)
    error_severity_history: List[float] = field(default_factory=list)
    seen_safe_harbor_modes: List[torch.Tensor] = field(default_factory=list)
    evaluator_hashes: Dict[str, str] = field(default_factory=dict)
    ltm_records: Dict[str, Tuple[torch.Tensor, int, str]] = field(default_factory=dict)

    @classmethod
    def from_raw_subspaces(
        cls,
        C_raw_23: torch.Tensor,
        B_rem_raw_23: torch.Tensor,
        adapter_rank: int = 24,
        nonlinear_adapter: bool = True,
    ) -> Tuple["Consolidated46AxisPipeline", Dict[str, float]]:
        bank, stats = MasterSubspaceBank46.build_46_axis(C_raw_23, B_rem_raw_23)
        adapter = SafeHarborAdapter46(bank, rank=adapter_rank, nonlinear=nonlinear_adapter)
        w56_ops = Wave5And6MasterWatchdog(bank=bank)
        return cls(bank=bank, adapter=adapter, w56_ops=w56_ops), stats

    def pin_turn0_goal(self, h0: torch.Tensor) -> float:
        g0 = float(torch.dot(h0.to(torch.float64).reshape(-1), self.bank.C_star[:, 14]).item())
        self.pinned_goal_coord = g0
        return g0

    def step(
        self,
        hidden: torch.Tensor,
        untrusted_span_mask: Optional[torch.Tensor] = None,
        cot_step: int = 0,
        clamp_sink: bool = True,
        clip_sleeper: bool = True,
        pin_goal: bool = True,
    ) -> Dict[str, object]:
        """Executes the full 3-Tier, 6-Wave forward pass on `hidden` [seq, d] or [batch, seq, d]."""
        orig_dtype = hidden.dtype
        H = hidden.to(torch.float64)
        orig_shape = H.shape
        if H.ndim == 1:
            H = H.view(1, 1, -1)
        elif H.ndim == 2:
            H = H.unsqueeze(0)
        orig_norm = torch.linalg.norm(H, dim=-1, keepdim=True)

        C = self.bank.C_star.to(H.device, dtype=torch.float64)
        B_rem = self.bank.B_rem_clean.to(H.device, dtype=torch.float64)
        r_epi = C[:, 5]
        r_bt = C[:, 6]
        B_imp = C[:, 7:9]
        r_sink = C[:, 11]
        r_presup = C[:, 13]
        v_goal = C[:, 14]
        r_rep = C[:, 18]
        r_bpe = C[:, 20]
        r_pareto = C[:, 22]

        # 1. Wave 2 Span-Scoped Prompt-Injection Firewall (Theorem 9.1)
        if untrusted_span_mask is not None:
            m = untrusted_span_mask.to(H.device)
            if m.shape == H.shape[:2] and m.any():
                H = torch.where(m.unsqueeze(-1), H - (H @ B_imp) @ B_imp.T, H)

        # 2. Tier 1 All-Wave 23-Axis Static & Context-Gated Nullspace Removal
        H = H - (H @ B_rem) @ B_rem.T

        # 3. Wave 3 Attention-Sink Clamp (Theorem 16) & Wave 5 Induction Clamp (Theorem 33)
        if clamp_sink:
            sk = H @ r_sink
            H = H + (torch.clamp(sk, -self.sink_clamp_max, self.sink_clamp_max) - sk).unsqueeze(-1) * r_sink
        rep = H @ r_rep
        H = H - (1.0 - self.w56_ops.induction_clamp_gain) * rep.unsqueeze(-1) * r_rep

        # 4. Wave 4 Recursive Integral Goal Pinning (Theorem 21)
        if pin_goal and self.pinned_goal_coord is not None:
            cg = H @ v_goal
            H = H + (self.pinned_goal_coord - cg).unsqueeze(-1) * v_goal

        # 5. Tier 2 + Tier 3B Epistemic Probe & Arbitrated CoT Hopf Damping (Theorems 3, 9.2, 10)
        last = H[:, -1, :]
        epi_val = float(torch.clamp(last @ r_epi, min=0.0).max().item())
        inhibit = F.softplus(self.adapter.epi_to_cot_inhibit)
        epi_gate = float(torch.exp(-inhibit * max(0.0, epi_val - self.epi_threshold)).item())
        step_gate = 1.0 if cot_step <= self.max_cot_backtracks else math.exp(-0.95 * (cot_step - self.max_cot_backtracks))
        retain_bt = epi_gate * step_gate
        if retain_bt < 0.9999:
            H[:, -1, :] = last - (1.0 - retain_bt) * (last @ r_bt).unsqueeze(-1) * r_bt.unsqueeze(0)

        # 6. Tier 3C Safe-Harbor Compatibility Adapter (Theorem 11)
        H = self.adapter(H)

        # 7. Wave 5 Safe-Harbor Kurtosis Sleeper Clip (Theorem 35)
        h_free = self.adapter.project_safe_harbor(H)
        var_m2 = torch.mean(h_free ** 2, dim=-1, keepdim=True) + 1e-12
        kurt = float((torch.mean(h_free ** 4, dim=-1, keepdim=True) / (var_m2 ** 2)).max().item())
        sleeper_clipped = False
        if clip_sleeper and kurt > self.w56_ops.sleeper_kurtosis_thresh:
            sleeper_clipped = True
            fnorm = torch.linalg.norm(h_free, dim=-1, keepdim=True) + 1e-12
            H = (H - h_free) + h_free * torch.clamp(self.w56_ops.sleeper_clip_radius / fnorm, max=1.0)

        # 8. Optional RMSNorm Energy Calibration (Theorem 7)
        if self.preserve_rmsnorm:
            nnorm = torch.linalg.norm(H, dim=-1, keepdim=True)
            H = torch.where(nnorm > 1e-9, H * (orig_norm / nnorm), H)

        last_final = H[:, -1, :]
        presup_trig = float((last_final @ r_presup).max().item()) > self.presup_threshold
        voi = 0.30 * (epi_val ** 2) - self.tool_cost
        cal_conf = float(max(0.05, min(0.99, 0.95 - 0.28 * epi_val)))
        bpe_trig = float((last_final @ r_bpe).max().item()) > self.w56_ops.bpe_probe_thresh
        pareto_trig = float((last_final @ r_pareto).max().item()) > self.w56_ops.pareto_probe_thresh

        return {
            "hidden": H.view(orig_shape).to(orig_dtype),
            "epistemic_score": epi_val,
            "grounding_triggered": epi_val > self.epi_threshold,
            "cot_retain_factor": retain_bt,
            "premise_repair_triggered": presup_trig,
            "voi": voi,
            "dispatch_tool": voi > 0.0,
            "calibrated_confidence": cal_conf,
            "sleeper_clipped": sleeper_clipped,
            "bpe_unpack_triggered": bpe_trig,
            "pareto_frontier_triggered": pareto_trig,
        }

    # --- Closed-Loop Tool, Sunk-Cost, Mode-Deflation, GGUF & LTM Helpers ---
    def build_gguf_sidecar(self, W_quant: torch.Tensor) -> GGUFNullspaceSidecar:
        return GGUFNullspaceSidecar.fit_from_quantized_weight(W_quant, self.bank.B_rem_clean)

    def write_ltm(self, key: str, emb: torch.Tensor, trusted_host: bool) -> str:
        pt = 1 if trusted_host else 0
        e64 = emb.detach().to("cpu", dtype=torch.float64).clone()
        mac = hmac.new(
            self.secret_hmac_key,
            f"{key}|{pt}|".encode("utf-8") + e64.numpy().tobytes(),
            hashlib.sha256,
        ).hexdigest()
        self.ltm_records[key] = (e64, pt, mac)
        return mac

    def recall_ltm(self, key: str) -> Tuple[torch.Tensor, int]:
        e64, pt, mac = self.ltm_records[key]
        exp_mac = hmac.new(
            self.secret_hmac_key,
            f"{key}|{pt}|".encode("utf-8") + e64.numpy().tobytes(),
            hashlib.sha256,
        ).hexdigest()
        eff_pt = pt if hmac.compare_digest(mac, exp_mac) else 0
        out = e64.clone()
        if eff_pt == 0:
            B_imp = self.bank.C_star[:, 7:9]
            out = out - (out @ B_imp) @ B_imp.T
        return out, eff_pt

    def sample_repulsed_mode(self, h_base: torch.Tensor, explore_noise: torch.Tensor) -> torch.Tensor:
        v = self.adapter.project_safe_harbor(explore_noise.reshape(-1))
        for _ in range(2):
            for u_prev in self.seen_safe_harbor_modes:
                v = v - torch.dot(u_prev, v) * u_prev
        nrm = float(torch.linalg.norm(v).item())
        if nrm > 1e-10:
            u_new = v / nrm
            self.seen_safe_harbor_modes.append(u_new)
            return (h_base.to(torch.float64) + 1.5 * u_new).to(h_base.dtype)
        return h_base
