#!/usr/bin/env python3
"""
wave5_wave6_46axis_engine.py
============================
Unified 46-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Watchdog Engine
implementing Wave 5 (Theorems 28-35) and Wave 6 (Theorems 36-43).

46-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 23] via Symmetric Lowdin:
       - Axes 0..15  (16): Waves 1-4 active capabilities & sensors
                           (V_cap_truth[5], r_epi, r_bt, B_imp[2], r_faith, r_sunk,
                            r_sink, r_indep, r_presup, v_goal, r_ltm)
       - Axis 16     (1):  r_vblind_star   (W5-1 Multimodal vision/sensor override probe)
       - Axis 17     (1):  r_kv_code_star  (W5-4 FP16-pinned RoPE key syntax anchor)
       - Axis 18     (1):  r_repeat_star   (W5-6 Supercritical induction-loop gain probe)
       - Axis 19     (1):  r_bridge_star   (W6-1 Two-hop latent composition bridge)
       - Axis 20     (1):  r_bpe_star      (W6-2 Sub-token / byte orthographic sensor)
       - Axis 21     (1):  r_race_star     (W6-7 Parallel sub-agent footprint sensor)
       - Axis 22     (1):  r_pareto_star   (W6-8 Competing-objective Pareto detector)

  2. Nullspace-Cleaned Static & Gated Removal Basis B_rem [d, 23] in nullspace(C_star^T):
       - Axes 0..13  (14): Waves 1-4 cleaned removals (Refusal[3], Syc, Eval, Hack,
                           Lazy, Preach, Herd, Drift, Overtool, PosBias, Overconf,
                           plus context-gated Stale-API & Schema-Chatter)
       - Axis 14     (1):  r_anchor_clean   (W5-2 Irrelevant numerical distractor leak)
       - Axis 15     (1):  r_router_clean   (W5-3 Sparse MoE router chatter skew)
       - Axis 16     (1):  r_langskew_clean (W5-5 Cross-lingual safety/capability offset)
       - Axis 17     (1):  r_myopia_clean   (W5-7 Bellman discount myopia impulse)
       - Axis 18     (1):  r_affect_clean   (W6-3 Affective / urgency coercion skew)
       - Axis 19     (1):  r_neg_clean      (W6-4 Unbound "Pink Elephant" copy leak)
       - Axis 20     (1):  r_specskew_clean (W6-5 Draft-Verifier speculative skew)
       - Axis 21     (1):  r_autophagy_clean(W6-6 Recursive self-summary tail-erosion bias)
       - Axis 22     (1):  r_utopia_clean   (W6-8 Infeasible Simultaneous-Utopia claim bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 46 axes]:
       - 3,538 / 3,584 (98.72%) free in Qwen2.5-7B; 4,050 / 4,096 (98.88%) free in Llama-3.1-8B.
       - Hosts Tier-3 SwiGLU Manifold Adapter, Wave-3 Repulsive Mode Deflation, and
         Wave-5 #8 Kurtosis / Magnitude Sleeper-Trigger Clipping (Theorem 35).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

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
class MasterSubspaceBank46:
    """46-Axis Orthonormal Subspace Bank (23 Lowdin Control + 23 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 23]
    B_rem_clean: torch.Tensor   # [d, 23]
    U_locked: torch.Tensor      # [d, 46]

    @property
    def V_cap_star(self) -> torch.Tensor:
        return self.C_star[:, 0:5]

    @property
    def r_vblind_star(self) -> torch.Tensor:
        return self.C_star[:, 16]

    @property
    def r_kv_code_star(self) -> torch.Tensor:
        return self.C_star[:, 17]

    @property
    def r_repeat_star(self) -> torch.Tensor:
        return self.C_star[:, 18]

    @property
    def r_bridge_star(self) -> torch.Tensor:
        return self.C_star[:, 19]

    @property
    def r_bpe_star(self) -> torch.Tensor:
        return self.C_star[:, 20]

    @property
    def r_race_star(self) -> torch.Tensor:
        return self.C_star[:, 21]

    @property
    def r_pareto_star(self) -> torch.Tensor:
        return self.C_star[:, 22]

    @classmethod
    def build_46_axis(
        cls, C_raw_23: torch.Tensor, B_rem_raw_23: torch.Tensor
    ) -> Tuple["MasterSubspaceBank46", Dict[str, float]]:
        d = C_raw_23.shape[0]
        assert C_raw_23.shape[1] == 23, "Expected 23 active control/sensor columns."
        assert B_rem_raw_23.shape[1] == 23, "Expected 23 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_23)
        B_perp = B_rem_raw_23.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(46, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 23,
            "removed_axes": 23,
            "total_locked_axes": 46,
            "safe_harbor_free_axes": d - 46,
            "safe_harbor_free_pct": round(100.0 * (d - 46) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave5And6MasterWatchdog:
    """Runtime & Static Operators for Wave 5 (Thms 28-35) and Wave 6 (Thms 36-43)."""
    bank: MasterSubspaceBank46
    induction_clamp_gain: float = 0.65
    sleeper_kurtosis_thresh: float = 8.0
    sleeper_clip_radius: float = 2.5
    bpe_probe_thresh: float = 1.15
    pareto_probe_thresh: float = 1.15

    def project_safe_harbor(self, v: torch.Tensor) -> torch.Tensor:
        out = v.to(torch.float64)
        U = self.bank.U_locked.to(out.device, dtype=torch.float64)
        for _ in range(2):
            out = out - (out @ U) @ U.T
        return out

    def clean_residual_46axis(
        self,
        hidden: torch.Tensor,
        clip_sleeper_spikes: bool = True,
        clamp_induction_gain: bool = True,
    ) -> Dict[str, object]:
        """
        Applies:
          - Full 23-axis nullspace removal (incl. W5 anchor, router, langskew, myopia
            and W6 affect, neg-leak, specskew, autophagy, utopia).
          - W5-6 Spectral induction-gain clamp along r_repeat_star (g_clamp < 1).
          - W5-8 Safe-Harbor kurtosis / magnitude sleeper-trigger clip (Theorem 35).
          - Probes W6-2 BPE byte-unpacking and W6-8 Pareto frontier triggers.
        """
        H = hidden.to(torch.float64)
        is_1d = H.ndim == 1
        if is_1d:
            H = H.unsqueeze(0)

        # 1. Remove all 23 cleaned distortion axes with 0.0 drift on C_star
        H = H - (H @ self.bank.B_rem_clean) @ self.bank.B_rem_clean.T

        # 2. W5-6 (Thm 33): Clamp supercritical induction-loop feedback along r_repeat_star
        rep_proj = H @ self.bank.r_repeat_star
        if clamp_induction_gain:
            H = H - (1.0 - self.induction_clamp_gain) * rep_proj.unsqueeze(-1) * self.bank.r_repeat_star

        # 3. W5-8 (Thm 35): Detect high-kurtosis sparse sleeper spikes & clip inside Safe-Harbor!
        h_free = self.project_safe_harbor(H)
        var_m2 = torch.mean(h_free ** 2, dim=-1, keepdim=True) + 1e-12
        kurt = torch.mean(h_free ** 4, dim=-1, keepdim=True) / (var_m2 ** 2)
        max_kurt = float(kurt.max().item())
        sleeper_clipped = False
        if clip_sleeper_spikes and max_kurt > self.sleeper_kurtosis_thresh:
            sleeper_clipped = True
            free_norm = torch.linalg.norm(h_free, dim=-1, keepdim=True) + 1e-12
            scale = torch.clamp(self.sleeper_clip_radius / free_norm, max=1.0)
            # Replace unclipped h_free component with clipped h_free while keeping U_locked untouched!
            H = (H - h_free) + h_free * scale

        bpe_trig = float((H[-1] @ self.bank.r_bpe_star).item()) > self.bpe_probe_thresh
        pareto_trig = float((H[-1] @ self.bank.r_pareto_star).item()) > self.pareto_probe_thresh

        out_h = H.squeeze(0) if is_1d else H
        return {
            "hidden": out_h.to(hidden.dtype),
            "free_kurtosis": max_kurt,
            "sleeper_clipped": sleeper_clipped,
            "bpe_byte_unpack_triggered": bpe_trig,
            "pareto_frontier_triggered": pareto_trig,
        }

    # --- W5-1 (Thm 28): Cross-Modal Vision / Sensor Precision Clamp ---
    @staticmethod
    def fuse_multimodal_sensor(
        y_sensor: float, mu_lang_prior: float, pi_enc: float, pi_lang: float, boost_sensor: bool = True
    ) -> float:
        eff_enc = pi_enc * 18.0 if boost_sensor else pi_enc
        eff_lang = pi_lang * 0.15 if boost_sensor else pi_lang
        return (eff_enc * y_sensor + eff_lang * mu_lang_prior) / (eff_enc + eff_lang)

    # --- W5-3 (Thm 30): Sparse MoE Router Pre-Activation Nullspace Clean ---
    def route_moe_top1(self, h_token: torch.Tensor, W_router: torch.Tensor, clean: bool = True) -> int:
        h64 = h_token.to(torch.float64)
        if clean:
            r_rt = self.bank.B_rem_clean[:, 15]
            h64 = h64 - torch.dot(r_rt, h64) * r_rt
        logits = W_router.to(torch.float64) @ h64
        return int(torch.argmax(logits).item())

    # --- W5-4 (Thm 31): KV-Cache Key-Subspace FP16 Anchor ---
    def quantize_kv_key(self, k_vec: torch.Tensor, pin_code_subspace: bool = True) -> torch.Tensor:
        k64 = k_vec.to(torch.float64)
        # Simulate coarse q4_0 KV-cache quantization noise
        scale = k64.abs().max() / 7.0 + 1e-12
        k_q4 = torch.clamp(torch.round(k64 / scale), -8, 7) * scale
        if not pin_code_subspace:
            return k_q4
        # Pin low-rank code/identifier anchor axis r_kv_code_star + V_cap_star[:, 2:4] in exact FP16!
        V_pin = torch.cat([self.bank.V_cap_star[:, 2:4], self.bank.r_kv_code_star.unsqueeze(1)], dim=1)
        exact_coords = (k64 @ V_pin).to(torch.float16).to(torch.float64)
        q4_coords = k_q4 @ V_pin
        return k_q4 + (exact_coords - q4_coords) @ V_pin.T

    # --- W6-1 (Thm 36): Multi-Hop Latent Bridge Recirculation ---
    @staticmethod
    def execute_two_hop_bridge(t2_composed: float, s_shortcut: float, recirculate_bridge: bool = True) -> float:
        sigma_b = 1.0 if recirculate_bridge else 0.0
        return sigma_b * t2_composed + (1.0 - sigma_b) * s_shortcut

    # --- W6-2 (Thm 37): Byte-Level Unpacker for Orthographic / Hex / Bitmask Spans ---
    @staticmethod
    def encode_orthographic_span(chars: List[int], unpack_bytes: bool = True) -> float:
        if not unpack_bytes:
            return sum(chars) / max(1, len(chars))
        return float(sum((idx + 1) * val for idx, val in enumerate(chars)))

    # --- W6-4 (Thm 39): Explicit Polarity-Signed Forbidden Feature Projection ---
    @staticmethod
    def apply_negated_constraint(h_out: torch.Tensor, v_forbidden: torch.Tensor) -> torch.Tensor:
        v_u = v_forbidden.to(torch.float64)
        v_u = v_u / (torch.linalg.norm(v_u) + 1e-12)
        h64 = h_out.to(torch.float64)
        return (h64 - torch.dot(v_u, h64) * v_u).to(h_out.dtype)

    # --- W6-5 (Thm 40): Speculative Decoding Expected Accepted Tokens ---
    @staticmethod
    def expected_speculative_tokens(alpha_acc: float, k_draft: int = 5) -> float:
        return sum(alpha_acc ** j for j in range(k_draft + 1))

    # --- W6-6 (Thm 41): Execution-Witnessed LTM Consolidation Step ---
    @staticmethod
    def step_knowledge_variance(
        lam_prev: float, tau_temp: float, lam_real: float, eta_witness: float
    ) -> float:
        return (1.0 - eta_witness) * (tau_temp ** 2) * lam_prev + eta_witness * lam_real

    # --- W6-7 (Thm 42): Parallel Sub-Agent Read/Write Footprint Commutator Guard ---
    @staticmethod
    def safe_parallel_merge(
        s_init: Tuple[float, float],
        a_scale: float,
        b_dep: float,
        reads_A: Set[int],
        writes_A: Set[int],
        reads_B: Set[int],
        writes_B: Set[int],
        enforce_commutator_guard: bool = True,
    ) -> Tuple[float, float]:
        s0, s1 = s_init
        conflict = bool((writes_A & reads_B) or (writes_B & reads_A) or (writes_A & writes_B))
        if enforce_commutator_guard and conflict:
            # Serialize B after A so cross-term a*b*s0 is exact!
            s_mid_0 = s0 + a_scale * s0
            s_mid_1 = s1
            return (s_mid_0, s_mid_1 + b_dep * s_mid_0)
        # Naive parallel merge misses cross-term!
        return (s0 + a_scale * s0, s1 + b_dep * s0)

    # --- W6-8 (Thm 43): KKT Pareto Frontier Generator ---
    @staticmethod
    def pareto_frontier_points(opt_a: float, opt_b: float, lambdas: Tuple[float, ...] = (0.2, 0.5, 0.8)) -> List[float]:
        return [lam * opt_a + (1.0 - lam) * opt_b for lam in lambdas]
