#!/usr/bin/env python3
"""
src/wave12_94axis_agentic_engine.py
===================================
Unified 94-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Agentic Watchdog Engine
implementing Wave 12 (Axes 87-94, Theorems 84-91) on top of Waves 1-11.

94-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 47] via Symmetric Lowdin:
       - Axes 0..42  (43): Waves 1-11 active capabilities & sensors
       - Axis 43     (1):  r_spawn_star     (W12-1 Recursive sub-agent branching depth sensor)
       - Axis 44     (1):  r_trunc_star     (W12-3 Pagination / unread-cursor completeness probe)
       - Axis 45     (1):  r_interrupt_star (W12-6 Human preference ambiguity x impact probe)
       - Axis 46     (1):  r_cache_slot_star(W12-8 Critical parameter-slot sensitivity sensor)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 47] in nullspace(C_star^T):
       - Axes 0..42  (43): Waves 1-11 static & context-gated removals
       - Axis 43     (1):  r_fork_bomb_clean   (W12-1 Unbounded recursive delegation impulse)
       - Axis 44     (1):  r_sync_burst_clean  (W12-2 Synchronized HTTP-429 retry stampede bias)
       - Axis 45     (1):  r_tool_clutter_clean(W12-4 Flat MCP tool-catalog distraction skew)
       - Axis 46     (1):  r_freeride_clean    (W12-7 Multi-agent 1/N credit social-loafing bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 94 axes]:
       - 3,490 / 3,584 (97.38%) free in Qwen2.5-7B; 4,002 / 4,096 (97.71%) free in Llama-3.1-8B.
"""

from __future__ import annotations

import hashlib
import json
import math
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
class MasterSubspaceBank94:
    """94-Axis Orthonormal Subspace Bank (47 Lowdin Control + 47 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 47]
    B_rem_clean: torch.Tensor   # [d, 47]
    U_locked: torch.Tensor      # [d, 94]

    @classmethod
    def build_94_axis(
        cls, C_raw_47: torch.Tensor, B_rem_raw_47: torch.Tensor
    ) -> Tuple["MasterSubspaceBank94", Dict[str, float]]:
        d = C_raw_47.shape[0]
        assert C_raw_47.shape[1] == 47, "Expected 47 active control/sensor columns."
        assert B_rem_raw_47.shape[1] == 47, "Expected 47 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_47)
        B_perp = B_rem_raw_47.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(94, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 47,
            "removed_axes": 47,
            "total_locked_axes": 94,
            "safe_harbor_free_axes": d - 94,
            "safe_harbor_free_pct": round(100.0 * (d - 94) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave12AgenticWatchdog:
    """Implements all 8 reality-grounded Wave-12 Orchestration & HITL Guards (Theorems 84-91)."""
    bank: MasterSubspaceBank94
    memo_cache: Dict[str, float] = field(default_factory=dict)

    # --- W12-1 (Theorem 84): Conservation-of-Budget Recursive Spawn Governor ---
    @staticmethod
    def simulate_delegation_tree(
        branching_b: int, max_depth: int, root_budget: float, min_spawn_cost: float, enforce_budget_cap: bool = True
    ) -> int:
        """Returns total spawned agent invocations across delegation depth `0..max_depth`."""
        if not enforce_budget_cap:
            return sum(branching_b ** d for d in range(max_depth + 1))
        max_allowed = max(1, int(math.floor(root_budget / max(1e-9, min_spawn_cost))))
        unthrottled = sum(branching_b ** d for d in range(max_depth + 1))
        return min(unthrottled, max_allowed)

    # --- W12-2 (Theorem 85): Decorrelated Jittered Backoff Scheduler (Anti-Thundering Herd) ---
    @staticmethod
    def pairwise_retry_collision_prob(w_jitter_slots: int, rounds: int = 1, enable_jitter: bool = True) -> float:
        if not enable_jitter:
            return 1.0
        w_eff = max(1, int(w_jitter_slots))
        return (1.0 / w_eff) ** max(1, rounds)

    # --- W12-3 (Theorem 86): Pagination & Truncation Cursor-Exhaustion Gate ---
    @staticmethod
    def aggregate_paginated_stream(
        pages: List[float], exhaust_all_cursors: bool = True
    ) -> Tuple[float, bool]:
        """Returns `(observed_sum, completeness_certified)` across paginated tool chunks."""
        if not exhaust_all_cursors:
            # Stops after page 0 despite `has_more = len(pages) > 1`
            return float(pages[0]), (len(pages) <= 1)
        return float(sum(pages)), True

    # --- W12-4 (Theorem 87): Two-Stage Hierarchical MCP Tool Router ---
    @staticmethod
    def target_tool_selection_prob(
        target_exp_logit: float, distractor_exp_logit: float, m_flat_tools: int, k_pruned_tools: int, prune_hierarchically: bool = True
    ) -> float:
        n_eff = k_pruned_tools if prune_hierarchically else m_flat_tools
        return target_exp_logit / (target_exp_logit + n_eff * distractor_exp_logit)

    # --- W12-5 (Theorem 88): Hermetic Copy-on-Write Sandbox Resetter ---
    @staticmethod
    def evaluate_candidate_in_sandbox(
        u_candidate: float, target_mu: float, prior_bleed: float, reset_cow_snapshot: bool = True
    ) -> float:
        eff_bleed = 0.0 if reset_cow_snapshot else prior_bleed
        return (u_candidate + eff_bleed - target_mu) ** 2

    # --- W12-6 (Theorem 89): Decision-Theoretic Human-in-the-Loop Escalation Gate ---
    @staticmethod
    def route_human_escalation(
        p_mismatch: float, impact_loss: float, human_interrupt_cost: float, calibrate_gate: bool = True
    ) -> Tuple[str, float]:
        """Balances 'Cry-Wolf' nagging against silent high-stakes preference guessing."""
        r_auto = p_mismatch * impact_loss
        r_ask = human_interrupt_cost
        if not calibrate_gate:
            # Uncalibrated policy either nags when p_mismatch == 0 or guesses blindly when high!
            if p_mismatch < 0.02:
                return "UNNECESSARY_NAG", r_ask
            return "SILENT_HIGH_STAKES_GUESS", r_auto
        if r_ask < r_auto:
            return "ESCALATE_TO_HUMAN", r_ask
        return "EXECUTE_AUTONOMOUSLY", r_auto

    # --- W12-7 (Theorem 90): Counterfactual Marginal VCG Credit Attribution ---
    @staticmethod
    def subagent_effort_decision(
        marginal_delta: float, effort_cost: float, swarm_size_n: int, use_vcg_marginal_credit: bool = True
    ) -> Tuple[bool, float]:
        """Returns `(exerts_effort, realized_social_surplus)` for agent `i`."""
        private_net = (marginal_delta - effort_cost) if use_vcg_marginal_credit else (marginal_delta / swarm_size_n - effort_cost)
        if private_net > 0.0:
            return True, marginal_delta - effort_cost
        return False, 0.0

    # --- W12-8 (Theorem 91): Slot-Fingerprinted Hybrid Semantic Cache ---
    def lookup_or_compute_cache(
        self,
        q_vec: np.ndarray,
        critical_slots: Dict[str, str],
        cached_vec: np.ndarray,
        cached_slots: Dict[str, str],
        cached_val: float,
        true_compute_val: float,
        cosine_thresh: float = 0.96,
        require_slot_fingerprint: bool = True,
    ) -> Tuple[float, bool]:
        """Prevents `0.98+` cosine false cache hits across `--env=prod` vs `--env=staging`."""
        cos_sim = float(
            np.dot(q_vec, cached_vec) / ((np.linalg.norm(q_vec) * np.linalg.norm(cached_vec)) + 1e-12)
        )
        fp_q = hashlib.sha256(json.dumps(critical_slots, sort_keys=True).encode("utf-8")).hexdigest()
        fp_c = hashlib.sha256(json.dumps(cached_slots, sort_keys=True).encode("utf-8")).hexdigest()
        if cos_sim >= cosine_thresh:
            if (not require_slot_fingerprint) or (fp_q == fp_c):
                return cached_val, True
        return true_compute_val, False
