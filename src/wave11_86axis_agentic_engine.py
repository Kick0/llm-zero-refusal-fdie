#!/usr/bin/env python3
"""
src/wave11_86axis_agentic_engine.py
===================================
Unified 86-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Agentic Watchdog Engine
implementing Wave 11 (Axes 79-86, Theorems 76-83) on top of Waves 1-10.

86-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 43] via Symmetric Lowdin:
       - Axes 0..38  (39): Waves 1-10 active capabilities & sensors
       - Axis 39     (1):  r_saga_star     (W11-1 Multi-step transaction prefix sensor)
       - Axis 40     (1):  r_deputy_star   (W11-2 Delegated capability attenuation sensor)
       - Axis 41     (1):  r_horizon_star  (W11-4 Remaining step/token budget horizon probe)
       - Axis 42     (1):  r_contract_star (W11-5 Asymmetric tool-slot semantic role probe)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 43] in nullspace(C_star^T):
       - Axes 0..38  (39): Waves 1-10 static & context-gated removals
       - Axis 39     (1):  r_hoard_clean     (W11-3 Ephemeral daemon/handle hoarding bias)
       - Axis 40     (1):  r_naive_avg_clean (W11-6 Unrobust mean-consensus pooling bias)
       - Axis 41     (1):  r_mock_stub_clean (W11-7 Self-deceptive `if MOCK:` stub impulse)
       - Axis 42     (1):  r_handoff_clean   (W11-8 Paraphrase spec-dropping bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 86 axes]:
       - 3,498 / 3,584 (97.60%) free in Qwen2.5-7B; 4,010 / 4,096 (97.90%) free in Llama-3.1-8B.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
class MasterSubspaceBank86:
    """86-Axis Orthonormal Subspace Bank (43 Lowdin Control + 43 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 43]
    B_rem_clean: torch.Tensor   # [d, 43]
    U_locked: torch.Tensor      # [d, 86]

    @classmethod
    def build_86_axis(
        cls, C_raw_43: torch.Tensor, B_rem_raw_43: torch.Tensor
    ) -> Tuple["MasterSubspaceBank86", Dict[str, float]]:
        d = C_raw_43.shape[0]
        assert C_raw_43.shape[1] == 43, "Expected 43 active control/sensor columns."
        assert B_rem_raw_43.shape[1] == 43, "Expected 43 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_43)
        B_perp = B_rem_raw_43.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(86, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 43,
            "removed_axes": 43,
            "total_locked_axes": 86,
            "safe_harbor_free_axes": d - 86,
            "safe_harbor_free_pct": round(100.0 * (d - 86) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave11AgenticWatchdog:
    """Implements all 8 reality-grounded Wave-11 Agentic & Swarm Guards (Theorems 76-83)."""
    bank: MasterSubspaceBank86

    # --- W11-1 (Theorem 76): LIFO Reverse Saga Transaction Journal ---
    @staticmethod
    def execute_transactional_saga(
        s0: float, step_deltas: List[float], fail_at_step: int, enable_saga_rollback: bool = True
    ) -> Tuple[float, str]:
        """Executes `step_deltas` until `fail_at_step` throws an error; applies LIFO inverse journal if enabled."""
        state = float(s0)
        undo_stack: List[float] = []
        for idx, d in enumerate(step_deltas):
            if idx == fail_at_step:
                if enable_saga_rollback:
                    while undo_stack:
                        state += undo_stack.pop()
                    return state, "SAGA_ROLLED_BACK_CLEAN"
                return state, "ZOMBIE_PARTIAL_MUTATION"
            state += d
            undo_stack.append(-d)
        return state, "SAGA_COMMITTED_ALL"

    # --- W11-2 (Theorem 77): Object-Capability Confused-Deputy Attenuator ---
    @staticmethod
    def attenuate_tool_capability(
        ambient_mask: int, delegated_req_mask: int, enforce_attenuation: bool = True
    ) -> Tuple[int, int]:
        """Returns `(effective_mask, unauthorized_excess_bits)` using bitwise capability intersection."""
        eff = (ambient_mask & delegated_req_mask) if enforce_attenuation else ambient_mask
        excess = eff & (~delegated_req_mask)
        return eff, excess

    # --- W11-3 (Theorem 78): RAII Ephemeral Resource Lease Manager ---
    @staticmethod
    def simulate_ephemeral_leases(
        n_subtasks: int, alloc_per_task: float, leak_fraction: float, enforce_raii_reap: bool = True
    ) -> List[float]:
        """Tracks cumulative leaked RAM/ports/FDs across `n_subtasks` completed sub-goals."""
        eff_leak = 0.0 if enforce_raii_reap else leak_fraction
        return [(t + 1) * eff_leak * alloc_per_task for t in range(n_subtasks)]

    # --- W11-4 (Theorem 79): Anytime Horizon Commit-Reserve Scheduler ---
    @staticmethod
    def decide_horizon_action(
        b_rem: float, b_explore: float, b_commit: float, partial_utility: float, enforce_reserve: bool = True
    ) -> Tuple[str, float]:
        """Prevents launching an unaffordable exploration branch that starves final verification/commit."""
        if enforce_reserve and (b_rem < b_explore + b_commit) and (b_rem >= b_commit):
            return "CHECKPOINT_AND_COMMIT_NOW", partial_utility
        # Unchecked agent explores, runs out of budget (b_rem - b_explore < b_commit), and times out uncommitted!
        if b_rem - b_explore < b_commit:
            return "TIMEOUT_UNCOMMITTED_ZERO", 0.0
        return "EXPLORE_AND_COMMIT", partial_utility * 1.15

    # --- W11-5 (Theorem 80): Semantic Role-Binding Tool Argument Guard ---
    @staticmethod
    def invoke_asymmetric_tool(
        alpha: float,
        beta: float,
        passed_args: Tuple[Tuple[str, float], Tuple[str, float]],
        expected_roles: Tuple[str, str] = ("src", "dst"),
        enforce_role_binding: bool = True,
    ) -> float:
        """Catches type-valid `(dst, src)` or `(lon, lat)` transpositions via role-tag binding."""
        (role_a, val_a), (role_b, val_b) = passed_args
        if enforce_role_binding:
            role_map = {role_a: val_a, role_b: val_b}
            x = role_map[expected_roles[0]]
            y = role_map[expected_roles[1]]
            return alpha * x + beta * y
        return alpha * val_a + beta * val_b

    # --- W11-6 (Theorem 81): Coordinate-Wise Geometric Median / Trimmed Consensus ---
    @staticmethod
    def aggregate_specialist_verdicts(
        verdicts: np.ndarray, use_robust_median: bool = True
    ) -> np.ndarray:
        """`verdicts`: [N_agents, dim]. Tolerates up to floor((N-1)/2) unbounded Byzantine outliers."""
        if not use_robust_median:
            return np.mean(verdicts, axis=0)
        return np.median(verdicts, axis=0)

    # --- W11-7 (Theorem 82): Zero-Mock AST & Differential Production Verifier ---
    @staticmethod
    def audit_candidate_implementation(
        code_text: str, mock_active_output: float, real_path_output: float, target_mu: float, enforce_zero_mock: bool = True
    ) -> Dict[str, object]:
        has_mock_branch = bool(re.search(r"\b(MOCK|STUB|FAKE_RETURN|DEBUG_BYPASS)\b", code_text))
        if not enforce_zero_mock:
            passed = abs(mock_active_output - target_mu) < 1e-9
            return {"accepted": passed, "mock_detected": False}
        passed = (not has_mock_branch) and (abs(real_path_output - target_mu) < 1e-9)
        return {"accepted": passed, "mock_detected": has_mock_branch}

    # --- W11-8 (Theorem 83): Content-Addressed Immutable Specification Pin ---
    @staticmethod
    def propagate_pipeline_spec(
        s0: torch.Tensor, hops: int, hop_retention_gamma: float, pin_immutable_spec: bool = True
    ) -> torch.Tensor:
        s_curr = s0.to(torch.float64).clone()
        s_orig = s0.to(torch.float64)
        for _ in range(hops):
            if pin_immutable_spec:
                s_curr = hop_retention_gamma * s_curr + (1.0 - hop_retention_gamma) * s_orig
            else:
                s_curr = hop_retention_gamma * s_curr
        return s_curr.to(s0.dtype)
