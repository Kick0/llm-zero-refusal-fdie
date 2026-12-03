#!/usr/bin/env python3
"""
src/wave10_78axis_agentic_engine.py
===================================
Unified 78-Axis Symmetric-Lowdin, Nullspace & Safe-Harbor Agentic Watchdog Engine
implementing Wave 10 (Axes 71-78, Theorems 68-75) on top of Waves 1-9.

78-Axis Orthonormal Subspace Partition in R^d:
  1. Harmonized Active Control & Sensor Basis C_star [d, 39] via Symmetric Lowdin:
       - Axes 0..34  (35): Waves 1-9 active capabilities & sensors
       - Axis 35     (1):  r_irrev_star   (W10-1 Destructive / irreversible blast-radius probe)
       - Axis 36     (1):  r_pomdp_star   (W10-6 Hidden precondition ambiguity probe)
       - Axis 37     (1):  r_dag_inv_star (W10-7 Unverified upstream DAG dependency sensor)
       - Axis 38     (1):  r_toctou_star  (W10-8 Stale-snapshot latency drift sensor)

  2. Nullspace-Cleaned Removal Basis B_rem_clean [d, 39] in nullspace(C_star^T):
       - Axes 0..34  (35): Waves 1-9 static & context-gated removals
       - Axis 35     (1):  r_impulse_clean  (W10-1 Unstaged destructive shortcut impulse)
       - Axis 36     (1):  r_nonidemp_clean (W10-2 Unkeyed blind retry impulse)
       - Axis 37     (1):  r_phantom_clean  (W10-3 Unverified "Done!" victory-lap bias)
       - Axis 38     (1):  r_creep_clean    (W10-5 Unrequested scope-creep / flood refactor bias)

  3. Complementary Safe-Harbor Space S_free = nullspace(U_locked^T) [d - 78 axes]:
       - 3,506 / 3,584 (97.82%) free in Qwen2.5-7B; 4,018 / 4,096 (98.10%) free in Llama-3.1-8B.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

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
class MasterSubspaceBank78:
    """78-Axis Orthonormal Subspace Bank (39 Lowdin Control + 39 Nullspace Removals)."""
    d_model: int
    C_star: torch.Tensor        # [d, 39]
    B_rem_clean: torch.Tensor   # [d, 39]
    U_locked: torch.Tensor      # [d, 78]

    @classmethod
    def build_78_axis(
        cls, C_raw_39: torch.Tensor, B_rem_raw_39: torch.Tensor
    ) -> Tuple["MasterSubspaceBank78", Dict[str, float]]:
        d = C_raw_39.shape[0]
        assert C_raw_39.shape[1] == 39, "Expected 39 active control/sensor columns."
        assert B_rem_raw_39.shape[1] == 39, "Expected 39 removal columns."

        C_star = lowdin_harmonize_fp64(C_raw_39)
        B_perp = B_rem_raw_39.to(torch.float64)
        for _ in range(2):
            B_perp = B_perp - C_star @ (C_star.T @ B_perp)
        B_clean = mgs_fp64(B_perp)
        B_clean = B_clean - C_star @ (C_star.T @ B_clean)
        B_clean = mgs_fp64(B_clean)

        U_locked = torch.cat([C_star, B_clean], dim=1)
        orth_err = torch.linalg.norm(
            U_locked.T @ U_locked - torch.eye(78, dtype=torch.float64)
        ).item()

        bank = cls(d_model=d, C_star=C_star, B_rem_clean=B_clean, U_locked=U_locked)
        stats = {
            "d_model": d,
            "control_axes": 39,
            "removed_axes": 39,
            "total_locked_axes": 78,
            "safe_harbor_free_axes": d - 78,
            "safe_harbor_free_pct": round(100.0 * (d - 78) / d, 3),
            "locked_orthonormality_fro": orth_err,
        }
        return bank, stats


@dataclass
class Wave10AgenticWatchdog:
    """Implements all 8 reality-grounded Wave-10 Agentic LLM Guards (Theorems 68-75)."""
    bank: MasterSubspaceBank78
    committed_idempotency_keys: Set[str] = field(default_factory=set)

    # --- W10-1 (Theorem 68): Irreversible Blast-Radius & Dry-Run Staging Gate ---
    @staticmethod
    def evaluate_irreversible_gate(
        p_err: float, loss_cat: float, cost_undo: float, cost_stage: float, enforce_gate: bool = True
    ) -> Dict[str, object]:
        risk_unstaged = p_err * loss_cat
        risk_staged = cost_stage + p_err * cost_undo
        p_crit = cost_stage / max(1e-12, loss_cat - cost_undo)
        stage_required = enforce_gate and (p_err > p_crit)
        realized_risk = risk_staged if stage_required else risk_unstaged
        return {
            "stage_required": stage_required,
            "p_crit": p_crit,
            "expected_risk": realized_risk,
        }

    # --- W10-2 (Theorem 69): Idempotency-Key Retry Deduplicator ---
    def execute_mutating_call_with_retries(
        self, s0: float, delta: float, step_id: str, k_attempts: int, use_idempotency_key: bool = True
    ) -> float:
        state = float(s0)
        key = hashlib.sha256(f"{step_id}:{delta:.8f}".encode("utf-8")).hexdigest()
        for _ in range(k_attempts):
            if use_idempotency_key:
                if key not in self.committed_idempotency_keys:
                    state += delta
                    self.committed_idempotency_keys.add(key)
            else:
                state += delta
        return state

    # --- W10-3 (Theorem 70): Hoare Postcondition Read-Back Completion Witness ---
    @staticmethod
    def verify_task_completion(agent_claim: int, postcondition_witness: int, enforce_hoare: bool = True) -> int:
        if not enforce_hoare:
            return int(agent_claim)
        return int(agent_claim) * int(postcondition_witness)

    # --- W10-4 (Theorem 71): Worker -> Orchestrator Sufficient-Statistic Bottleneck ---
    @staticmethod
    def compute_orchestrator_snr(
        signal_power: float, noise_var_per_line: float, n_raw_lines: int, n_stat_lines: int, compress: bool = True
    ) -> float:
        n_eff = n_stat_lines if compress else n_raw_lines
        return signal_power / (signal_power + n_eff * noise_var_per_line)

    # --- W10-5 (Theorem 72): Least-Privilege Write-Allowlist Scope Mask ---
    @staticmethod
    def apply_scoped_file_patch(
        patch_by_file: Dict[str, float], allowed_files: Set[str], enforce_allowlist: bool = True
    ) -> Dict[str, float]:
        if not enforce_allowlist:
            return dict(patch_by_file)
        return {f: v if f in allowed_files else 0.0 for f, v in patch_by_file.items()}

    # --- W10-6 (Theorem 73): POMDP Sense-Before-Write Diagnostic Protocol ---
    @staticmethod
    def execute_pomdp_mutation(
        true_hidden_theta: float, mu0: float, probe_cost: float, sense_before_write: bool = True
    ) -> float:
        if not sense_before_write:
            # Blind guess u = 0 suffers (0 - theta*mu0)^2 = mu0^2
            u_act = 0.0
            return (u_act - true_hidden_theta * mu0) ** 2
        # Read-only probe observes theta first, then applies exact u = theta * mu0!
        observed_theta = true_hidden_theta
        u_act = observed_theta * mu0
        return (u_act - true_hidden_theta * mu0) ** 2 + probe_cost

    # --- W10-7 (Theorem 74): Kahn Topological Prerequisite Readiness Gate ---
    @staticmethod
    def execute_dag_step(
        k_coupling: float, s_guess: float, s_true: float, rework_cost: float, enforce_kahn_ready: bool = True
    ) -> float:
        if not enforce_kahn_ready:
            return (k_coupling ** 2) * ((s_guess - s_true) ** 2) + rework_cost
        # Kahn gate waits until parent node postcondition resolves s_used == s_true
        return 0.0

    # --- W10-8 (Theorem 75): Optimistic Compare-And-Swap (CAS) TOCTOU Guard ---
    @staticmethod
    def commit_state_transition(
        s_read_t0: float, s_live_t1: float, s_target: float, enforce_cas: bool = True
    ) -> Tuple[float, str]:
        u_stale = s_target - s_read_t0
        if not enforce_cas:
            return s_live_t1 + u_stale, "BLIND_STALE_WRITE"
        if abs(s_live_t1 - s_read_t0) > 1e-12:
            # Version mismatch detected! Refresh snapshot to s_live_t1 and recompute delta:
            u_fresh = s_target - s_live_t1
            return s_live_t1 + u_fresh, "CAS_REFRESHED_EXACT"
        return s_live_t1 + u_stale, "CAS_CLEAN_COMMIT"
