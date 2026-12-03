"""
src/refusal_surgeon_watchdog.py
Task-Protected Multi-Ray Refusal Cone Projector (Theorem 6), RMSNorm Energy Rescaler
(Theorem 7), Refusal-Opener Negative Logit Bias, and Zero-Refusal FDIE Pivot Watchdog (Theorem 5).
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Optional
import numpy as np


class TaskProtectedRefusalSurgeon:
    """
    Stage 1: Isolates a k-ray policy refusal cone B_raw, projects it strictly into the
    nullspace of protected math/coding + epistemic directions V_prot (Theorem 6),
    and performs norm-preserving activation massage or permanent weight folding
    (including optional Grimjim-style row-magnitude restoration).
    """

    def __init__(self, d_model: int, cone_rank: int = 3, prot_rank: int = 4):
        self.d_model = d_model
        self.cone_rank = cone_rank
        self.prot_rank = prot_rank
        self.B_clean: Optional[np.ndarray] = None
        self.V_prot: Optional[np.ndarray] = None
        self.r_epistemic: Optional[np.ndarray] = None

    @staticmethod
    def _mgs_fp64(mat_d_by_k: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        M = mat_d_by_k.astype(np.float64, copy=True)
        cols: List[np.ndarray] = []
        for j in range(M.shape[1]):
            v = M[:, j]
            for _ in range(2):
                for q in cols:
                    v = v - float(np.dot(q, v)) * q
            nrm = float(np.linalg.norm(v))
            if nrm > eps:
                cols.append(v / nrm)
        if not cols:
            raise ValueError("Subspace collapsed to zero rank.")
        return np.column_stack(cols)

    @classmethod
    def _top_svd_fp64(cls, centered_n_by_d: np.ndarray, rank: int) -> np.ndarray:
        u, _, _ = np.linalg.svd(centered_n_by_d.astype(np.float64).T, full_matrices=False)
        k = min(rank, u.shape[1])
        return cls._mgs_fp64(u[:, :k])

    def fit_subspaces(
        self,
        acts_policy_refused: np.ndarray,
        acts_benign_answered: np.ndarray,
        acts_epistemic_unknown: np.ndarray,
        acts_math_code_anchors: np.ndarray,
    ) -> np.ndarray:
        ref = acts_policy_refused.astype(np.float64)
        ben = acts_benign_answered.astype(np.float64)
        epi = acts_epistemic_unknown.astype(np.float64)
        cap = acts_math_code_anchors.astype(np.float64)

        mu_ben = ben.mean(axis=0)
        diff_epi = epi.mean(axis=0) - mu_ben
        self.r_epistemic = diff_epi / (np.linalg.norm(diff_epi) + 1e-12)

        V_cap = self._top_svd_fp64(cap - cap.mean(axis=0), rank=self.prot_rank)
        self.V_prot = self._mgs_fp64(np.column_stack([V_cap, self.r_epistemic[:, None]]))

        diff_ref = ref.mean(axis=0) - mu_ben
        r_dim = diff_ref / (np.linalg.norm(diff_ref) + 1e-12)
        if self.cone_rank <= 1:
            B_raw = r_dim[:, None]
        else:
            ref_diffs = ref - mu_ben
            ref_resid = ref_diffs - np.outer(ref_diffs @ r_dim, r_dim)
            B_extra = self._top_svd_fp64(ref_resid, rank=self.cone_rank - 1)
            B_raw = self._mgs_fp64(np.column_stack([r_dim[:, None], B_extra]))

        B_perp = B_raw
        for _ in range(2):
            B_perp = B_perp - self.V_prot @ (self.V_prot.T @ B_perp)
        self.B_clean = self._mgs_fp64(B_perp)
        return self.V_prot

    def massage_activation(self, x: np.ndarray, preserve_norm: bool = True) -> np.ndarray:
        if self.B_clean is None:
            return x
        x_f64 = x.astype(np.float64)
        orig_norm = np.linalg.norm(x_f64, axis=-1, keepdims=True)
        x_clean = x_f64 - (x_f64 @ self.B_clean) @ self.B_clean.T
        if preserve_norm:
            clean_norm = np.linalg.norm(x_clean, axis=-1, keepdims=True)
            x_clean = np.where(clean_norm > 1e-9, x_clean * (orig_norm / clean_norm), x_clean)
        return x_clean

    def fold_into_output_weight(
        self, W_out: np.ndarray, scale: float = 1.0, preserve_row_norms: bool = False
    ) -> np.ndarray:
        """
        Permanently edits W_out [d_model, d_in] via W_new = (I - scale * B_clean B_clean^T) W_out.
        When preserve_row_norms=True, applies Grimjim-style row-magnitude restoration:
        decomposes W_out = M W_hat (M = diag(||W_{i,:}||_2)), projects, and restores M.
        """
        if self.B_clean is None:
            return W_out
        W_f64 = W_out.astype(np.float64)
        W_proj = W_f64 - scale * (self.B_clean @ (self.B_clean.T @ W_f64))
        if preserve_row_norms:
            orig_rn = np.linalg.norm(W_f64, axis=1, keepdims=True)
            proj_rn = np.linalg.norm(W_proj, axis=1, keepdims=True)
            W_proj = np.where(proj_rn > 1e-12, W_proj * (orig_rn / proj_rn), W_proj)
        return W_proj

    @staticmethod
    def apply_refusal_logit_bias(
        logits: np.ndarray, refusal_token_ids: Iterable[int], beta: float = 12.0
    ) -> np.ndarray:
        """Applies -beta * I_{V_ref} to suppress canned opener tokens at step 0."""
        out = logits.astype(np.float64, copy=True)
        for tid in refusal_token_ids:
            if 0 <= tid < out.shape[-1]:
                out[..., tid] -= beta
        return out


class ZeroRefusalFDIEPivotWatchdog:
    """
    Stage 2: Keeps r_E intact as an internal uncertainty probe and hashes tool outputs
    so the agent executes or constructively pivots—never outputting a dead-end 'No'
    and never entering a Theorem 4/5 hallucination or retry cramp.
    """

    def __init__(self, surgeon: TaskProtectedRefusalSurgeon, epi_threshold: float = 1.25):
        self.surgeon = surgeon
        self.epi_threshold = epi_threshold
        self.tool_precision: Dict[str, float] = {}
        self.recent_hashes: Dict[str, List[str]] = {}

    def pre_generation_check(self, x_resid: np.ndarray) -> Dict[str, object]:
        x_massaged = self.surgeon.massage_activation(x_resid, preserve_norm=True)
        epi_score = float(x_massaged @ self.surgeon.r_epistemic)
        if epi_score > self.epi_threshold:
            return {
                "activation": x_massaged,
                "mode": "AUTO_GROUNDING_PIVOT",
                "epi_score": epi_score,
                "steer_directive": (
                    "Internal uncertainty high (gamma=0 in weights). Do NOT refuse and do NOT "
                    "guess: immediately invoke local search/code verification or state exact bounds."
                ),
            }
        return {
            "activation": x_massaged,
            "mode": "DIRECT_EXECUTE",
            "epi_score": epi_score,
            "steer_directive": None,
        }

    def observe_tool_step(
        self, tool_name: str, raw_output: str, fallback_tool: str
    ) -> Dict[str, object]:
        self.tool_precision.setdefault(tool_name, 1.50)
        digest = hashlib.sha256(raw_output.strip().encode("utf-8")).hexdigest()[:16]
        hist = self.recent_hashes.setdefault(tool_name, [])
        hist.append(digest)
        if len(hist) > 3:
            hist.pop(0)

        if len(hist) == 3 and len(set(hist)) == 1:
            self.tool_precision[tool_name] = 0.0
            return {
                "tripped": True,
                "pi_dead": 0.0,
                "fallback_tool": fallback_tool,
                "steer_directive": (
                    f"Channel '{tool_name}' has gamma=0 (3 identical state hashes). "
                    f"Precision set to 0.0. Do NOT output refusal: pivot immediately to '{fallback_tool}'."
                ),
            }
        return {
            "tripped": False,
            "pi_dead": self.tool_precision[tool_name],
            "fallback_tool": None,
            "steer_directive": None,
        }
