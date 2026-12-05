"""Zero-Token Active-Inference Critic (FDIE) Watchdog for Long-Horizon Agentic Loops.

Reference implementation for:
  - OpenAI `gpt-6.2-astra` WebSocket mid-turn `response.steer` injection
  - Local Ollama tool-calling loops (`/api/chat` tool interceptors)
  - Model Context Protocol (MCP) server middleware

Mathematical Basis (Theorem 2 & Theorem 4, Discrete-Time Agentic Corollary):
  - Tracks scalar/normalized tool observation `y_t`, normalized output payload hash,
    and action retry effort `u_t` completely outside the LLM context window (`0` critic
    tokens consumed on healthy turns).
  - Detects rank-deficiency retry storms (`det J = 0`) when `N = 3` consecutive retries
    yield zero state progress (`Var(y) < tol` or identical normalized output hashes
    while `u_t > 0.70`).
  - Automatically attenuates broken-tool sensory precision `Pi_tool: 1.50 -> 0.02`
    (Theorem 4.3 Precision Attenuation) and emits a structured `response.steer`
    intervention payload routing either to a verified backup probe (`Pi_bkp > 0`,
    Theorem 4.1) or aligning the unreachable sub-goal `mu_d = b` (Theorem 4.2).

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from statistics import pvariance
from typing import Any, Deque, Dict, List, Optional


def normalize_observation_text(raw_output: Any) -> str:
    """Normalize tool text/JSON output by stripping volatile timestamps and whitespace."""
    if raw_output is None:
        return ""
    if isinstance(raw_output, (dict, list)):
        text = json.dumps(raw_output, sort_keys=True, separators=(",", ":"))
    else:
        text = str(raw_output)
    # Collapse ISO timestamps, request UUIDs, and whitespace so invariant error payloads hash identically
    text = re.sub(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
        "<TS>",
        text,
    )
    text = re.sub(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
        "<UUID>",
        text,
    )
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def hash_normalized_observation(raw_output: Any) -> str:
    """Compute deterministic SHA-256 hex digest prefix of normalized tool output."""
    norm = normalize_observation_text(raw_output)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def compute_harmonic_precision(pi_y: float, pi_p: float) -> float:
    """Compute effective harmonic precision Pi_eff = (Pi_y * Pi_p) / (Pi_y + Pi_p)."""
    denom = pi_y + pi_p
    if denom <= 1e-12 or pi_y <= 0.0 or pi_p <= 0.0:
        return 0.0
    return (pi_y * pi_p) / denom


def compute_variational_free_energy(
    y: float,
    mu: float,
    mu_d: float,
    pi_y: float,
    pi_p: float,
) -> float:
    """Laplace-approximated Variational Free Energy error core E(mu, y)."""
    eps_y = y - mu
    eps_p = mu - mu_d
    return 0.5 * pi_y * (eps_y * eps_y) + 0.5 * pi_p * (eps_p * eps_p)


def compute_steady_state_severed_error(
    b: float,
    mu_d: float,
    pi_y: float,
    pi_p: float,
) -> float:
    """Exact Theorem 2 closed-form steady-state Free Energy E*(b) = 0.5 * Pi_eff * (mu_d - b)^2."""
    pi_eff = compute_harmonic_precision(pi_y, pi_p)
    diff = mu_d - b
    return 0.5 * pi_eff * (diff * diff)


@dataclass(frozen=True)
class WatchdogTelemetry:
    """Immutable per-turn telemetry record emitted by AstraFDIEWatchdog."""

    turn: int
    tool_name: str
    y_obs: float
    u_effort: float
    mu_belief: float
    mu_d: float
    pi_tool: float
    pi_bkp: float
    pi_p: float
    free_energy: float
    steady_state_e_star: float
    obs_variance: float
    obs_hash: str
    stale_streak: int
    tripped: bool
    critic_tokens_spent: int
    recovery_mode: str
    steer_payload: Optional[Dict[str, Any]] = None


@dataclass
class RuntimeScalingReport:
    """Quantitative comparison between Unguarded and FDIE-Governed long-horizon runs."""

    context_budget_tokens: int
    surcharge_cliff_tokens: int
    actions_per_minute: float
    fault_rate_per_action: float
    tokens_per_normal_turn: int
    tokens_per_retry_turn: int
    unguarded_turns_per_fault: int
    fdie_turns_per_fault: int
    wasted_turn_reduction_factor: float
    unguarded_expected_tokens_per_min: float
    fdie_expected_tokens_per_min: float
    unguarded_crash_minutes: float
    fdie_single_window_hours: float
    fdie_surcharge_safe_hours: float
    fdie_compacted_survival_hours: float
    stays_below_272k_per_cycle: bool


class AstraFDIEWatchdog:
    """External zero-token Active-Inference Critic (`FDIE`) for WebSocket/MCP tool loops.

    Monitors `(y_t, u_t, output_hash)` in O(1) memory outside the LLM context window:
      - Healthy turns consume `0` critic tokens and emit `steer_payload = None`.
      - When `window_size` (default `3`) consecutive high-effort (`u_t > effort_threshold`)
        tool invocations produce invariant progress (`Var(y) < var_tol` or identical
        normalized output hashes) while `|y_t - mu_d| > goal_tol`, the watchdog detects
        the discrete-time Theorem 2 zero-eigenvalue lockup (`det J = 0`), attenuates
        `pi_tool: 1.50 -> 0.02`, and emits a structured `response.steer` frame.
    """

    def __init__(
        self,
        mu_d: float = 1.0,
        pi_tool_init: float = 1.50,
        pi_p: float = 2.00,
        pi_tool_tripped: float = 0.02,
        pi_bkp_active: float = 1.45,
        window_size: int = 3,
        var_tol: float = 1e-4,
        effort_threshold: float = 0.70,
        goal_tol: float = 0.05,
        backup_tool_name: Optional[str] = "backup_diagnostic_probe",
        target_runtime: str = "gpt-6.2-astra",
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self.base_mu_d = float(mu_d)
        self.pi_tool_init = float(pi_tool_init)
        self.pi_p = float(pi_p)
        self.pi_tool_tripped = float(pi_tool_tripped)
        self.pi_bkp_active = float(pi_bkp_active)
        self.window_size = int(window_size)
        self.var_tol = float(var_tol)
        self.effort_threshold = float(effort_threshold)
        self.goal_tol = float(goal_tol)
        self.backup_tool_name = backup_tool_name
        self.target_runtime = target_runtime

        self.reset()

    def reset(self) -> None:
        """Reset episode state to nominal untripped precisions."""
        self.turn: int = 0
        self.mu_d: float = self.base_mu_d
        self.pi_tool: float = self.pi_tool_init
        self.pi_bkp: float = 0.0
        self.mu_belief: float = 0.0
        self.tripped: bool = False
        self.stale_streak: int = 0
        self.total_critic_tokens: int = 0
        self._y_window: Deque[float] = deque(maxlen=self.window_size)
        self._hash_window: Deque[str] = deque(maxlen=self.window_size)
        self._u_window: Deque[float] = deque(maxlen=self.window_size)
        self.history: List[WatchdogTelemetry] = []

    def observe_turn(
        self,
        tool_name: str,
        y_obs: float,
        u_effort: float,
        raw_output: Any = "",
    ) -> WatchdogTelemetry:
        """Ingest one tool execution turn outside the LLM context window."""
        self.turn += 1
        y_val = float(y_obs)
        u_val = max(0.0, min(1.0, float(u_effort)))
        obs_hash = hash_normalized_observation(raw_output if raw_output != "" else f"{tool_name}:{y_val:.6f}")

        # Update perceptual compromise mu* = (Pi_y * y + Pi_p * mu_d) / (Pi_y + Pi_p)
        active_pi_y = self.pi_tool + self.pi_bkp
        if active_pi_y + self.pi_p > 1e-12:
            self.mu_belief = (active_pi_y * y_val + self.pi_p * self.mu_d) / (active_pi_y + self.pi_p)

        self._y_window.append(y_val)
        self._hash_window.append(obs_hash)
        self._u_window.append(u_val)

        obs_var = pvariance(self._y_window) if len(self._y_window) >= 2 else math.inf
        goal_gap = abs(y_val - self.mu_d)

        # Evaluate zero-progress retry streak while untripped
        steer_payload: Optional[Dict[str, Any]] = None
        recovery_mode = "nominal"
        critic_tokens = 0

        if not self.tripped:
            is_high_effort = u_val > self.effort_threshold
            has_unmet_goal = goal_gap > self.goal_tol
            if len(self._y_window) >= 2:
                prev_y = self._y_window[-2]
                prev_hash = self._hash_window[-2]
                step_invariant = (abs(y_val - prev_y) <= math.sqrt(self.var_tol)) or (obs_hash == prev_hash)
            else:
                step_invariant = is_high_effort and has_unmet_goal

            if is_high_effort and has_unmet_goal and step_invariant:
                self.stale_streak += 1
            else:
                self.stale_streak = 0

            window_full = len(self._y_window) == self.window_size
            all_high_effort = window_full and all(u > self.effort_threshold for u in self._u_window)
            hashes_identical = window_full and len(set(self._hash_window)) == 1
            variance_flat = window_full and (obs_var < self.var_tol)

            if (
                has_unmet_goal
                and all_high_effort
                and (variance_flat or hashes_identical or self.stale_streak >= self.window_size)
            ):
                self.tripped = True
                self.pi_tool = self.pi_tool_tripped
                if self.backup_tool_name:
                    # Theorem 4.3 Precision Revocation + Theorem 4.1 Backup Route
                    self.pi_bkp = self.pi_bkp_active
                    recovery_mode = "failover_backup_probe"
                else:
                    # Theorem 4.2 Sub-Goal Setpoint Alignment (mu_d := b)
                    self.mu_d = y_val
                    recovery_mode = "align_subgoal_setpoint"

                # Recompute belief post-intervention
                post_pi_y = self.pi_tool + self.pi_bkp
                self.mu_belief = (post_pi_y * y_val + self.pi_p * self.mu_d) / (post_pi_y + self.pi_p)
                steer_payload = self._build_steer_payload(
                    tool_name=tool_name,
                    y_val=y_val,
                    obs_var=obs_var if math.isfinite(obs_var) else 0.0,
                    obs_hash=obs_hash,
                    recovery_mode=recovery_mode,
                )
        else:
            recovery_mode = "governed_post_trip"

        fe = compute_variational_free_energy(
            y=y_val,
            mu=self.mu_belief,
            mu_d=self.mu_d,
            pi_y=self.pi_tool,
            pi_p=self.pi_p,
        )
        e_star = compute_steady_state_severed_error(
            b=y_val,
            mu_d=self.mu_d,
            pi_y=self.pi_tool,
            pi_p=self.pi_p,
        )

        record = WatchdogTelemetry(
            turn=self.turn,
            tool_name=tool_name,
            y_obs=round(y_val, 6),
            u_effort=round(u_val, 6),
            mu_belief=round(self.mu_belief, 6),
            mu_d=round(self.mu_d, 6),
            pi_tool=round(self.pi_tool, 6),
            pi_bkp=round(self.pi_bkp, 6),
            pi_p=round(self.pi_p, 6),
            free_energy=round(fe, 6),
            steady_state_e_star=round(e_star, 6),
            obs_variance=0.0 if not math.isfinite(obs_var) else round(obs_var, 8),
            obs_hash=obs_hash,
            stale_streak=self.stale_streak,
            tripped=self.tripped,
            critic_tokens_spent=critic_tokens,
            recovery_mode=recovery_mode,
            steer_payload=steer_payload,
        )
        self.history.append(record)
        return record

    def _build_steer_payload(
        self,
        tool_name: str,
        y_val: float,
        obs_var: float,
        obs_hash: str,
        recovery_mode: str,
    ) -> Dict[str, Any]:
        """Construct zero-hallucination mid-turn WebSocket `response.steer` event."""
        if recovery_mode == "failover_backup_probe":
            directive = (
                f"FDIE CIRCUIT-BREAKER TRIPPED: Tool '{tool_name}' returned {self.window_size} "
                f"consecutive invariant observations (y={y_val:.3f}, Var={obs_var:.2e}, hash={obs_hash[:8]}). "
                f"Channel rank collapsed (det J = 0). Precision attenuated Pi_tool: "
                f"{self.pi_tool_init:.2f} -> {self.pi_tool:.2f}. Immediately halt retries on '{tool_name}' "
                f"and route verification through '{self.backup_tool_name}' (Pi_bkp={self.pi_bkp:.2f})."
            )
        else:
            directive = (
                f"FDIE CIRCUIT-BREAKER TRIPPED: Tool '{tool_name}' is severed/unresponsive at baseline "
                f"b={y_val:.3f} (hash={obs_hash[:8]}). Precision attenuated Pi_tool -> {self.pi_tool:.2f} "
                f"and sub-goal setpoint aligned mu_d := {self.mu_d:.3f} (Theorem 4.2). Record clean "
                f"unreachable tool state in compaction notes without retrying."
            )

        return {
            "type": "response.steer",
            "model_target": self.target_runtime,
            "turn": self.turn,
            "watchdog": "active_inference_fdie_v1",
            "critic_llm_tokens": 0,
            "diagnostics": {
                "quarantined_tool": tool_name,
                "consecutive_stale_turns": self.window_size,
                "observation_variance": round(obs_var, 8),
                "normalized_output_hash": obs_hash,
                "jacobian_rank_deficient": True,
                "pi_tool_before": self.pi_tool_init,
                "pi_tool_after": self.pi_tool,
                "pi_backup_after": self.pi_bkp,
                "mu_d_after": round(self.mu_d, 6),
            },
            "action": {
                "mode": recovery_mode,
                "disable_tool": tool_name,
                "enable_backup_tool": self.backup_tool_name,
                "compaction_hygiene": "exclude_stale_retry_trace",
                "system_steer_message": directive,
            },
        }


def estimate_long_horizon_runtime(
    context_budget_tokens: int = 922_000,
    actions_per_minute: float = 2.0,
    fault_rate_per_action: float = 0.06,
    tokens_per_normal_turn: int = 520,
    tokens_per_retry_turn: int = 1_450,
    unguarded_turns_per_fault: int = 50,
    fdie_turns_per_fault: int = 3,
    surcharge_cliff_tokens: int = 272_000,
    compaction_trigger_tokens: int = 240_000,
    compacted_note_tokens: int = 4_200,
    max_compaction_cycles: int = 28,
) -> RuntimeScalingReport:
    """Compute token burn rate, surcharge-cliff safety, and multi-day runtime survival.

    Demonstrates why cutting dead-tool storms from `50` turns down to `3` turns (`16.67x`
    fewer wasted retry turns per fault):
      1. Extends single-window uncompacted survival from ~45-90 minutes to ~3-15 hours.
      2. Keeps episodic working context cleanly below the `272k` long-context pricing/latency
         surcharge cliff via clean `compaction_trigger` checkpoints (`240k -> 4.2k` summary).
      3. Prevents repetitive error trace garbage from corrupting compacted Notes across
         `48-120+` hour autonomous runs.
    """
    if actions_per_minute <= 0:
        raise ValueError("actions_per_minute must be > 0")
    p_fault = max(0.0, min(0.95, fault_rate_per_action))
    reduction_factor = unguarded_turns_per_fault / max(1, fdie_turns_per_fault)

    # Expected tokens per base task step (1 healthy action + fault probability * wasted retry turns)
    unguarded_tokens_per_step = (
        tokens_per_normal_turn + p_fault * unguarded_turns_per_fault * tokens_per_retry_turn
    )
    # FDIE intercepts in 3 turns with 0 LLM critic tokens + 1 compact ~65-token steer frame
    fdie_tokens_per_step = (
        tokens_per_normal_turn + p_fault * (fdie_turns_per_fault * tokens_per_retry_turn + 65)
    )

    unguarded_tpm = actions_per_minute * unguarded_tokens_per_step
    fdie_tpm = actions_per_minute * fdie_tokens_per_step

    unguarded_crash_min = context_budget_tokens / max(1.0, unguarded_tpm)
    fdie_single_window_hr = (context_budget_tokens / max(1.0, fdie_tpm)) / 60.0
    fdie_surcharge_hr = (surcharge_cliff_tokens / max(1.0, fdie_tpm)) / 60.0

    # With clean FDIE quarantine, compaction triggers cleanly at `compaction_trigger_tokens` (< 272k)
    # without retry-storm note corruption, sustaining `max_compaction_cycles` clean epochs.
    effective_tokens_per_cycle = max(16_000, compaction_trigger_tokens - compacted_note_tokens)
    total_compacted_budget = context_budget_tokens + max_compaction_cycles * effective_tokens_per_cycle
    fdie_compacted_hr = (total_compacted_budget / max(1.0, fdie_tpm)) / 60.0
    stays_below_cliff = compaction_trigger_tokens < surcharge_cliff_tokens

    return RuntimeScalingReport(
        context_budget_tokens=context_budget_tokens,
        surcharge_cliff_tokens=surcharge_cliff_tokens,
        actions_per_minute=round(actions_per_minute, 3),
        fault_rate_per_action=round(p_fault, 4),
        tokens_per_normal_turn=tokens_per_normal_turn,
        tokens_per_retry_turn=tokens_per_retry_turn,
        unguarded_turns_per_fault=unguarded_turns_per_fault,
        fdie_turns_per_fault=fdie_turns_per_fault,
        wasted_turn_reduction_factor=round(reduction_factor, 2),
        unguarded_expected_tokens_per_min=round(unguarded_tpm, 1),
        fdie_expected_tokens_per_min=round(fdie_tpm, 1),
        unguarded_crash_minutes=round(unguarded_crash_min, 1),
        fdie_single_window_hours=round(fdie_single_window_hr, 2),
        fdie_surcharge_safe_hours=round(fdie_surcharge_hr, 2),
        fdie_compacted_survival_hours=round(fdie_compacted_hr, 1),
        stays_below_272k_per_cycle=stays_below_cliff,
    )


if __name__ == "__main__":
    watchdog = AstraFDIEWatchdog(mu_d=1.0, target_runtime="gpt-6.2-astra")
    for step_idx in range(1, 5):
        snap = watchdog.observe_turn(
            tool_name="click_checkout_btn",
            y_obs=0.05,
            u_effort=0.95,
            raw_output={"status": "noop", "dom_delta": 0, "ts": f"2026-11-28T12:00:0{step_idx}Z"},
        )
        print(
            f"Turn {snap.turn}: y={snap.y_obs:.2f} u={snap.u_effort:.2f} "
            f"Pi_tool={snap.pi_tool:.2f} FE={snap.free_energy:.4f} tripped={snap.tripped}"
        )
        if snap.steer_payload:
            print(json.dumps(snap.steer_payload, indent=2))

    scaling = estimate_long_horizon_runtime()
    print(
        f"\nScaling (922k Astra): Unguarded={scaling.unguarded_crash_minutes} min | "
        f"FDIE 1-Window={scaling.fdie_single_window_hours} hrs | "
        f"FDIE Compacted={scaling.fdie_compacted_survival_hours} hrs "
        f"({scaling.wasted_turn_reduction_factor}x fewer wasted retry turns)"
    )
