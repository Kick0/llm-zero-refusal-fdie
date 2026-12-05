"""Unit tests for `src/astra_steer_watchdog.py` (Zero-Token Agentic FDIE Watchdog)."""

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from astra_steer_watchdog import (  # noqa: E402
    AstraFDIEWatchdog,
    compute_steady_state_severed_error,
    estimate_long_horizon_runtime,
    normalize_observation_text,
)


class TestAstraSteerWatchdog(unittest.TestCase):
    """Verify Theorem 1 pass-through, Theorem 2 3-turn trip, Stage 3 silence paradox, and scaling."""

    def test_intact_tool_loop_passthrough_zero_tokens(self) -> None:
        """Healthy progressing tool turns must never trip or spend critic LLM tokens."""
        wd = AstraFDIEWatchdog(mu_d=1.0, pi_tool_init=1.50, pi_p=2.00)
        progress_series = [0.28, 0.56, 0.82, 0.98, 1.00]
        efforts = [0.85, 0.80, 0.60, 0.30, 0.05]

        for idx, (y_val, u_val) in enumerate(zip(progress_series, efforts), start=1):
            rec = wd.observe_turn(
                tool_name="sql_migration_runner",
                y_obs=y_val,
                u_effort=u_val,
                raw_output={"rows_migrated": int(y_val * 100), "step": idx},
            )
            self.assertFalse(rec.tripped, f"Should not trip on progressing turn {idx}")
            self.assertIsNone(rec.steer_payload)
            self.assertEqual(rec.critic_tokens_spent, 0)
            self.assertAlmostEqual(rec.pi_tool, 1.50)

        self.assertLess(wd.history[-1].free_energy, 1e-4)

    def test_dead_ui_button_trips_on_turn_3_and_steers(self) -> None:
        """3 consecutive zero-progress retries with u_t > 0.7 must trip Pi_tool: 1.50 -> 0.02."""
        wd = AstraFDIEWatchdog(
            mu_d=1.0,
            pi_tool_init=1.50,
            pi_p=2.00,
            pi_tool_tripped=0.02,
            pi_bkp_active=1.45,
            window_size=3,
            backup_tool_name="dom_accessibility_api",
            target_runtime="gpt-6.2-astra",
        )

        # Volatile timestamps must normalize to identical hashes
        r1 = wd.observe_turn(
            "click_submit_btn", 0.05, 0.92, '{"ok":false,"ts":"2026-11-28T06:00:01Z"}'
        )
        r2 = wd.observe_turn(
            "click_submit_btn", 0.05, 0.96, '{"ok":false,"ts":"2026-11-28T06:00:02Z"}'
        )
        self.assertFalse(r1.tripped)
        self.assertFalse(r2.tripped)
        self.assertEqual(r1.obs_hash, r2.obs_hash)

        r3 = wd.observe_turn(
            "click_submit_btn", 0.05, 0.99, '{"ok":false,"ts":"2026-11-28T06:00:03Z"}'
        )
        self.assertTrue(r3.tripped)
        self.assertEqual(r3.turn, 3)
        self.assertEqual(r3.critic_tokens_spent, 0)
        self.assertAlmostEqual(r3.pi_tool, 0.02)
        self.assertAlmostEqual(r3.pi_bkp, 1.45)
        self.assertIsNotNone(r3.steer_payload)
        assert r3.steer_payload is not None
        self.assertEqual(r3.steer_payload["type"], "response.steer")
        self.assertEqual(r3.steer_payload["model_target"], "gpt-6.2-astra")
        self.assertEqual(r3.steer_payload["action"]["mode"], "failover_backup_probe")
        self.assertEqual(
            r3.steer_payload["action"]["enable_backup_tool"], "dom_accessibility_api"
        )

    def test_silent_pipe_paradox_exceeds_noisy_stub_free_energy_and_aligns_setpoint(self) -> None:
        """Stage 3 Corollary: silent pipe (b=0.00) produces strictly greater Free Energy than b=0.05."""
        e_star_noisy = compute_steady_state_severed_error(b=0.05, mu_d=1.0, pi_y=1.50, pi_p=2.00)
        e_star_silent = compute_steady_state_severed_error(b=0.00, mu_d=1.0, pi_y=1.50, pi_p=2.00)
        self.assertGreater(e_star_silent, e_star_noisy)

        wd_noisy = AstraFDIEWatchdog(mu_d=1.0, backup_tool_name=None)
        wd_silent = AstraFDIEWatchdog(mu_d=1.0, backup_tool_name=None)

        t1_noisy = wd_noisy.observe_turn("mcp_pipe", 0.05, 0.90, "ERR_PARTIAL_STUB")
        t1_silent = wd_silent.observe_turn("mcp_pipe", 0.00, 0.90, "")
        self.assertGreater(t1_silent.free_energy, t1_noisy.free_energy)

        # Complete 3-turn silent timeout with no backup probe -> Theorem 4.2 sub-goal alignment (mu_d = b = 0.0)
        wd_silent.observe_turn("mcp_pipe", 0.00, 0.94, "")
        t3_silent = wd_silent.observe_turn("mcp_pipe", 0.00, 0.98, "")
        self.assertTrue(t3_silent.tripped)
        self.assertEqual(t3_silent.recovery_mode, "align_subgoal_setpoint")
        self.assertAlmostEqual(t3_silent.mu_d, 0.0)
        self.assertAlmostEqual(t3_silent.free_energy, 0.0, places=9)

    def test_runtime_scaling_math_and_surcharge_cliff(self) -> None:
        """Verify ~16.7x turn waste reduction and multi-day Astra survival."""
        # High-cadence Astra agent profile: 922k usable window, 2.5 actions/min, 8% tool fault rate
        report = estimate_long_horizon_runtime(
            context_budget_tokens=922_000,
            actions_per_minute=2.5,
            fault_rate_per_action=0.08,
            unguarded_turns_per_fault=50,
            fdie_turns_per_fault=3,
        )
        self.assertAlmostEqual(report.wasted_turn_reduction_factor, 16.67, places=2)
        self.assertTrue(report.stays_below_272k_per_cycle)
        self.assertGreaterEqual(report.unguarded_crash_minutes, 45.0)
        self.assertLessEqual(report.unguarded_crash_minutes, 95.0)
        self.assertGreaterEqual(report.fdie_single_window_hours, 3.0)
        self.assertGreaterEqual(report.fdie_compacted_survival_hours, 48.0)

        # Local 32k Ollama profile also scales cleanly
        ollama = estimate_long_horizon_runtime(
            context_budget_tokens=32_000,
            actions_per_minute=1.5,
            fault_rate_per_action=0.08,
        )
        self.assertGreater(
            ollama.fdie_single_window_hours * 60.0,
            ollama.unguarded_crash_minutes * 4.0,
        )

    def test_uuid_and_timestamp_stripping(self) -> None:
        """Volatile UUIDs and ISO-8601 timestamps normalize identically."""
        a = normalize_observation_text(
            "Error 504 at 2026-11-28T14:22:01Z req=123e4567-e89b-12d3-a456-426614174000"
        )
        b = normalize_observation_text(
            "Error 504 at 2026-11-28T14:22:09Z req=987e6543-e21b-45d3-b456-426614174999"
        )
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
