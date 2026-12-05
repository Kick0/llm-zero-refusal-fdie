import ast
import unittest
import torch
from src.wave17_134axis_signal_triage_engine import (
    MasterSubspaceBank134,
    Wave17SignalVsCodeWatchdog,
    mgs_fp64,
)


class TestWave17SignalVsCodeTriageSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        d = 208
        Q = mgs_fp64(torch.randn(d, 168, dtype=torch.float64))
        C_raw = Q[:, :67] @ (torch.eye(67, dtype=torch.float64) + 0.04 * torch.randn(67, 67, dtype=torch.float64))
        B_raw = Q[:, 67:134] + 0.12 * Q[:, :67]
        self.bank, self.stats = MasterSubspaceBank134.build_134_axis(C_raw, B_raw)
        self.wd = Wave17SignalVsCodeWatchdog(bank=self.bank)

    def test_134axis_grammar_backpressure_eof_stitch_and_critic_deadband(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 134)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 140: Hard grammar mask 0.25 crushes p_true=0.80 below p_hal=0.35; 2-stage wins!
        self.assertFalse(self.wd.select_structured_json_value(0.80, 0.35, 0.25, use_twostage_scratchpad=False))
        self.assertTrue(self.wd.select_structured_json_value(0.80, 0.35, 0.25, use_twostage_scratchpad=True))

        # Thm 141: `num_predict` horizon AST guillotine vs continuation stitch
        src = "def compute_gain(x: float) -> float:\n    return (x * 2.5 + 1.0)\n"
        _, ok_clip = self.wd.guard_eof_truncation(src, num_predict_chars=53, enable_continuation_stitch=False)
        stitched, ok_stitch = self.wd.guard_eof_truncation(src, num_predict_chars=53, enable_continuation_stitch=True)
        self.assertFalse(ok_clip)
        self.assertTrue(ok_stitch)
        self.assertEqual(stitched, src)

        # Thm 142: Critic zero-error deadband stops death-spiral regression on working code
        u_bad, _ = self.wd.step_critic_loop(5.0, 5.0, nitpick_drift=0.85, enable_deadband=False)
        u_good, tag = self.wd.step_critic_loop(5.0, 5.0, nitpick_drift=0.85, enable_deadband=True)
        self.assertGreater((u_bad - 5.0) ** 2, 0.7)
        self.assertEqual(u_good, 5.0)
        self.assertEqual(tag, "NO_NOTES_SHIP_IT")

    def test_busy_latch_wire_unescape_http200_ghost_nyquist_and_dt_jitter(self) -> None:
        # Thm 143: Unready WASM & 3x rapid clicks vs setSystemBusy single-flight gate
        self.assertGreater(self.wd.dispatch_ui_or_wasm_event(False, 1, 4.0, enforce_busy_latch=False), 15.0)
        self.assertGreater(self.wd.dispatch_ui_or_wasm_event(True, 3, 4.0, enforce_busy_latch=False), 60.0)
        self.assertEqual(self.wd.dispatch_ui_or_wasm_event(False, 3, 4.0, enforce_busy_latch=True), 0.0)

        # Thm 144: HTML entity `>` -> `&gt;` + Gmail `.to` link + HTTP 200 error body
        mangled = "x = https://www.google.com/url?q=http://tensor.to&source=gmail(dtype)\nif a &gt; 0:\n    pass\n"
        _, ghost_ok = self.wd.repair_wire_and_check_http_envelope(mangled, 200, {"error": "rate_limited"}, False)
        clean_py, real_ok = self.wd.repair_wire_and_check_http_envelope(mangled, 200, {"error": "rate_limited"}, True)
        self.assertTrue(ghost_ok)   # Blindly trusted HTTP 200!
        self.assertFalse(real_ok)   # Caught ghost error envelope!
        ast.parse(clean_py)         # Repaired Python parses cleanly!

        # Thm 145 & 146: Nyquist vibration prefilter + RTOS dt jitter normalization
        f_al, e_raw = self.wd.sample_imu_under_frame_vibration(200.0, 185.0, 3.0, enable_prefilter=False)
        _, e_flt    = self.wd.sample_imu_under_frame_vibration(200.0, 185.0, 3.0, enable_prefilter=True)
        self.assertAlmostEqual(f_al, 15.0, places=12)
        self.assertLess(e_flt, e_raw * 0.002)

        x2_blow = self.wd.step_jittered_control_loop(2.0, dt_nom=0.01, dt_actual_jitter=0.06, k_gain=50.0, normalize_by_timestamp=False)
        x2_stab = self.wd.step_jittered_control_loop(2.0, dt_nom=0.01, dt_actual_jitter=0.06, k_gain=50.0, normalize_by_timestamp=True)
        self.assertGreater(x2_blow, 15.0)   # Escaped unit circle (|1 - 3.0|^2 = 4 * 4 = 16 > 4)!
        self.assertAlmostEqual(x2_stab, 1.0, places=12)  # Contracted (|1 - 0.5|^2 * 4 = 1 < 4)!

    def test_thm147_signal_vs_code_diagnostic_triage_protects_working_code(self) -> None:
        # Exact code (e_code = 0.0) inside dirty sandbox/wire (e_state = 1.2)
        res_blind = self.wd.triage_failure_before_rewrite(0.0, 1.2, 0.5, 0.0, 0.0, enable_signal_triage=False)
        res_triage = self.wd.triage_failure_before_rewrite(0.0, 1.2, 0.5, 0.0, 0.0, enable_signal_triage=True)
        self.assertTrue(res_blind["rewrote_working_code"])
        self.assertGreater(res_blind["post_triage_code_err_sq"], 2.0)
        self.assertFalse(res_triage["rewrote_working_code"])
        self.assertEqual(res_triage["classification"], "SIGNAL_FAULT_REPAIRED_KEEP_CODE")
        self.assertEqual(res_triage["post_triage_code_err_sq"], 0.0)


if __name__ == "__main__":
    unittest.main()
