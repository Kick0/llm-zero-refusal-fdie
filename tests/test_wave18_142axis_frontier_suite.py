import unittest
import torch
from src.wave18_142axis_frontier_engine import (
    MasterSubspaceBank142,
    Wave18MultiModalWatchdog,
    mgs_fp64,
)


class TestWave18MultiModalFrontierSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        d = 208
        Q = mgs_fp64(torch.randn(d, 176, dtype=torch.float64))
        C_raw = Q[:, :71] @ (torch.eye(71, dtype=torch.float64) + 0.04 * torch.randn(71, 71, dtype=torch.float64))
        B_raw = Q[:, 71:142] + 0.12 * Q[:, :71]
        self.bank, self.stats = MasterSubspaceBank142.build_142_axis(C_raw, B_raw)
        self.wd = Wave18MultiModalWatchdog(bank=self.bank)

    def test_142axis_rope_unwrap_and_moe_safe_harbor_fallback(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 142)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 148: Distance 64000 * 0.000045 = 2.88 rad -> cos(2.88) < 0 (repulsion!); unwrap > 0!
        att_wrap = self.wd.compute_rope_attention_alignment(64000.0, 0.000045, 2.5, enable_unwrap=False)
        att_fix  = self.wd.compute_rope_attention_alignment(64000.0, 0.000045, 2.5, enable_unwrap=True)
        self.assertLess(att_wrap, -2.0)
        self.assertGreater(att_fix, 0.5)

        # Thm 149: MoE capacity overflow + dormant KV identifier pin
        em_raw, ek_raw = self.wd.route_moe_and_kv_identifier(32, 16, 1.5, 4.0, False)
        em_fix, ek_fix = self.wd.route_moe_and_kv_identifier(32, 16, 1.5, 4.0, True)
        self.assertGreater(em_raw, 500.0)
        self.assertGreater(ek_raw, 15.0)
        self.assertEqual(em_fix, 0.0)
        self.assertEqual(ek_fix, 0.0)

    def test_vla_saddle_escape_humanoid_zmp_and_drone_bernoulli_cbf(self) -> None:
        # Thm 150: Bimodal obstacle crash at u=0 vs saddle-escape clearance
        _, safe_mean = self.wd.resolve_bimodal_obstacle_avoidance(0.35, 0.45, enable_saddle_escape=False)
        u_esc, safe_esc = self.wd.resolve_bimodal_obstacle_avoidance(0.35, 0.45, enable_saddle_escape=True)
        self.assertFalse(safe_mean)
        self.assertTrue(safe_esc)
        self.assertAlmostEqual(abs(u_esc), 0.45, places=12)

        # Thm 151: Humanoid ZMP payload tip-over vs foot support polygon clamp
        _, tip_raw = self.wd.shield_humanoid_zmp(0.04, 0.16, foot_half_len=0.11, enable_zmp_shield=False)
        z_cl, tip_fix = self.wd.shield_humanoid_zmp(0.04, 0.16, foot_half_len=0.11, enable_zmp_shield=True)
        self.assertGreater(tip_raw, 0.02)
        self.assertEqual(tip_fix, 0.0)
        self.assertAlmostEqual(z_cl, 0.11, places=12)

        # Thm 152 & 153: Bernoulli baro dive + mag toilet-bowl + downwash cylindrical CBF
        ep_raw, ey_raw = self.wd.filter_highspeed_baro_and_mag(101325.0, 1.225, 0.65, 18.0, 0.55, False)
        ep_fix, ey_fix = self.wd.filter_highspeed_baro_and_mag(101325.0, 1.225, 0.65, 18.0, 0.55, True)
        self.assertGreater(ep_raw, 1e4)
        self.assertGreater(ey_raw, 0.25)
        self.assertLess(ep_fix, 1e-18)
        self.assertEqual(ey_fix, 0.0)

        h_bad, sh_bad = self.wd.enforce_downwash_wake_cbf(0.0, 0.60, 14.0, enable_cbf=False)
        h_cbf, sh_cbf = self.wd.enforce_downwash_wake_cbf(0.0, 0.60, 14.0, enable_cbf=True)
        self.assertLess(h_bad, -0.3)
        self.assertAlmostEqual(sh_bad, 14.0, places=12)
        self.assertGreaterEqual(h_cbf, 0.0)
        self.assertLessEqual(sh_cbf, 7.0 + 1e-12)

    def test_world_signorini_sdf_complementarity_and_cfl_lcb_guard(self) -> None:
        # Thm 154: Signorini SDF non-penetration & exact complementarity
        s_raw = self.wd.project_signorini_contact(-0.18, enforce_signorini=False)
        s_fix = self.wd.project_signorini_contact(-0.18, enforce_signorini=True)
        self.assertGreater(s_raw["penetration_err_sq"], 0.03)
        self.assertEqual(s_fix["penetration_err_sq"], 0.0)
        self.assertEqual(s_fix["complementarity_prod"], 0.0)
        self.assertAlmostEqual(s_fix["phi_next"] - s_fix["lambda_n"], -0.18, places=12)

        # Thm 155: CFL causal light-cone + Pessimistic LCB anti-reward-hacking
        ac_raw, ok_raw = self.wd.guard_cfl_and_reward_overoptimization(
            25.0, 10.0, 0.05, 3.0, r_good_true=0.92, r_hack_true=0.40, b_ood_inflation=0.75, pen_lcb=0.80,
            enable_cfl_and_lcb=False
        )
        ac_fix, ok_fix = self.wd.guard_cfl_and_reward_overoptimization(
            25.0, 10.0, 0.05, 3.0, r_good_true=0.92, r_hack_true=0.40, b_ood_inflation=0.75, pen_lcb=0.80,
            enable_cfl_and_lcb=True
        )
        self.assertGreater(ac_raw, 8.0)
        self.assertFalse(ok_raw)
        self.assertEqual(ac_fix, 0.0)
        self.assertTrue(ok_fix)


if __name__ == "__main__":
    unittest.main()
