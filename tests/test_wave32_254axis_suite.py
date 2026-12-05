import unittest
import torch
from src.wave32_254axis_quaddomain_engine import (
    MasterSubspaceBank254,
    Wave32QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave32QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 320
        Q = mgs_fp64(torch.randn(self.d, 276, dtype=torch.float64))
        C_raw = Q[:, :127] @ (torch.eye(127, dtype=torch.float64) + 0.04 * torch.randn(127, 127, dtype=torch.float64))
        B_raw = Q[:, 127:254] + 0.12 * Q[:, :127]
        self.bank, self.stats = MasterSubspaceBank254.build_254_axis(C_raw, B_raw)
        self.wd = Wave32QuadDomainWatchdog(bank=self.bank)

    def test_254axis_drone_1p_whirl_unbalance_and_brownout_spray_gate(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 254)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 268: Blade rime-ice mass unbalance 1P centrifugal whirl vs notch + RPM CBF
        lk_r, ex_r = self.wd.guard_blade_1p_whirl_unbalance(0.008, 0.18, 450000.0, 0.9, 320.0, False)
        lk_f, ex_f = self.wd.guard_blade_1p_whirl_unbalance(0.008, 0.18, 450000.0, 0.9, 320.0, True)
        self.assertGreater(lk_r, 3e5)
        self.assertGreater(ex_r, 250.0)
        self.assertEqual(lk_f, 0.0)
        self.assertLessEqual(ex_f, 1e-12)

        # Thm 269: Brownout airborne dust/snow spray premature first-return vs solid-echo gate
        self.assertGreater(self.wd.filter_brownout_spray_lidar(0.6, 0.18, 4.2, 0.88, 0.45, False), 12.0)
        self.assertEqual(self.wd.filter_brownout_spray_lidar(0.6, 0.18, 4.2, 0.88, 0.45, True), 0.0)

    def test_robot_capstan_bowden_drive_and_cooperative_payload_consensus(self) -> None:
        # Thm 270: Bowden sheath capstan exponential tension loss vs Euler-Eytelwein drive
        td_r, ec_r = self.wd.drive_capstan_bowden_tendon(30.0, 0.28, 3.14159, 250.0, False)
        td_f, ec_f = self.wd.drive_capstan_bowden_tendon(30.0, 0.28, 3.14159, 250.0, True)
        self.assertLess(td_r, 15.0)
        self.assertGreater(ec_r, 250.0)
        self.assertAlmostEqual(td_f, 30.0, places=12)
        self.assertLess(ec_f, 1e-26)

        # Thm 271: Dual-arm shared-payload internal shear vs L2-optimal cooperative consensus
        sh_r, _ = self.wd.project_shared_payload_velocity(0.65, 0.25, 18000.0, 0.01, False)
        sh_f, l2_c = self.wd.project_shared_payload_velocity(0.65, 0.25, 18000.0, 0.01, True)
        self.assertGreater(sh_r, 5000.0)
        self.assertEqual(sh_f, 0.0)
        self.assertAlmostEqual(l2_c, 0.08, places=12)

    def test_world_stokes_stefan_boltzmann_and_llm_pinned_swa_multitab_cas(self) -> None:
        # Thm 272 & 273: Low-Reynolds implicit Stokes viscous dissipation + Stefan-Boltzmann T^4
        _, ok_st_r = self.wd.step_low_reynolds_stokes_drag(0.8, 0.25, 1.5, 0.2, False)
        _, ok_st_f = self.wd.step_low_reynolds_stokes_drag(0.8, 0.25, 1.5, 0.2, True)
        self.assertFalse(ok_st_r)
        self.assertTrue(ok_st_f)

        _, _, ok_sb_r = self.wd.evaluate_stefan_boltzmann_cooling(-45.0, 293.15, enable_kelvin_and_t4=False)
        ts_f, q_hot, ok_sb_f = self.wd.evaluate_stefan_boltzmann_cooling(900.0, 293.15, enable_kelvin_and_t4=True)
        self.assertFalse(ok_sb_r)
        self.assertTrue(ok_sb_f)
        self.assertAlmostEqual(ts_f, 900.0, places=9)
        self.assertGreater(q_hot, 30000.0)

        # Thm 274 & 275: Sliding-window system-prefix eviction + Multi-tab lost-update CAS rebase
        sh_swa_r, _ = self.wd.compute_pinned_swa_prefix_retention(18.0, 128, 1024, 0.05, 16384, False)
        sh_swa_f, saved_kv = self.wd.compute_pinned_swa_prefix_retention(18.0, 128, 1024, 0.05, 16384, True)
        self.assertEqual(sh_swa_r, 0.0)
        self.assertGreater(sh_swa_f, 0.25)
        self.assertEqual(saved_kv, 16384 - 1152)

        _, _, lu_r = self.wd.commit_multitab_shared_store(100.0, 25.0, 14.0, 1, False)
        val_f, gen_f, lu_f = self.wd.commit_multitab_shared_store(100.0, 25.0, 14.0, 1, True)
        self.assertAlmostEqual(lu_r, 625.0, places=9)
        self.assertAlmostEqual(val_f, 139.0, places=9)
        self.assertEqual(gen_f, 3)
        self.assertEqual(lu_f, 0.0)


if __name__ == "__main__":
    unittest.main()
