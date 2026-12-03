import unittest
import torch
from src.wave15_118axis_quaddomain_engine import (
    MasterSubspaceBank118,
    Wave15QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave15QuadDomainSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 176
        Q = mgs_fp64(torch.randn(self.d, 142, dtype=torch.float64))
        C_raw = Q[:, :59] @ (torch.eye(59, dtype=torch.float64) + 0.05 * torch.randn(59, 59, dtype=torch.float64))
        B_raw = Q[:, 59:118] + 0.14 * Q[:, :59]
        self.bank, self.stats = MasterSubspaceBank118.build_118_axis(C_raw, B_raw)
        self.wd = Wave15QuadDomainWatchdog(bank=self.bank)

    def test_118axis_drone_ground_effect_and_posicast_slung_load(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 118)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        f_bounce = self.wd.compute_ground_effect_landing_thrust(0.12, 0.25, 15.0, compensate_ige=False)
        f_clean  = self.wd.compute_ground_effect_landing_thrust(0.12, 0.25, 15.0, compensate_ige=True)
        self.assertGreater(f_bounce, 20.0)
        self.assertAlmostEqual(f_clean, 15.0, places=12)

        imp_raw, sw_raw = self.wd.compute_slung_load_residual_swing(4.0, damping_zeta=0.04, use_posicast_zv=False)
        imp_zv, sw_zv   = self.wd.compute_slung_load_residual_swing(4.0, damping_zeta=0.04, use_posicast_zv=True)
        self.assertAlmostEqual(imp_zv, imp_raw, places=12)
        self.assertGreater(sw_raw, 3.4)
        self.assertLess(sw_zv, 1e-14)

    def test_robot_bimanual_wrench_nullspace_and_coulomb_friction_cone(self) -> None:
        fL_b, fR_b, err_b = self.wd.command_bimanual_wrenches(20.0, 5.0, desync_perturbation=18.0, enforce_wrench_nullspace=False)
        fL_g, fR_g, err_g = self.wd.command_bimanual_wrenches(20.0, 5.0, desync_perturbation=18.0, enforce_wrench_nullspace=True)
        self.assertAlmostEqual(fL_b + fR_b, 20.0, places=12)
        self.assertGreater(err_b, 160.0)
        self.assertAlmostEqual(fL_g + fR_g, 20.0, places=12)
        self.assertLess(err_g, 1e-14)

        _, viol_raw = self.wd.clamp_coulomb_friction_cone(14.0, mu_static=0.6, f_normal_preload=10.0, enforce_cone=False)
        f_cl, viol_fix = self.wd.clamp_coulomb_friction_cone(14.0, mu_static=0.6, f_normal_preload=10.0, enforce_cone=True)
        self.assertGreater(viol_raw, 150.0)
        self.assertEqual(viol_fix, 0.0)
        self.assertAlmostEqual(f_cl, 6.0, places=12)

    def test_world_async_cam_symplectic_and_agent_backpressure_compaction(self) -> None:
        self.assertGreater(self.wd.fuse_asynchronous_camera_pair(3.0, 8.0, 0.05, align_timestamps=False), 0.15)
        self.assertLess(self.wd.fuse_asynchronous_camera_pair(3.0, 8.0, 0.05, align_timestamps=True), 1e-14)

        e0, e_exp, sh_exp = self.wd.simulate_conservative_oscillator(1.0, 0.0, dt=0.08, omega=2.5, steps=80, symplectic_guard=False)
        _, e_sym, sh_sym  = self.wd.simulate_conservative_oscillator(1.0, 0.0, dt=0.08, omega=2.5, steps=80, symplectic_guard=True)
        self.assertGreater(e_exp, e0 * 20.0)
        self.assertGreater(sh_exp, 15.0)
        self.assertLess(abs(e_sym - e0) / e0, 0.10)
        self.assertLess(sh_sym, 1e-13)

        q_flood, _ = self.wd.step_event_queue(4.0, arrival_rate=18.0, service_rate=5.0, horizons=20, enforce_backpressure=False)
        q_bp, _    = self.wd.step_event_queue(4.0, arrival_rate=18.0, service_rate=5.0, horizons=20, enforce_backpressure=True)
        self.assertGreater(q_flood, 250.0)
        self.assertAlmostEqual(q_bp, 4.0, places=12)

        err_drop, _ = self.wd.compact_agent_context(3.0, 120, 4000, pin_hard_invariants=False)
        err_pin, toks = self.wd.compact_agent_context(3.0, 120, 4000, pin_hard_invariants=True)
        self.assertGreater(err_drop, 5.0)
        self.assertEqual(err_pin, 0.0)
        self.assertLess(toks, 1200.0)


if __name__ == "__main__":
    unittest.main()
