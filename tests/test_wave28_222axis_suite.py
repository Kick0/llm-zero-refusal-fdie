import unittest
import numpy as np
import torch
from src.wave28_222axis_quaddomain_engine import (
    MasterSubspaceBank222,
    Wave28QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave28QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 252, dtype=torch.float64))
        C_raw = Q[:, :111] @ (torch.eye(111, dtype=torch.float64) + 0.04 * torch.randn(111, 111, dtype=torch.float64))
        B_raw = Q[:, 111:222] + 0.12 * Q[:, :111]
        self.bank, self.stats = MasterSubspaceBank222.build_222_axis(C_raw, B_raw)
        self.wd = Wave28QuadDomainWatchdog(bank=self.bank)

    def test_222axis_drone_centripetal_imu_and_lipo_ohmic_uvlo_cbf(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 222)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 228: Coordinated-turn centripetal IMU false horizon tilt vs decoupling
        eg_raw = self.wd.decouple_centripetal_imu_gravity(0.0, 18.0, 0.45, False)
        eg_fix = self.wd.decouple_centripetal_imu_gravity(0.0, 18.0, 0.45, True)
        self.assertGreater(eg_raw, 60.0)
        self.assertLess(eg_fix, 1e-26)

        # Thm 229: Cold-soak LiPo internal-resistance UVLO brownout vs current CBF
        vt_r, _, ok_r = self.wd.clamp_lipo_ohmic_uvlo_current(65.0, 15.6, 13.2, 0.05, 0.40, False)
        vt_f, _, ok_f = self.wd.clamp_lipo_ohmic_uvlo_current(65.0, 15.6, 13.2, 0.05, 0.40, True)
        self.assertLess(vt_r, 13.2)   # Tripped BMS hard UVLO cutoff mid-air!
        self.assertFalse(ok_r)
        self.assertGreaterEqual(vt_f, 13.6 - 1e-12)
        self.assertTrue(ok_f)

    def test_robot_closed_chain_gauss_baumgarte_and_tactile_autogrip(self) -> None:
        # Thm 230: Closed-chain holonomic hinge/crank drift vs Gauss tangent + Baumgarte projection
        j_vec = np.array([1.2, -0.9])
        dq_in = np.array([0.8, 0.5])
        tv_r, ph_r = self.wd.project_closed_chain_holonomic_step(j_vec, dq_in, 0.08, 0.05, 8.0, False)
        tv_f, ph_f = self.wd.project_closed_chain_holonomic_step(j_vec, dq_in, 0.08, 0.05, 8.0, True)
        self.assertGreater(tv_r, 0.2)
        self.assertGreater(ph_r, 0.08 ** 2)
        self.assertLess(tv_f, 1e-26)
        self.assertLess(ph_f, 0.08 ** 2)

        # Thm 231: Fragile vial slip (static light) & shatter (static heavy) vs tactile auto-grip
        _, sl_light, cr_light = self.wd.regulate_fragile_tactile_grip(6.5, 16.0, 2.5, 0.55, "static_light")
        _, sl_heavy, cr_heavy = self.wd.regulate_fragile_tactile_grip(6.5, 16.0, 2.5, 0.55, "static_heavy")
        _, sl_auto,  cr_auto  = self.wd.regulate_fragile_tactile_grip(6.5, 16.0, 2.5, 0.55, "tactile_autogrip")
        self.assertFalse(sl_light)   # Dropped!
        self.assertFalse(cr_heavy)   # Crushed!
        self.assertTrue(sl_auto and cr_auto)

    def test_world_spd_hyperelastic_pbr_brdf_and_llm_streaming_rope_vcg(self) -> None:
        # Thm 232 & 233: Inverted FEM stiffness explosion + Super-unit PBR radiosity blowup
        _, _, ok_el_r = self.wd.project_hyperelastic_spd_stiffness(np.array([-3.5, 2.0]), np.array([0.4, 0.1]), 0.25, False)
        _, _, ok_el_f = self.wd.project_hyperelastic_spd_stiffness(np.array([-3.5, 2.0]), np.array([0.4, 0.1]), 0.25, True)
        self.assertFalse(ok_el_r)
        self.assertTrue(ok_el_f)

        _, _, ok_pb_r = self.wd.clamp_pbr_albedo_radiosity(0.75, 0.55, 10.0, 0.96, False)
        _, _, ok_pb_f = self.wd.clamp_pbr_albedo_radiosity(0.75, 0.55, 10.0, 0.96, True)
        self.assertFalse(ok_pb_r)
        self.assertTrue(ok_pb_f)

        # Thm 234 & 235: StreamingLLM KV eviction RoPE phase shear + VCG truthful procurement
        er_r, _ = self.wd.rephase_streaming_kv_after_eviction(8192.0, 4096.0, 2048.0, 0.015, False)
        er_f, nq = self.wd.rephase_streaming_kv_after_eviction(8192.0, 4096.0, 2048.0, 0.015, True)
        self.assertGreater(er_r, 900.0)
        self.assertLess(er_f, 1e-26)
        self.assertAlmostEqual(nq, 6144.0, places=12)

        _, _, ok_fp  = self.wd.settle_task_procurement_auction([4.0, 5.2, 7.0], 1.50, False)
        _, p_vcg, ok_vcg = self.wd.settle_task_procurement_auction([4.0, 5.2, 7.0], 1.50, True)
        self.assertFalse(ok_fp)
        self.assertTrue(ok_vcg)
        self.assertAlmostEqual(p_vcg, 5.2, places=12)


if __name__ == "__main__":
    unittest.main()
