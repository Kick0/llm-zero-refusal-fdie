import unittest
import numpy as np
import torch
from src.wave23_182axis_quaddomain_engine import (
    MasterSubspaceBank182,
    Wave23QuadDomainWatchdog,
    mgs_fp64,
)


class TestWave23QuadDomainSignalsSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 256
        Q = mgs_fp64(torch.randn(self.d, 220, dtype=torch.float64))
        C_raw = Q[:, :91] @ (torch.eye(91, dtype=torch.float64) + 0.04 * torch.randn(91, 91, dtype=torch.float64))
        B_raw = Q[:, 91:182] + 0.12 * Q[:, :91]
        self.bank, self.stats = MasterSubspaceBank182.build_182_axis(C_raw, B_raw)
        self.wd = Wave23QuadDomainWatchdog(bank=self.bank)

    def test_182axis_drone_gyro_precession_and_density_altitude_scaling(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 182)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

        # Thm 188: Gyroscopic pitch-roll precession coupling vs skew-symmetric feedforward
        eg_r, pw_r = self.wd.decouple_gyroscopic_precession(1.0, -0.5, 2.5, 3.0, 0.85, False)
        eg_f, pw_f = self.wd.decouple_gyroscopic_precession(1.0, -0.5, 2.5, 3.0, 0.85, True)
        self.assertGreater(eg_r, 10.0)
        self.assertLess(abs(pw_r), 1e-15)
        self.assertLess(eg_f, 1e-26)
        self.assertLess(abs(pw_f), 1e-15)

        # Thm 189: High-altitude / hot-day 32% air-density lapse vs ISA RPM scaling
        _, el_r = self.wd.scale_rotor_rpm_for_density_altitude(24.0, 1.2e-5, 1.225, 0.32, False)
        lf_f, el_f = self.wd.scale_rotor_rpm_for_density_altitude(24.0, 1.2e-5, 1.225, 0.32, True)
        self.assertGreater(el_r, 55.0)
        self.assertAlmostEqual(lf_f, 24.0, places=12)
        self.assertLess(el_f, 1e-24)

    def test_robot_coriolis_passivity_projection_and_peg_rcc_nulling(self) -> None:
        # Thm 190: Multi-link Coriolis skew-symmetry passivity projection
        m_dot = np.array([[1.8, -0.7], [-0.7, 1.2]])
        c_bad = np.array([[0.2, 0.5], [-0.1, -0.3]])
        dq = np.array([2.2, -1.7])
        qp_r, sf_r = self.wd.project_coriolis_passivity_matrix(m_dot, c_bad, dq, False)
        qp_f, sf_f = self.wd.project_coriolis_passivity_matrix(m_dot, c_bad, dq, True)
        self.assertGreater(qp_r, 50.0)
        self.assertGreater(sf_r, 1.5)
        self.assertLess(qp_f, 1e-26)
        self.assertLess(sf_f, 1e-14)

        # Thm 191: Peg-in-hole two-point jamming moment vs RCC tip projection
        self.assertGreater(self.wd.step_peg_in_hole_rcc(0.08, 18.0, 12.0, False), 2.0)
        self.assertLess(self.wd.step_peg_in_hole_rcc(0.08, 18.0, 12.0, True), 1e-26)

    def test_world_mirror_glass_doppler_and_llm_ksmooth_crdt_merkle(self) -> None:
        # Thm 192 & 193: Mirror virtual-room (2*d) + glass background + Doppler calibration
        self.assertGreater(self.wd.fuse_mirror_and_glass_depth(1.5, 3.0, False), 2.0)
        self.assertEqual(self.wd.fuse_mirror_and_glass_depth(1.5, 3.0, True), 0.0)
        self.assertEqual(self.wd.fuse_mirror_and_glass_depth(1.5, 9.5, True), 0.0)

        ef_r, ex_r = self.wd.calibrate_doppler_and_retarded_pos(400.0, 34.3, 12.0, 20.0, 68.6, 343.0, False)
        ef_f, ex_f = self.wd.calibrate_doppler_and_retarded_pos(400.0, 34.3, 12.0, 20.0, 68.6, 343.0, True)
        self.assertGreater(ef_r, 1900.0)
        self.assertGreater(ex_r, 15.0)
        self.assertLess(ef_f, 1e-22)
        self.assertLess(ex_f, 1e-26)

        # Thm 194: GQA/MLA 2-bit KV cache K-smoothing (channel bias mu_K = 12.0)
        rng = np.random.default_rng(42)
        q = rng.normal(0.0, 1.1, size=(8, 32))
        bias_ch = np.zeros((1, 32))
        bias_ch[0, 0] = 28.0
        bias_ch[0, 1] = -24.0
        k = rng.normal(0.0, 0.8, size=(24, 32)) + bias_ch
        mse_raw, r_raw = self.wd.quantize_kv_with_key_centering(q, k, False)
        mse_fix, r_fix = self.wd.quantize_kv_with_key_centering(q, k, True)
        self.assertLess(r_fix, r_raw * 0.05)
        self.assertLess(mse_fix, mse_raw * 0.15)

        # Thm 195: Join-Semilattice CRDT + Merkle dirty-leaf sync (2 dirty out of 32 blocks)
        a_sl = np.array([10.0, 4.0, 7.0])
        b_sl = np.array([10.0, 9.0, 7.0])
        blks_a = [f"blk-{i}".encode() for i in range(32)]
        blks_b = list(blks_a)
        blks_b[3] = b"mutated-3"
        blks_b[19] = b"mutated-19"
        dc_r, tx_r = self.wd.sync_crdt_and_merkle_leaves(a_sl, b_sl, blks_a, blks_b, False)
        dc_f, tx_f = self.wd.sync_crdt_and_merkle_leaves(a_sl, b_sl, blks_a, blks_b, True)
        self.assertGreater(dc_r, 150.0)
        self.assertEqual(dc_f, 0.0)
        self.assertLess(tx_f, tx_r * 0.15)


if __name__ == "__main__":
    unittest.main()
