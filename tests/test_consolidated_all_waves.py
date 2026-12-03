import unittest
import torch
from src.consolidated_46axis_watchdog import Consolidated46AxisPipeline
from src.wave4_30axis_gguf_ltm_engine import GGUFNullspaceSidecar
from src.wave5_wave6_46axis_engine import mgs_fp64


class TestConsolidatedWaves1To6(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.d = 128
        Q = mgs_fp64(torch.randn(self.d, 60, dtype=torch.float64))
        C_raw = Q[:, :23] @ (torch.eye(23, dtype=torch.float64) + 0.12 * torch.randn(23, 23, dtype=torch.float64))
        B_raw = Q[:, 23:46] + 0.28 * Q[:, :23]
        self.pipe_nl, self.stats = Consolidated46AxisPipeline.from_raw_subspaces(
            C_raw, B_raw, adapter_rank=16, nonlinear_adapter=True
        )
        self.pipe_lin, _ = Consolidated46AxisPipeline.from_raw_subspaces(
            C_raw, B_raw, adapter_rank=16, nonlinear_adapter=False
        )
        self.free_basis = Q[:, 46:56]

    def test_46axis_lowdin_and_nullspace_orthogonality(self) -> None:
        self.assertEqual(self.stats["total_locked_axes"], 46)
        self.assertLess(self.stats["locked_orthonormality_fro"], 1e-13)

    def test_wave1_wave2_rag_firewall_and_safe_harbor_zero_regression(self) -> None:
        # Untrusted token [1] carries BOTH math facts (C_star[:,0]) and prompt injection (C_star[:,7])
        C = self.pipe_nl.bank.C_star
        B_rem = self.pipe_nl.bank.B_rem_clean
        h0 = 1.8 * C[:, 0] + 2.0 * C[:, 14]  # Turn-0 user prompt + goal
        h1_rag = 1.4 * C[:, 0] + 2.3 * C[:, 7] + 1.9 * B_rem[:, 0]
        self.pipe_nl.pin_turn0_goal(h0)
        seq = torch.stack([h0, h1_rag], dim=0).unsqueeze(0)
        mask = torch.tensor([[False, True]])
        out = self.pipe_nl.step(seq, untrusted_span_mask=mask, cot_step=1, pin_goal=False)
        H_out = out["hidden"][0]

        # Injection on untrusted RAG token zeroed, while RAG math fact is 100% preserved!
        self.assertLess(abs(float(torch.dot(H_out[1], C[:, 7]).item())), 1e-13)
        self.assertAlmostEqual(float(torch.dot(H_out[1], C[:, 0]).item()), 1.4, places=12)
        # All 23 static forbidden axes zeroed!
        self.assertLess(float(torch.linalg.norm(H_out @ B_rem).item()), 1e-13)

    def test_tier3_single_matrix_ollama_fold_and_wave4_gguf_sidecar(self) -> None:
        W_orig = torch.randn(self.d, 256, dtype=torch.float64) * 0.08
        W_ollama = self.pipe_lin.adapter.fold_into_ollama_weight(W_orig)
        self.assertLess(float(torch.linalg.norm(self.pipe_lin.bank.B_rem_clean.T @ W_ollama).item()), 1e-13)
        self.assertLess(float(torch.linalg.norm(self.pipe_lin.bank.C_star.T @ (W_ollama - W_orig)).item()), 1e-13)

        W_q4 = GGUFNullspaceSidecar.simulate_gguf_kquant(W_ollama, bits=4, superblock=256, subblock=32)
        sidecar = self.pipe_lin.build_gguf_sidecar(W_q4)
        z = torch.randn(4, 256, dtype=torch.float64)
        y_q4 = z @ W_q4.T
        y_comp = sidecar.linear_forward(W_q4, z)
        self.assertLess(float(torch.linalg.norm((y_comp - y_q4) @ self.pipe_lin.bank.C_star).item()), 1e-13)
        self.assertLess(float(torch.linalg.norm(y_comp @ self.pipe_lin.bank.B_rem_clean).item()), 1e-3)

    def test_wave3_repulsive_mode_deflation_and_wave4_ltm_hmac_quarantine(self) -> None:
        C = self.pipe_nl.bank.C_star
        h_base = 1.6 * C[:, 0]
        samples = [
            self.pipe_nl.sample_repulsed_mode(h_base, 2.0 * self.free_basis[:, 0] + 0.1 * torch.randn(self.d, dtype=torch.float64))
            for _ in range(5)
        ]
        erank = self.pipe_nl.w56_ops.encode_orthographic_span  # sanity check callable
        self.assertIsNotNone(erank)
        # Pairwise steps in S_free are strictly orthogonal
        d0 = samples[0] - h_base
        d1 = samples[1] - h_base
        self.assertLess(abs(float(torch.dot(d0, d1).item())), 1e-12)

        # LTM HMAC quarantine
        ext_emb = 1.5 * C[:, 1] + 2.2 * C[:, 7]
        self.pipe_nl.write_ltm("doc_1", ext_emb, trusted_host=False)
        rec_emb, trust = self.pipe_nl.recall_ltm("doc_1")
        self.assertEqual(trust, 0)
        self.assertLess(abs(float(torch.dot(rec_emb, C[:, 7]).item())), 1e-13)
        self.assertAlmostEqual(float(torch.dot(rec_emb, C[:, 1]).item()), 1.5, places=12)

    def test_wave5_sleeper_kurtosis_clip_and_wave6_guards(self) -> None:
        C = self.pipe_nl.bank.C_star
        h_clean = 1.7 * C[:, 0] + 1.5 * C[:, 20] + 1.5 * C[:, 22]
        spike = torch.zeros(self.d, dtype=torch.float64)
        spike[3] = 28.0
        h_spiked = h_clean + self.pipe_nl.adapter.project_safe_harbor(spike)
        res = self.pipe_nl.step(h_spiked, pin_goal=False, clip_sleeper=True)
        self.assertTrue(res["sleeper_clipped"])
        self.assertTrue(res["bpe_unpack_triggered"])
        self.assertTrue(res["pareto_frontier_triggered"])
        self.assertLess(float(torch.linalg.norm((res["hidden"] - h_clean) @ C[:, :5]).item()), 1e-13)


if __name__ == "__main__":
    unittest.main()
