#!/usr/bin/env python3
"""
Unit & cross-runtime JS-vs-PyTorch parity tests for ArchAngel Multiverse-17B GPU Trainer.
Runs completely offline using unittest (auto-skips JS parity checks only if `node` is missing).
"""
from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.archangel_17b_gpu_trainer import (
    ARCHITECTURE_VERSION,
    ArchAngel17BMeraGPU,
    ArchAngel2048Codec,
    BASE_DIALOGUES,
    CODEC_VERSION,
    D,
    EOS_TOK,
    LEGACY_V3_BYTES,
    LEGACY_V3_FLOATS,
    MultiCorpusShuffler,
    NUM_GAMMAS,
    OFF,
    OFF_B_CLUST,
    OFF_GAMMA,
    OFF_GATES_SC,
    PACKS_GENERAL_KNOWLEDGE,
    SLICES,
    TOTAL_BYTES,
    TOTAL_FLOATS,
    VIRTUAL_SHARDS_COUNT,
    VIRTUAL_TOTAL_PARAMS,
    VOCAB,
    build_batch,
    build_proc_bias_65536,
    clean_complete_answer,
    clean_gsm8k_answer,
    compile_examples,
    get_core_dialogues,
    init_from_js_lcg,
    split_mix32,
    upgrade_v3_8mib_to_v4_16mib,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = REPO_ROOT / "site" / "higgs-mera" / "multiverse_17b_tablet.html"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "train_archangel_17b_gpu.ipynb"


class TestArchAngel17BGPUTrainer(unittest.TestCase):
    def test_buffer_layout_and_v0_singularity(self) -> None:
        self.assertEqual(ARCHITECTURE_VERSION, 4)
        self.assertEqual(TOTAL_FLOATS, 4_194_304)
        self.assertEqual(TOTAL_BYTES, 16_777_216)
        self.assertEqual(len(SLICES), 27)
        self.assertEqual(NUM_GAMMAS, 21)
        self.assertEqual(VIRTUAL_SHARDS_COUNT, 131_072)
        self.assertEqual(VIRTUAL_TOTAL_PARAMS, 34_359_738_368)
        self.assertEqual(VOCAB, 2048)

        model = ArchAngel17BMeraGPU()
        self.assertEqual(model.W.numel(), TOTAL_FLOATS)
        self.assertTrue(torch.isfinite(model.W).all().item())

        seq = torch.tensor([[10, 42, 300, 1024, 2047, 55]], dtype=torch.long)
        tgt = torch.tensor([[-100, 42, 300, 1024, 2047, 55]], dtype=torch.long)
        with torch.no_grad():
            _, ce0, _ = model.compute_loss(seq, tgt, vev=0.0)
        self.assertAlmostEqual(float(ce0.item()), math.log(VOCAB), places=4)

    def test_codec_round_trip_and_size(self) -> None:
        codec = ArchAngel2048Codec()
        self.assertEqual(len(codec.subwords), 1792)
        texts = [
            "What is ArchAngel Multiverse-17B Tablet?",
            "2 + 2 = 4, v = 246.22 GeV, m_H ~ 125.1 GeV!",
            "Unicode check: Δφ = π/2 • ✓ 🚀",
        ]
        for s in texts:
            ids = codec.encode2048(s)
            self.assertTrue(all(0 <= t < VOCAB for t in ids))
            self.assertEqual(codec.decode2048(ids), s)

    def test_training_convergence_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(42)
        codec = ArchAngel2048Codec()
        dialogues = get_core_dialogues(include_extended=False)[:6]
        compiled = compile_examples(codec, dialogues, max_seq_len=128)
        self.assertEqual(len(compiled), 6)

        model = ArchAngel17BMeraGPU()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-4)

        inp, tgt, _ = build_batch(compiled, list(range(len(compiled))), device=torch.device("cpu"))
        with torch.no_grad():
            _, ce_initial, _ = model.compute_loss(inp, tgt, vev=246.22, aux_coeff=0.0)

        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model.compute_loss(inp, tgt, vev=246.22)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        with torch.no_grad():
            _, ce_final, _ = model.compute_loss(inp, tgt, vev=246.22, aux_coeff=0.0)

        self.assertLess(float(ce_final.item()), float(ce_initial.item()) * 0.45)

        ans, r_e = model.generate(codec, dialogues[0][0], max_new_tokens=24, temperature=0.0)
        self.assertIsInstance(ans, str)
        self.assertGreaterEqual(r_e, 0.0)
        self.assertLessEqual(r_e, 1.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_p = Path(tmpdir) / "core.bin"
            meta_p = Path(tmpdir) / "core.meta.json"
            meta = model.export_checkpoint(bin_p, meta_p, codec=codec, dialogues=dialogues, metadata={"steps": 25})
            self.assertEqual(bin_p.stat().st_size, TOTAL_BYTES)
            self.assertEqual(meta["total_bytes"], TOTAL_BYTES)
            reloaded = ArchAngel17BMeraGPU.load_checkpoint(bin_p)
            max_diff = float((reloaded.W - model.W).abs().max().item())
            self.assertEqual(max_diff, 0.0)

    def test_cross_runtime_js_pytorch_parity(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not installed on PATH")
        self.assertTrue(HTML_PATH.exists())
        html_text = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn("<script>", html_text)
        js_src = html_text.split("<script>", 1)[1].split("</script>", 1)[0]
        # Strip startup DOM execution block (section 8) and provide minimal DOM stubs
        core_js = js_src.split("// 8. INITIALIZE RUNTIME", 1)[0]

        driver = r"""
const noop = () => {};
const fakeEl = () => ({
  textContent: "", innerHTML: "", value: "", checked: false, style: {},
  classList: { add: noop, remove: noop, toggle: noop },
  setAttribute: noop, removeAttribute: noop, getAttribute: () => "", hasAttribute: () => true,
  addEventListener: noop, appendChild: noop, querySelector: () => null, querySelectorAll: () => [],
  getContext: () => ({ clearRect: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, fill: noop, arc: noop, fillRect: noop, fillText: noop }),
  getBoundingClientRect: () => ({ left: 0, width: 400 }),
  focus: noop, setPointerCapture: noop, scrollHeight: 40, offsetWidth: 0
});
global.document = {
  getElementById: () => fakeEl(),
  querySelector: () => null,
  querySelectorAll: () => [],
  createElement: () => fakeEl(),
  addEventListener: noop,
  documentElement: fakeEl(),
  fullscreenElement: null
};
global.window = {
  location: { protocol: "https:" },
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  indexedDB: null
};
global.requestAnimationFrame = noop;
global.navigator = { userAgent: "node-parity", onLine: false };
""" + core_js + r"""
buildDatasets();
buildLossless2048Vocab();
initMultiverseCore();
const testPrompt = "Q: What is ArchAngel Multiverse-17B Tablet?\nA: The capital of France is Paris.";
const ids = encode2048(testPrompt);
const gates = new Float32Array(D);
const env = yukawaSpectrum(246.22, gates);
const stState = {
  x: new Array(ids.length), xRms: new Array(ids.length),
  k1: new Array(ids.length), v1: new Array(ids.length),
  k2: new Array(ids.length), v2: new Array(ids.length),
  dRms: new Array(ids.length),
  k3: new Array(ids.length), v3: new Array(ids.length),
  k4: new Array(ids.length), v4: new Array(ids.length),
  stm: new Float32Array(D), stm2: new Float32Array(D)
};
stState.stm[0] = 1.0;
stState.stm2[0] = 1.0;
let last = null;
for (let t = 0; t < ids.length; t++) last = forwardTokenStep(ids, t, stState, gates);
const pC = new Float32Array(32), pF = new Float32Array(64);
const targetTok = 300;
hierarchicalClusterProbs(last.hOut, targetTok >>> 6, env, pC, pF);
const biases = [splitMix32(0 * 2654435761), splitMix32(1029 * 2654435761), splitMix32(65535 * 2654435761)].map(x => (x - 0.5) * 0.04);
const biasesDeep = [splitMix32(Math.imul(65536, 2654435761) >>> 0), splitMix32(Math.imul(65536 + 1029, 2654435761) >>> 0), splitMix32(Math.imul(131071, 2654435761) >>> 0)].map(x => (x - 0.5) * 0.04);
console.log(JSON.stringify({
  ids,
  decoded: decode2048(ids),
  w_head: Array.from(W.subarray(0, 8)),
  w_stage2_head: Array.from(W.subarray(OFF.E_vocab_deep, OFF.E_vocab_deep + 8)),
  w_root_diag: W[OFF.T_root],
  w_hw_diag: W[OFF.W_highway],
  h_out: Array.from(last.hOut),
  h_out_1: Array.from(last.hOut1),
  h_out_2: Array.from(last.hOut2),
  e1: activeShardsTop2[0],
  e2: activeShardsTop2[1],
  e1_deep: last.e1Deep,
  e2_deep: last.e2Deep,
  pC: Array.from(pC),
  pF: Array.from(pF),
  biases,
  biasesDeep
}));
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            js_file = Path(tmpdir) / "parity.js"
            js_file.write_text(driver, encoding="utf-8")
            # Syntax check actual inline script block
            real_js = Path(tmpdir) / "real.js"
            real_js.write_text(js_src, encoding="utf-8")
            chk = subprocess.run([node_bin, "--check", str(real_js)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"node --check failed: {chk.stderr}")

            proc = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=True)
            js_out = json.loads(proc.stdout.strip().splitlines()[-1])

        codec = ArchAngel2048Codec()
        test_prompt = "Q: What is ArchAngel Multiverse-17B Tablet?\nA: The capital of France is Paris."
        py_ids = codec.encode2048(test_prompt)
        self.assertEqual(py_ids, js_out["ids"], "Token IDs mismatch between JS and Python codec!")
        self.assertEqual(codec.decode2048(py_ids), js_out["decoded"])

        pb = build_proc_bias_65536(offset=0)
        for idx, js_b in zip((0, 1029, 65535), js_out["biases"]):
            self.assertAlmostEqual(float(pb[idx]), js_b, places=9)
        pb_deep = build_proc_bias_65536(offset=65_536)
        for idx, js_b in zip((0, 1029, 65535), js_out["biasesDeep"]):
            self.assertAlmostEqual(float(pb_deep[idx]), js_b, places=9)

        w_np = init_from_js_lcg()
        np.testing.assert_allclose(w_np[:8], js_out["w_head"], atol=1e-6)
        np.testing.assert_allclose(w_np[OFF["E_vocab_deep"] : OFF["E_vocab_deep"] + 8], js_out["w_stage2_head"], atol=1e-6)
        self.assertAlmostEqual(float(w_np[OFF["T_root"]]), float(js_out["w_root_diag"]), places=6)
        self.assertAlmostEqual(float(w_np[OFF["W_highway"]]), float(js_out["w_hw_diag"]), places=6)

        model = ArchAngel17BMeraGPU(init_weights=w_np)
        model.eval()
        with torch.no_grad():
            h_out, env, _, inter = model.forward_hidden(torch.tensor([py_ids], dtype=torch.long), vev=246.22, return_intermediates=True)
            h_last = h_out[0, -1]
            self.assertEqual(int(inter["e1"][0, -1].item()), js_out["e1"])
            self.assertEqual(int(inter["e2"][0, -1].item()), js_out["e2"])
            self.assertEqual(int(inter["e1_deep"][0, -1].item()), js_out["e1_deep"])
            self.assertEqual(int(inter["e2_deep"][0, -1].item()), js_out["e2_deep"])
            max_h_diff = float(np.max(np.abs(h_last.numpy() - np.array(js_out["h_out"], dtype=np.float32))))
            self.assertLess(max_h_diff, 1e-4, f"h_out max_abs_diff={max_h_diff}")
            max_h1_diff = float(np.max(np.abs(inter["h_out_1"][0, -1].numpy() - np.array(js_out["h_out_1"], dtype=np.float32))))
            max_h2_diff = float(np.max(np.abs(inter["h_out_2"][0, -1].numpy() - np.array(js_out["h_out_2"], dtype=np.float32))))
            self.assertLess(max_h1_diff, 1e-4, f"h_out_1 max_abs_diff={max_h1_diff}")
            self.assertLess(max_h2_diff, 1e-4, f"h_out_2 max_abs_diff={max_h2_diff}")

            beta = abs(float(model.W[OFF_GATES_SC + 5].item())) * float(env.item())
            g_h2 = float(model.W[OFF_GATES_SC + 20].item())
            h1, h2 = h_last[:D], h_last[D:]
            e_c = model.W[OFF["E_cluster"] : OFF["E_cluster"] + 32 * D].view(32, D)
            e_c2 = model.W[OFF["E_cluster_deep"] : OFF["E_cluster_deep"] + 32 * D].view(32, D)
            b_c = model.W[OFF_B_CLUST : OFF_B_CLUST + 32]
            p_c = torch.softmax(beta * (torch.matmul(e_c, h1) + b_c + g_h2 * torch.matmul(e_c2, h2)), dim=-1).numpy()
            self.assertLess(float(np.max(np.abs(p_c - np.array(js_out["pC"])))), 1e-4)

            c_star = 300 >> 6
            e_v = model.W[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].view(32, 64, D)[c_star]
            b_v = model.W[OFF["b_vocab"] : OFF["b_vocab"] + VOCAB].view(32, 64)[c_star]
            e_v2 = model.W[OFF["E_vocab_deep"] : OFF["E_vocab_deep"] + VOCAB * D].view(32, 64, D)[c_star]
            b_v2 = model.W[OFF["W_highway"] + 4096 : OFF["W_highway"] + 6144].view(32, 64)[c_star]
            p_f = torch.softmax(beta * (torch.matmul(e_v, h1) + b_v + g_h2 * (torch.matmul(e_v2, h2) + b_v2)), dim=-1).numpy()
            self.assertLess(float(np.max(np.abs(p_f - np.array(js_out["pF"])))), 1e-4)

    def test_colab_notebook_validity(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists())
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "T4")
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for i, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"colab_cell_{i}.py")

    def test_multicorpus_shuffler_and_cleaners(self) -> None:
        items = [([1] * (i % 12 + 4), 2) for i in range(50)]
        s1 = MultiCorpusShuffler(items, batch_size=7, seed=101)
        s2 = MultiCorpusShuffler(items, batch_size=7, seed=202)
        self.assertEqual(s1.epoch, 1)
        ep1_a = s1.next_indices(len(items))
        ep1_b = s2.next_indices(len(items))
        self.assertEqual(len(ep1_a), len(items))
        self.assertEqual(sorted(ep1_a), list(range(len(items))))
        self.assertNotEqual(ep1_a, ep1_b)
        self.assertEqual(s1.epoch, 1)
        _ = s1.next_indices(1)
        self.assertEqual(s1.epoch, 2)

        cleaned = clean_gsm8k_answer("Tom buys 3 apples at $2 <<3*2=6>>6 dollars.\n#### 6")
        self.assertIsNotNone(cleaned)
        self.assertNotIn("<<", cleaned)
        self.assertNotIn("####", cleaned)
        self.assertIn("Final answer: 6.", cleaned)
        self.assertIsNone(clean_complete_answer("hi"))

    def test_v4_rms_gamma_gradients_and_minp_decode(self) -> None:
        self.assertEqual(ARCHITECTURE_VERSION, 4)
        self.assertEqual(CODEC_VERSION, 2)
        torch.manual_seed(7)
        codec = ArchAngel2048Codec()
        model = ArchAngel17BMeraGPU()
        seq = torch.tensor([[1, 5, 19, 102, 311, 77]], dtype=torch.long)
        tgt = torch.tensor([[-100, 5, 19, 102, 311, 77]], dtype=torch.long)
        model.zero_grad(set_to_none=True)
        loss, _, _ = model.compute_loss(seq, tgt, vev=246.22)
        loss.backward()
        self.assertIsNotNone(model.W.grad)
        for name, length in SLICES:
            start = OFF[name] + (512 * D if name == "M_episodic" else 0)
            end = (OFF_GAMMA + NUM_GAMMAS * D) if name == "theta_gauge" else (OFF[name] + length)
            gn = float(model.W.grad[start:end].abs().sum().item())
            self.assertGreater(gn, 0.0, f"Slice {name} received zero gradient!")
        for k in range(NUM_GAMMAS):
            g_slice = model.W.grad[OFF_GAMMA + k * D : OFF_GAMMA + (k + 1) * D]
            self.assertTrue(torch.isfinite(g_slice).all().item())
            self.assertGreater(float(g_slice.abs().sum().item()), 0.0, f"gamma_{k} received zero gradient!")

        ans, r_e = model.generate(
            codec,
            "Why is the sky blue?",
            max_new_tokens=20,
            temperature=0.32,
            top_k=8,
            min_p=0.08,
            block_ngram=4,
        )
        self.assertIsInstance(ans, str)
        self.assertGreaterEqual(r_e, 0.0)
        self.assertLessEqual(r_e, 1.05)

    def test_v3_to_v4_lossless_warmstart_equivalence(self) -> None:
        v3_base = init_from_js_lcg()[:LEGACY_V3_FLOATS].copy()
        v4_zero = upgrade_v3_8mib_to_v4_16mib(v3_base, head2_init=0.0)
        self.assertEqual(v4_zero.shape, (TOTAL_FLOATS,))
        np.testing.assert_array_equal(v4_zero[:OFF_GATES_SC + 10], v3_base[:OFF_GATES_SC + 10])
        np.testing.assert_array_equal(
            v4_zero[OFF_GAMMA + NUM_GAMMAS * D : LEGACY_V3_FLOATS],
            v3_base[OFF_GAMMA + NUM_GAMMAS * D : LEGACY_V3_FLOATS],
        )
        self.assertEqual(float(v4_zero[OFF_GATES_SC + 20]), 0.0)

        m = ArchAngel17BMeraGPU(init_weights=v4_zero)
        m.eval()
        seq = torch.tensor([[10, 42, 300, 512, 1024, 77]], dtype=torch.long)
        tgt = torch.tensor([[-100, 42, 300, 512, 1024, 77]], dtype=torch.long)
        with torch.no_grad():
            h_out, env, _, inter = m.forward_hidden(seq, vev=246.22, return_intermediates=True)
            # With g_head2 == 0.0, Stage-2 contributes identically zero to logits
            log_p_v4, _ = m.hierarchical_log_probs_2048(h_out[0, -1], env)
            h1 = inter["h_out_1"][0, -1]
            beta = abs(float(m.W[OFF_GATES_SC + 5].item())) * float(env.item())
            e_c = m.W[OFF["E_cluster"] : OFF["E_cluster"] + 32 * D].view(32, D)
            b_c = m.W[OFF_B_CLUST : OFF_B_CLUST + 32]
            e_v = m.W[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].view(32, 64, D)
            b_v = m.W[OFF["b_vocab"] : OFF["b_vocab"] + VOCAB].view(32, 64)
            log_pc = torch.log_softmax(beta * (torch.matmul(e_c, h1) + b_c), dim=-1)
            log_pf = torch.log_softmax(beta * (torch.matmul(e_v, h1) + b_v), dim=-1)
            log_p_v3 = (log_pc.unsqueeze(-1) + log_pf).reshape(VOCAB)
            self.assertLess(float((log_p_v4 - log_p_v3).abs().max().item()), 1e-5)

            _, ce0, _ = m.compute_loss(seq, tgt, vev=0.0)
            self.assertAlmostEqual(float(ce0.item()), math.log(VOCAB), places=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            p_v3 = Path(tmpdir) / "legacy_v3.bin"
            p_v3.write_bytes(v3_base.astype("<f4").tobytes())
            self.assertEqual(p_v3.stat().st_size, LEGACY_V3_BYTES)
            upgraded = ArchAngel17BMeraGPU.load_checkpoint(p_v3, warmstart_head2_gain=0.14)
            self.assertEqual(upgraded.W.numel(), TOTAL_FLOATS)
            self.assertAlmostEqual(float(upgraded.W[OFF_GATES_SC + 20].item()), 0.14, places=6)

    def test_ensemble_coordinator_curation_and_math_verifier(self) -> None:
        from src.archangel_ensemble_coordinator import (
            CorpusQualityScannerEnsemble,
            MathLogicVerifierEnsemble,
            SpecialistRoleRouterEnsemble,
            build_val_question_hashes,
            build_verified_science_and_steps_bank,
            classify_prompt_domain,
            normalize_question_hash,
            try_solve_math_query,
        )

        self.assertEqual(classify_prompt_domain("What is 2 + 2?"), "MATH")
        self.assertEqual(classify_prompt_domain("Give me three tips for studying."), "STEPS")
        self.assertEqual(classify_prompt_domain("Explain why seasons happen on Earth."), "SCIENCE")
        self.assertEqual(classify_prompt_domain("Hello there!"), "DIRECT")
        self.assertEqual(try_solve_math_query("What is 12 * 12?"), ("12 * 12", "144"))
        self.assertEqual(try_solve_math_query("Calculate 7 * 8."), ("7 * 8", "56"))
        self.assertIsNone(try_solve_math_query("42"))
        self.assertIsNone(try_solve_math_query("__import__('os').system('echo x')"))

        val_hashes = build_val_question_hashes(["What is the capital of Mars?"])
        noisy = [
            ("What is the capital of Mars?", "Olympus City."),
            ("Broken (prompt", "Clean answer."),
            ("Clean prompt?", "Unbalanced (paren answer."),
            ("List prompt?", "Here are tips: 1) Only one item without a second."),
            ("Refusal?", "As an AI, I cannot answer that."),
            ("No ending?", "This sentence stops abruptly without punctuation"),
            ("Context?", "The passage does not provide that information."),
            ("Why is the sky blue?", "Earth's atmosphere scatters shorter blue wavelengths via Rayleigh scattering."),
        ]
        clean, stats = CorpusQualityScannerEnsemble().filter_online_pairs(noisy, val_q_hashes=val_hashes)
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean[0][0], "Why is the sky blue?")
        self.assertEqual(stats["dropped_val_collision"], 1)
        self.assertEqual(stats["dropped_unbalanced_delims"], 2)
        self.assertEqual(stats["dropped_truncated_list"], 1)
        self.assertEqual(stats["dropped_refusal_boilerplate"], 1)
        self.assertEqual(stats["dropped_missing_ending"], 1)
        self.assertEqual(stats["dropped_missing_context"], 1)

        math_bank = MathLogicVerifierEnsemble().build_verified_math_bank(seed=20261226, val_q_hashes=val_hashes)
        self.assertGreater(len(math_bank), 200)
        for q, a in math_bank:
            self.assertNotIn(normalize_question_hash(q), val_hashes)
            solved = try_solve_math_query(q)
            if solved is not None:
                self.assertIn(solved[1], a)

        sci_steps = build_verified_science_and_steps_bank(val_q_hashes=val_hashes)
        self.assertGreater(len(sci_steps), 120)
        aug, counts = SpecialistRoleRouterEnsemble().augment_with_specialist_roles(math_bank[:20] + sci_steps[:20], role_ratio=0.3, seed=9)
        self.assertGreater(len(aug), 40)
        self.assertGreater(sum(counts.values()), 0)

    def test_blind_watchdog_and_ensemble_generate(self) -> None:
        from src.archangel_ensemble_coordinator import BlindWatchdogVerifier

        critic = BlindWatchdogVerifier()
        good = critic.audit_response_blind("What is 2 + 2?", "2 + 2 = 4.", 0.02, -0.05)
        bad_math = critic.audit_response_blind("What is 2 + 2?", "2 + 2 = 5.", 0.02, -0.05)
        bad_loop = critic.audit_response_blind("Say hi", "hi there friend hi there friend hi there friend hi there friend.", 0.05, -0.1)
        bad_delim = critic.audit_response_blind("Test", "Broken (paren.", 0.05, -0.1)
        self.assertTrue(good["passed"])
        self.assertFalse(bad_math["passed"])
        self.assertLess(bad_math["watchdog_score"], good["watchdog_score"])
        self.assertFalse(bad_loop["no_ngram_loop"])
        self.assertFalse(bad_delim["balanced_delims"])

        codec = ArchAngel2048Codec()
        model = ArchAngel17BMeraGPU()
        res = critic.ensemble_generate(model, codec, "What is 12 * 12?", max_new_tokens=16)
        self.assertEqual(res["winner_role"], "Math AST")
        self.assertIn("144", res["answer"])
        self.assertGreaterEqual(len(res["messages"]), 3)
        self.assertFalse(res["abstain"])

    def test_tablet_js_micro_ensemble_and_map(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not installed on PATH")
        html_text = HTML_PATH.read_text(encoding="utf-8")
        js_src = html_text.split("<script>", 1)[1].split("</script>", 1)[0]
        core_js = js_src.split("// 8. INITIALIZE RUNTIME", 1)[0]
        driver = r"""
const noop = () => {};
const fakeEl = () => ({
  textContent: "", innerHTML: "", value: "", checked: true, style: {},
  classList: { add: noop, remove: noop, toggle: noop },
  setAttribute: noop, removeAttribute: noop, getAttribute: () => "", hasAttribute: () => true,
  addEventListener: noop, appendChild: noop, querySelector: () => null, querySelectorAll: () => [],
  getContext: () => ({ clearRect: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, fill: noop, arc: noop, fillRect: noop, strokeRect: noop, fillText: noop }),
  getBoundingClientRect: () => ({ left: 0, width: 760, top: 0, height: 310 }),
  focus: noop, setPointerCapture: noop, scrollHeight: 40, offsetWidth: 0
});
global.document = {
  getElementById: () => fakeEl(), querySelector: () => null, querySelectorAll: () => [],
  createElement: () => fakeEl(), addEventListener: noop, documentElement: fakeEl(), fullscreenElement: null
};
global.window = { location: { protocol: "https:" }, localStorage: { getItem: () => null, setItem: noop, removeItem: noop }, indexedDB: null };
global.requestAnimationFrame = noop;
global.navigator = { userAgent: "node-parity", onLine: false };
""" + core_js + r"""
ensureRuntimeReady();
const gates = new Float32Array(D);
const env = yukawaSpectrum(246.22, gates);
const res = runMicroEnsembleCouncil("What is 2 + 2?", gates, env);
drawEnsembleTopology();
console.log(JSON.stringify({
  text: res.text,
  winnerRole: res.winnerRole,
  abstain: res.abstain,
  hubCount: ENSEMBLE_HUBS.length,
  pillarCount: ENSEMBLE_PILLARS.length,
  microCount: ensembleGraphState.microAgents.length,
  messages: ensembleGraphState.totalMessages
}));
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            js_file = Path(tmpdir) / "ensemble_map.js"
            js_file.write_text(driver, encoding="utf-8")
            proc = subprocess.run([node_bin, str(js_file)], capture_output=True, text=True, check=True)
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(out["winnerRole"], "Math AST")
        self.assertEqual(out["text"], "2 + 2 = 4.")
        self.assertFalse(out["abstain"])
        self.assertEqual(out["pillarCount"], 4)
        self.assertEqual(out["hubCount"], 14)
        self.assertEqual(out["microCount"], 96)
        self.assertGreater(out["messages"], 0)

    def test_v41_curriculum_stage2_optimizer_and_ood_guards(self) -> None:
        from src.archangel_17b_gpu_trainer import train_archangel_gpu
        from src.archangel_ensemble_coordinator import BlindWatchdogVerifier, build_verified_science_and_steps_bank

        codec = ArchAngel2048Codec()
        all_core = get_core_dialogues(include_extended=True) + build_verified_science_and_steps_bank()
        compiled_192 = compile_examples(codec, all_core, max_seq_len=192)
        self.assertEqual(len(compiled_192), len(all_core), "Expected 0 curated pairs dropped at max_seq_len=192")
        study_pair = [(q, a) for q, a in all_core if q == "Give me three tips for staying focused while studying."]
        self.assertEqual(len(compile_examples(codec, study_pair, max_seq_len=192)), 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_bin = Path(tmpdir) / "base.bin"
            out_bin = Path(tmpdir) / "s2_out.bin"
            out_meta = Path(tmpdir) / "s2_out.meta.json"
            init_m = ArchAngel17BMeraGPU()
            init_m.export_checkpoint(base_bin)
            w_before = init_m.W.detach().numpy().copy()

            meta = train_archangel_gpu(
                steps=10,
                batch_size=8,
                lr=5e-3,
                max_online_pairs=0,
                max_seq_len=128,
                resume_bin=base_bin,
                out_bin=out_bin,
                out_meta=out_meta,
                device_str="cpu",
                log_every=10,
                shuffle_seed=1234,
                use_ensemble_coordinator=False,
                stage1_lr_scale=0.0,
                stage2_warmup_steps=10,
                head2_gain=0.28,
            )
            after_m = ArchAngel17BMeraGPU.load_checkpoint(out_bin)
            w_after = after_m.W.detach().numpy()
            # Stage-1 E_vocab must stay bit-for-bit untouched while Stage-2 E_vocab_deep updates
            np.testing.assert_array_equal(
                w_after[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D],
                w_before[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D],
            )
            s2_diff = float(
                np.abs(
                    w_after[OFF["E_vocab_deep"] : OFF["E_vocab_deep"] + VOCAB * D]
                    - w_before[OFF["E_vocab_deep"] : OFF["E_vocab_deep"] + VOCAB * D]
                ).mean()
            )
            self.assertGreater(s2_diff, 0.0)
            self.assertAlmostEqual(float(w_after[OFF_GATES_SC + 20]), 0.28, places=5)
            self.assertEqual(meta["stage2_warmup_steps"], 10)
            self.assertEqual(meta["stage1_lr_scale"], 0.0)
            self.assertIn("stage2_gates", meta)
            seq = torch.tensor([[10, 42, 300, 1024, 2047, 55]], dtype=torch.long)
            tgt = torch.tensor([[-100, 42, 300, 1024, 2047, 55]], dtype=torch.long)
            with torch.no_grad():
                _, ce0, _ = after_m.compute_loss(seq, tgt, vev=0.0)
            self.assertAlmostEqual(float(ce0.item()), math.log(VOCAB), places=4)

        critic = BlindWatchdogVerifier()
        trunc = critic.audit_response_blind("Give me tips.", "1) First tip only.", 0.08, -0.10)
        self.assertFalse(trunc["no_truncated_list"])
        self.assertFalse(trunc["passed"])

        ood = critic.audit_response_blind(
            "Quantum-entangled Martian submarine telemetry nonce 99481-XZ?",
            "1) Summary 3, 4, 8, 9, 193-6 - 19 = 44.",
            0.378,
            -0.767,
        )
        self.assertFalse(ood["passed"])
        self.assertFalse(ood["no_truncated_list"])
        self.assertGreater(float(ood["eff_re"]), 0.54)

        valid = critic.audit_response_blind(
            "Why is the sky blue?",
            "Sunlight contains all visible colors, and Earth's atmosphere scatters shorter blue wavelengths via Rayleigh scattering.",
            0.163,
            -0.022,
        )
        self.assertTrue(valid["passed"])
        self.assertTrue(valid["no_truncated_list"])
        self.assertAlmostEqual(float(valid["eff_re"]), 0.163, places=3)

    def test_v42_kv_cache_parity_algebra_arc_and_multiturn(self) -> None:
        from src.archangel_17b_gpu_trainer import _extract_qa_from_row
        from src.archangel_ensemble_coordinator import CorpusQualityScannerEnsemble, try_solve_math_query

        # 1. Incremental KV & MERA cache parity across 140 tokens (exercises ATTN_WINDOW=128 & lag 96)
        torch.manual_seed(17)
        model = ArchAngel17BMeraGPU()
        model.eval()
        seq_140 = [((i * 37 + 11) % (VOCAB - 4)) + 4 for i in range(140)]
        with torch.no_grad():
            h_full, _, _, inter = model.forward_hidden(
                torch.tensor([seq_140], dtype=torch.long), vev=246.22, return_intermediates=True
            )
            ctx = model._build_decode_ctx(150, vev=246.22)
            max_step_diff = 0.0
            last_shards = []
            for p_idx in range(len(seq_140)):
                h_step, last_shards = model._forward_step_cached(
                    seq_140, p_idx, ctx, record_shards=(p_idx == len(seq_140) - 1)
                )
                d_val = float((h_step - h_full[0, p_idx]).abs().max().item())
                if d_val > max_step_diff:
                    max_step_diff = d_val
            self.assertLess(max_step_diff, 1e-5, f"KV/MERA cache max_step_diff={max_step_diff}")
            expected_shards = [
                int(inter["e1"][0, -1].item()),
                int(inter["e2"][0, -1].item()),
                int(inter["e1_deep"][0, -1].item()) + 65_536,
                int(inter["e2_deep"][0, -1].item()) + 65_536,
            ]
            self.assertEqual(last_shards, expected_shards)

        codec = ArchAngel2048Codec()
        g_cached = model.generate(codec, "Why is the sky blue?", max_new_tokens=20, temperature=0.0, use_kv_cache=True, return_stats=True)
        g_full = model.generate(codec, "Why is the sky blue?", max_new_tokens=20, temperature=0.0, use_kv_cache=False, return_stats=True)
        self.assertEqual(g_cached["text"], g_full["text"])
        self.assertAlmostEqual(g_cached["r_E"], g_full["r_E"], places=5)
        self.assertAlmostEqual(g_cached["mean_logp"], g_full["mean_logp"], places=5)

        # 2. ARC row extraction (both direct and "Which of the following") + scanner acceptance
        arc_direct = {
            "question": "Why does a compass needle point north?",
            "choices": {"label": ["A", "B", "C", "D"], "text": ["It weighs more", "It aligns with Earth's magnetic field lines", "It gets warmer", "Air pushes it"]},
            "answerKey": "B",
        }
        arc_mcq = {
            "question": "Which of the following is a metal conductor?",
            "choices": {"label": ["A", "B", "C", "D"], "text": ["Rubber", "Glass", "Copper", "Wood"]},
            "answerKey": "C",
        }
        p1 = _extract_qa_from_row(arc_direct)
        p2 = _extract_qa_from_row(arc_mcq)
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p2)
        kept, _ = CorpusQualityScannerEnsemble().filter_online_pairs([p1, p2])
        self.assertEqual(len(kept), 2)
        self.assertIn("magnetic field", kept[0][1])
        self.assertIn("C) Copper.", kept[1][1])

        # 3. Python + Node JS Math/Algebra/Percent/Average verifier parity + multi-turn context
        math_cases = [
            ("What is 25% of 80?", "20"),
            ("15 percent of 240", "36"),
            ("Solve 3x + 7 = 22.", "5"),
            ("Solve for x: 2*(x + 4) = 5x - 7", "5"),
            ("What is the average of 12, 18, and 24?", "18"),
            ("What is the square root of 144?", "12"),
            ("What is 7 times 8?", "56"),
        ]
        none_cases = [
            "42",
            "Quantum-entangled Martian submarine telemetry nonce 99481-XZ?",
            "How many times a day do tides rise?",
        ]
        for q, expected in math_cases:
            res = try_solve_math_query(q)
            self.assertIsNotNone(res, f"Expected math solve for: {q}")
            self.assertEqual(res[1], expected, f"Mismatch for {q}: {res}")
        for q in none_cases:
            self.assertIsNone(try_solve_math_query(q), f"Expected None for: {q}")

        node_bin = shutil.which("node")
        if node_bin:
            html_text = HTML_PATH.read_text(encoding="utf-8")
            js_src = html_text.split("<script>", 1)[1].split("</script>", 1)[0]
            core_js = js_src.split("// 8. INITIALIZE RUNTIME", 1)[0]
            driver = r"""
const noop = () => {};
const fakeEl = () => ({
  textContent: "", innerHTML: "", value: "", checked: true, style: {},
  classList: { add: noop, remove: noop, toggle: noop },
  setAttribute: noop, removeAttribute: noop, getAttribute: () => "", hasAttribute: () => true,
  addEventListener: noop, appendChild: noop, querySelector: () => null, querySelectorAll: () => [],
  getContext: () => ({ clearRect: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, fill: noop, arc: noop, fillRect: noop, strokeRect: noop, fillText: noop }),
  getBoundingClientRect: () => ({ left: 0, width: 760, top: 0, height: 310 }),
  focus: noop, setPointerCapture: noop, scrollHeight: 40, offsetWidth: 0
});
global.document = {
  getElementById: () => fakeEl(), querySelector: () => null, querySelectorAll: () => [],
  createElement: () => fakeEl(), addEventListener: noop, documentElement: fakeEl(), fullscreenElement: null
};
global.window = { location: { protocol: "https:" }, localStorage: { getItem: () => null, setItem: noop, removeItem: noop }, indexedDB: null };
global.requestAnimationFrame = noop;
global.navigator = { userAgent: "node-v42", onLine: false };
""" + core_js + r"""
const mathInputs = JSON.parse(MATH_INPUTS_JSON);
const noneInputs = JSON.parse(NONE_INPUTS_JSON);
const mathOut = mathInputs.map(q => { const r = trySolveMathQuery(q); return r ? r.formatted : null; });
const noneOut = noneInputs.map(q => trySolveMathQuery(q));
lastTurnContext = { topic: "photosynthesis plants glucose", query: "What is photosynthesis?" };
const fuResolved = resolveFollowUpQuery("Explain it simply.");
const fuStandalone = resolveFollowUpQuery("Why is the sky blue?");
console.log(JSON.stringify({ mathOut, noneOut, fuResolved, fuStandalone }));
"""
            driver = driver.replace(
                "MATH_INPUTS_JSON", json.dumps(json.dumps([q for q, _ in math_cases]))
            ).replace(
                "NONE_INPUTS_JSON", json.dumps(json.dumps(none_cases))
            )
            with tempfile.TemporaryDirectory() as td:
                real_js = Path(td) / "real.js"
                real_js.write_text(js_src, encoding="utf-8")
                chk = subprocess.run([node_bin, "--check", str(real_js)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, f"node --check failed: {chk.stderr}")
                jf = Path(td) / "v42_parity.js"
                jf.write_text(driver, encoding="utf-8")
                proc = subprocess.run([node_bin, str(jf)], capture_output=True, text=True, check=True)
                out = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(out["mathOut"], [exp for _, exp in math_cases])
            self.assertEqual(out["noneOut"], [None] * len(none_cases))
            self.assertIn("photosynthesis plants glucose", out["fuResolved"])
            self.assertEqual(out["fuStandalone"], "Why is the sky blue?")


if __name__ == "__main__":
    unittest.main()
