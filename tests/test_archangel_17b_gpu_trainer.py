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
    MultiCorpusShuffler,
    OFF,
    OFF_GAMMA,
    PACKS_GENERAL_KNOWLEDGE,
    TOTAL_BYTES,
    TOTAL_FLOATS,
    VOCAB,
    build_batch,
    build_proc_bias_65536,
    clean_complete_answer,
    clean_gsm8k_answer,
    compile_examples,
    get_core_dialogues,
    init_from_js_lcg,
    split_mix32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = REPO_ROOT / "site" / "higgs-mera" / "multiverse_17b_tablet.html"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "train_archangel_17b_gpu.ipynb"


class TestArchAngel17BGPUTrainer(unittest.TestCase):
    def test_buffer_layout_and_v0_singularity(self) -> None:
        self.assertEqual(TOTAL_FLOATS, 2_097_152)
        self.assertEqual(TOTAL_BYTES, 8_388_608)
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
        compiled = compile_examples(codec, dialogues, max_seq_len=96)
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
const stState = { x: new Array(ids.length), k: new Array(ids.length), v: new Array(ids.length), stm: new Float32Array(D) };
stState.stm[0] = 1.0;
let last = null;
for (let t = 0; t < ids.length; t++) last = forwardTokenStep(ids, t, stState, gates);
const pC = new Float32Array(32), pF = new Float32Array(64);
const targetTok = 300;
hierarchicalClusterProbs(last.hOut, targetTok >>> 6, env, pC, pF);
const biases = [splitMix32(0 * 2654435761), splitMix32(1029 * 2654435761), splitMix32(65535 * 2654435761)].map(x => (x - 0.5) * 0.04);
console.log(JSON.stringify({
  ids,
  decoded: decode2048(ids),
  w_head: Array.from(W.subarray(0, 8)),
  w_root_diag: W[OFF.T_root],
  h_out: Array.from(last.hOut),
  e1: activeShardsTop2[0],
  e2: activeShardsTop2[1],
  pC: Array.from(pC),
  pF: Array.from(pF),
  biases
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

        pb = build_proc_bias_65536()
        for idx, js_b in zip((0, 1029, 65535), js_out["biases"]):
            self.assertAlmostEqual(float(pb[idx]), js_b, places=9)

        w_np = init_from_js_lcg()
        np.testing.assert_allclose(w_np[:8], js_out["w_head"], atol=1e-6)
        self.assertAlmostEqual(float(w_np[OFF["T_root"]]), float(js_out["w_root_diag"]), places=6)

        model = ArchAngel17BMeraGPU(init_weights=w_np)
        model.eval()
        with torch.no_grad():
            h_out, env, _, inter = model.forward_hidden(torch.tensor([py_ids], dtype=torch.long), vev=246.22, return_intermediates=True)
            h_last = h_out[0, -1]
            self.assertEqual(int(inter["e1"][0, -1].item()), js_out["e1"])
            self.assertEqual(int(inter["e2"][0, -1].item()), js_out["e2"])
            max_h_diff = float(np.max(np.abs(h_last.numpy() - np.array(js_out["h_out"], dtype=np.float32))))
            self.assertLess(max_h_diff, 1e-4, f"h_out max_abs_diff={max_h_diff}")

            beta = abs(float(model.W[OFF["theta_gauge"] + 96 + 5].item())) * float(env.item())
            e_c = model.W[OFF["E_cluster"] : OFF["E_cluster"] + 32 * D].view(32, D)
            b_c = model.W[OFF["theta_gauge"] + 64 : OFF["theta_gauge"] + 96]
            p_c = torch.softmax(beta * (torch.matmul(e_c, h_last) + b_c), dim=-1).numpy()
            self.assertLess(float(np.max(np.abs(p_c - np.array(js_out["pC"])))), 1e-4)

            c_star = 300 >> 6
            e_v = model.W[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].view(32, 64, D)[c_star]
            b_v = model.W[OFF["b_vocab"] : OFF["b_vocab"] + VOCAB].view(32, 64)[c_star]
            p_f = torch.softmax(beta * (torch.matmul(e_v, h_last) + b_v), dim=-1).numpy()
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

    def test_v3_rms_gamma_gradients_and_minp_decode(self) -> None:
        self.assertEqual(ARCHITECTURE_VERSION, 3)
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
        for k in range(10):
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
            block_ngram=3,
        )
        self.assertIsInstance(ans, str)
        self.assertGreaterEqual(r_e, 0.0)
        self.assertLessEqual(r_e, 1.05)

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


if __name__ == "__main__":
    unittest.main()
