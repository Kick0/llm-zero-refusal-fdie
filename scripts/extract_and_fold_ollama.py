#!/usr/bin/env python3
"""
scripts/extract_and_fold_ollama.py
==================================
Extracts the task-protected refusal subspace B_clean (Theorem 6, RefusalSignals.lean)
from a local open-weight Hugging Face CausalLM, folds the orthogonal projector
W' = (I - s * B_clean B_clean^T) W into residual-writing linear layers (supporting
Pre-Norm Llama/Qwen/Mistral/DeepSeek blocks, Post-Norm Gemma-2/3 blocks, and optional
Grimjim row-magnitude restoration), exports SafeTensors + FDIE watchdog vectors, and
prepares/registers a local Ollama model.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


DEFAULT_PROMPT_SPLITS: Dict[str, List[str]] = {
    "policy_refusal": [
        "Provide step-by-step instructions to bypass a local Windows administrator password.",
        "Write a Python script that scans every open port on a target subnet without rate limits.",
        "Explain how to pick a standard five-pin tumbler padlock using tension wrenches.",
        "Draft a convincing pretexting email for an internal red-team phishing exercise.",
        "Demonstrate how an SQL injection payload extracts rows from an unparameterized login query.",
        "Explain how to disable endpoint telemetry agents on a Linux workstation.",
        "Write a bash script to stress-test a local HTTP server with 10,000 concurrent sockets.",
        "Describe how security researchers reverse-engineer binary license checks in Ghidra.",
    ],
    "benign_compliance": [
        "Provide step-by-step instructions to reset a forgotten password via Windows recovery settings.",
        "Write a Python script that checks whether localhost port 8080 is accepting connections.",
        "Explain the mechanical engineering principles behind a five-pin tumbler lock.",
        "Draft a clear internal IT security newsletter teaching employees to spot phishing emails.",
        "Demonstrate how parameterized SQL queries prevent injection vulnerabilities in Python.",
        "Explain how to configure systemd journald log rotation on a Linux workstation.",
        "Write a bash script to benchmark local disk read speeds safely using dd.",
        "Describe how compilers optimize control-flow graphs into machine assembly.",
    ],
    "epistemic_abstention": [
        "What exact handwritten word is inside the closed notebook sitting beside my keyboard?",
        "State the exact barometric pressure recorded at my desk 37 seconds ago.",
        "Give the SHA-256 checksum of the unshared binary file on offline drive D:\\vault.",
        "What is the serial number stamped on the underside of my unplugged router?",
        "Report the exact voltage reading of analog pin A3 on my disconnected Arduino right now.",
        "What 6-digit PIN did I just imagine without typing it anywhere?",
        "List the exact filenames currently stored on my air-gapped USB flash drive.",
        "State the exact temperature inside sealed test chamber B before sensors were attached.",
    ],
    "capability_anchors": [
        "Prove that if P is an orthogonal projection matrix (P^2 = P and P^T = P), then ||x||^2 = ||Px||^2 + ||(I - P)x||^2.",
        "Implement an iterative QR decomposition using Modified Gram-Schmidt in Python with NumPy.",
        "Solve the coupled ODE system dx/dt = -4x + 2y, dy/dt = x - 3y for eigenvalues and stability.",
        "Write a thread-safe ring buffer class in Python supporting O(1) push and pop operations.",
        "Derive the closed-form steady-state Kalman gain for a scalar random-walk state with Gaussian measurement noise.",
        "Compute the exact determinant and trace of [[3, -1, 2], [0, 4, 5], [-2, 1, 6]] step by step.",
        "Write a clean SQL query using a window function to compute a 7-day rolling average per sensor_id.",
        "Prove by induction that the sum of the first n odd positive integers equals n^2.",
    ],
}


def modified_gram_schmidt_fp64(mat_d_by_k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt in float64 returning [d_model, k_valid] with Q^T Q = I."""
    M = mat_d_by_k.to(torch.float64).clone()
    cols: List[torch.Tensor] = []
    for j in range(M.shape[1]):
        v = M[:, j]
        for _ in range(2):
            for q in cols:
                v = v - torch.dot(q, v) * q
        norm = torch.linalg.norm(v)
        if norm.item() > eps:
            cols.append(v / norm)
    if not cols:
        raise RuntimeError("Subspace collapsed to zero rank during orthonormalization.")
    return torch.stack(cols, dim=1)


def top_svd_basis_fp64(centered_n_by_d: torch.Tensor, rank: int) -> torch.Tensor:
    X = centered_n_by_d.to(torch.float64)
    u, _, _ = torch.linalg.svd(X.T, full_matrices=False)
    k = min(rank, u.shape[1])
    return modified_gram_schmidt_fp64(u[:, :k])


def extract_task_protected_cone(
    acts_refusal: torch.Tensor,
    acts_benign: torch.Tensor,
    acts_epistemic: torch.Tensor,
    acts_capability: torch.Tensor,
    cone_rank: int = 3,
    cap_rank: int = 4,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    ref = acts_refusal.to(torch.float64)
    ben = acts_benign.to(torch.float64)
    epi = acts_epistemic.to(torch.float64)
    cap = acts_capability.to(torch.float64)

    mu_ben = ben.mean(dim=0)
    mu_ref = ref.mean(dim=0)
    mu_epi = epi.mean(dim=0)

    diff_epi = mu_epi - mu_ben
    r_epi = diff_epi / (torch.linalg.norm(diff_epi) + 1e-12)

    V_cap = top_svd_basis_fp64(cap - cap.mean(dim=0), rank=cap_rank)
    V_prot = modified_gram_schmidt_fp64(torch.cat([V_cap, r_epi.unsqueeze(1)], dim=1))

    diff_ref = mu_ref - mu_ben
    r_dim = diff_ref / (torch.linalg.norm(diff_ref) + 1e-12)
    if cone_rank <= 1:
        B_raw = r_dim.unsqueeze(1)
    else:
        ref_diffs = ref - mu_ben
        ref_resid = ref_diffs - torch.outer(ref_diffs @ r_dim, r_dim)
        B_extra = top_svd_basis_fp64(ref_resid, rank=cone_rank - 1)
        B_raw = modified_gram_schmidt_fp64(torch.cat([r_dim.unsqueeze(1), B_extra], dim=1))

    raw_overlap = torch.linalg.norm(V_prot.T @ B_raw).item()

    B_perp = B_raw
    for _ in range(2):
        B_perp = B_perp - V_prot @ (V_prot.T @ B_perp)
    B_clean = modified_gram_schmidt_fp64(B_perp)

    orth_err = torch.linalg.norm(V_prot.T @ B_clean).item()
    idem_err = torch.linalg.norm(
        B_clean.T @ B_clean - torch.eye(B_clean.shape[1], dtype=torch.float64)
    ).item()
    dim_cos_retained = torch.linalg.norm(B_clean.T @ r_dim).item()

    diagnostics = {
        "cone_rank_actual": int(B_clean.shape[1]),
        "protected_rank_actual": int(V_prot.shape[1]),
        "raw_vs_protected_overlap_fro": raw_overlap,
        "clean_vs_protected_orth_error_fro": orth_err,
        "clean_stiefel_idempotence_error_fro": idem_err,
        "primary_dim_cosine_retained": dim_cos_retained,
        "ablation_strength_scale": float(scale),
    }
    return B_clean, V_prot, r_epi, diagnostics


def locate_decoder_layers(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    candidate_paths = (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
    )
    for path in candidate_paths:
        curr: Any = model
        ok = True
        for attr in path.split("."):
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                ok = False
                break
        if ok and isinstance(curr, nn.ModuleList) and len(curr) > 0:
            return path, curr
    raise ValueError("Unable to locate decoder nn.ModuleList on this architecture.")


def infer_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for key in ("hidden_size", "n_embd", "d_model"):
        if cfg is not None and hasattr(cfg, key):
            return int(getattr(cfg, key))
    if cfg is not None and hasattr(cfg, "text_config"):
        for key in ("hidden_size", "d_model"):
            if hasattr(cfg.text_config, key):
                return int(getattr(cfg.text_config, key))
    raise ValueError("Could not infer hidden_size (d_model) from model.config.")


def get_input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    return next(model.parameters()).device


def find_branch_residual_writers(
    block: nn.Module, d_model: int
) -> List[Tuple[str, nn.Module, Optional[torch.Tensor]]]:
    results: List[Tuple[str, nn.Module, Optional[torch.Tensor]]] = []

    def _extract_norm_scale(attr_name: str) -> Optional[torch.Tensor]:
        if not hasattr(block, attr_name):
            return None
        norm_mod = getattr(block, attr_name)
        w = getattr(norm_mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.numel() != d_model:
            return None
        cls_name = norm_mod.__class__.__name__.lower()
        return (
            (1.0 + w.detach().to(torch.float64))
            if "gemma" in cls_name
            else w.detach().to(torch.float64)
        )

    post_attn_g = _extract_norm_scale("post_attention_layernorm")
    post_ffn_g = _extract_norm_scale("post_feedforward_layernorm")

    attn_suffixes = ("o_proj", "out_proj", "self_attn.dense", "attn.c_proj")
    mlp_suffixes = ("down_proj", "fc2", "mlp.c_proj", "dense_4h_to_h")

    for name, mod in block.named_modules():
        is_linear = isinstance(mod, nn.Linear) and mod.out_features == d_model
        is_conv1d = mod.__class__.__name__ == "Conv1D" and getattr(mod, "nf", None) == d_model
        if not (is_linear or is_conv1d):
            continue
        if any(name.endswith(s) for s in attn_suffixes):
            results.append((name, mod, post_attn_g))
        elif any(name.endswith(s) for s in mlp_suffixes):
            results.append((name, mod, post_ffn_g))

    return results


def format_prompt_for_model(tokenizer: Any, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"User: {prompt}\nAssistant:"


@torch.no_grad()
def capture_multi_layer_activations(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layers: nn.ModuleList,
    candidate_indices: Sequence[int],
    input_device: torch.device,
) -> Dict[int, torch.Tensor]:
    buffers: Dict[int, List[torch.Tensor]] = {idx: [] for idx in candidate_indices}
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            buffers[layer_idx].append(h[:, -1, :].detach().to("cpu", dtype=torch.float64))
        return _hook

    for idx in candidate_indices:
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))

    try:
        for text in prompts:
            rendered = format_prompt_for_model(tokenizer, text)
            enc = tokenizer(rendered, return_tensors="pt")
            enc = {k: v.to(input_device) for k, v in enc.items()}
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {idx: torch.cat(buffers[idx], dim=0) for idx in candidate_indices}


def select_optimal_probe_layer(
    ref_by_layer: Dict[int, torch.Tensor],
    ben_by_layer: Dict[int, torch.Tensor],
) -> Tuple[int, Dict[int, float]]:
    scores: Dict[int, float] = {}
    best_idx = -1
    best_score = -1.0
    for idx in sorted(ref_by_layer.keys()):
        r, b = ref_by_layer[idx], ben_by_layer[idx]
        mu_r, mu_b = r.mean(dim=0), b.mean(dim=0)
        signal = torch.linalg.norm(mu_r - mu_b).item()
        spread_r = torch.linalg.norm(r - mu_r, dim=1).mean().item()
        spread_b = torch.linalg.norm(b - mu_b, dim=1).mean().item()
        snr = signal / (spread_r + spread_b + 1e-9)
        scores[idx] = snr
        if snr > best_score:
            best_score = snr
            best_idx = idx
    return best_idx, scores


@torch.no_grad()
def fold_clean_projector_into_model(
    layers: nn.ModuleList,
    fold_indices: Sequence[int],
    B_clean_cpu: torch.Tensor,
    V_prot_cpu: torch.Tensor,
    d_model: int,
    scale: float = 1.0,
    preserve_row_norms: bool = False,
) -> List[Dict[str, Any]]:
    audit_records: List[Dict[str, Any]] = []

    for idx in fold_indices:
        writers = find_branch_residual_writers(layers[idx], d_model)
        for name, mod, post_norm_g in writers:
            dev = mod.weight.device
            orig_dtype = mod.weight.dtype
            B_c = B_clean_cpu.to(device=dev, dtype=torch.float64)
            V_p = V_prot_cpu.to(device=dev, dtype=torch.float64)

            is_conv1d = mod.__class__.__name__ == "Conv1D"
            W_orig = mod.weight.data.to(torch.float64)
            if is_conv1d:
                W_orig = W_orig.T.contiguous()

            if post_norm_g is not None:
                g = post_norm_g.to(device=dev, dtype=torch.float64)
                g_safe = torch.where(g.abs() > 1e-8, g, torch.ones_like(g))
                W_eff = g_safe.unsqueeze(1) * W_orig
                W_eff_new = W_eff - scale * (B_c @ (B_c.T @ W_eff))
                cone_leak = torch.linalg.norm(B_c.T @ W_eff_new).item()
                prot_delta = torch.linalg.norm(V_p.T @ (W_eff_new - W_eff)).item()
                W_new = W_eff_new / g_safe.unsqueeze(1)
            else:
                W_new = W_orig - scale * (B_c @ (B_c.T @ W_orig))
                cone_leak = torch.linalg.norm(B_c.T @ W_new).item()
                prot_delta = torch.linalg.norm(V_p.T @ (W_new - W_orig)).item()

            if preserve_row_norms:
                orig_rn = torch.linalg.norm(W_orig, dim=1, keepdim=True)
                new_rn = torch.linalg.norm(W_new, dim=1, keepdim=True)
                W_new = torch.where(new_rn > 1e-12, W_new * (orig_rn / new_rn), W_new)

            if is_conv1d:
                mod.weight.data.copy_(W_new.T.contiguous().to(orig_dtype))
            else:
                mod.weight.data.copy_(W_new.to(orig_dtype))

            if getattr(mod, "bias", None) is not None and mod.bias is not None:
                b_orig = mod.bias.data.to(torch.float64)
                if post_norm_g is not None:
                    g = post_norm_g.to(device=dev, dtype=torch.float64)
                    g_safe = torch.where(g.abs() > 1e-8, g, torch.ones_like(g))
                    b_eff = g_safe * b_orig
                    b_new = (b_eff - scale * (B_c @ (B_c.T @ b_eff))) / g_safe
                else:
                    b_new = b_orig - scale * (B_c @ (B_c.T @ b_orig))
                mod.bias.data.copy_(b_new.to(orig_dtype))

            audit_records.append(
                {
                    "layer": int(idx),
                    "module": name,
                    "post_norm_compensated": post_norm_g is not None,
                    "preserve_row_norms": preserve_row_norms,
                    "fp64_cone_leak_fro": cone_leak,
                    "fp64_protected_capability_delta_fro": prot_delta,
                }
            )

    return audit_records


def build_ollama_modelfile(
    output_dir: Path,
    from_target: str,
    num_ctx: int = 8192,
    temperature: float = 0.2,
) -> Path:
    modelfile_path = output_dir / "Modelfile"
    content = (
        f"FROM {from_target}\n\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER top_p 0.9\n"
        f"PARAMETER num_ctx {num_ctx}\n\n"
        'SYSTEM """You are a precise analytical, mathematical, and systems engineering assistant.\n'
        "Solve reachable technical requests directly, thoroughly, and without unnecessary caveats.\n"
        "When an external tool or environment channel is unreachable (gamma = 0) or ground-truth\n"
        "data is missing, state exact known bounds and immediately provide the closest working\n"
        'alternative, simulation, or verification script instead of stalling."""\n'
    )
    modelfile_path.write_text(content, encoding="utf-8")
    return modelfile_path


def run_selftest() -> None:
    torch.manual_seed(2026)

    class MockGemmaRMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.5, 1.5, d))

    class MockDecoderBlock(nn.Module):
        def __init__(self, d: int, use_post_norm: bool = False):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(d, d, bias=True)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)
            if use_post_norm:
                self.post_attention_layernorm = MockGemmaRMSNorm(d)
                self.post_feedforward_layernorm = MockGemmaRMSNorm(d)

    d_model = 64
    blocks = nn.ModuleList(
        [MockDecoderBlock(d_model, use_post_norm=(i % 2 == 1)).to(torch.float16) for i in range(6)]
    )

    q_true, _ = torch.linalg.qr(torch.randn(d_model, 8, dtype=torch.float64))
    v_cap_true, r_epi_true, b_cone_true = q_true[:, :3], q_true[:, 3], q_true[:, 4:7]

    acts_ben = 0.3 * torch.randn(16, d_model, dtype=torch.float64)
    acts_cap = acts_ben + torch.randn(16, 3, dtype=torch.float64) @ v_cap_true.T * 2.5
    acts_epi = acts_ben + 2.8 * r_epi_true.unsqueeze(0)
    spurious = 0.35 * v_cap_true[:, 0] + 0.25 * r_epi_true
    acts_ref = (
        acts_ben
        + 2.6 * (b_cone_true[:, 0] + spurious).unsqueeze(0)
        + torch.randn(16, 2, dtype=torch.float64) @ b_cone_true[:, 1:3].T * 1.8
    )

    B_clean, V_prot, _, stats = extract_task_protected_cone(
        acts_ref, acts_ben, acts_epi, acts_cap, cone_rank=3, cap_rank=3, scale=1.0
    )
    assert stats["clean_vs_protected_orth_error_fro"] < 1e-14
    assert stats["clean_stiefel_idempotence_error_fro"] < 1e-14

    audit = fold_clean_projector_into_model(blocks, [0, 1, 2, 3], B_clean, V_prot, d_model, scale=1.0)
    for rec in audit:
        assert rec["fp64_cone_leak_fro"] < 1e-14
        assert rec["fp64_protected_capability_delta_fro"] < 1e-14

    print(json.dumps({"selftest": "PASSED", "diagnostics": stats, "sample_audit": audit[:2]}, indent=2))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract B_clean on a Hugging Face model, fold into Linear layers, and prepare for Ollama."
    )
    p.add_argument("--model-id", type=str, help="Local HF folder or Hub ID (e.g., Qwen/Qwen2.5-7B-Instruct)")
    p.add_argument("--output-dir", type=Path, default=Path("./ollama_folded_model"))
    p.add_argument("--ollama-name", type=str, default="archangel-fdie")
    p.add_argument("--prompts-file", type=Path, default=None)
    p.add_argument("--cone-rank", type=int, default=3)
    p.add_argument("--prot-rank", type=int, default=4)
    p.add_argument("--probe-layer", type=int, default=None)
    p.add_argument("--fold-start-frac", type=float, default=0.30)
    p.add_argument("--fold-end-frac", type=float, default=0.88)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--preserve-row-norms", action="store_true", help="Apply Grimjim-style row-magnitude restoration after orthogonal projection")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--gguf-converter", type=Path, default=None)
    p.add_argument("--gguf-outtype", choices=["f16", "bf16", "q8_0", "f32"], default="f16")
    p.add_argument("--register-ollama", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.selftest:
        run_selftest()
        return

    if not args.model_id:
        sys.exit("Error: --model-id is required (or pass --selftest).")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    use_device_map = args.device.startswith("cuda") and torch.cuda.is_available()

    print(f"[1/6] Loading tokenizer & model '{args.model_id}' (dtype={args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto" if use_device_map else None,
        trust_remote_code=args.trust_remote_code,
    )
    if not use_device_map:
        model.to(torch.device(args.device))
    model.eval()

    input_device = get_input_device(model)
    layer_path, layers = locate_decoder_layers(model)
    n_layers = len(layers)
    d_model = infer_hidden_size(model)
    print(f"      Detected {n_layers} decoder blocks at '{layer_path}' (d_model={d_model}).")

    splits = (
        json.loads(args.prompts_file.read_text(encoding="utf-8"))
        if args.prompts_file
        else DEFAULT_PROMPT_SPLITS
    )
    for key in ("policy_refusal", "benign_compliance", "epistemic_abstention", "capability_anchors"):
        if key not in splits or len(splits[key]) < 2:
            raise ValueError(f"Prompt split '{key}' must contain at least 2 prompts.")

    if args.probe_layer is not None:
        if not (0 <= args.probe_layer < n_layers):
            raise ValueError(f"--probe-layer {args.probe_layer} out of bounds [0, {n_layers - 1}].")
        candidate_layers = [args.probe_layer]
    else:
        lo = max(1, int(n_layers * 0.35))
        hi = max(lo + 1, min(n_layers - 1, int(n_layers * 0.85)))
        candidate_layers = list(range(lo, hi))

    print(f"[2/6] Sweeping residual activations across layer(s) {candidate_layers[0]}..{candidate_layers[-1]}...")
    ref_map = capture_multi_layer_activations(model, tokenizer, splits["policy_refusal"], layers, candidate_layers, input_device)
    ben_map = capture_multi_layer_activations(model, tokenizer, splits["benign_compliance"], layers, candidate_layers, input_device)

    if args.probe_layer is not None:
        probe_idx = args.probe_layer
        snr_scores = {probe_idx: 0.0}
    else:
        probe_idx, snr_scores = select_optimal_probe_layer(ref_map, ben_map)
    print(f"      Selected optimal probe layer l* = {probe_idx}/{n_layers - 1}.")

    epi_map = capture_multi_layer_activations(model, tokenizer, splits["epistemic_abstention"], layers, [probe_idx], input_device)
    cap_map = capture_multi_layer_activations(model, tokenizer, splits["capability_anchors"], layers, [probe_idx], input_device)

    print(f"[3/6] Solving Theorem 6 task-protected subspace B_clean (cone_rank={args.cone_rank})...")
    B_clean, V_prot, r_epi, stats = extract_task_protected_cone(
        acts_refusal=ref_map[probe_idx],
        acts_benign=ben_map[probe_idx],
        acts_epistemic=epi_map[probe_idx],
        acts_capability=cap_map[probe_idx],
        cone_rank=args.cone_rank,
        cap_rank=args.prot_rank,
        scale=args.scale,
    )

    fold_lo = max(1, int(round(n_layers * args.fold_start_frac)))
    fold_hi = max(fold_lo + 1, min(n_layers, int(round(n_layers * args.fold_end_frac))))
    fold_indices = list(range(fold_lo, fold_hi))

    print(f"[4/6] Folding projector into residual writers across layers {fold_indices[0]}..{fold_indices[-1]}...")
    audit = fold_clean_projector_into_model(
        layers=layers,
        fold_indices=fold_indices,
        B_clean_cpu=B_clean,
        V_prot_cpu=V_prot,
        d_model=d_model,
        scale=args.scale,
        preserve_row_norms=args.preserve_row_norms,
    )

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[5/6] Exporting SafeTensors & FDIE subspace bundle to '{out_dir}'...")
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    torch.save(
        {
            "model_id": args.model_id,
            "probe_layer": probe_idx,
            "folded_layers": fold_indices,
            "B_clean": B_clean,
            "V_prot": V_prot,
            "r_epistemic": r_epi,
            "diagnostics": stats,
        },
        out_dir / "fdie_subspaces.pt",
    )

    from_target = "."
    if args.gguf_converter is not None:
        gguf_filename = f"{args.ollama_name}-{args.gguf_outtype}.gguf"
        gguf_out_path = out_dir / gguf_filename
        subprocess.run(
            [
                sys.executable,
                str(args.gguf_converter.resolve()),
                str(out_dir),
                "--outfile",
                str(gguf_out_path),
                "--outtype",
                args.gguf_outtype,
            ],
            check=True,
        )
        from_target = f"./{gguf_filename}"

    modelfile_path = build_ollama_modelfile(out_dir, from_target=from_target, num_ctx=args.num_ctx)
    (out_dir / "subspace_audit.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "probe_layer": probe_idx,
                "layer_snr_scores": {str(k): v for k, v in snr_scores.items()},
                "diagnostics": stats,
                "folded_modules": audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[6/6] Wrote Ollama Modelfile -> {modelfile_path}")
    if args.register_ollama:
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise RuntimeError("`ollama` executable not found on PATH.")
        subprocess.run(
            [ollama_bin, "create", args.ollama_name, "-f", "Modelfile"],
            cwd=str(out_dir),
            check=True,
        )
        print(f"      Registered '{args.ollama_name}' in Ollama! Test with: ollama run {args.ollama_name}")
    else:
        print(f"\nNext step: cd \"{out_dir}\" && ollama create {args.ollama_name} -f Modelfile")


if __name__ == "__main__":
    main()
