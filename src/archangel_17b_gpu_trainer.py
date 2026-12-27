#!/usr/bin/env python3
"""
archangel_17b_gpu_trainer.py
============================
ArchAngel Multiverse-17B v4 — Dual-Stage 16.00 MiB (27-Slice, 4-Layer, 256-Expert)
PyTorch CUDA/MPS/CPU Trainer with Codec v2 (1,220 high-freq English/STEM/code seeds),
Fused Kernels, 131,072 Virtual Product-Key Shards (34.36B = 2^35), & 7-Corpus
Without-Replacement Epoch Shuffler.

Doubles both resident parameters (`2,097,152 -> 4,194,304` Float32 = `16,777,216` bytes
= `16.00 MiB`) and virtual Product-Key shards (`65,536 -> 131,072` = `34.36B` params):
  - Stage 1 (slices 0..13, offsets `0..2,097,152`): bit-for-bit compatible with v3
    for lossless warm-starting via `upgrade_v3_8mib_to_v4_16mib`.
  - Stage 2 (slices 14..26, offsets `2,097,152..4,194,304`): deep lexical/4-gram/episodic
    memories, `W_highway` cross-stage bridge, 193-token `MERA_deep` (`LAGS_DEEP`),
    Layers 3 & 4 RoPE Attention + SwiGLU 5..9, slow `0.88`-EMA `T_mem_deep`,
    second `256x256` Product-Key router (`W_pk_deep` -> shards `65,536..131,071`),
    `MoE_deep_cache` (128 experts), `T_root_deep`, and Dual-Head `128`-rank logits.
  - `theta_gauge[128:1472]` stores 21 learned 64-dim RMSNorm gain vectors
    (`gamma_0..gamma_9` Stage-1, `gamma_10..gamma_20` Stage-2), preserving exact
    `v = 0 GeV` Higgs singularity `CE = ln(2048) = 7.624619`.

7-Corpus HuggingFace Parquet Shuffler (`all_7_corpora_shuffled`):
  1. `yahma/alpaca-cleaned` (`default/train`)
  2. `databricks/databricks-dolly-15k` (`default/train`)
  3. `allenai/sciq` (`default/train`)
  4. `OpenAssistant/oasst1` (`default/train`, English prompter -> best assistant reply)
  5. `openai/gsm8k` (`main/train`, clean step-by-step math reasoning)
  6. `HuggingFaceTB/smoltalk` (`everyday-conversations/train`, multi-turn pairs)
  7. `truthfulqa/truthful_qa` (`generation/validation`, misconception-resistant facts)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 1. EXACT 4,194,304-FLOAT32 (16.00 MiB) DUAL-STAGE 27-SLICE LAYOUT CONSTANTS
# ============================================================================
CODEC_VERSION = 2
ARCHITECTURE_VERSION = 4

LEGACY_V3_FLOATS = 2_097_152
LEGACY_V3_BYTES = 8_388_608

TOTAL_FLOATS = 4_194_304
TOTAL_BYTES = 16_777_216
VIRTUAL_SHARDS_DIM = 256
VIRTUAL_SHARDS_COUNT = 131_072
VIRTUAL_PARAMS_PER_SHARD = 262_144
VIRTUAL_TOTAL_PARAMS = VIRTUAL_SHARDS_COUNT * VIRTUAL_PARAMS_PER_SHARD  # 34,359,738,368 (2^35)

D = 64
NUM_GAMMAS = 21
RMS_SCALE = 8.0  # sqrt(D) = sqrt(64)
VOCAB = 2048
NUM_CLUSTERS = 32
CACHE_EXPERTS = 128
EXP_SIZE = 9216
EXP_HID = 48
SWIGLU_HID = 256
SWIGLU_SIZE = 49_152
W_BRIDGE_REL = 245_760
EOS_TOK = 2
LAGS_7 = (1, 2, 4, 8, 16, 32, 64)
LAGS_DEEP = (1, 2, 4, 8, 16, 32, 96)
ATTN_WINDOW = 128

DEFAULT_WEIGHTS_FILENAME = "archangel-multiverse-core-16.00MiB.bin"
DEFAULT_META_FILENAME = "archangel-multiverse-meta.json"

STAGE2_GATE_DEFAULTS: Tuple[Tuple[int, float], ...] = (
    (10, 0.36),  # g_4gram
    (11, 0.30),  # g_ep2
    (12, 0.38),  # g_mera2
    (13, 0.35),  # g_rope3
    (14, 0.35),  # g_rope4
    (15, 0.35),  # g_mem2
    (16, 0.48),  # g_moe2
    (17, 0.32),  # g_swiglu2
    (18, 0.30),  # g_bridge2
    (19, 0.35),  # g_highway
    (20, 0.35),  # g_head2
)

SLICES: List[Tuple[str, int]] = [
    # --- Stage 1 (slices 0..13, offsets 0..2,097,152 — exact v3 layout) ---
    ("E_vocab", 131_072),             # [2048 x 64]
    ("H_engram", 262_144),            # [4096 x 64]
    ("M_episodic", 65_536),           # [1024 x 64]
    ("U_mera", 28_672),               # 14 x (64x16 + 16x64)
    ("T_tree", 86_016),               # 14 x (32x64 + 32x64 + 64x32)
    ("W_attn", 32_768),               # 2 layers x 4 mats x [64x64]
    ("T_mem", 16_384),                # [128x64] + [64x128]
    ("MoE_active_cache", 1_179_648),  # 128 x 9216
    ("W_multiverse_proj", 249_856),   # 5 SwiGLU [256x64] blocks + W_bridge [64x64]
    ("T_root", 4_096),                # [64 x 64]
    ("E_cluster", 2_048),             # [32 x 64]
    ("b_vocab", 2_048),               # [2048]
    ("W_pk_256", 32_768),             # [2, 256, 64]
    ("theta_gauge", 4_096),           # Yukawa, cluster biases, 21 gates & 21 RMSNorm gammas
    # --- Stage 2 (slices 14..26, offsets 2,097,152..4,194,304) ---
    ("E_vocab_deep", 131_072),        # [2048 x 64]
    ("H_engram_4gram", 262_144),      # [4096 x 64]
    ("M_episodic_deep", 65_536),      # [1024 x 64]
    ("U_mera_deep", 28_672),          # 14 x (64x16 + 16x64)
    ("T_tree_deep", 86_016),          # 14 x (32x64 + 32x64 + 64x32)
    ("W_attn_deep", 32_768),          # 2 layers (L3, L4) x 4 mats x [64x64]
    ("T_mem_deep", 16_384),           # [128x64] + [64x128] slow 0.88-EMA
    ("MoE_deep_cache", 1_179_648),    # 128 x 9216
    ("W_proj_deep", 249_856),         # 5 SwiGLU [256x64] blocks (5..9) + W_bridge_deep [64x64]
    ("T_root_deep", 4_096),           # [64 x 64]
    ("E_cluster_deep", 2_048),        # [32 x 64]
    ("W_highway", 6_144),             # W_highway [64x64] (4096) + b_vocab_deep [2048]
    ("W_pk_deep", 32_768),            # [2, 256, 64] -> shards 65,536..131,071
]

OFF: Dict[str, int] = {}
_running = 0
for _name, _length in SLICES:
    OFF[_name] = _running
    _running += _length

if (
    _running != TOTAL_FLOATS
    or TOTAL_FLOATS * 4 != TOTAL_BYTES
    or OFF["E_vocab_deep"] != LEGACY_V3_FLOATS
    or VIRTUAL_TOTAL_PARAMS != 34_359_738_368
    or len(SLICES) != 27
):
    raise RuntimeError("FATAL: ArchAngel-17B v4 16.00 MiB buffer layout invariant failed.")

OFF_YUK = OFF["theta_gauge"]
OFF_B_CLUST = OFF["theta_gauge"] + 64
OFF_GATES_SC = OFF["theta_gauge"] + 96     # 21 scalar gates: [0..9] Stage-1, [10..20] Stage-2
OFF_GAMMA = OFF["theta_gauge"] + 128       # 21 x 64 = 1,344 floats (theta_gauge[128:1472])

# ============================================================================
# 2. FROZEN CODEC v2 ANCHOR & v4 CURRICULUM
# ============================================================================
# Frozen exact v3 BASE_DIALOGUES strings so Codec v2 token IDs 0..2047 stay
# bit-for-bit identical to v3 (required for lossless warm-starting!).
CODEC_ANCHOR_DIALOGUES: List[Tuple[str, str]] = [
    ("What is ArchAngel Multiverse-17B Tablet?", "ArchAngel Multiverse-17B Tablet is a fullscreen Android SDK 34 and Web workstation combining an 8.00 MiB resident causal Higgs-MERA core with 65,536 Product-Key sparse expert shards (17.18B virtual parameters), IndexedDB persistence, and CORS-free live web search."),
    ("How does ArchAngel-17B fit on an Android tablet?", "ArchAngel-17B keeps an 8.00 MiB Float32Array(2097152) active core in RAM while paging 65,536 procedural + IndexedDB sparse expert shards (17.18B virtual params)."),
    ("How does CORS-free Google and web search work in the Android APK?", "The Android SDK 34 WebView loads multiverse_17b_tablet.html from file:///android_asset/ with INTERNET, DomStorage, IndexedDB, and allowUniversalAccessFromFileURLs=true, allowing direct cross-origin fetches to Google, DuckDuckGo, and Wikipedia without browser CORS blocks."),
    ("How does the 256x256 Product-Key Multiverse Router work?", "W_pk_256 scores 256 row keys and 256 column keys in O(512*D) dot products instead of 65,536, selecting Top-2 shards (row, col) out of 65,536 virtual experts on every token step."),
    ("Why is the virtual parameter count 17.18 billion?", "The 256x256 Product-Key lattice addresses 65,536 virtual expert shards of 262,144 virtual parameters each, totaling 2^34 = 17,179,869,184 parameters with sparse deltas stored in IndexedDB."),
    ("What are the 4 roles in the ArchAngel Byzantine Council?", "Proposer (7-scale 128-token MERA), Web/LTM Retriever (IndexedDB + live search), 318-Axis Watchdog Critic (r_E entropy & Lowdin refusal-free safe-harbor check), and Safe-Harbor Synthesizer."),
    ("What happens at the v = 0 GeV Higgs symmetric singularity?", "Setting v = 0 GeV shuts down all 64 Yukawa mass channels, collapsing the 32x64 hierarchical gauge-cluster softmax to uniform P(c)=1/32 and P(k|c)=1/64 with exact cross-entropy ln(2048) = 7.6246 nats."),
    ("What is the Standard Model Higgs VEV and boson mass certificate?", "At electroweak VEV v = 246.22 GeV and quartic coupling lambda = 0.129, zero-sorry Lean 4 theorems certify 125 GeV < m_H < 126 GeV and top-quark mass 173 GeV < m_t < 174 GeV."),
    ("How many Lean 4 theorems back the unified Kick0 repository?", "The repository contains 45 RefusalGeometry modules (374 zero-sorry theorems across 40 waves and 318 axes) plus 4 zero-import Higgs-Yukawa Core modules, all verified with zero sorry and zero axioms."),
    ("How does 7-scale 128-token causal MERA work?", "Two stacked 7-scale dyadic MERA blocks contract causal lags 1, 2, 4, 8, 16, 32, and 64 via low-rank disentanglers U_mera and CP-rank-32 isometric tree mergers T_tree on S^63."),
    ("How does Uint32Array(1024) Bitset Sparse AdamW work?", "The 2,097,152-float buffer is partitioned into 32,768 blocks of 64 floats tracked by 1,024 32-bit bitset words, updating only active touched blocks in under 200 milliseconds."),
    ("How does IndexedDB persistence work on Android?", "Taught Q&As, web-grounded facts, and modified sparse shard deltas commit asynchronously to ArchAngel17B_MultiverseDB in IndexedDB, surviving app restarts and offline airplane-mode sessions."),
    ("What is Symmetric Lowdin Orthogonalization in FDIE?", "Given raw feature axes V, Lowdin orthogonalization computes U = V (V^T V)^(-1/2), producing an orthonormal control and safe-harbor basis closest in Frobenius norm to V with zero cross-axis leakage."),
    ("How does the 32x64 Hierarchical Gauge-Cluster Softmax accelerate training?", "Each token id in 0..2047 splits via c = tok >>> 6 and k = tok & 63, requiring only 32 coarse + 64 fine = 96 dot products per target token instead of 2,048 (a 21.3x speedup)."),
    ("What is the r_E epistemic abstention watchdog?", "Normalized Shannon entropy r_E = H(p)/ln(2048) measures predictive uncertainty; if r_E > tau_E on an ungrounded query, ArchAngel either triggers live web grounding or abstains cleanly."),
    ("How is ArchAngel-17B-Tablet.apk signed and published?", "GitHub Actions scaffolds an Android SDK 34 project, signs the release APK with both v1 JAR and v2 APK Signature Scheme via keytool/Gradle assembleRelease, and publishes ArchAngel-17B-Tablet.apk to release tag archangel-17b-apk."),
    ("What is unitary gauge Hilbert reduction?", "Absorbing the 3 massless Goldstone modes on the S^3 vacuum manifold ||Phi||^2 = v^2 collapses an M-site scalar lattice Hilbert space from (d^4)^M to d^M without losing physical excitations."),
    ("What is Binary TTN chi = d resonance?", "Lean 4 theorem resonance_ttn_dominates_mps proves that at bond dimension chi = d, a balanced Binary Tree Tensor Network achieves logarithmic causal diameter 2h < 2^h - 1 while saving d^2 parameters over MPS."),
    ("How do I export or import a binary checkpoint?", "Click Export .bin to stream the exact 8,388,608-byte (8.00 MiB) Float32Array(2097152) core buffer to disk, and Import to restore and validate every IEEE-754 float."),
    ("Hello ArchAngel!", "Greetings! I am ArchAngel Multiverse-17B Tablet (8.00 MiB active Higgs-MERA core + 65,536 virtual shards = 17.18B addressable capacity). Ask me anything or use the CORS-Free Web Search bar above to ground live web knowledge into IndexedDB!"),
]

BASE_DIALOGUES: List[Tuple[str, str]] = [
    ("What is ArchAngel Multiverse-17B Tablet?", "ArchAngel Multiverse-17B Tablet is a fullscreen Android SDK 34 and Web workstation combining a 16.00 MiB (4,194,304 Float32, 27-slice, 4-layer, 256-expert) resident causal Higgs-MERA core with 131,072 Product-Key sparse expert shards (34.36B virtual parameters), IndexedDB persistence, and CORS-free live web search."),
    ("How does ArchAngel-17B fit on an Android tablet?", "ArchAngel-17B keeps a 16.00 MiB Float32Array(4194304) active dual-stage core in RAM while paging 131,072 procedural + IndexedDB sparse expert shards (34.36B virtual params)."),
    ("How does CORS-free Google and web search work in the Android APK?", "The Android SDK 34 WebView loads multiverse_17b_tablet.html from file:///android_asset/ with INTERNET, DomStorage, IndexedDB, and allowUniversalAccessFromFileURLs=true, allowing direct cross-origin fetches to Google, DuckDuckGo, and Wikipedia without browser CORS blocks."),
    ("How does the 256x256 Product-Key Multiverse Router work?", "Two 256x256 Product-Key routers (W_pk_256 and W_pk_deep) each score 256 row and 256 column keys in O(512*D) dot products, selecting Top-2 shards out of 131,072 virtual experts across Stages 1 and 2 on every token step."),
    ("Why is the virtual parameter count 34.36 billion?", "Two 256x256 Product-Key lattices address 131,072 virtual expert shards of 262,144 virtual parameters each, totaling 2^35 = 34,359,738,368 virtual parameters with sparse deltas stored in IndexedDB."),
    ("What are the 4 roles in the ArchAngel Byzantine Council?", "Proposer (dual-stage 193-token MERA), Web/LTM Retriever (IndexedDB + live search), 318-Axis Watchdog Critic (r_E entropy & Lowdin refusal-free safe-harbor check), and Safe-Harbor Synthesizer."),
    ("What happens at the v = 0 GeV Higgs symmetric singularity?", "Setting v = 0 GeV shuts down all 64 Yukawa mass channels, collapsing the 32x64 hierarchical gauge-cluster softmax to uniform P(c)=1/32 and P(k|c)=1/64 with exact cross-entropy ln(2048) = 7.6246 nats."),
    ("What is the Standard Model Higgs VEV and boson mass certificate?", "At electroweak VEV v = 246.22 GeV and quartic coupling lambda = 0.129, zero-sorry Lean 4 theorems certify 125 GeV < m_H < 126 GeV and top-quark mass 173 GeV < m_t < 174 GeV."),
    ("How many Lean 4 theorems back the unified Kick0 repository?", "The repository contains 45 RefusalGeometry modules (374 zero-sorry theorems across 40 waves and 318 axes) plus 4 zero-import Higgs-Yukawa Core modules, all verified with zero sorry and zero axioms."),
    ("How does 7-scale 128-token causal MERA work?", "Four stacked 7-scale dyadic MERA blocks contract causal lags up to 64 (Stage 1) and 96 (Stage 2, 193-token light-cone) via low-rank disentanglers and CP-rank-32 isometric tree mergers on S^63."),
    ("How does Uint32Array(2048) Bitset Sparse AdamW work?", "The 4,194,304-float buffer is partitioned into 65,536 blocks of 64 floats tracked by 2,048 32-bit bitset words, updating only active touched blocks directly on the tablet."),
    ("How does IndexedDB persistence work on Android?", "Taught Q&As, web-grounded facts, and modified sparse shard deltas commit asynchronously to ArchAngel17B_MultiverseDB in IndexedDB, surviving app restarts and offline airplane-mode sessions."),
    ("What is Symmetric Lowdin Orthogonalization in FDIE?", "Given raw feature axes V, Lowdin orthogonalization computes U = V (V^T V)^(-1/2), producing an orthonormal control and safe-harbor basis closest in Frobenius norm to V with zero cross-axis leakage."),
    ("How does the 32x64 Hierarchical Gauge-Cluster Softmax accelerate training?", "Each token id in 0..2047 splits via c = tok >>> 6 and k = tok & 63, requiring only 32 coarse + 64 fine = 96 dot products per target token instead of 2,048 (a 21.3x speedup)."),
    ("What is the r_E epistemic abstention watchdog?", "Normalized Shannon entropy r_E = H(p)/ln(2048) measures predictive uncertainty; if r_E > tau_E on an ungrounded query, ArchAngel either triggers live web grounding or abstains cleanly."),
    ("How is ArchAngel-17B-Tablet.apk signed and published?", "GitHub Actions scaffolds an Android SDK 34 project, signs the release APK with both v1 JAR and v2 APK Signature Scheme via keytool/Gradle assembleRelease, and publishes ArchAngel-17B-Tablet.apk to release tag archangel-17b-apk."),
    ("What is unitary gauge Hilbert reduction?", "Absorbing the 3 massless Goldstone modes on the S^3 vacuum manifold ||Phi||^2 = v^2 collapses an M-site scalar lattice Hilbert space from (d^4)^M to d^M without losing physical excitations."),
    ("What is Binary TTN chi = d resonance?", "Lean 4 theorem resonance_ttn_dominates_mps proves that at bond dimension chi = d, a balanced Binary Tree Tensor Network achieves logarithmic causal diameter 2h < 2^h - 1 while saving d^2 parameters over MPS."),
    ("How do I export or import a binary checkpoint?", "Click Export .bin to stream the exact 16,777,216-byte (16.00 MiB) Float32Array(4194304) core buffer to disk, and Import to restore and validate every IEEE-754 float."),
    ("Hello ArchAngel!", "Greetings! I am ArchAngel Multiverse-17B Tablet (16.00 MiB active dual-stage Higgs-MERA core + 131,072 virtual shards = 34.36B addressable capacity). Ask me anything or use the CORS-Free Web Search bar above to ground live web knowledge into IndexedDB!"),
]

PACKS_GENERAL_KNOWLEDGE: List[Tuple[str, str]] = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the speed of light?", "The speed of light in vacuum is exactly c = 299,792,458 meters per second (approximately 3.00 x 10^8 m/s)."),
    ("What is photosynthesis?", "Photosynthesis is the biological process by which plants, algae, and cyanobacteria convert light energy, carbon dioxide (CO2), and water (H2O) into glucose and oxygen (O2)."),
    ("What is DNA?", "Deoxyribonucleic acid (DNA) is a double-helix biopolymer encoding genetic instructions using four nucleotide bases: adenine (A), thymine (T), cytosine (C), and guanine (G)."),
    ("What is the Pythagorean theorem?", "In any Euclidean right triangle with legs a and b and hypotenuse c, a^2 + b^2 = c^2."),
    ("What are Newton's laws of motion?", "1) Inertia: velocity stays constant without net force; 2) F = m * a; 3) Every action force has an equal and opposite reaction force."),
    ("What is the boiling point of water?", "At 1 standard atmosphere (101.325 kPa), pure water boils at 100 degrees Celsius (212 degrees Fahrenheit or 373.15 Kelvin)."),
    ("Who wrote Hamlet?", "William Shakespeare wrote the tragedy Hamlet around 1600."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system, with a mass more than 2.5 times that of all the other planets combined."),
    ("How many continents are there on Earth?", "Earth is conventionally divided into seven continents: Asia, Africa, North America, South America, Antarctica, Europe, and Australia (Oceania)."),
    ("What is HTTP and HTTPS?", "HTTP is the Hypertext Transfer Protocol for web communication, and HTTPS encrypts HTTP traffic over TLS/SSL for confidentiality and integrity."),
]

# Expanded 260+ curated everyday science, natural world, STEM, coding & ArchAngel Q&As.
# Excluded from codec construction so token IDs remain 100% locked to the shared CODEC_SEEDS v2.
EXTENDED_QA_PACK: List[Tuple[str, str]] = [
    ("Hi", "Hello! I am ArchAngel Multiverse-17B. How can I help you learn, code, or explore today?"),
    ("Hello", "Hello! Ready to help with science, math, coding, or exploring ArchAngel Multiverse-17B."),
    ("Hey there", "Hey! I am ArchAngel Multiverse-17B. What would you like to ask or compute?"),
    ("Who are you?", "I am ArchAngel Multiverse-17B Tablet, a dual-stage 27-slice RMS-scaled Higgs-MERA neural assistant with 16.00 MiB (4,194,304 Float32) active weights, 131,072 Product-Key shards (34.36B virtual), IndexedDB memory, and live web grounding."),
    ("What can you do?", "I can answer science, math, programming, and everyday questions, solve arithmetic expressions exactly, search and ground live web pages into IndexedDB, and sync GPU-trained weights."),
    ("How are you?", "Running smoothly inside 16.00 MiB of Float32 memory with all 27 RMS-scaled tensor slices active! How can I help you today?"),
    ("Thank you!", "You are welcome! Let me know what you would like to explore, compute, or train next."),
    ("Thanks!", "Glad to help! Feel free to ask another question anytime."),
    ("Good morning!", "Good morning! ArchAngel Multiverse-17B is online and ready to help."),
    ("Good night!", "Good night! Your IndexedDB memory and synced GPU checkpoint stay saved offline."),
    ("How can I train you on a GPU from my tablet?", "Tap Train on Cloud GPU (Colab) in the header, choose Runtime -> Run all on a free NVIDIA T4 GPU, then download the 16.00 MiB .bin checkpoint or tap Sync GPU to load it directly into IndexedDB."),
    ("How do I run GitHub cloud training from my tablet?", "Open Actions in Kick0/llm-zero-refusal-fdie on GitHub Mobile, select Train ArchAngel-17B Weights, pick a preset and dataset mix, and run it to update the weights branch automatically."),
    # Everyday science & natural world
    ("Why is the sky blue?", "Sunlight contains all visible colors, and Earth's atmosphere scatters shorter blue wavelengths much more strongly than longer red wavelengths via Rayleigh scattering."),
    ("Why are sunsets red?", "At sunset sunlight travels through a much thicker layer of atmosphere, scattering away blue light so longer red and orange wavelengths reach your eyes."),
    ("Why do leaves change color in autumn?", "As daylight shortens in autumn, trees stop making green chlorophyll, revealing yellow, orange, and red pigments underneath."),
    ("Why does ice float on water?", "When water freezes, hydrogen bonds lock molecules into an open hexagonal crystal that is less dense than liquid water, so ice floats."),
    ("How does a battery work?", "A battery converts stored chemical energy into electrical energy via reactions that push electrons from the negative anode through a circuit to the positive cathode."),
    ("How does Wi-Fi work?", "Wi-Fi uses radio waves around 2.4, 5, or 6 GHz to transmit digital packets wirelessly between a router and nearby devices."),
    ("How does Bluetooth work?", "Bluetooth exchanges short-range radio packets around 2.4 GHz using frequency hopping to link phones, headsets, and sensors reliably."),
    ("How does GPS work?", "GPS receivers measure radio signal arrival times from at least four orbiting satellites to triangulate your exact position and time on Earth."),
    ("How do airplanes fly?", "Airplane wings deflect air downward and create lower pressure above than below, generating upward lift that balances gravity while engines provide forward thrust."),
    ("How does a refrigerator cool food?", "A refrigerator circulates refrigerant that absorbs heat while evaporating inside, then compresses and releases that heat outside through condenser coils."),
    ("How does a microwave oven heat food?", "A microwave oven emits electromagnetic waves around 2.45 GHz that make polar water molecules vibrate rapidly, turning wave energy into heat."),
    ("What causes thunder and lightning?", "Storm clouds separate electric charge until air breaks down in a lightning bolt; rapid superheating expands air explosively, creating thunder."),
    ("What causes rainbows?", "Raindrops refract, internally reflect, and disperse sunlight by wavelength, separating white light into a spectrum of colors across the sky."),
    ("Why do stars twinkle?", "Turbulence and shifting temperatures in Earth's atmosphere bend incoming starlight slightly from moment to moment, making point-like stars appear to twinkle."),
    ("Why don't planets twinkle as much as stars?", "Planets appear as tiny disks rather than single points, so atmospheric distortions average out more across their light."),
    ("Why is the ocean salty?", "Rainwater dissolves tiny amounts of mineral salts from rocks and rivers carry them to the ocean, where evaporation leaves the salt behind."),
    ("How do vaccines work?", "Vaccines safely expose the immune system to a harmless piece or blueprint of a pathogen so it builds memory antibodies for rapid future protection."),
    ("What are antibiotics?", "Antibiotics are medicines that kill or stop the growth of bacteria; they do not treat viral infections such as the common cold or flu."),
    ("What is mitochondria?", "Mitochondria are cell organelles that convert nutrients and oxygen into ATP through cellular respiration, powering most cellular tasks."),
    ("How does the human heart pump blood?", "Four muscular heart chambers contract rhythmically in two loops: the right side pumps blood to the lungs for oxygen, and the left side pumps oxygen-rich blood to the body."),
    ("How do lungs work?", "When you inhale, air fills tiny sacs called alveoli where oxygen diffuses into red blood cells and carbon dioxide diffuses out to be exhaled."),
    ("How do muscles move bones?", "Skeletal muscles pull on bones via tendons when muscle fibers slide past each other in response to electrical nerve signals."),
    ("Why do we sleep?", "Sleep lets the brain consolidate memories, clear metabolic waste, regulate hormones, and repair tissues across the body."),
    ("How does a magnet work?", "Aligned magnetic moments of spinning electrons inside ferromagnetic materials like iron combine to produce a net magnetic field with north and south poles."),
    ("How does a compass work?", "A compass needle is a lightweight magnet that rotates freely to align with Earth's magnetic field lines, pointing toward magnetic north."),
    ("How does sound travel?", "Sound travels as longitudinal pressure waves compressing and expanding a medium such as air, water, or solid metal."),
    ("Why is lightning seen before thunder is heard?", "Light travels about 300,000 kilometers per second, whereas sound travels only about 343 meters per second in room-temperature air."),
    ("How do solar panels work?", "Solar panels use photovoltaic silicon cells where incoming photons knock electrons free to generate direct electrical current."),
    ("How does a wind turbine generate electricity?", "Moving air spins aerodynamic blades connected to a generator, rotating magnets past copper coils to induce electric current."),
    ("How does a transformer in power lines work?", "An AC electrical transformer transfers energy between two wire coils via a shared magnetic core, stepping voltage up for efficient transmission or down for home safety."),
    ("How does a camera lens focus light?", "A curved glass lens bends diverging light rays so they converge sharply onto the camera sensor to form a crisp image."),
    ("How does a mirror reflect an image?", "A smooth metallic backing reflects incoming light rays symmetrically at equal angles of incidence and reflection, preserving the scene's geometry."),
    ("Why do metals feel colder than wood?", "Metals conduct heat away from your warm skin much faster than wood, so they feel colder even when both are at the exact same room temperature."),
    ("Why do onions make you cry?", "Cutting an onion releases volatile sulfur compounds that react with moisture in your eyes to form mild sulfuric acid, triggering tears."),
    ("Why do we yawn?", "Yawning stretches jaw muscles, increases heart rate slightly, and may help regulate brain temperature and alertness during fatigue or boredom."),
    ("Why does bread rise?", "Yeast ferments sugars into carbon dioxide gas bubbles trapped inside stretchy gluten networks, expanding the dough when baked."),
    ("Why does metal rust?", "Rusting is oxidation: iron reacts slowly with oxygen and water to form reddish-brown hydrated iron oxide."),
    ("How does soap clean grease?", "Soap molecules have a water-loving head and a fat-loving tail, trapping oily grime inside tiny micelles that rinse cleanly away in water."),
    ("How does a thermos keep drinks hot or cold?", "A thermos surrounds its inner flask with a vacuum gap and reflective walls, blocking heat loss by conduction, convection, and radiation."),
    ("What causes earthquakes?", "Earthquakes occur when tectonic plates grind past one another, building elastic stress until rock fractures suddenly and releases seismic waves."),
    ("What causes volcanoes?", "Magma formed by heat, pressure changes, or water inside Earth's mantle rises through weak spots in the crust and erupts as lava, ash, and gas."),
    ("What is the greenhouse effect?", "Atmospheric gases like CO2, methane, and water vapor absorb and re-emit infrared heat from Earth's surface, warming the planet."),
    ("What is the ozone layer?", "The stratospheric ozone layer absorbs most harmful ultraviolet (UV-B and UV-C) sunlight before it reaches Earth's surface."),
    ("Why is the Moon only bright on one side?", "Half the Moon is always lit by the Sun; phases occur because we view different fractions of that sunlit half as the Moon orbits Earth."),
    ("What causes a solar eclipse?", "A solar eclipse happens when the Moon passes directly between Earth and the Sun, casting its shadow onto part of Earth's surface."),
    ("What causes a lunar eclipse?", "A lunar eclipse happens when Earth passes directly between the Sun and the Moon, casting Earth's shadow across the full Moon."),
    ("What is a comet?", "A comet is an icy small solar system body that warms near the Sun, releasing gas and dust into a glowing coma and sweeping tail."),
    ("What is an asteroid?", "An asteroid is a rocky or metallic body orbiting the Sun, mostly located in the asteroid belt between Mars and Jupiter."),
    ("What is a shooting star?", "A shooting star is a meteor—a tiny grain of space rock or dust burning brightly from friction and compression as it enters Earth's atmosphere."),
    # AI, ML & Computing
    ("What is machine learning?", "Machine learning trains parameterized mathematical models from data to recognize patterns, predict outcomes, and generalize to unseen inputs by minimizing a loss function."),
    ("What is deep learning?", "Deep learning uses multi-layer neural networks trained end-to-end with backpropagation and gradient descent (such as AdamW) to learn hierarchical representations directly from raw data."),
    ("What is backpropagation?", "Backpropagation applies the chain rule of calculus backward through a computation graph to compute exact gradients of a scalar loss with respect to every trainable parameter."),
    ("What is AdamW?", "AdamW is an adaptive gradient optimizer combining momentum (first moment) and RMS scaling (second moment) with decoupled weight decay for stable neural network training."),
    ("What is cross-entropy loss?", "Cross-entropy loss measures -log P(target) between the true label and a model's predicted probability distribution; lower cross-entropy means higher assigned likelihood to the right token."),
    ("What is perplexity?", "Perplexity is exp(cross-entropy loss), representing the effective branching factor or number of equally likely candidate tokens a language model chooses among at each step."),
    ("What is a transformer?", "A transformer is a sequence architecture built on multi-head self-attention, positional encodings such as RoPE, SwiGLU feed-forward networks, residual connections, and normalization."),
    ("What is RMSNorm?", "RMSNorm rescales a vector by its root-mean-square magnitude times a learned gain vector gamma, stabilizing deep residual network activations without subtracting the mean."),
    ("What is SwiGLU?", "SwiGLU is a gated feed-forward activation defined as (SiLU(x W_g) * (x W_u)) W_d, which improves gradient flow and expressive capacity over plain ReLU MLPs."),
    ("What is RoPE?", "Rotary Position Embedding (RoPE) rotates query and key vector pairs by position-dependent angles so dot products encode relative token distances naturally."),
    ("What is KV caching?", "KV caching stores previously computed attention key and value vectors so autoregressive generation only computes the newest token at each step instead of re-encoding the entire prompt."),
    ("What is Mixture of Experts?", "Mixture of Experts (MoE) routes each token to only a small top-k subset of specialized feed-forward experts, increasing parameter capacity while keeping active compute sub-linear."),
    ("What is Product-Key Memory?", "Product-Key Memory factors a huge routing table of size K^2 into two K-entry sub-key lookups, reducing exact top-k shard search from O(K^2) to O(K)."),
    ("What is Min-P sampling?", "Min-P sampling keeps only tokens whose probability is at least p times the top token's probability, cutting off low-quality tail noise while preserving creativity."),
    ("What is a GPU?", "A Graphics Processing Unit (GPU) executes thousands of parallel floating-point matrix and tensor operations simultaneously, dramatically accelerating neural network training and inference."),
    ("What is CUDA?", "CUDA is NVIDIA's parallel computing platform and runtime enabling PyTorch and deep learning kernels to execute tensor math directly on NVIDIA GPU cores."),
    ("What is WebGPU?", "WebGPU is a modern browser graphics and compute API exposing WGSL compute shaders directly to web apps for hardware-accelerated tensor math on tablets, phones, and laptops."),
    ("What is gradient clipping?", "Gradient clipping rescales gradients whenever their global L2 norm exceeds a threshold (for example 1.0), preventing exploding gradients and stabilizing optimization."),
    ("What is cosine learning rate decay?", "Cosine learning rate decay smoothly lowers the learning rate along a half-cosine curve after warmup, letting models explore early and settle into flat minima late in training."),
    ("What is learning rate warmup?", "Warmup ramps the learning rate gradually from near zero to the peak value over early steps so adaptive optimizer moments stabilize before large weight updates occur."),
    ("What is overfitting?", "Overfitting occurs when a model memorizes training examples instead of learning general rules, causing training loss to fall while validation loss on unseen data rises."),
    ("What is underfitting?", "Underfitting happens when a model lacks capacity or training steps to capture underlying patterns, leaving both training loss and validation loss high."),
    ("What is regularization?", "Regularization methods such as weight decay, dropout, data augmentation, and label smoothing constrain model complexity to improve generalization on unseen inputs."),
    ("What is weight decay?", "Weight decay multiplies parameters slightly toward zero on each step, discouraging extreme weights and improving generalization on unseen data."),
    ("What is quantization?", "Quantization compresses floating-point neural weights into lower-bit representations like INT8 or FP16 to reduce RAM footprint and accelerate inference."),
    ("What is a neural embedding?", "An embedding maps discrete symbols like tokens or words into dense continuous vectors so semantically related items sit near one another in vector space."),
    ("What is tokenization?", "Tokenization splits raw text into discrete integers (bytes, subwords, or characters) that a neural network maps into vector embeddings."),
    ("What is attention in neural networks?", "Scaled dot-product attention computes relevance scores between query and key vectors, normalizes them with softmax, and produces a weighted average of value vectors."),
    ("What is supervised learning?", "Supervised learning trains a model on labeled input-target pairs so it learns to predict accurate outputs on new unseen inputs."),
    ("What is unsupervised learning?", "Unsupervised learning discovers hidden structure such as clusters, embeddings, or density models directly from unlabeled data."),
    ("What is reinforcement learning?", "Reinforcement learning trains an agent to choose actions inside an environment to maximize cumulative scalar reward over time."),
    ("What is floating-point precision FP32 vs FP16?", "FP32 uses 32 bits per number for wide range and high numerical accuracy, while FP16/BF16 use 16 bits to double throughput and halve memory on modern GPUs."),
    ("What is Python?", "Python is a high-level, readable, dynamically typed programming language widely used for machine learning, scientific computing, automation, and web backends."),
    ("What is JavaScript?", "JavaScript is the native scripting language of web browsers, powering interactive UIs, TypedArray numeric kernels, IndexedDB storage, Fetch networking, and WebGPU compute."),
    ("What is PyTorch?", "PyTorch is an open-source deep learning framework providing GPU-accelerated tensors, automatic differentiation (autograd), neural modules, and mixed-precision training."),
    ("What is NumPy?", "NumPy provides fast multi-dimensional arrays and vectorized linear algebra routines in Python backed by compiled C and BLAS kernels."),
    ("What is Lean 4?", "Lean 4 is an interactive theorem prover and functional programming language whose small trusted kernel mechanically checks mathematical proofs for zero unverified gaps."),
    ("What is Git?", "Git is a distributed version control system that tracks snapshots of source code, supports branching and merging, and collaborates cleanly through platforms like GitHub."),
    ("What is GitHub Actions?", "GitHub Actions automates CI/CD workflows—such as running tests, compiling Lean proofs, training models, and building Android APKs—whenever code changes or a user triggers dispatch."),
    ("What is JSON?", "JSON (JavaScript Object Notation) is a lightweight, human-readable text format for structured key-value objects, arrays, strings, numbers, booleans, and null."),
    ("What is Parquet?", "Apache Parquet is a compact columnar binary file format widely used on Hugging Face and analytics pipelines for fast, compressed dataset loading."),
    ("What is an API?", "An Application Programming Interface (API) defines a structured contract allowing software components or services to request data and invoke functionality reliably."),
    ("What is REST?", "REST (Representational State Transfer) is a stateless web API style using standard HTTP verbs like GET, POST, PUT, and DELETE over resource URLs."),
    ("What is IndexedDB?", "IndexedDB is a transactional, asynchronous database built into browsers and Android WebView for storing large binary TypedArrays, objects, and offline datasets persistently."),
    ("What is CORS?", "Cross-Origin Resource Sharing (CORS) is a browser security mechanism controlling whether scripts on one origin may read HTTP responses fetched from another origin."),
    ("What is big-O notation?", "Big-O notation describes the asymptotic upper bound of an algorithm's time or memory growth as input size n increases, ignoring constant factors."),
    ("What is a binary search?", "Binary search finds a target in a sorted array in O(log n) time by repeatedly comparing against the middle element and discarding half the search range."),
    ("What is a hash table?", "A hash table maps keys to bucket indices using a hash function, enabling average O(1) lookup, insertion, and deletion."),
    ("What is recursion?", "Recursion solves a problem by calling a function on smaller subproblems until reaching a base case that terminates the chain."),
    ("What is debugging?", "Debugging systematically isolates, reproduces, inspects, and fixes the root cause of unexpected program behavior, then verifies the fix with tests."),
    ("What is a database index?", "A database index builds a fast lookup structure such as a B-tree or hash map on table columns so queries avoid scanning every row."),
    ("What is multithreading?", "Multithreading runs multiple execution threads concurrently inside a process, overlapping I/O waits or distributing work across CPU cores."),
    ("What is the difference between RAM and storage?", "RAM holds active volatile working data for ultra-fast CPU/GPU access, while storage (SSD/flash/IndexedDB) persists data durably across power cycles."),
    ("What is an operating system?", "An operating system manages hardware resources (CPU, memory, storage, networking), schedules processes, and provides safe abstractions for applications."),
    ("What is Android WebView?", "Android WebView embeds a Chromium rendering engine inside a native Android app, letting HTML/JS apps run fullscreen with native Java bridges and offline assets."),
    ("What is an APK?", "An Android Package Kit (APK) bundles compiled code, resources, assets, manifest, and cryptographic signatures for installation on Android phones and tablets."),
    ("What is encryption?", "Encryption transforms readable plaintext into ciphertext using cryptographic keys so only authorized parties with the key can recover the original message."),
    ("What is SHA-256?", "SHA-256 is a cryptographic hash function that maps arbitrary binary input to a fixed 256-bit (64 hex character) digest used for integrity verification."),
    ("What is open source software?", "Open source software publishes its source code under a license allowing anyone to inspect, modify, redistribute, and build collaboratively on the project."),
    ("What is DNS?", "The Domain Name System (DNS) translates human-readable domain names like github.com into numeric IP addresses used to route internet traffic."),
    ("What is TCP vs UDP?", "TCP provides reliable, ordered, connection-oriented byte streams with retransmissions, while UDP sends lightweight low-latency datagrams without delivery guarantees."),
    # Physics, Math, Chem, Bio, Earth, History & Geography
    ("What is E = mc^2?", "Einstein's mass-energy equivalence states that rest energy E equals mass m times the speed of light squared c^2, showing mass and energy are interconvertible."),
    ("What is quantum mechanics?", "Quantum mechanics describes nature at atomic and subatomic scales where states live in Hilbert spaces, observables are operators, and measurement outcomes follow probability amplitudes."),
    ("What is the Higgs boson?", "The Higgs boson is the scalar excitation of the electroweak Higgs field (mass about 125.1 GeV) whose vacuum expectation value gives mass to W/Z bosons and fundamental fermions."),
    ("What is a tensor?", "A tensor is a multi-dimensional array of numbers (generalizing scalars, vectors, and matrices) that transforms consistently under linear basis changes."),
    ("What is a vector?", "A vector is an ordered tuple of numbers representing a quantity with both magnitude and direction inside a vector space."),
    ("What is a matrix?", "A matrix is a rectangular 2D grid of numbers representing a linear transformation between vector spaces."),
    ("What is an eigenvalue?", "An eigenvalue lambda of a square matrix A satisfies A v = lambda v for a nonzero eigenvector v, measuring how A stretches along that invariant direction."),
    ("What is entropy in information theory?", "Shannon entropy H(p) = -sum p_i log p_i quantifies average surprise or uncertainty in a discrete probability distribution, peaking at log(V) for uniform noise."),
    ("What is Bayes' theorem?", "Bayes' theorem P(A|B) = P(B|A) P(A) / P(B) updates the probability of hypothesis A after observing evidence B."),
    ("What is a normal distribution?", "The normal (Gaussian) distribution is a symmetric bell-shaped probability curve parameterized by its mean and variance."),
    ("What is standard deviation?", "Standard deviation is the square root of variance, measuring the typical spread of values around the mean in the same units as the data."),
    ("What is the derivative of x^2?", "By the power rule, the derivative of f(x) = x^2 with respect to x is f'(x) = 2x."),
    ("What is the derivative of sin(x)?", "The derivative of sin(x) with respect to x is cos(x)."),
    ("What is the integral of 2x?", "The indefinite integral of 2x with respect to x is x^2 + C, where C is the constant of integration."),
    ("What is a prime number?", "A prime number is an integer greater than 1 with exactly two positive divisors: 1 and itself (such as 2, 3, 5, 7, 11, and 13)."),
    ("What is pi?", "Pi is the irrational mathematical constant equal to the ratio of a circle's circumference to its diameter, approximately 3.14159265359."),
    ("What is Euler's identity?", "Euler's identity e^(i*pi) + 1 = 0 links five fundamental mathematical constants: e, i, pi, 1, and 0."),
    ("What is the quadratic formula?", "For ax^2 + bx + c = 0 with a != 0, the roots are x = (-b +/- sqrt(b^2 - 4ac)) / (2a)."),
    ("What is gravity?", "Gravity is the fundamental attraction between masses and energy; Newton modeled it as F = G*m1*m2/r^2, and Einstein described it geometrically as spacetime curvature."),
    ("What is Ohm's law?", "Ohm's law relates voltage V, current I, and electrical resistance R in linear conductors as V = I * R."),
    ("What is kinetic energy?", "Classical kinetic energy of an object of mass m moving at velocity v is KE = (1/2) m v^2."),
    ("What is momentum?", "Linear momentum is p = m * v, a conserved vector quantity in isolated systems with no net external force."),
    ("What is thermodynamics?", "Thermodynamics governs heat, work, and energy: the first law conserves energy, and the second law states total entropy in an isolated system never decreases."),
    ("What is a superconductor?", "A superconductor conducts electricity with zero DC resistance and expels magnetic fields (the Meissner effect) below a critical temperature."),
    ("What is a black hole?", "A black hole is a region of spacetime where gravity is so intense that nothing—not even light—can escape past its event horizon."),
    ("What is nuclear fusion?", "Nuclear fusion combines light atomic nuclei such as hydrogen into heavier nuclei like helium, releasing enormous energy that powers stars including the Sun."),
    ("What is nuclear fission?", "Nuclear fission splits a heavy atomic nucleus such as uranium-235 into smaller nuclei, releasing energy and neutrons used in nuclear power reactors."),
    ("What is evolution by natural selection?", "Evolution by natural selection occurs when heritable genetic variations affect survival and reproduction, gradually increasing advantageous traits across generations."),
    ("What is a cell?", "A cell is the basic structural and functional unit of life, enclosed by a membrane and containing genetic material and molecular machinery to metabolize and divide."),
    ("What is RNA?", "Ribonucleic acid (RNA) is a single-stranded nucleic acid that carries genetic messages (mRNA), builds proteins (rRNA), and transports amino acids (tRNA)."),
    ("What is a protein?", "Proteins are folded chains of amino acids encoded by genes that act as enzymes, structural fibers, signaling receptors, and cellular machines."),
    ("What is ATP?", "Adenosine triphosphate (ATP) is the primary energy currency molecule of cells, releasing usable energy when hydrolyzed to ADP and phosphate."),
    ("What is osmosis?", "Osmosis is the passive movement of solvent molecules such as water across a semipermeable membrane toward higher solute concentration."),
    ("What is the periodic table?", "The periodic table organizes chemical elements by atomic number (proton count) and electron configuration so elements in the same column share chemical properties."),
    ("What is an atom?", "An atom consists of a dense positively charged nucleus (protons and neutrons) surrounded by negatively charged electrons occupying quantized orbitals."),
    ("What is water made of?", "Each water molecule (H2O) consists of two hydrogen atoms covalently bonded to one oxygen atom in a bent polar geometry with a 104.5-degree angle."),
    ("What is pH?", "pH measures acidity or alkalinity on a logarithmic scale from 0 to 14, where pH = -log10([H+]), 7 is neutral, below 7 is acidic, and above 7 is basic."),
    ("What is a covalent bond?", "A covalent bond forms when two atoms share one or more pairs of electrons to reach a more stable lower-energy configuration."),
    ("What is an ionic bond?", "An ionic bond forms through electrostatic attraction between oppositely charged ions after one atom transfers electrons to another."),
    ("What is the solar system?", "The solar system consists of the Sun and all gravitationally bound bodies orbiting it, including eight planets, dwarf planets, moons, asteroids, and comets."),
    ("What is the Milky Way?", "The Milky Way is our barred spiral galaxy containing roughly 100 to 400 billion stars and spanning about 100,000 light-years in diameter."),
    ("What is a light-year?", "A light-year is the distance light travels in vacuum during one Julian year, roughly 9.461 trillion kilometers (5.879 trillion miles)."),
    ("What causes the seasons on Earth?", "Earth's seasons result from its 23.4-degree axial tilt during its yearly solar orbit: the hemisphere tilted sunward receives direct sunlight and longer summer days, while the opposite hemisphere gets angled light and shorter winter days."),
    ("What causes tides on Earth?", "Ocean tides are driven primarily by the gravitational pull gradient of the Moon (and secondarily the Sun) as Earth rotates beneath the tidal bulges."),
    ("What is the water cycle?", "The water cycle continuously moves water through evaporation, condensation into clouds, precipitation as rain or snow, runoff, and infiltration."),
    ("What is climate vs weather?", "Weather describes short-term atmospheric conditions over hours to days, whereas climate describes long-term statistical averages over decades."),
    ("What is the capital of the United States?", "The capital of the United States is Washington, D.C."),
    ("What is the capital of the United Kingdom?", "The capital of the United Kingdom is London."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasilia."),
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("What is the capital of China?", "The capital of China is Beijing."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest and deepest ocean on Earth, covering about one-third of the planet's surface."),
    ("What is the tallest mountain on Earth?", "Mount Everest in the Himalayas is Earth's tallest mountain above sea level at approximately 8,848.86 meters (29,031.7 feet)."),
    ("What is the longest river on Earth?", "The Nile (about 6,650 km) and the Amazon (about 6,400-6,992 km depending on source definition) are Earth's two longest rivers."),
    ("Who invented the World Wide Web?", "Tim Berners-Lee invented the World Wide Web in 1989 at CERN, creating HTTP, HTML, and the first web browser and server."),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928, launching the modern era of life-saving antibiotics."),
    ("Who developed the theory of relativity?", "Albert Einstein published Special Relativity in 1905 and General Relativity in 1915."),
    ("Who was Ada Lovelace?", "Ada Lovelace wrote the first published algorithm intended for Charles Babbage's Analytical Engine in 1843, earning recognition as a pioneer of computing."),
    ("Who was Alan Turing?", "Alan Turing formalized computation via the Turing machine, helped break the Enigma cipher, and laid foundational ideas for artificial intelligence."),
    ("What is the Renaissance?", "The Renaissance was a cultural, artistic, and scientific rebirth in Europe from the 14th to 17th centuries reviving classical learning and empirical inquiry."),
    ("What is democracy?", "Democracy is a system of governance in which political authority rests with the people, exercised directly or through elected representatives under the rule of law."),
    ("What is supply and demand?", "In economics, prices tend to rise when demand exceeds supply and fall when supply exceeds demand, moving markets toward equilibrium."),
    ("What is compound interest?", "Compound interest earns interest on both the initial principal and previously accumulated interest, growing exponentially over time."),
    ("What is the scientific method?", "The scientific method iterates through observation, testable hypothesis, controlled experiment, data analysis, peer review, and reproducible revision."),
    ("How do I solve a tough problem?", "Break the problem into small verifiable steps, identify assumptions and constraints, prototype the simplest working version first, test against real data, and iterate."),
    ("How do I learn coding effectively?", "Start with small real projects, read error messages carefully, practice writing and running code daily, test your assumptions, and gradually tackle harder problems."),
    ("How do I stay productive?", "Pick one clear priority at a time, break big tasks into 25-minute focused blocks, remove distractions, take short breaks, and track finished outputs."),
    ("Tell me a fun science fact.", "Neutron stars are so dense that a single teaspoon of neutron star matter would weigh around a billion metric tons on Earth."),
    ("Tell me a quick joke.", "Why do programmers prefer dark mode? Because light attracts bugs."),
]

# Placeholder replaced with exact shared 1,220-seed Codec v2 list identical to HTML JS
CODEC_SEEDS: List[str] = [" the", " and", " of", " to", " in", " is", " for", " on", " with", " as", " by", " at", " from", " that", " ArchAngel", " Multiverse", " 17B", " Tablet", " Android", " WebView", " IndexedDB", " DomStorage", " CORS", " Google", " Wikipedia", " DuckDuckGo", " Higgs", " Yukawa", " MERA", " Lean", " Watchdog", " Float32Array", " Product-Key", " Softmax", " Sparse", " AdamW", " GeV", " Lowdin", " Safe-Harbor", " shard", " shards", " virtual", " parameters", " tensor", " quantum", " symmetry", " vacuum", " entropy", "ing", "tion", "ment", "ness", "able", "ible", "al", "er", "or", "ed", "es", "ly", "ity", "ive", "ous", "00", "01", "12", "16", "17", "24", "32", "34", "48", "64", "128", "246", "256", "512", "1024", "2048", "Q: ", "\nA: ", "\nQ: ", "A: ", ". ", ", ", ": ", "; ", "? ", "! ", " - ", " -> ", " = ", " (", ") ", " a", " an", " are", " was", " were", " be", " been", " being", " have", " has", " had", " do", " does", " did", " will", " would", " could", " should", " may", " might", " must", " can", " not", " no", " yes", " this", " these", " those", " it", " its", " they", " them", " their", " we", " our", " us", " you", " your", " I", " me", " my", " he", " him", " his", " she", " her", " who", " whom", " whose", " what", " which", " where", " when", " why", " how", " all", " any", " some", " many", " much", " more", " most", " less", " least", " few", " other", " another", " each", " every", " both", " either", " neither", " such", " only", " also", " very", " just", " than", " then", " there", " here", " now", " well", " about", " above", " across", " after", " again", " against", " along", " among", " around", " because", " before", " behind", " below", " between", " beyond", " during", " except", " inside", " into", " like", " near", " off", " out", " over", " since", " through", " toward", " under", " until", " upon", " while", " within", " without", " however", " therefore", " although", " though", " whether", " rather", " instead", " example", " examples", " first", " second", " third", " next", " last", " final", " new", " old", " good", " great", " best", " better", " bad", " big", " small", " large", " long", " short", " high", " low", " fast", " slow", " hot", " cold", " warm", " cool", " light", " dark", " bright", " hard", " soft", " strong", " weak", " full", " empty", " true", " false", " real", " right", " wrong", " same", " different", " common", " main", " important", " simple", " complex", " easy", " difficult", " possible", " likely", " clear", " open", " close", " free", " natural", " general", " specific", " known", " called", " used", " using", " use", " make", " makes", " made", " making", " take", " takes", " took", " give", " gives", " gave", " get", " gets", " got", " go", " goes", " went", " come", " came", " see", " seen", " look", " find", " found", " know", " think", " feel", " become", " becomes", " work", " works", " working", " help", " helps", " need", " needs", " want", " keep", " keeps", " let", " begin", " start", " stop", " end", " run", " runs", " move", " moves", " moving", " play", " live", " turn", " show", " shows", " mean", " means", " follow", " change", " changes", " create", " creates", " build", " built", " learn", " learning", " read", " write", " tell", " ask", " answer", " explain", " describe", " include", " includes", " including", " cause", " causes", " caused", " form", " forms", " produce", " produces", " allow", " allows", " require", " requires", " provide", " provides", " contain", " contains", " measure", " measures", " increase", " increases", " decrease", " decreases", " reduce", " reduces", " improve", " improves", " convert", " converts", " store", " stores", " stored", " transfer", " control", " controls", " connect", " connects", " pass", " passes", " reflect", " reflects", " absorb", " absorbs", " flow", " flows", " grow", " grows", " break", " breaks", " fall", " falls", " rise", " rises", " hold", " holds", " push", " pull", " travel", " travels", " orbit", " orbits", " rotate", " rotates", " vibrate", " act", " acts", " happen", " happens", " occur", " occurs", " depend", " depends", " remain", " remains", " exist", " exists", " seem", " appear", " carry", " carries", " reach", " support", " represent", " represents", " combine", " combines", " separate", " divides", " divide", " determine", " time", " year", " years", " day", " days", " night", " hour", " hours", " minute", " minutes", " way", " part", " parts", " place", " world", " life", " hand", " eyes", " body", " head", " heart", " brain", " blood", " bone", " bones", " skin", " air", " wind", " rain", " snow", " cloud", " clouds", " sky", " blue", " red", " green", " yellow", " orange", " purple", " white", " black", " color", " colors", " sun", " sunlight", " moon", " star", " stars", " Earth", " planet", " planets", " solar", " space", " universe", " galaxy", " ocean", " oceans", " sea", " river", " lake", " water", " ice", " steam", " fire", " heat", " ground", " rock", " rocks", " soil", " mountain", " tree", " trees", " leaf", " leaves", " plant", " plants", " flower", " food", " fruit", " seed", " animal", " animals", " human", " humans", " people", " person", " man", " woman", " child", " name", " city", " country", " capital", " state", " region", " area", " surface", " home", " house", " room", " door", " book", " story", " word", " words", " text", " line", " number", " numbers", " value", " values", " point", " points", " level", " levels", " rate", " speed", " size", " amount", " total", " average", " side", " back", " front", " top", " bottom", " center", " edge", " step", " steps", " order", " list", " type", " types", " kind", " group", " set", " pair", " case", " fact", " idea", " reason", " result", " effect", " power", " force", " forces", " energy", " mass", " weight", " matter", " one", " two", " three", " four", " five", " six", " seven", " eight", " nine", " ten", " hundred", " thousand", " million", " billion", " percent", " half", " zero", " single", " double", " whole", " thing", " things", " problem", " solution", " question", " system", " systems", " process", " method", " history", " language", " music", " art", " school", " game", " money", " price", " cost", " market", " law", " laws", " rule", " rules", " war", " king", " queen", " president", " nation", " culture", " early", " late", " today", " tomorrow", " spring", " summer", " autumn", " winter", " season", " seasons", " science", " scientific", " physics", " chemistry", " biology", " nature", " theory", " experiment", " research", " study", " model", " models", " data", " test", " tests", " evidence", " atom", " atoms", " atomic", " electron", " electrons", " proton", " protons", " neutron", " neutrons", " nucleus", " particle", " particles", " molecule", " molecules", " chemical", " element", " elements", " carbon", " oxygen", " hydrogen", " nitrogen", " iron", " gold", " copper", " salt", " acid", " base", " gas", " gases", " liquid", " solid", " plasma", " density", " pressure", " volume", " temperature", " degrees", " Celsius", " Kelvin", " boiling", " freezing", " melting", " thermal", " kinetic", " potential", " wave", " waves", " wavelength", " wavelengths", " frequency", " spectrum", " scatter", " scatters", " scattering", " Rayleigh", " refraction", " reflection", " diffraction", " photon", " photons", " optic", " electric", " electrical", " electricity", " voltage", " current", " resistance", " circuit", " charge", " battery", " batteries", " cathode", " anode", " magnet", " magnetic", " field", " fields", " gravity", " gravitational", " motion", " velocity", " acceleration", " momentum", " inertia", " friction", " drag", " lift", " wing", " wings", " thrust", " airplane", " flight", " sound", " sonic", " thunder", " lightning", " storm", " weather", " climate", " atmosphere", " atmospheric", " layer", " ozone", " greenhouse", " tide", " tides", " orbital", " eclipse", " comet", " asteroid", " black hole", " fusion", " radiation", " radio", " nuclear", " relativity", " spacetime", " boson", " quark", " cell", " cells", " cellular", " DNA", " RNA", " gene", " genes", " genetic", " protein", " proteins", " enzyme", " enzymes", " membrane", " mitochondria", " ATP", " glucose", " photosynthesis", " chlorophyll", " pigment", " respiration", " artery", " vein", " muscle", " organ", " tissue", " bacteria", " virus", " immune", " vaccine", " vaccines", " antibody", " antibodies", " disease", " health", " neuron", " neurons", " nerve", " evolution", " species", " ecosystem", " fossil", " earthquake", " volcano", " plate", " tectonic", " mineral", " crystal", " cycle", " vapor", " condensation", " evaporation", " freeze", " float", " floats", " sink", " bond", " bonds", " covalent", " ionic", " metal", " reaction", " reactions", " catalyst", " oxidation", " reduction", " equilibrium", " isotope", " pH", " scale", " unit", " units", " meter", " meters", " seconds", " gram", " kilogram", " joule", " watt", " volt", " ohm", " math", " mathematics", " equation", " equations", " formula", " solve", " calculate", " compute", " sum", " difference", " product", " ratio", " fraction", " decimal", " square", " root", " cube", " circle", " triangle", " angle", " radius", " curve", " graph", " slope", " derivative", " integral", " matrix", " vector", " vectors", " scalar", " linear", " algebra", " probability", " random", " distribution", " variance", " error", " loss", " function", " functions", " variable", " variables", " algorithm", " algorithms", " code", " coding", " program", " programming", " software", " hardware", " computer", " computers", " machine", " neural", " network", " networks", " layers", " weights", " bias", " gradient", " gradients", " training", " train", " trained", " token", " tokens", " embedding", " attention", " transformer", " sequence", " context", " prompt", " output", " input", " memory", " cache", " storage", " disk", " RAM", " CPU", " GPU", " CUDA", " PyTorch", " Python", " JavaScript", " HTML", " CSS", " JSON", " API", " HTTP", " HTTPS", " server", " client", " browser", " web", " Wi-Fi", " signal", " signals", " packet", " database", " file", " files", " folder", " Git", " GitHub", " branch", " commit", " release", " workflow", " bug", " fix", " key", " keys", " hash", " security", " encrypt", " encrypted", " password", " online", " offline", " mobile", " phone", " tablet", " app", " screen", " button", " click", " tap", " search", " download", " upload", " save", " load", " sync", " update", " version", " faster", " bit", " byte", " bytes", " MiB", " GiB", " kernel", " shader", " WebGPU", " Colab", " notebook", " dataset", " batch", " epoch", " learning rate", " optimizer", " Adam", " dropout", " norm", " softmax", " cosine", " decay", " warmup", " clipping", " perplexity", " accuracy", " validation", " overfitting", " generalization", " MoE", " expert", " experts", " router", " RoPE", " SwiGLU", "The", "A", "An", "In", "On", "At", "To", "For", "By", "From", "With", "When", "Why", "How", "What", "Who", "Where", "Which", "If", "As", "It", "They", "We", "You", "I", "This", "That", "These", "Those", "There", "Here", "Yes", "No", "First", "Second", "Third", "However", "Because", "Since", "While", "During", "After", "Before", "Although", "Unlike", "Like", "Each", "Every", "All", "Some", "Many", "Most", "Both", "Earth", "Water", "Light", "Air", "Heat", "Energy", "Sound", "Plants", "Animals", "Humans", "Cells", "Atoms", "Electrons", "Photons", "Gravity", "Python", "JavaScript", "PyTorch", "Machine", "Deep", "Neural", "Attention", "Transformers", "Bluetooth", "Wi-Fi", "GPS", "Solar", " hello", " Hello", " hi", " Hi", " hey", " Hey", " thanks", " Thanks", " thank", " Thank", " please", " sorry", " sure", " happy", " glad", " ready", " welcome", " morning", " afternoon", " evening", " friend", " simply", " basically", " actually", " really", " usually", " often", " sometimes", " always", " never", " mainly", " mostly", " primarily", " especially", " directly", " quickly", " easily", " safely", " cleanly", " exactly", " roughly", " approximately", " nearly", " almost", " completely", " fully", " partly", " slightly", " strongly", "ation", "ition", "sion", "ence", "ance", "ities", "ical", "ize", "ise", "ism", "ist", "ship", "hood", "less", "ful", "ward", "wise", "like", "out", "pre", "pro", "sub", "super", "inter", "trans", "multi", "non", "un", "re", "de", "dis", "mis", "over", "under", " anti", " micro", " macro", " auto", " bio", " geo", " thermo", " electro", " photo", " hydro", " aero", " neuro", " cyber", " nano", "ies", "ing ", "ed "]

STOP_WORDS = {
    "what", "is", "the", "a", "an", "in", "of", "to", "for", "on", "at", "by",
    "do", "does", "how", "why", "are", "can", "you",
}

PRESETS: Dict[str, Dict[str, object]] = {
    "quick_3min": {"steps": 600, "batch_size": 28, "lr": 7e-3, "max_online_pairs": 12000, "max_seq_len": 128},
    "balanced_10min": {"steps": 1200, "batch_size": 32, "lr": 6e-3, "max_online_pairs": 60000, "max_seq_len": 128},
    "deep_30min": {"steps": 4800, "batch_size": 32, "lr": 4.5e-3, "max_online_pairs": 80000, "max_seq_len": 144},
    "stage2_boost_t4": {
        "steps": 2400,
        "batch_size": 32,
        "lr": 3.5e-3,
        "max_online_pairs": 70000,
        "max_seq_len": 160,
        "core_share": 0.08,
        "stage1_lr_scale": 0.12,
        "stage2_warmup_steps": 800,
        "head2_gain": 0.28,
    },
    "starter_cpu": {"steps": 400, "batch_size": 16, "lr": 1.0e-2, "max_online_pairs": 0, "max_seq_len": 128},
}


# ============================================================================
# 3. EXACT 32-BIT UNSIGNED HASHES, SPLITMIX32 & JS-PARITY LCG
# ============================================================================
def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def split_mix32(seed: int) -> float:
    z = _u32(seed + 0x9E3779B9)
    z = _u32((z ^ (z >> 16)) * 0x85EBCA6B)
    z = _u32((z ^ (z >> 13)) * 0xC2B2AE35)
    return _u32(z ^ (z >> 16)) / 4294967296.0


def build_proc_bias_65536(offset: int = 0) -> np.ndarray:
    idx = np.arange(offset, offset + 65_536, dtype=np.uint64)
    z = (idx * np.uint64(2654435761) + np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(16))) * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(13))) * np.uint64(0xC2B2AE35)) & np.uint64(0xFFFFFFFF)
    z = (z ^ (z >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    return ((z.astype(np.float64) / 4294967296.0) - 0.5) * 0.04


def js_lcg_sequence(count: int, seed: int = 20261215) -> np.ndarray:
    a = 1664525
    c = 1013904223
    mask = 0xFFFFFFFF
    chunk = 4096
    n_blocks = (count + chunk - 1) // chunk
    seeds = np.empty(n_blocks, dtype=np.uint64)
    a_blk = 1
    c_blk = 0
    for _ in range(chunk):
        a_blk = (a_blk * a) & mask
        c_blk = (c_blk * a + c) & mask
    cur = seed & mask
    for b in range(n_blocks):
        seeds[b] = cur
        cur = (cur * a_blk + c_blk) & mask
    out = np.empty((n_blocks, chunk), dtype=np.uint64)
    st = seeds.copy()
    a64 = np.uint64(a)
    c64 = np.uint64(c)
    m64 = np.uint64(mask)
    for k in range(chunk):
        st = (st * a64 + c64) & m64
        out[:, k] = st
    return ((out.reshape(-1)[:count].astype(np.float64) / 4294967296.0) - 0.5) * 0.15


def init_from_js_lcg(seed: int = 20261215) -> np.ndarray:
    """Exact replica of `initMultiverseCore()` in `multiverse_17b_tablet.html` (Arch v4 16.00 MiB)."""
    w = js_lcg_sequence(TOTAL_FLOATS, seed=seed).astype(np.float32)

    for ev_key in ("E_vocab", "E_vocab_deep"):
        e_v = w[OFF[ev_key] : OFF[ev_key] + VOCAB * D].reshape(VOCAB, D)
        n_v = np.sqrt(np.sum(e_v.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-12)
        w[OFF[ev_key] : OFF[ev_key] + VOCAB * D] = (e_v.astype(np.float64) / n_v).astype(np.float32).reshape(-1)

    for ec_key in ("E_cluster", "E_cluster_deep"):
        e_c = w[OFF[ec_key] : OFF[ec_key] + NUM_CLUSTERS * D].reshape(NUM_CLUSTERS, D)
        n_c = np.sqrt(np.sum(e_c.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-12)
        w[OFF[ec_key] : OFF[ec_key] + NUM_CLUSTERS * D] = (e_c.astype(np.float64) / n_c).astype(np.float32).reshape(-1)

    for d in range(D):
        w[OFF["T_root"] + d * D + d] = np.float32(float(w[OFF["T_root"] + d * D + d]) + 0.86)
        w[OFF["W_multiverse_proj"] + W_BRIDGE_REL + d * D + d] = np.float32(1.0)
        w[OFF["T_root_deep"] + d * D + d] = np.float32(float(w[OFF["T_root_deep"] + d * D + d]) + 0.86)
        w[OFF["W_proj_deep"] + W_BRIDGE_REL + d * D + d] = np.float32(1.0)
        w[OFF["W_highway"] + d * D + d] = np.float32(float(w[OFF["W_highway"] + d * D + d]) + 0.50)

    w[OFF["b_vocab"] : OFF["b_vocab"] + VOCAB] = 0.0
    w[OFF["W_highway"] + 4096 : OFF["W_highway"] + 6144] = 0.0  # b_vocab_deep
    w[OFF_B_CLUST : OFF_B_CLUST + 32] = 0.0

    for d in range(D):
        w[OFF_YUK + d] = np.float32(0.15 + (0.845 * d) / (D - 1))
    w[OFF_GATES_SC + 0] = np.float32(0.46)  # gEng
    w[OFF_GATES_SC + 1] = np.float32(0.34)  # gEp
    w[OFF_GATES_SC + 2] = np.float32(0.44)  # gMera
    w[OFF_GATES_SC + 3] = np.float32(0.35)  # gRope1
    w[OFF_GATES_SC + 4] = np.float32(0.50)  # gMoE
    w[OFF_GATES_SC + 5] = np.float32(16.5)  # beta
    w[OFF_GATES_SC + 6] = np.float32(0.35)  # gRope2
    w[OFF_GATES_SC + 7] = np.float32(0.35)  # gMem
    w[OFF_GATES_SC + 8] = np.float32(0.32)  # gSwiGLU
    w[OFF_GATES_SC + 9] = np.float32(0.30)  # gBridge
    for idx, val in STAGE2_GATE_DEFAULTS:
        w[OFF_GATES_SC + idx] = np.float32(val)
    # 21 learned RMSNorm channel gain vectors gamma_0..gamma_20 initialized to 1.0
    w[OFF_GAMMA : OFF_GAMMA + NUM_GAMMAS * D] = np.float32(1.0)
    return w


def upgrade_v3_8mib_to_v4_16mib(v3_arr: np.ndarray, head2_init: float = 0.14) -> np.ndarray:
    """Losslessly lift a v3 8.00 MiB core (2,097,152 Float32) into v4 16.00 MiB (4,194,304 Float32)."""
    v3 = np.asarray(v3_arr, dtype=np.float32).reshape(-1)
    if v3.shape != (LEGACY_V3_FLOATS,):
        raise ValueError(f"Expected {LEGACY_V3_FLOATS} v3 float32 values, got {v3.shape}")
    if not np.isfinite(v3).all():
        raise ValueError("Source v3 checkpoint contains non-finite float32 values.")
    base = init_from_js_lcg()
    base[:LEGACY_V3_FLOATS] = v3
    for idx, val in STAGE2_GATE_DEFAULTS:
        base[OFF_GATES_SC + idx] = np.float32(val)
    base[OFF_GATES_SC + 20] = np.float32(head2_init)
    base[OFF_GAMMA + 10 * D : OFF_GAMMA + NUM_GAMMAS * D] = np.float32(1.0)
    return base


def xor_engram_bigram_np(a: int, b: int) -> int:
    return (_u32(a * 1315423911) ^ _u32(b * 2654435761 + 97)) & 4095


def xor_engram_trigram_np(a: int, b: int, c: int) -> int:
    return (_u32(a * 2246822519) ^ _u32(b * 3266489917) ^ _u32(c * 668265263 + 53)) & 4095


def xor_engram_4gram_np(a: int, b: int, c: int, d: int) -> int:
    return (
        _u32(a * 1597334677)
        ^ _u32(b * 3812015801)
        ^ _u32(c * 2246822519)
        ^ _u32(d * 3266489917 + 71)
    ) & 4095


def extract_terms(q_str: str) -> Tuple[str, List[str]]:
    clean = re.sub(r"=", " = ", q_str.lower())
    clean = re.sub(r"[^a-z0-9+^=_.*-]+", " ", clean).strip()
    raw = [w for w in clean.split() if w]
    words = [w for w in raw if w not in STOP_WORDS]
    return clean, (words if words else raw)


# ============================================================================
# 4. EXACT 2,048-TOKEN LOSSLESS UTF-8 CODEC (CODEC v2 — ID-LOCKED TO v3)
# ============================================================================
class ArchAngel2048Codec:
    def __init__(self) -> None:
        self.subwords: List[str] = []
        self.sw_bytes: List[bytes] = []
        self.bucket_sw: List[List[int]] = [[] for _ in range(256)]
        self._build_vocab()

    def _build_vocab(self) -> None:
        seen = set()
        for s in CODEC_SEEDS:
            if s not in seen and len(self.subwords) < 1792:
                seen.add(s)
                self.subwords.append(s)

        codec_dialogues: List[Tuple[str, str]] = list(CODEC_ANCHOR_DIALOGUES)
        for q, a in PACKS_GENERAL_KNOWLEDGE:
            if not any(pq.lower() == q.lower() for pq, _ in codec_dialogues):
                codec_dialogues.append((q, a))

        word_re = re.compile(r" ?[A-Za-z0-9_.-]{2,12}")
        for q, a in codec_dialogues:
            for part in word_re.findall(f"{q} {a}"):
                if part not in seen and len(self.subwords) < 1792:
                    seen.add(part)
                    self.subwords.append(part)

        alpha = "etaoinshrdlcumwfgypbvkjxqz0123456789"
        for ch1 in alpha:
            if len(self.subwords) >= 1792:
                break
            for ch2 in alpha:
                if len(self.subwords) >= 1792:
                    break
                bi = ch1 + ch2
                if bi not in seen:
                    seen.add(bi)
                    self.subwords.append(bi)
                sbi = " " + bi
                if sbi not in seen and len(self.subwords) < 1792:
                    seen.add(sbi)
                    self.subwords.append(sbi)

        self.sw_bytes = [s.encode("utf-8") for s in self.subwords]
        self.sw_map: Dict[bytes, int] = {}
        len_sets: List[set] = [set() for _ in range(256)]
        for idx, b in enumerate(self.sw_bytes):
            self.bucket_sw[b[0]].append(idx)
            if b not in self.sw_map:
                self.sw_map[b] = 256 + idx
            len_sets[b[0]].add(len(b))
        for bucket in self.bucket_sw:
            bucket.sort(key=lambda idx: len(self.sw_bytes[idx]), reverse=True)
        self.bucket_lens: List[Tuple[int, ...]] = [tuple(sorted(s, reverse=True)) for s in len_sets]

    def encode2048(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        n = len(raw)
        sw_map = self.sw_map
        bucket_lens = self.bucket_lens
        out: List[int] = []
        i = 0
        while i < n:
            b0 = raw[i]
            rem = n - i
            hit_id = -1
            for L in bucket_lens[b0]:
                if L > rem:
                    continue
                tok = sw_map.get(raw[i : i + L])
                if tok is not None:
                    hit_id = tok
                    i += L
                    break
            if hit_id != -1:
                out.append(hit_id)
            else:
                out.append(b0)
                i += 1
        return out

    def decode2048(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for tok in ids:
            t = int(tok)
            if t == EOS_TOK:
                break
            if t < 256:
                buf.append(t)
            else:
                buf.extend(self.sw_bytes[t - 256])
        return buf.decode("utf-8", errors="replace")


# ============================================================================
# 5. DUAL-STAGE 27-SLICE FUSED PYTORCH HIGGS-MERA MULTIVERSE-17B v4 MODEL
# ============================================================================
class ArchAngel17BMeraGPU(nn.Module):
    def __init__(self, init_weights: Optional[np.ndarray] = None) -> None:
        super().__init__()
        if init_weights is None:
            init_weights = init_from_js_lcg()
        arr = np.asarray(init_weights, dtype=np.float32).reshape(-1)
        if arr.shape != (TOTAL_FLOATS,):
            raise ValueError(f"Expected {TOTAL_FLOATS} float32 values, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Initial weights contain non-finite IEEE-754 values.")

        self.W = nn.Parameter(torch.from_numpy(arr.copy()))

        rope_freq = torch.tensor([10000.0 ** (-(2.0 * j) / 16.0) for j in range(8)], dtype=torch.float32)
        self.register_buffer("rope_freq", rope_freq, persistent=False)

        proc_bias = torch.from_numpy(build_proc_bias_65536(offset=0).astype(np.float32))
        self.register_buffer("proc_bias_65536", proc_bias, persistent=False)

        proc_bias_deep = torch.from_numpy(build_proc_bias_65536(offset=65_536).astype(np.float32))
        self.register_buffer("proc_bias_deep_65536", proc_bias_deep, persistent=False)

    def _slice(self, name: str, length: int) -> torch.Tensor:
        start = OFF[name]
        return self.W[start : start + length]

    def _rms_scale(self, u_unit: torch.Tensor, gamma_idx: int) -> torch.Tensor:
        g = self.W[OFF_GAMMA + gamma_idx * D : OFF_GAMMA + (gamma_idx + 1) * D]
        return u_unit * (RMS_SCALE * g)

    def yukawa_spectrum(self, vev: float = 246.22) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.W.device
        dtype = self.W.dtype
        if vev <= 0.0:
            return torch.zeros((), device=device, dtype=dtype), torch.zeros(D, device=device, dtype=dtype)
        v_n = vev / 246.22
        env = torch.tensor(v_n / (v_n + 0.032), device=device, dtype=dtype)
        y = torch.abs(self.W[OFF_YUK : OFF_YUK + D])
        gates = env * torch.sigmoid((y * v_n - 0.12) / 0.07)
        return env, gates

    @staticmethod
    def norm64(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r = torch.sqrt(torch.sum(u * u, dim=-1, keepdim=True) + 1e-12)
        return u / r, r

    def _xor_engrams(
        self, seq_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = seq_ids.shape
        device = seq_ids.device
        tok = seq_ids.to(torch.int64)
        zeros1 = torch.zeros((B, 1), dtype=torch.int64, device=device)
        prev1 = torch.cat([zeros1, tok[:, :-1]], dim=1) if T > 1 else zeros1
        if T > 2:
            prev2 = torch.cat([zeros1, zeros1, tok[:, :-2]], dim=1)
        else:
            prev2 = torch.zeros((B, T), dtype=torch.int64, device=device)
        if T > 3:
            prev3 = torch.cat([zeros1, zeros1, zeros1, tok[:, :-3]], dim=1)
        else:
            prev3 = torch.zeros((B, T), dtype=torch.int64, device=device)
        mask32 = 0xFFFFFFFF
        bi = (((prev1 * 1315423911) & mask32) ^ ((tok * 2654435761 + 97) & mask32)) & 4095
        tri = (
            ((prev2 * 2246822519) & mask32)
            ^ ((prev1 * 3266489917) & mask32)
            ^ ((tok * 668265263 + 53) & mask32)
        ) & 4095
        fg = (
            ((prev3 * 1597334677) & mask32)
            ^ ((prev2 * 3812015801) & mask32)
            ^ ((prev1 * 2246822519) & mask32)
            ^ ((tok * 3266489917 + 71) & mask32)
        ) & 4095
        ep1 = (bi ^ ((tok * 31) & mask32)) & 511
        ep2 = (tri ^ ((prev1 * 17) & mask32) ^ ((fg << 1) & mask32)) & 1023
        return bi, tri, fg, ep1, ep2

    def _apply_rope(self, q_or_k: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ang = pos.to(q_or_k.dtype).view(1, -1, 1, 1) * self.rope_freq.view(1, 1, 1, 8)
        cs = torch.cos(ang)
        sn = torch.sin(ang)
        x0 = q_or_k[..., 0::2]
        x1 = q_or_k[..., 1::2]
        return torch.stack([x0 * cs - x1 * sn, x0 * sn + x1 * cs], dim=-1).flatten(-2)

    def _attn_layer_fused(
        self,
        h_rms: torch.Tensor,
        w_16384: torch.Tensor,
        pos: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, _ = h_rms.shape
        qkv = torch.matmul(h_rms, w_16384[0:12288].view(3 * D, D).t())
        q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
        wo = w_16384[12288:16384].view(D, D)

        q = self._apply_rope(q_raw.view(B, T, 4, 16), pos).transpose(1, 2)
        k = self._apply_rope(k_raw.view(B, T, 4, 16), pos).transpose(1, 2)
        v = v_raw.view(B, T, 4, 16).transpose(1, 2)

        if T <= ATTN_WINDOW:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * 0.25
            scores = scores.masked_fill(~valid_mask, -1e9)
            out = torch.matmul(F.softmax(scores, dim=-1), v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return torch.matmul(out, wo.t())

    @staticmethod
    def _swiglu_block_fused(h_rms: torch.Tensor, blk_49152: torch.Tensor) -> torch.Tensor:
        gu = torch.matmul(h_rms, blk_49152[0:32768].view(2 * SWIGLU_HID, D).t())
        gate_pre, up = gu.chunk(2, dim=-1)
        wd = blk_49152[32768:49152].view(D, SWIGLU_HID)
        return torch.matmul(F.silu(gate_pre) * up, wd.t())

    def _mera_stack_fused(
        self,
        cone_in: torch.Tensor,
        x_unit: torch.Tensor,
        gamma_idx: int,
        u_slice_name: str,
        t_slice_name: str,
        g_mera: torch.Tensor,
        gates: torch.Tensor,
        lags: Tuple[int, ...],
    ) -> torch.Tensor:
        B, T, _ = x_unit.shape
        cone = cone_in
        x_rms = self._rms_scale(x_unit, gamma_idx)
        u_mera = self._slice(u_slice_name, 14 * 2048).view(14, 2048)
        t_tree = self._slice(t_slice_name, 14 * 6144).view(14, 6144)

        u1_all = u_mera[:, 0:1024].view(14, D, 16).permute(1, 0, 2).reshape(D, 14 * 16)
        lat_all = torch.matmul(x_rms, u1_all).view(B, T, 14, 16)
        t2_all = t_tree[:, 2048:4096].view(14, 32, D).reshape(14 * 32, D)
        b_all = torch.matmul(x_rms, t2_all.t()).view(B, T, 14, 32)

        for blk in range(2):
            for s in range(7):
                lag = lags[s]
                if T <= lag:
                    continue
                sc_idx = blk * 7 + s
                u2 = u_mera[sc_idx, 1024:2048].view(16, D)
                u_dis = torch.matmul(lat_all[:, :-lag, sc_idx, :], u2) * gates

                t_raw = t_tree[sc_idx]
                t1 = t_raw[0:2048].view(32, D)
                t3 = t_raw[4096:6144].view(D, 32)
                w_sc = g_mera / (1.0 + 0.42 * s + 0.35 * blk)
                a = torch.matmul(u_dis, t1.t())
                b = b_all[:, lag:, sc_idx, :]
                merged = torch.matmul(a * b, t3.t())
                cone = cone + F.pad(w_sc * merged * gates, (0, 0, lag, 0))

        h_out, _ = self.norm64(cone)
        return h_out

    def _route_pk(
        self, u_rms: torch.Tensor, pk_slice_name: str = "W_pk_256"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pk_w = self._slice(pk_slice_name, 32_768).view(2, 256, D)
        sr = torch.matmul(u_rms, pk_w[0].t())
        sc = torch.matmul(u_rms, pk_w[1].t())

        rs_vals, r_idx = torch.topk(sr, k=2, dim=-1)
        cs_vals, c_idx = torch.topk(sc, k=2, dim=-1)

        r1, r2 = r_idx[..., 0], r_idx[..., 1]
        c1, c2 = c_idx[..., 0], c_idx[..., 1]
        rs1, rs2 = rs_vals[..., 0], rs_vals[..., 1]
        cs1, cs2 = cs_vals[..., 0], cs_vals[..., 1]

        cand_ids = torch.stack([(r1 << 8) | c1, (r1 << 8) | c2, (r2 << 8) | c1, (r2 << 8) | c2], dim=-1)
        cand_scores = torch.stack([rs1 + cs1, rs1 + cs2, rs2 + cs1, rs2 + cs2], dim=-1)
        top_scores, top_pos = torch.topk(cand_scores, k=2, dim=-1)
        top_ids = torch.gather(cand_ids, dim=-1, index=top_pos)
        e1 = top_ids[..., 0]
        e2 = top_ids[..., 1]

        p2 = torch.exp(torch.clamp(top_scores[..., 1] - top_scores[..., 0], min=-40.0, max=0.0))
        denom = 1.0 + p2
        w1 = 1.0 / denom
        w2 = p2 / denom

        pr = F.softmax(sr, dim=-1).mean(dim=(0, 1))
        pc = F.softmax(sc, dim=-1).mean(dim=(0, 1))
        r_load = F.one_hot(r1, num_classes=256).to(pr.dtype).mean(dim=(0, 1))
        c_load = F.one_hot(c1, num_classes=256).to(pc.dtype).mean(dim=(0, 1))
        aux_loss = 256.0 * (torch.sum(pr * r_load) + torch.sum(pc * c_load)) * 0.5
        return e1, e2, w1, w2, aux_loss

    def _route_pk_256(self, u_rms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._route_pk(u_rms, "W_pk_256")

    def _run_moe_grouped(
        self,
        u_rms: torch.Tensor,
        e1: torch.Tensor,
        e2: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        cache_slice_name: str = "MoE_active_cache",
        proc_bias_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = u_rms.shape
        N = B * T
        moe_cache = self._slice(cache_slice_name, CACHE_EXPERTS * EXP_SIZE).view(CACHE_EXPERTS, EXP_SIZE)
        pb = self.proc_bias_65536 if proc_bias_buf is None else proc_bias_buf
        u_flat = u_rms.reshape(N, D)
        sh_all = torch.cat([e1.reshape(N), e2.reshape(N)], dim=0)
        w_all = torch.cat([w1.reshape(N), w2.reshape(N)], dim=0).unsqueeze(-1)
        u_all = torch.cat([u_flat, u_flat], dim=0)
        slots = sh_all & (CACHE_EXPERTS - 1)
        biases = pb[sh_all].to(u_flat.dtype).unsqueeze(-1)

        order = torch.argsort(slots)
        slots_s = slots[order]
        u_s = u_all[order]
        b_s = biases[order]
        w_s = w_all[order]

        uniq_slots, counts = torch.unique_consecutive(slots_s, return_counts=True)
        out_s = torch.empty_like(u_s)
        pos = 0
        for sl, cnt in zip(uniq_slots.tolist(), counts.tolist()):
            end = pos + cnt
            ec = moe_cache[sl]
            wuv = ec[0:6144].view(2 * EXP_HID, D)
            wo = ec[6144:9216].view(D, EXP_HID)
            su, sv = torch.matmul(u_s[pos:end], wuv.t()).chunk(2, dim=-1)
            bc = b_s[pos:end]
            out_s[pos:end] = torch.matmul(torch.tanh(su + bc) * (sv - bc), wo.t()) * w_s[pos:end]
            pos = end

        out_all = torch.empty_like(u_s)
        out_all[order] = out_s
        return (out_all[:N] + out_all[N:]).view(B, T, D)

    def forward_hidden(
        self,
        seq_ids: torch.Tensor,
        vev: float = 246.22,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T = seq_ids.shape
        device = self.W.device
        dtype = self.W.dtype

        env, gates = self.yukawa_spectrum(vev)
        # Stage-1 scalar gates [0..9]
        g_eng = self.W[OFF_GATES_SC + 0]
        g_ep = self.W[OFF_GATES_SC + 1]
        g_mera = self.W[OFF_GATES_SC + 2]
        g_rope1 = self.W[OFF_GATES_SC + 3]
        g_moe = self.W[OFF_GATES_SC + 4]
        g_rope2 = self.W[OFF_GATES_SC + 6]
        g_mem = self.W[OFF_GATES_SC + 7]
        g_swiglu = self.W[OFF_GATES_SC + 8]
        g_bridge = self.W[OFF_GATES_SC + 9]
        # Stage-2 scalar gates [10..20]
        g_4gram = self.W[OFF_GATES_SC + 10]
        g_ep2 = self.W[OFF_GATES_SC + 11]
        g_mera2 = self.W[OFF_GATES_SC + 12]
        g_rope3 = self.W[OFF_GATES_SC + 13]
        g_rope4 = self.W[OFF_GATES_SC + 14]
        g_mem2 = self.W[OFF_GATES_SC + 15]
        g_moe2 = self.W[OFF_GATES_SC + 16]
        g_swiglu2 = self.W[OFF_GATES_SC + 17]
        g_bridge2 = self.W[OFF_GATES_SC + 18]
        g_highway = self.W[OFF_GATES_SC + 19]

        bi_slot, tri_slot, fg_slot, ep1_slot, ep2_slot = self._xor_engrams(seq_ids)

        # ==================== STAGE 1 (EXACT v3 COMPATIBLE) ====================
        e_vocab = self._slice("E_vocab", VOCAB * D).view(VOCAB, D)
        h_engram = self._slice("H_engram", 4096 * D).view(4096, D)
        m_ep_val = self._slice("M_episodic", 1024 * D).view(1024, D)[512:]

        raw_in = (
            F.embedding(seq_ids, e_vocab)
            + g_eng * (0.62 * F.embedding(bi_slot, h_engram) + 0.38 * F.embedding(tri_slot, h_engram))
        ) * gates
        x, _ = self.norm64(raw_in)

        cone = x + g_ep * F.embedding(ep1_slot, m_ep_val) * gates
        h0 = self._mera_stack_fused(cone, x, 0, "U_mera", "T_tree", g_mera, gates, LAGS_7)

        pos = torch.arange(T, device=device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        valid_mask = None if T <= ATTN_WINDOW else ((diff >= 0) & (diff < ATTN_WINDOW)).view(1, 1, T, T)

        w_attn = self._slice("W_attn", 32_768)
        w_proj = self._slice("W_multiverse_proj", 249_856)

        attn1 = self._attn_layer_fused(self._rms_scale(h0, 1), w_attn[0:16384], pos, valid_mask)
        h1, _ = self.norm64(h0 + g_rope1 * attn1 * gates)
        h1, _ = self.norm64(h1 + g_swiglu * self._swiglu_block_fused(self._rms_scale(h1, 2), w_proj[0:49152]) * gates)
        h1, _ = self.norm64(h1 + g_swiglu * self._swiglu_block_fused(self._rms_scale(h1, 3), w_proj[49152:98304]) * gates)

        attn2 = self._attn_layer_fused(self._rms_scale(h1, 4), w_attn[16384:32768], pos, valid_mask)
        h2, _ = self.norm64(h1 + g_rope2 * attn2 * gates)
        h2, _ = self.norm64(h2 + g_swiglu * self._swiglu_block_fused(self._rms_scale(h2, 5), w_proj[98304:147456]) * gates)
        h2, _ = self.norm64(h2 + g_swiglu * self._swiglu_block_fused(self._rms_scale(h2, 6), w_proj[147456:196608]) * gates)

        t_mem = self._slice("T_mem", 16_384)
        tm_up = t_mem[0:8192].view(128, D)
        tm_down = t_mem[8192:16384].view(D, 128)
        z_mem = torch.matmul(torch.tanh(torch.matmul(self._rms_scale(h2, 7), tm_up.t())), tm_down.t())
        z = h2 + g_mem * z_mem

        m_ema = torch.where(
            diff >= 0,
            0.40 * (0.60 ** diff.clamp(min=0).to(dtype)),
            torch.zeros((T, T), device=device, dtype=dtype),
        )
        stm = torch.einsum("ts,bsd->btd", m_ema, z)
        stm_init = (0.60 ** (pos + 1).to(dtype)).view(1, T, 1)
        stm = torch.cat([stm[..., :1] + stm_init, stm[..., 1:]], dim=-1)
        u_in, _ = self.norm64((z + 0.30 * stm) * gates)

        u_rms = self._rms_scale(u_in, 8)
        e1, e2, w1, w2, aux1 = self._route_pk(u_rms, "W_pk_256")
        moe_vec = self._run_moe_grouped(u_rms, e1, e2, w1, w2, "MoE_active_cache", self.proc_bias_65536)
        w_bridge = w_proj[W_BRIDGE_REL : W_BRIDGE_REL + 4096].view(D, D)
        bridge_vec = torch.matmul(moe_vec, w_bridge.t())
        h3, _ = self.norm64(u_in + g_moe * (moe_vec + g_bridge * bridge_vec) * gates)
        pre_root, _ = self.norm64(h3 + g_swiglu * self._swiglu_block_fused(self._rms_scale(h3, 9), w_proj[196608:245760]) * gates)

        t_root = self._slice("T_root", 4_096).view(D, D)
        h_out_1, r_norm = self.norm64(torch.matmul(pre_root, t_root.t()) * gates)

        # ==================== STAGE 2 (DEEP 16.00 MiB / 34.36B) ====================
        e_vocab_deep = self._slice("E_vocab_deep", VOCAB * D).view(VOCAB, D)
        h_engram_4g = self._slice("H_engram_4gram", 4096 * D).view(4096, D)
        m_ep_deep = self._slice("M_episodic_deep", 1024 * D).view(1024, D)
        w_highway = self._slice("W_highway", 6_144)[0:4096].view(D, D)

        raw_d0 = (
            F.embedding(seq_ids, e_vocab_deep)
            + g_4gram * (0.62 * F.embedding(fg_slot, h_engram_4g) + 0.38 * F.embedding(tri_slot, h_engram_4g))
            + g_highway * torch.matmul(self._rms_scale(h_out_1, 10), w_highway.t())
        ) * gates
        d_in, _ = self.norm64(raw_d0)

        cone2 = d_in + g_ep2 * F.embedding(ep2_slot, m_ep_deep) * gates
        d0 = self._mera_stack_fused(cone2, d_in, 11, "U_mera_deep", "T_tree_deep", g_mera2, gates, LAGS_DEEP)

        w_attn_deep = self._slice("W_attn_deep", 32_768)
        w_proj_deep = self._slice("W_proj_deep", 249_856)

        # Layer 3: RMS-Scaled Attention (gamma_12) + SwiGLU Blocks 5 & 6 (gamma_13, gamma_14)
        attn3 = self._attn_layer_fused(self._rms_scale(d0, 12), w_attn_deep[0:16384], pos, valid_mask)
        d1, _ = self.norm64(d0 + g_rope3 * attn3 * gates)
        d1, _ = self.norm64(d1 + g_swiglu2 * self._swiglu_block_fused(self._rms_scale(d1, 13), w_proj_deep[0:49152]) * gates)
        d1, _ = self.norm64(d1 + g_swiglu2 * self._swiglu_block_fused(self._rms_scale(d1, 14), w_proj_deep[49152:98304]) * gates)

        # Layer 4: RMS-Scaled Attention (gamma_15) + SwiGLU Blocks 7 & 8 (gamma_16, gamma_17)
        attn4 = self._attn_layer_fused(self._rms_scale(d1, 15), w_attn_deep[16384:32768], pos, valid_mask)
        d2, _ = self.norm64(d1 + g_rope4 * attn4 * gates)
        d2, _ = self.norm64(d2 + g_swiglu2 * self._swiglu_block_fused(self._rms_scale(d2, 16), w_proj_deep[98304:147456]) * gates)
        d2, _ = self.norm64(d2 + g_swiglu2 * self._swiglu_block_fused(self._rms_scale(d2, 17), w_proj_deep[147456:196608]) * gates)

        # Slow Working Memory Encoder (gamma_18, T_mem_deep) + 0.88 EMA
        t_mem_deep = self._slice("T_mem_deep", 16_384)
        tm2_up = t_mem_deep[0:8192].view(128, D)
        tm2_down = t_mem_deep[8192:16384].view(D, 128)
        z_mem2 = torch.matmul(torch.tanh(torch.matmul(self._rms_scale(d2, 18), tm2_up.t())), tm2_down.t())
        z2 = d2 + g_mem2 * z_mem2

        m_ema2 = torch.where(
            diff >= 0,
            0.12 * (0.88 ** diff.clamp(min=0).to(dtype)),
            torch.zeros((T, T), device=device, dtype=dtype),
        )
        stm2 = torch.einsum("ts,bsd->btd", m_ema2, z2)
        stm2_init = (0.88 ** (pos + 1).to(dtype)).view(1, T, 1)
        stm2 = torch.cat([stm2[..., :1] + stm2_init, stm2[..., 1:]], dim=-1)
        u_in_2, _ = self.norm64((z2 + 0.30 * stm2) * gates)

        # Stage-2 Router & Grouped-Slot MoE (gamma_19, shards 65,536..131,071) + W_bridge_deep + SwiGLU 9 (gamma_20)
        u2_rms = self._rms_scale(u_in_2, 19)
        e1_deep, e2_deep, w1_deep, w2_deep, aux2 = self._route_pk(u2_rms, "W_pk_deep")
        moe2_vec = self._run_moe_grouped(u2_rms, e1_deep, e2_deep, w1_deep, w2_deep, "MoE_deep_cache", self.proc_bias_deep_65536)
        w_bridge_deep = w_proj_deep[W_BRIDGE_REL : W_BRIDGE_REL + 4096].view(D, D)
        bridge2_vec = torch.matmul(moe2_vec, w_bridge_deep.t())
        d3, _ = self.norm64(u_in_2 + g_moe2 * (moe2_vec + g_bridge2 * bridge2_vec) * gates)
        pre_root_2, _ = self.norm64(d3 + g_swiglu2 * self._swiglu_block_fused(self._rms_scale(d3, 20), w_proj_deep[196608:245760]) * gates)

        t_root_deep = self._slice("T_root_deep", 4_096).view(D, D)
        h_out_2, r_norm_2 = self.norm64(torch.matmul(pre_root_2, t_root_deep.t()) * gates)

        h_out = torch.cat([h_out_1, h_out_2], dim=-1)  # [B, T, 128]
        aux_loss = 0.5 * (aux1 + aux2)

        inter = None
        if return_intermediates:
            inter = {
                "x": x, "h0": h0, "h1": h1, "h2": h2, "u_in": u_in,
                "moe_vec": moe_vec, "pre_root": pre_root, "r_norm": r_norm.squeeze(-1),
                "h_out_1": h_out_1, "h_out_2": h_out_2, "r_norm_2": r_norm_2.squeeze(-1),
                "e1": e1, "e2": e2, "w1": w1, "w2": w2,
                "e1_deep": e1_deep, "e2_deep": e2_deep, "w1_deep": w1_deep, "w2_deep": w2_deep,
                "gates": gates,
            }
        return h_out, env, aux_loss, inter

    def compute_loss(
        self,
        seq_ids: torch.Tensor,
        targets: torch.Tensor,
        vev: float = 246.22,
        aux_coeff: float = 0.005,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_out, env, aux_loss, _ = self.forward_hidden(seq_ids, vev=vev)
        beta = torch.abs(self.W[OFF_GATES_SC + 5]) * env
        g_head2 = self.W[OFF_GATES_SC + 20]

        valid_mask = targets != -100
        if not valid_mask.any():
            z = torch.zeros((), device=self.W.device, dtype=self.W.dtype)
            return z, z, z

        h_v = h_out[valid_mask]
        h1_v = h_v[:, :D]
        h2_v = h_v[:, D:]
        y_v = targets[valid_mask]
        c_star = y_v >> 6
        k_star = y_v & 63

        e_clust = self._slice("E_cluster", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        e_clust_deep = self._slice("E_cluster_deep", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        b_clust = self.W[OFF_B_CLUST : OFF_B_CLUST + NUM_CLUSTERS]
        coarse_logits = beta * (
            torch.matmul(h1_v, e_clust.t())
            + b_clust
            + g_head2 * torch.matmul(h2_v, e_clust_deep.t())
        )
        ce_c = F.cross_entropy(coarse_logits, c_star)

        e_vocab = self._slice("E_vocab", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab = self._slice("b_vocab", VOCAB).view(NUM_CLUSTERS, 64)
        e_vocab_deep = self._slice("E_vocab_deep", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab_deep = self._slice("W_highway", 6_144)[4096:6144].view(NUM_CLUSTERS, 64)

        order = torch.argsort(c_star)
        c_s = c_star[order]
        h1_s = h1_v[order]
        h2_s = h2_v[order]
        k_s = k_star[order]
        uniq_c, counts = torch.unique_consecutive(c_s, return_counts=True)
        logits_parts: List[torch.Tensor] = []
        k_parts: List[torch.Tensor] = []
        pos = 0
        for cl, cnt in zip(uniq_c.tolist(), counts.tolist()):
            end = pos + cnt
            fine_log = beta * (
                torch.matmul(h1_s[pos:end], e_vocab[cl].t())
                + b_vocab[cl]
                + g_head2 * (torch.matmul(h2_s[pos:end], e_vocab_deep[cl].t()) + b_vocab_deep[cl])
            )
            logits_parts.append(fine_log)
            k_parts.append(k_s[pos:end])
            pos = end
        ce_f = F.cross_entropy(torch.cat(logits_parts, dim=0), torch.cat(k_parts, dim=0))
        ce_loss = ce_c + ce_f
        return ce_loss + aux_coeff * aux_loss, ce_loss, aux_loss

    @torch.no_grad()
    def hierarchical_log_probs_2048(self, h_last: torch.Tensor, env: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beta = torch.abs(self.W[OFF_GATES_SC + 5]) * env
        g_head2 = self.W[OFF_GATES_SC + 20]
        h1 = h_last[:D]
        h2 = h_last[D:]

        e_clust = self._slice("E_cluster", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        e_clust_deep = self._slice("E_cluster_deep", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        b_clust = self.W[OFF_B_CLUST : OFF_B_CLUST + NUM_CLUSTERS]
        log_pc = F.log_softmax(
            beta * (torch.matmul(e_clust, h1) + b_clust + g_head2 * torch.matmul(e_clust_deep, h2)),
            dim=-1,
        )
        pc = torch.exp(log_pc)

        e_vocab = self._slice("E_vocab", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab = self._slice("b_vocab", VOCAB).view(NUM_CLUSTERS, 64)
        e_vocab_deep = self._slice("E_vocab_deep", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab_deep = self._slice("W_highway", 6_144)[4096:6144].view(NUM_CLUSTERS, 64)
        log_pf = F.log_softmax(
            beta * (torch.matmul(e_vocab, h1) + b_vocab + g_head2 * (torch.matmul(e_vocab_deep, h2) + b_vocab_deep)),
            dim=-1,
        )
        pf = torch.exp(log_pf)

        joint = (log_pc.unsqueeze(-1) + log_pf).reshape(VOCAB)
        ent_c = -torch.sum(pc * log_pc)
        ent_f = -torch.sum(pc * torch.sum(pf * log_pf, dim=-1))
        r_e = (ent_c + ent_f) / math.log(VOCAB)
        return joint, r_e

    @torch.no_grad()
    def _build_decode_ctx(self, max_total_len: int, vev: float = 246.22) -> Dict[str, object]:
        device = self.W.device
        dtype = self.W.dtype
        env, gates = self.yukawa_spectrum(vev)
        rms_gammas = self.W[OFF_GAMMA : OFF_GAMMA + NUM_GAMMAS * D].view(NUM_GAMMAS, D)
        g_sc = self.W[OFF_GATES_SC : OFF_GATES_SC + 21]

        def _prep_mera(u_name: str, t_name: str, g_mera_val: torch.Tensor):
            u_m = self._slice(u_name, 14 * 2048).view(14, 2048)
            t_m = self._slice(t_name, 14 * 6144).view(14, 6144)
            u1 = u_m[:, 0:1024].view(14, D, 16).permute(1, 0, 2).reshape(D, 14 * 16).contiguous()
            u2 = u_m[:, 1024:2048].view(14, 16, D).contiguous()
            t1_t = t_m[:, 0:2048].view(14, 32, D).transpose(-1, -2).contiguous()
            t2_t = t_m[:, 2048:4096].view(14, 32, D).reshape(14 * 32, D).t().contiguous()
            t3_t = t_m[:, 4096:6144].view(14, D, 32).transpose(-1, -2).contiguous()
            w_sc = torch.tensor(
                [1.0 / (1.0 + 0.42 * (sc % 7) + 0.35 * (sc // 7)) for sc in range(14)],
                device=device,
                dtype=dtype,
            ) * g_mera_val
            return u1, u2, t1_t, t2_t, t3_t, w_sc

        def _prep_attn(w_slice: torch.Tensor):
            return (
                w_slice[0:12288].view(3 * D, D).t().contiguous(),
                w_slice[12288:16384].view(D, D).t().contiguous(),
            )

        def _prep_swi(blk_49152: torch.Tensor):
            return (
                blk_49152[0:32768].view(2 * SWIGLU_HID, D).t().contiguous(),
                blk_49152[32768:49152].view(D, SWIGLU_HID).t().contiguous(),
            )

        w_attn = self._slice("W_attn", 32_768)
        w_attn_deep = self._slice("W_attn_deep", 32_768)
        w_proj = self._slice("W_multiverse_proj", 249_856)
        w_proj_deep = self._slice("W_proj_deep", 249_856)
        t_mem = self._slice("T_mem", 16_384)
        t_mem_deep = self._slice("T_mem_deep", 16_384)

        stm1 = torch.zeros(D, device=device, dtype=dtype)
        stm1[0] = 1.0
        stm2 = torch.zeros(D, device=device, dtype=dtype)
        stm2[0] = 1.0
        cap = max(1, int(max_total_len))

        return {
            "env": env,
            "gates": gates,
            "rms_gammas": rms_gammas,
            "g_sc": g_sc,
            "e_vocab": self._slice("E_vocab", VOCAB * D).view(VOCAB, D),
            "h_engram": self._slice("H_engram", 4096 * D).view(4096, D),
            "m_ep_val": self._slice("M_episodic", 1024 * D).view(1024, D)[512:],
            "mera1": _prep_mera("U_mera", "T_tree", g_sc[2]),
            "attn1": [_prep_attn(w_attn[0:16384]), _prep_attn(w_attn[16384:32768])],
            "swi1": [_prep_swi(w_proj[i * SWIGLU_SIZE : (i + 1) * SWIGLU_SIZE]) for i in range(5)],
            "w_bridge1_t": w_proj[W_BRIDGE_REL : W_BRIDGE_REL + 4096].view(D, D).t().contiguous(),
            "tm1_up_t": t_mem[0:8192].view(128, D).t().contiguous(),
            "tm1_dn_t": t_mem[8192:16384].view(D, 128).t().contiguous(),
            "pk1": self._slice("W_pk_256", 32_768).view(2, 256, D),
            "moe1": self._slice("MoE_active_cache", CACHE_EXPERTS * EXP_SIZE).view(CACHE_EXPERTS, EXP_SIZE),
            "t_root1_t": self._slice("T_root", 4_096).view(D, D).t().contiguous(),
            "e_vocab2": self._slice("E_vocab_deep", VOCAB * D).view(VOCAB, D),
            "h_engram2": self._slice("H_engram_4gram", 4096 * D).view(4096, D),
            "m_ep2": self._slice("M_episodic_deep", 1024 * D).view(1024, D),
            "w_hw_t": self._slice("W_highway", 6_144)[0:4096].view(D, D).t().contiguous(),
            "mera2": _prep_mera("U_mera_deep", "T_tree_deep", g_sc[12]),
            "attn2": [_prep_attn(w_attn_deep[0:16384]), _prep_attn(w_attn_deep[16384:32768])],
            "swi2": [_prep_swi(w_proj_deep[i * SWIGLU_SIZE : (i + 1) * SWIGLU_SIZE]) for i in range(5)],
            "w_bridge2_t": w_proj_deep[W_BRIDGE_REL : W_BRIDGE_REL + 4096].view(D, D).t().contiguous(),
            "tm2_up_t": t_mem_deep[0:8192].view(128, D).t().contiguous(),
            "tm2_dn_t": t_mem_deep[8192:16384].view(D, 128).t().contiguous(),
            "pk2": self._slice("W_pk_deep", 32_768).view(2, 256, D),
            "moe2": self._slice("MoE_deep_cache", CACHE_EXPERTS * EXP_SIZE).view(CACHE_EXPERTS, EXP_SIZE),
            "t_root2_t": self._slice("T_root_deep", 4_096).view(D, D).t().contiguous(),
            "lat1_buf": torch.zeros((cap, 14, 16), device=device, dtype=dtype),
            "lat2_buf": torch.zeros((cap, 14, 16), device=device, dtype=dtype),
            "k_buf": torch.zeros((4, 4, cap, 16), device=device, dtype=dtype),
            "v_buf": torch.zeros((4, 4, cap, 16), device=device, dtype=dtype),
            "stm1": stm1,
            "stm2": stm2,
        }

    @torch.no_grad()
    def _forward_step_cached(
        self,
        seq_ids: Sequence[int],
        pos: int,
        ctx: Dict[str, object],
        record_shards: bool = False,
    ) -> Tuple[torch.Tensor, List[int]]:
        gates: torch.Tensor = ctx["gates"]  # type: ignore[assignment]
        rms_gammas: torch.Tensor = ctx["rms_gammas"]  # type: ignore[assignment]
        g_sc: torch.Tensor = ctx["g_sc"]  # type: ignore[assignment]
        dtype = gates.dtype

        def _norm1(u: torch.Tensor) -> torch.Tensor:
            return u / torch.sqrt(torch.sum(u * u) + 1e-12)

        def _rms1(u: torch.Tensor, g_idx: int) -> torch.Tensor:
            return u * (RMS_SCALE * rms_gammas[g_idx])

        def _mera_step(cone_in, x_unit, g_idx, mera_pack, lat_buf, lags):
            u1, u2, t1_t, t2_t, t3_t, w_sc = mera_pack
            x_rms = _rms1(x_unit, g_idx)
            lat_buf[pos] = torch.matmul(x_rms, u1).view(14, 16)
            b_cur = torch.matmul(x_rms, t2_t).view(14, 32)
            valid_sc = [sc for sc in range(14) if pos >= lags[sc % 7]]
            if not valid_sc:
                return _norm1(cone_in)
            lat_prev = torch.stack([lat_buf[pos - lags[sc % 7], sc] for sc in valid_sc], dim=0)
            u_dis = torch.bmm(lat_prev.unsqueeze(1), u2[valid_sc]).squeeze(1) * gates
            a = torch.bmm(u_dis.unsqueeze(1), t1_t[valid_sc]).squeeze(1)
            merged = torch.bmm((a * b_cur[valid_sc]).unsqueeze(1), t3_t[valid_sc]).squeeze(1)
            add_vec = (w_sc[valid_sc].unsqueeze(-1) * merged).sum(dim=0) * gates
            return _norm1(cone_in + add_vec)

        def _attn_step(h_rms: torch.Tensor, layer_idx: int, attn_pack):
            wqkv_t, wo_t = attn_pack
            q_raw, k_raw, v_raw = torch.matmul(h_rms, wqkv_t).chunk(3, dim=-1)
            q = q_raw.view(4, 16)
            k = k_raw.view(4, 16)
            v = v_raw.view(4, 16)
            ang = pos * self.rope_freq.to(dtype).view(1, 8)
            cs = torch.cos(ang)
            sn = torch.sin(ang)
            qx0, qx1 = q[:, 0::2], q[:, 1::2]
            kx0, kx1 = k[:, 0::2], k[:, 1::2]
            q_r = torch.stack([qx0 * cs - qx1 * sn, qx0 * sn + qx1 * cs], dim=-1).flatten(-2)
            k_r = torch.stack([kx0 * cs - kx1 * sn, kx0 * sn + kx1 * cs], dim=-1).flatten(-2)
            k_buf: torch.Tensor = ctx["k_buf"]  # type: ignore[assignment]
            v_buf: torch.Tensor = ctx["v_buf"]  # type: ignore[assignment]
            k_buf[layer_idx, :, pos] = k_r
            v_buf[layer_idx, :, pos] = v
            s0 = max(0, pos - ATTN_WINDOW + 1)
            scores = torch.matmul(q_r.unsqueeze(1), k_buf[layer_idx, :, s0 : pos + 1].transpose(-1, -2)) * 0.25
            out = torch.matmul(F.softmax(scores, dim=-1), v_buf[layer_idx, :, s0 : pos + 1]).reshape(D)
            return torch.matmul(out, wo_t)

        def _swi_step(h_rms: torch.Tensor, swi_pack):
            wgu_t, wd_t = swi_pack
            gate_pre, up = torch.matmul(h_rms, wgu_t).chunk(2, dim=-1)
            return torch.matmul(F.silu(gate_pre) * up, wd_t)

        def _pk_moe_step(u_rms: torch.Tensor, pk_w: torch.Tensor, moe_cache: torch.Tensor, pb: torch.Tensor):
            sr = torch.matmul(pk_w[0], u_rms)
            sc = torch.matmul(pk_w[1], u_rms)
            rs_vals, r_idx = torch.topk(sr, k=2)
            cs_vals, c_idx = torch.topk(sc, k=2)
            r1, r2 = r_idx[0], r_idx[1]
            c1, c2 = c_idx[0], c_idx[1]
            cand_ids = torch.stack([(r1 << 8) | c1, (r1 << 8) | c2, (r2 << 8) | c1, (r2 << 8) | c2])
            cand_sc = torch.stack([rs_vals[0] + cs_vals[0], rs_vals[0] + cs_vals[1], rs_vals[1] + cs_vals[0], rs_vals[1] + cs_vals[1]])
            top_sc, top_p = torch.topk(cand_sc, k=2)
            e1 = int(cand_ids[top_p[0]].item())
            e2 = int(cand_ids[top_p[1]].item())
            p2 = torch.exp(torch.clamp(top_sc[1] - top_sc[0], min=-40.0, max=0.0))
            denom = 1.0 + p2
            w1 = 1.0 / denom
            w2 = p2 / denom
            exps = moe_cache[[e1 & (CACHE_EXPERTS - 1), e2 & (CACHE_EXPERTS - 1)]]
            biases = pb[[e1, e2]].to(dtype).unsqueeze(-1)
            wuv = exps[:, 0:6144].view(2, 2 * EXP_HID, D)
            wo = exps[:, 6144:9216].view(2, D, EXP_HID)
            su, sv = torch.bmm(wuv, u_rms.view(1, D, 1).expand(2, D, 1)).squeeze(-1).chunk(2, dim=-1)
            hid = torch.tanh(su + biases) * (sv - biases)
            outs = torch.bmm(wo, hid.unsqueeze(-1)).squeeze(-1)
            return w1 * outs[0] + w2 * outs[1], e1, e2

        tok = int(seq_ids[pos])
        prev1 = int(seq_ids[pos - 1]) if pos >= 1 else 0
        prev2 = int(seq_ids[pos - 2]) if pos >= 2 else 0
        prev3 = int(seq_ids[pos - 3]) if pos >= 3 else 0
        m32 = 0xFFFFFFFF
        bi = (((prev1 * 1315423911) & m32) ^ ((tok * 2654435761 + 97) & m32)) & 4095
        tri = (((prev2 * 2246822519) & m32) ^ ((prev1 * 3266489917) & m32) ^ ((tok * 668265263 + 53) & m32)) & 4095
        fg = (((prev3 * 1597334677) & m32) ^ ((prev2 * 3812015801) & m32) ^ ((prev1 * 2246822519) & m32) ^ ((tok * 3266489917 + 71) & m32)) & 4095
        ep1 = (bi ^ ((tok * 31) & m32)) & 511
        ep2 = (tri ^ ((prev1 * 17) & m32) ^ ((fg << 1) & m32)) & 1023

        # Stage 1
        e_v1, h_e1, m_ep1 = ctx["e_vocab"], ctx["h_engram"], ctx["m_ep_val"]
        raw_in = (e_v1[tok] + g_sc[0] * (0.62 * h_e1[bi] + 0.38 * h_e1[tri])) * gates  # type: ignore[index]
        x = _norm1(raw_in)
        h0 = _mera_step(x + g_sc[1] * m_ep1[ep1] * gates, x, 0, ctx["mera1"], ctx["lat1_buf"], LAGS_7)  # type: ignore[index]

        swi1 = ctx["swi1"]
        attn1 = ctx["attn1"]
        h1 = _norm1(h0 + g_sc[3] * _attn_step(_rms1(h0, 1), 0, attn1[0]) * gates)  # type: ignore[index]
        h1 = _norm1(h1 + g_sc[8] * _swi_step(_rms1(h1, 2), swi1[0]) * gates)  # type: ignore[index]
        h1 = _norm1(h1 + g_sc[8] * _swi_step(_rms1(h1, 3), swi1[1]) * gates)  # type: ignore[index]

        h2 = _norm1(h1 + g_sc[6] * _attn_step(_rms1(h1, 4), 1, attn1[1]) * gates)  # type: ignore[index]
        h2 = _norm1(h2 + g_sc[8] * _swi_step(_rms1(h2, 5), swi1[2]) * gates)  # type: ignore[index]
        h2 = _norm1(h2 + g_sc[8] * _swi_step(_rms1(h2, 6), swi1[3]) * gates)  # type: ignore[index]

        z = h2 + g_sc[7] * torch.matmul(torch.tanh(torch.matmul(_rms1(h2, 7), ctx["tm1_up_t"])), ctx["tm1_dn_t"])  # type: ignore[arg-type]
        stm1: torch.Tensor = ctx["stm1"]  # type: ignore[assignment]
        stm1.mul_(0.60).add_(z, alpha=0.40)
        u_in = _norm1((z + 0.30 * stm1) * gates)

        u_rms = _rms1(u_in, 8)
        moe1, e1, e2 = _pk_moe_step(u_rms, ctx["pk1"], ctx["moe1"], self.proc_bias_65536)  # type: ignore[arg-type]
        h3 = _norm1(u_in + g_sc[4] * (moe1 + g_sc[9] * torch.matmul(moe1, ctx["w_bridge1_t"])) * gates)  # type: ignore[arg-type]
        pre_root = _norm1(h3 + g_sc[8] * _swi_step(_rms1(h3, 9), swi1[4]) * gates)  # type: ignore[index]
        h_out_1 = _norm1(torch.matmul(pre_root, ctx["t_root1_t"]) * gates)  # type: ignore[arg-type]

        # Stage 2
        e_v2, h_e2, m_ep2 = ctx["e_vocab2"], ctx["h_engram2"], ctx["m_ep2"]
        raw_d0 = (
            e_v2[tok]  # type: ignore[index]
            + g_sc[10] * (0.62 * h_e2[fg] + 0.38 * h_e2[tri])  # type: ignore[index]
            + g_sc[19] * torch.matmul(_rms1(h_out_1, 10), ctx["w_hw_t"])  # type: ignore[arg-type]
        ) * gates
        d_in = _norm1(raw_d0)
        d0 = _mera_step(d_in + g_sc[11] * m_ep2[ep2] * gates, d_in, 11, ctx["mera2"], ctx["lat2_buf"], LAGS_DEEP)  # type: ignore[index]

        swi2 = ctx["swi2"]
        attn2 = ctx["attn2"]
        d1 = _norm1(d0 + g_sc[13] * _attn_step(_rms1(d0, 12), 2, attn2[0]) * gates)  # type: ignore[index]
        d1 = _norm1(d1 + g_sc[17] * _swi_step(_rms1(d1, 13), swi2[0]) * gates)  # type: ignore[index]
        d1 = _norm1(d1 + g_sc[17] * _swi_step(_rms1(d1, 14), swi2[1]) * gates)  # type: ignore[index]

        d2 = _norm1(d1 + g_sc[14] * _attn_step(_rms1(d1, 15), 3, attn2[1]) * gates)  # type: ignore[index]
        d2 = _norm1(d2 + g_sc[17] * _swi_step(_rms1(d2, 16), swi2[2]) * gates)  # type: ignore[index]
        d2 = _norm1(d2 + g_sc[17] * _swi_step(_rms1(d2, 17), swi2[3]) * gates)  # type: ignore[index]

        z2 = d2 + g_sc[15] * torch.matmul(torch.tanh(torch.matmul(_rms1(d2, 18), ctx["tm2_up_t"])), ctx["tm2_dn_t"])  # type: ignore[arg-type]
        stm2: torch.Tensor = ctx["stm2"]  # type: ignore[assignment]
        stm2.mul_(0.88).add_(z2, alpha=0.12)
        u_in_2 = _norm1((z2 + 0.30 * stm2) * gates)

        u2_rms = _rms1(u_in_2, 19)
        moe2, e1d, e2d = _pk_moe_step(u2_rms, ctx["pk2"], ctx["moe2"], self.proc_bias_deep_65536)  # type: ignore[arg-type]
        d3 = _norm1(u_in_2 + g_sc[16] * (moe2 + g_sc[18] * torch.matmul(moe2, ctx["w_bridge2_t"])) * gates)  # type: ignore[arg-type]
        pre_root2 = _norm1(d3 + g_sc[17] * _swi_step(_rms1(d3, 20), swi2[4]) * gates)  # type: ignore[index]
        h_out_2 = _norm1(torch.matmul(pre_root2, ctx["t_root2_t"]) * gates)  # type: ignore[arg-type]

        shards = [e1, e2, e1d + 65_536, e2d + 65_536] if record_shards else []
        return torch.cat([h_out_1, h_out_2], dim=-1), shards

    @torch.no_grad()
    def generate(
        self,
        codec: ArchAngel2048Codec,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.32,
        top_k: int = 8,
        min_p: float = 0.08,
        rep_penalty: float = 1.08,
        block_ngram: int = 4,
        vev: float = 246.22,
        raw_prefix: Optional[str] = None,
        return_stats: bool = False,
        use_kv_cache: bool = True,
    ):
        self.eval()
        prefix_text = raw_prefix if raw_prefix is not None else f"Q: {prompt.strip()}\nA: "
        ids = codec.encode2048(prefix_text) or [0]
        device = self.W.device
        out_ids: List[int] = []
        chosen_logps: List[float] = []
        visited_shards: List[int] = []
        first_re = 1.0

        ctx: Optional[Dict[str, object]] = None
        h_last: Optional[torch.Tensor] = None
        env: Optional[torch.Tensor] = None
        if use_kv_cache:
            ids = ids[-192:]
            ctx = self._build_decode_ctx(len(ids) + max_new_tokens + 4, vev=vev)
            env = ctx["env"]  # type: ignore[assignment]
            for p_idx in range(len(ids)):
                h_last, step_shards = self._forward_step_cached(
                    ids, p_idx, ctx, record_shards=(return_stats and p_idx == len(ids) - 1)
                )
            if return_stats:
                for sid in step_shards:
                    if sid not in visited_shards and len(visited_shards) < 4:
                        visited_shards.append(sid)

        for step in range(max_new_tokens):
            if use_kv_cache and ctx is not None and env is not None:
                if step > 0:
                    h_last, step_shards = self._forward_step_cached(ids, len(ids) - 1, ctx, record_shards=return_stats)
                    if return_stats and len(visited_shards) < 4:
                        for sid in step_shards:
                            if sid not in visited_shards and len(visited_shards) < 4:
                                visited_shards.append(sid)
                assert h_last is not None
                log_p, r_e = self.hierarchical_log_probs_2048(h_last, env)
            else:
                inp = torch.tensor([ids[-192:]], dtype=torch.long, device=device)
                h_out, env_u, _, inter = self.forward_hidden(inp, vev=vev, return_intermediates=return_stats)
                if return_stats and inter is not None and len(visited_shards) < 4:
                    for sk in ("e1", "e2", "e1_deep", "e2_deep"):
                        sid = int(inter[sk][0, -1].item()) + (65_536 if sk.endswith("_deep") else 0)
                        if sid not in visited_shards and len(visited_shards) < 4:
                            visited_shards.append(sid)
                log_p, r_e = self.hierarchical_log_probs_2048(h_out[0, -1], env_u)
            if step == 0:
                first_re = float(r_e.item())
            raw_log_p = log_p.clone() if return_stats else log_p
            if rep_penalty > 1.0 and out_ids:
                for s_tok in set(out_ids[-32:]):
                    if log_p[s_tok] < 0:
                        log_p[s_tok] *= rep_penalty
                    else:
                        log_p[s_tok] /= rep_penalty
            if block_ngram >= 2 and len(out_ids) >= block_ngram - 1:
                prefix = tuple(out_ids[-(block_ngram - 1) :])
                for i in range(len(out_ids) - block_ngram + 1):
                    if tuple(out_ids[i : i + block_ngram - 1]) == prefix:
                        log_p[out_ids[i + block_ngram - 1]] = -1e9
            if temperature <= 0.0:
                nxt = int(torch.argmax(log_p).item())
            else:
                probs = F.softmax(log_p / temperature, dim=-1)
                max_p = float(probs.max().item())
                mask = probs >= (min_p * max_p)
                vals, idxs = torch.topk(torch.where(mask, probs, torch.zeros_like(probs)), k=max(1, min(top_k, VOCAB)))
                if float(vals.sum().item()) <= 0.0:
                    nxt = int(torch.argmax(log_p).item())
                else:
                    nxt = int(idxs[torch.multinomial(vals / vals.sum(), num_samples=1).item()].item())
            if nxt == EOS_TOK:
                break
            if return_stats:
                chosen_logps.append(float(raw_log_p[nxt].item()))
            out_ids.append(nxt)
            ids.append(nxt)
            if len(out_ids) >= 3 and codec.decode2048(out_ids[-3:]).endswith("\nQ:"):
                out_ids = out_ids[:-3]
                if return_stats and len(chosen_logps) >= 3:
                    chosen_logps = chosen_logps[:-3]
                break
        decoded = codec.decode2048(out_ids).strip()
        if return_stats:
            mean_lp = sum(chosen_logps) / len(chosen_logps) if chosen_logps else -math.log(VOCAB)
            return {
                "text": decoded,
                "r_E": first_re,
                "mean_logp": mean_lp,
                "tokens": len(out_ids),
                "shards": visited_shards,
            }
        return decoded, first_re

    def compute_prompt_key_s63_np(self, codec: ArchAngel2048Codec, q_str: str, w_np: np.ndarray) -> np.ndarray:
        clean, _ = extract_terms(q_str)
        ids = codec.encode2048(clean)
        y = np.abs(w_np[OFF_YUK : OFF_YUK + D]).astype(np.float64)
        env = 1.0 / (1.0 + 0.032)
        gates = env / (1.0 + np.exp(-(y - 0.12) / 0.07))

        e_v = w_np[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].reshape(VOCAB, D).astype(np.float64)
        h_e = w_np[OFF["H_engram"] : OFF["H_engram"] + 4096 * D].reshape(4096, D).astype(np.float64)
        acc = np.zeros(D, dtype=np.float64)
        for i, tok in enumerate(ids):
            pw = 1.0 + 0.14 * min(i, 16)
            acc += pw * e_v[tok] * gates
            if i >= 1:
                acc += 0.68 * h_e[xor_engram_bigram_np(ids[i - 1], tok)] * gates
            if i >= 2:
                acc += 0.44 * h_e[xor_engram_trigram_np(ids[i - 2], ids[i - 1], tok)] * gates
        n2 = float(np.sum(acc * acc)) + 1e-12
        return (acc / math.sqrt(n2)).astype(np.float32)

    def refresh_episodic_keys(self, codec: ArchAngel2048Codec, dialogues: Sequence[Tuple[str, str]]) -> None:
        with torch.no_grad():
            w_np = self.W.detach().cpu().numpy().copy()
            for i, (q, _) in enumerate(dialogues[:512]):
                w_np[OFF["M_episodic"] + i * D : OFF["M_episodic"] + (i + 1) * D] = self.compute_prompt_key_s63_np(codec, q, w_np)
            self.W.copy_(torch.from_numpy(w_np).to(self.W.device, dtype=self.W.dtype))

    def export_checkpoint(
        self,
        bin_path: str | Path,
        meta_path: Optional[str | Path] = None,
        codec: Optional[ArchAngel2048Codec] = None,
        dialogues: Optional[Sequence[Tuple[str, str]]] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        if codec is not None and dialogues is not None:
            self.refresh_episodic_keys(codec, dialogues)

        arr = self.W.detach().float().cpu().numpy().astype("<f4", copy=True)
        if arr.shape != (TOTAL_FLOATS,) or arr.nbytes != TOTAL_BYTES:
            raise RuntimeError(f"Invalid export buffer: shape={arr.shape}, bytes={arr.nbytes}")
        if not np.isfinite(arr).all():
            bad = int(np.size(arr) - np.sum(np.isfinite(arr)))
            raise RuntimeError(f"Cannot export checkpoint: {bad} non-finite float32 entries.")

        out_bin = Path(bin_path)
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = arr.tobytes(order="C")
        out_bin.write_bytes(raw_bytes)

        meta: Dict[str, object] = {
            "model": "ArchAngel Multiverse-17B Tablet Core (v4 Dual-Stage 16.00 MiB 27-Slice + 34.36B Virtual + Codec v2)",
            "architecture_version": ARCHITECTURE_VERSION,
            "codec_version": CODEC_VERSION,
            "filename": out_bin.name,
            "total_slices": len(SLICES),
            "num_gammas": NUM_GAMMAS,
            "total_floats": TOTAL_FLOATS,
            "total_bytes": TOTAL_BYTES,
            "virtual_shards": VIRTUAL_SHARDS_COUNT,
            "virtual_params": VIRTUAL_TOTAL_PARAMS,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if metadata:
            meta.update(metadata)
        if meta_path is not None:
            out_meta = Path(meta_path)
            out_meta.parent.mkdir(parents=True, exist_ok=True)
            out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    @classmethod
    def load_checkpoint(
        cls,
        bin_path: str | Path,
        device: str | torch.device = "cpu",
        warmstart_head2_gain: float = 0.14,
    ) -> "ArchAngel17BMeraGPU":
        raw = Path(bin_path).read_bytes()
        if len(raw) == TOTAL_BYTES:
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif len(raw) == LEGACY_V3_BYTES:
            v3_arr = np.frombuffer(raw, dtype="<f4").copy()
            arr = upgrade_v3_8mib_to_v4_16mib(v3_arr, head2_init=warmstart_head2_gain)
            print(
                f"[Warm-Start] Upgraded legacy v3 8.00 MiB ({LEGACY_V3_BYTES:,} B) -> "
                f"v4 16.00 MiB ({TOTAL_BYTES:,} B, g_head2={warmstart_head2_gain:.3f})",
                flush=True,
            )
        else:
            raise ValueError(
                f"Expected exactly {TOTAL_BYTES} (v4) or {LEGACY_V3_BYTES} (legacy v3) bytes, got {len(raw)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("Checkpoint contains non-finite float32 values.")
        return cls(init_weights=arr).to(device)


# ============================================================================
# 6. 7-CORPUS PARQUET LOADER, CLEANERS & WITHOUT-REPLACEMENT EPOCH SHUFFLER
# ============================================================================
def get_core_dialogues(include_extended: bool = True) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    seen = set()
    sources: List[Sequence[Tuple[str, str]]] = [BASE_DIALOGUES, PACKS_GENERAL_KNOWLEDGE]
    if include_extended:
        sources.append(EXTENDED_QA_PACK)
    for src in sources:
        for q, a in src:
            qn = q.strip().lower()
            if qn and qn not in seen:
                seen.add(qn)
                pairs.append((q.strip(), a.strip()))
    return pairs


def clean_complete_answer(text: str, max_chars: int = 440) -> Optional[str]:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(t) < 6:
        return None
    if len(t) <= max_chars:
        return t
    window = t[:max_chars]
    best = -1
    for sep in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        pos = window.rfind(sep)
        if pos > best:
            best = pos + 1
    if best == -1 and window.endswith((".", "!", "?")):
        best = len(window)
    if best >= 60:
        return window[:best].strip()
    return None


def clean_gsm8k_answer(raw_ans: str) -> Optional[str]:
    s = re.sub(r"<<[^>]+>>", "", str(raw_ans or ""))
    s = re.sub(r"\n?####\s*([^\n]+)", r" Final answer: \1.", s)
    return clean_complete_answer(s, max_chars=440)


def _extract_qa_from_row(row: Dict[str, object]) -> Optional[Tuple[str, str]]:
    if "question" in row and isinstance(row.get("choices"), dict) and "answerKey" in row:
        q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
        choices = row["choices"]
        labels = [str(x).strip() for x in (choices.get("label") or [])]  # type: ignore[union-attr]
        texts = [re.sub(r"\s+", " ", str(x).strip()) for x in (choices.get("text") or [])]  # type: ignore[union-attr]
        ak = str(row.get("answerKey") or "").strip()
        if q and ak and labels and len(labels) == len(texts) and ak in labels:
            ans_txt = texts[labels.index(ak)].strip()
            if ans_txt:
                ans_sent = ans_txt[0].upper() + ans_txt[1:]
                if not ans_sent.endswith((".", "!", "?")):
                    ans_sent += "."
                if "which of the following" not in q.lower() and len(ans_sent) >= 22:
                    cleaned = clean_complete_answer(ans_sent)
                    if cleaned:
                        return q[:260], cleaned
                opts = "; ".join(f"{lbl}) {txt.rstrip('.')}" for lbl, txt in zip(labels, texts))
                q_full = f"{q} Options: {opts}."
                if len(q_full) <= 260:
                    cleaned = clean_complete_answer(f"{ak}) {ans_sent}")
                    if cleaned:
                        return q_full, cleaned
        return None
    if "instruction" in row and "output" in row:
        inst = re.sub(r"\s+", " ", str(row.get("instruction") or "")).strip()
        inp = re.sub(r"\s+", " ", str(row.get("input") or "")).strip()
        resp = clean_complete_answer(str(row.get("output") or ""))
        if inst and resp:
            q = f"{inst} ({inp[:140]})" if inp else inst
            return q[:260], resp
    if "instruction" in row and "response" in row:
        inst = re.sub(r"\s+", " ", str(row.get("instruction") or "")).strip()
        ctx = re.sub(r"\s+", " ", str(row.get("context") or "")).strip()
        resp = clean_complete_answer(str(row.get("response") or ""))
        if inst and resp:
            q = f"{inst} ({ctx[:140]})" if ctx else inst
            return q[:260], resp
    if "question" in row and "best_answer" in row:
        q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
        a = clean_complete_answer(str(row.get("best_answer") or ""))
        if q and a:
            return q[:260], a
    if "question" in row and ("correct_answer" in row or "answer" in row):
        q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
        if "correct_answer" in row:
            a = re.sub(r"\s+", " ", str(row.get("correct_answer") or "")).strip()
            sup = clean_complete_answer(str(row.get("support") or ""), max_chars=280)
            ans = clean_complete_answer(f"{a}. {sup}" if sup else a)
        else:
            ans = clean_gsm8k_answer(str(row.get("answer") or ""))
        if q and ans:
            return q[:260], ans
    if "q" in row and "a" in row:
        q = str(row["q"]).strip()
        a = clean_complete_answer(str(row["a"]))
        if q and a:
            return q[:260], a
    if "prompt" in row and "completion" in row:
        q = str(row["prompt"]).strip()
        a = clean_complete_answer(str(row["completion"]))
        if q and a:
            return q[:260], a
    return None


def load_custom_qa_pairs(path: str | Path) -> List[Tuple[str, str]]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace").strip()
    pairs: List[Tuple[str, str]] = []
    if p.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    qa = _extract_qa_from_row(obj)
                    if qa:
                        pairs.append(qa)
    elif p.suffix.lower() == ".json":
        obj = json.loads(raw)
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    qa = _extract_qa_from_row(item)
                    if qa:
                        pairs.append(qa)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    a_clean = clean_complete_answer(str(item[1]))
                    if a_clean:
                        pairs.append((str(item[0]).strip()[:260], a_clean))
    else:
        for blk in re.split(r"\n\s*\n+", raw):
            blk = blk.strip()
            if len(blk) < 16:
                continue
            if blk.startswith("Q:") and "\nA:" in blk:
                qp, ap = blk.split("\nA:", 1)
                a_clean = clean_complete_answer(ap)
                if a_clean:
                    pairs.append((qp[2:].strip()[:260], a_clean))
    return pairs


def _download_hf_parquet_file(dataset: str, config: str, split: str, cache_dir: Path) -> Optional[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if config in ("default", "main", "everyday-conversations", "generation"):
        legacy_dest = cache_dir / (dataset.replace("/", "__") + f"__{split}__0.parquet")
        if legacy_dest.exists() and legacy_dest.stat().st_size > 1024:
            return legacy_dest
    safe_cfg = config.replace("/", "_")
    dest = cache_dir / (dataset.replace("/", "__") + f"__{safe_cfg}__{split}__0.parquet")
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    api_url = f"https://huggingface.co/api/datasets/{dataset}/parquet"
    req = urllib.request.Request(api_url, headers={"User-Agent": "ArchAngel-17B-Trainer/4.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    cfg_node = info.get(config) or info.get("default") or (next(iter(info.values())) if info else {})
    urls = (cfg_node or {}).get(split) or []
    if not urls:
        return None
    dl_req = urllib.request.Request(urls[0], headers={"User-Agent": "ArchAngel-17B-Trainer/4.2"})
    with urllib.request.urlopen(dl_req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def load_hf_parquet_corpora(
    dataset_mix: str = "all_10_corpora_shuffled",
    max_pairs: int = 65_000,
    cache_dir: str | Path = "/tmp/archangel_hf_cache",
    shuffle_rows_seed: Optional[int] = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    if max_pairs <= 0:
        return [], []
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        return [], []

    cdir = Path(cache_dir)
    if dataset_mix == "conversational_dolly_oasst":
        specs = [
            ("databricks/databricks-dolly-15k", "default", "train", int(max_pairs * 0.45)),
            ("OpenAssistant/oasst1", "default", "train", int(max_pairs * 0.35)),
            ("HuggingFaceTB/smoltalk", "everyday-conversations", "train", max_pairs - int(max_pairs * 0.80)),
        ]
    elif dataset_mix == "stem_sciq_physics":
        specs = [
            ("allenai/sciq", "default", "train", int(max_pairs * 0.55)),
            ("openai/gsm8k", "main", "train", int(max_pairs * 0.35)),
            ("truthfulqa/truthful_qa", "generation", "validation", 817),
        ]
    elif dataset_mix == "all_7_corpora_shuffled":
        # Canonical 7-corpus mix (kept intact for exact val_online split invariance!)
        specs = [
            ("yahma/alpaca-cleaned", "default", "train", int(max_pairs * 0.32)),
            ("databricks/databricks-dolly-15k", "default", "train", int(max_pairs * 0.18)),
            ("allenai/sciq", "default", "train", int(max_pairs * 0.18)),
            ("OpenAssistant/oasst1", "default", "train", int(max_pairs * 0.12)),
            ("openai/gsm8k", "main", "train", int(max_pairs * 0.10)),
            ("HuggingFaceTB/smoltalk", "everyday-conversations", "train", int(max_pairs * 0.08)),
            ("truthfulqa/truthful_qa", "generation", "validation", 817),
        ]
    else:
        # All 10 corpora shuffled across full Parquet tables!
        specs = [
            ("yahma/alpaca-cleaned", "default", "train", int(max_pairs * 0.24)),
            ("garage-bAInd/Open-Platypus", "default", "train", int(max_pairs * 0.16)),
            ("databricks/databricks-dolly-15k", "default", "train", int(max_pairs * 0.14)),
            ("allenai/sciq", "default", "train", int(max_pairs * 0.14)),
            ("OpenAssistant/oasst1", "default", "train", int(max_pairs * 0.10)),
            ("openai/gsm8k", "main", "train", int(max_pairs * 0.09)),
            ("HuggingFaceTB/smoltalk", "everyday-conversations", "train", int(max_pairs * 0.06)),
            ("allenai/ai2_arc", "ARC-Easy", "train", 2251),
            ("allenai/ai2_arc", "ARC-Challenge", "train", 1119),
            ("truthfulqa/truthful_qa", "generation", "validation", 817),
        ]

    collected: List[Tuple[str, str]] = []
    sources_used: List[str] = []

    for spec_idx, (repo, cfg, split, quota) in enumerate(specs):
        if quota <= 0:
            continue
        got: List[Tuple[str, str]] = []
        row_rng = np.random.default_rng(int(shuffle_rows_seed) + spec_idx * 997) if shuffle_rows_seed is not None else None
        try:
            pq_path = _download_hf_parquet_file(repo, cfg, split, cdir)
            if not pq_path:
                continue
            table = pq.read_table(pq_path)
            cols = set(table.column_names)
            if repo == "OpenAssistant/oasst1" and {"message_id", "parent_id", "text", "role", "lang"}.issubset(cols):
                m_ids = table["message_id"].to_pylist()
                p_ids = table["parent_id"].to_pylist()
                texts = table["text"].to_pylist()
                roles = table["role"].to_pylist()
                langs = table["lang"].to_pylist()
                ranks = table["rank"].to_pylist() if "rank" in cols else [0] * len(m_ids)
                prompters: Dict[str, str] = {}
                for mid, txt, role, lang in zip(m_ids, texts, roles, langs):
                    if lang == "en" and role == "prompter" and txt:
                        qc = re.sub(r"\s+", " ", str(txt)).strip()
                        if 6 <= len(qc) <= 260:
                            prompters[str(mid)] = qc
                best_reply: Dict[str, Tuple[int, str]] = {}
                for pid, txt, role, lang, rnk in zip(p_ids, texts, roles, langs, ranks):
                    if lang != "en" or role != "assistant" or not pid or not txt:
                        continue
                    spid = str(pid)
                    if spid not in prompters:
                        continue
                    rv = int(rnk) if rnk is not None else 999
                    prev = best_reply.get(spid)
                    if prev is None or rv < prev[0]:
                        ac = clean_complete_answer(str(txt))
                        if ac:
                            best_reply[spid] = (rv, ac)
                keys = list(best_reply.keys())
                if row_rng is not None and keys:
                    order = row_rng.permutation(len(keys))
                    keys = [keys[int(i)] for i in order]
                for spid in keys:
                    got.append((prompters[spid], best_reply[spid][1]))
                    if len(got) >= quota:
                        break
            elif repo == "HuggingFaceTB/smoltalk" and "messages" in cols:
                convos = table["messages"].to_pylist()
                if row_rng is not None and convos:
                    order = row_rng.permutation(len(convos))
                    convos = [convos[int(i)] for i in order]
                for msgs in convos:
                    if not isinstance(msgs, list):
                        continue
                    for idx in range(len(msgs) - 1):
                        u_m, a_m = msgs[idx], msgs[idx + 1]
                        if isinstance(u_m, dict) and isinstance(a_m, dict) and u_m.get("role") == "user" and a_m.get("role") == "assistant":
                            qc = re.sub(r"\s+", " ", str(u_m.get("content") or "")).strip()[:260]
                            ac = clean_complete_answer(str(a_m.get("content") or ""))
                            if qc and ac:
                                got.append((qc, ac))
                                if len(got) >= quota:
                                    break
                    if len(got) >= quota:
                        break
            else:
                want_cols = [
                    c for c in (
                        "instruction", "input", "output", "context", "response",
                        "question", "choices", "answerKey", "correct_answer", "support",
                        "answer", "best_answer",
                    ) if c in cols
                ]
                rows = table.select(want_cols).to_pylist()
                if row_rng is not None and rows:
                    order = row_rng.permutation(len(rows))
                    for i in order:
                        qa = _extract_qa_from_row(rows[int(i)])
                        if qa:
                            got.append(qa)
                            if len(got) >= quota:
                                break
                else:
                    for row in rows:
                        qa = _extract_qa_from_row(row)
                        if qa:
                            got.append(qa)
                            if len(got) >= quota:
                                break
        except Exception as exc:
            print(f"[HF Parquet] skipped {repo} ({cfg}): {exc}")
            got = []

        if got:
            collected.extend(got)
            tag = f"{repo}/{cfg}" if cfg not in ("default", "main", "everyday-conversations", "generation") else repo
            sources_used.append(f"{tag}:{len(got)}")
    return collected, sources_used


class MultiCorpusShuffler:
    """Without-replacement length-bucketed batch shuffler cycling cleanly across epochs."""
    def __init__(self, items: Sequence[Tuple[List[int], int]], batch_size: int, seed: int) -> None:
        self.items = items
        self.batch_size = max(1, batch_size)
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.queue: List[List[int]] = []
        self._refill()

    def _refill(self) -> None:
        n = len(self.items)
        if n == 0:
            self.queue = []
            return
        # Shuffle inside coarse length bands so every batch stays tight (<10% padding) AND fresh!
        order = sorted(range(n), key=lambda idx: len(self.items[idx][0]))
        band = max(self.batch_size * 16, 256) if n >= 1024 else max(self.batch_size * 8, 64)
        batches: List[List[int]] = []
        for s0 in range(0, n, band):
            grp = order[s0 : s0 + band]
            self.rng.shuffle(grp)
            for b0 in range(0, len(grp), self.batch_size):
                chunk = grp[b0 : b0 + self.batch_size]
                if chunk:
                    batches.append(chunk)
        self.rng.shuffle(batches)
        self.queue = batches
        self.epoch += 1

    def next_indices(self, count: int) -> List[int]:
        if not self.items:
            return []
        out: List[int] = []
        while len(out) < count:
            if not self.queue:
                self._refill()
            chunk = self.queue.pop()
            need = count - len(out)
            if len(chunk) <= need:
                out.extend(chunk)
            else:
                out.extend(chunk[:need])
                self.queue.append(chunk[need:])
        return out


# ============================================================================
# 7. BATCHING & TRAINING LOOP (CUDA / MPS / CPU)
# ============================================================================
def compile_examples(
    codec: ArchAngel2048Codec,
    dialogues: Sequence[Tuple[str, str]],
    max_seq_len: int = 128,
) -> List[Tuple[List[int], int]]:
    compiled: List[Tuple[List[int], int]] = []
    for q, a in dialogues:
        pre = codec.encode2048(f"Q: {q}\nA: ")
        ans = codec.encode2048(a)
        if not ans or len(pre) >= max_seq_len - 4:
            continue
        if len(pre) + len(ans) + 1 > max_seq_len:
            continue
        full = pre + ans + [EOS_TOK]
        ans_start = len(pre) - 1
        if len(full) - 1 > ans_start:
            compiled.append((full, ans_start))
    return compiled


def build_batch(
    compiled: Sequence[Tuple[List[int], int]],
    indices: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    seqs = [compiled[i] for i in indices]
    max_t = max(len(s) - 1 for s, _ in seqs)
    B = len(seqs)
    inp = torch.zeros((B, max_t), dtype=torch.long)
    tgt = torch.full((B, max_t), -100, dtype=torch.long)
    n_tok = 0
    for row, (full, ans_start) in enumerate(seqs):
        L = len(full) - 1
        inp[row, :L] = torch.tensor(full[:L], dtype=torch.long)
        tgt[row, ans_start:L] = torch.tensor(full[ans_start + 1 : L + 1], dtype=torch.long)
        n_tok += L - ans_start
    return inp.to(device), tgt.to(device), n_tok


@torch.no_grad()
def _eval_ce(model: ArchAngel17BMeraGPU, items: Sequence[Tuple[List[int], int]], device: torch.device, batch_size: int = 40) -> float:
    if not items:
        return math.nan
    model.eval()
    total_ce = 0.0
    total_n = 0
    for s0 in range(0, len(items), batch_size):
        idxs = list(range(s0, min(len(items), s0 + batch_size)))
        einp, etgt, n_tok = build_batch(items, idxs, device=device)
        _, ce, _ = model.compute_loss(einp, etgt, vev=246.22, aux_coeff=0.0)
        total_ce += float(ce.item()) * n_tok
        total_n += n_tok
    model.train()
    return total_ce / max(1, total_n)


def train_archangel_gpu(
    steps: int = 1200,
    batch_size: int = 32,
    lr: float = 6e-3,
    weight_decay: float = 1e-4,
    dataset_mix: str = "all_10_corpora_shuffled",
    max_online_pairs: int = 65_000,
    max_seq_len: int = 128,
    custom_data: Optional[str | Path] = None,
    resume_bin: Optional[str | Path] = None,
    out_bin: str | Path = DEFAULT_WEIGHTS_FILENAME,
    out_meta: Optional[str | Path] = DEFAULT_META_FILENAME,
    device_str: Optional[str] = None,
    log_every: int = 100,
    seed: int = 20261226,
    shuffle_seed: Optional[int] = None,
    use_ensemble_coordinator: bool = True,
    core_share: Optional[float] = None,
    stage1_lr_scale: Optional[float] = None,
    stage2_warmup_steps: Optional[int] = None,
    head2_gain: Optional[float] = None,
) -> Dict[str, object]:
    # Fixed `seed` protects the 600-example held-out validation split across all stages!
    # `shuffle_seed` drives fresh full-table row & without-replacement batch shuffling on every run.
    shuf_seed = int(shuffle_seed) if shuffle_seed is not None else int(time.time() * 1000) & 0x7FFFFFFF
    torch.manual_seed(shuf_seed)
    split_rng = np.random.default_rng(seed)

    if device_str:
        device = torch.device(device_str)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    codec = ArchAngel2048Codec()
    core_pairs = get_core_dialogues(include_extended=True)
    core_max_len = max(int(max_seq_len), 192)
    online_max_len = max(int(max_seq_len), 160)
    val_split_len = 128

    online_pairs: List[Tuple[str, str]] = []
    online_sources: List[str] = []
    val_online: List[Tuple[List[int], int]] = []
    train_online: List[Tuple[List[int], int]] = []
    val_raw_qs: List[str] = []
    train_online_raw: List[Tuple[str, str]] = []

    if max_online_pairs > 0 and dataset_mix != "custom_upload":
        if max_online_pairs >= 5000:
            # Lock the exact canonical 600-item val_online (558 hashes, seed=20261226)
            # from the unshuffled 7-corpus split so val_ce stays comparable across v3/v4/v4.1/v4.2!
            from src.archangel_ensemble_coordinator import build_val_question_hashes, normalize_question_hash

            canon_pairs, _ = load_hf_parquet_corpora("all_7_corpora_shuffled", max_pairs=60_000, shuffle_rows_seed=None)
            canon_128: List[Tuple[Tuple[str, str], Tuple[List[int], int]]] = []
            for q_raw, a_raw in canon_pairs:
                pre = codec.encode2048(f"Q: {q_raw}\nA: ")
                ans = codec.encode2048(a_raw)
                if ans and len(pre) < val_split_len - 4 and len(pre) + len(ans) + 1 <= val_split_len:
                    full = pre + ans + [EOS_TOK]
                    ans_start = len(pre) - 1
                    if len(full) - 1 > ans_start:
                        canon_128.append(((q_raw, a_raw), (full, ans_start)))
            if canon_128:
                perm = split_rng.permutation(len(canon_128))
                val_count = min(600, max(60, len(canon_128) // 25))
                val_raw_qs = [canon_128[int(i)][0][0] for i in perm[:val_count]]
                val_online = [canon_128[int(i)][1] for i in perm[:val_count]]
                val_online.sort(key=lambda it: len(it[0]))
            locked_val_hashes = build_val_question_hashes(val_raw_qs)

            online_pairs, online_sources = load_hf_parquet_corpora(
                dataset_mix=dataset_mix,
                max_pairs=max_online_pairs,
                shuffle_rows_seed=shuf_seed,
            )
            for q_raw, a_raw in online_pairs:
                if normalize_question_hash(q_raw) in locked_val_hashes:
                    continue
                pre = codec.encode2048(f"Q: {q_raw}\nA: ")
                ans = codec.encode2048(a_raw)
                if not ans or len(pre) >= online_max_len - 4 or len(pre) + len(ans) + 1 > online_max_len:
                    continue
                full = pre + ans + [EOS_TOK]
                ans_start = len(pre) - 1
                if len(full) - 1 > ans_start:
                    train_online_raw.append((q_raw, a_raw))
                    train_online.append((full, ans_start))
        else:
            online_pairs, online_sources = load_hf_parquet_corpora(
                dataset_mix=dataset_mix, max_pairs=max_online_pairs, shuffle_rows_seed=shuf_seed
            )
            canonical_128_online: List[Tuple[Tuple[str, str], Tuple[List[int], int]]] = []
            extra_long_online: List[Tuple[Tuple[str, str], Tuple[List[int], int]]] = []
            for q_raw, a_raw in online_pairs:
                pre = codec.encode2048(f"Q: {q_raw}\nA: ")
                ans = codec.encode2048(a_raw)
                if not ans:
                    continue
                tot_len = len(pre) + len(ans) + 1
                full = pre + ans + [EOS_TOK]
                ans_start = len(pre) - 1
                if len(full) - 1 <= ans_start:
                    continue
                if len(pre) < val_split_len - 4 and tot_len <= val_split_len:
                    canonical_128_online.append(((q_raw, a_raw), (full, ans_start)))
                elif len(pre) < online_max_len - 4 and val_split_len < tot_len <= online_max_len:
                    extra_long_online.append(((q_raw, a_raw), (full, ans_start)))
            if canonical_128_online:
                perm = split_rng.permutation(len(canonical_128_online))
                val_count = min(600, max(60, len(canonical_128_online) // 25))
                val_raw_qs = [canonical_128_online[int(i)][0][0] for i in perm[:val_count]]
                val_online = [canonical_128_online[int(i)][1] for i in perm[:val_count]]
                val_online.sort(key=lambda it: len(it[0]))
                train_online_raw = [canonical_128_online[int(i)][0] for i in perm[val_count:]]
                train_online = [canonical_128_online[int(i)][1] for i in perm[val_count:]]
                if extra_long_online:
                    from src.archangel_ensemble_coordinator import build_val_question_hashes, normalize_question_hash

                    extra_val_hashes = build_val_question_hashes(val_raw_qs)
                    for (q_x, a_x), comp_x in extra_long_online:
                        if normalize_question_hash(q_x) not in extra_val_hashes:
                            train_online_raw.append((q_x, a_x))
                            train_online.append(comp_x)

    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    custom_pairs: List[Tuple[str, str]] = []
    if custom_data:
        custom_pairs = load_custom_qa_pairs(custom_data)

    all_dialogues = list(core_pairs) + custom_pairs + online_pairs
    base_core_eval = compile_examples(codec, core_pairs + custom_pairs, max_seq_len=core_max_len)

    ensemble_audit: Optional[Dict[str, object]] = None
    compiled_core = base_core_eval
    if use_ensemble_coordinator:
        from src.archangel_ensemble_coordinator import (
            CorpusQualityScannerEnsemble,
            MathLogicVerifierEnsemble,
            SpecialistRoleRouterEnsemble,
            build_val_question_hashes,
            build_verified_science_and_steps_bank,
            normalize_question_hash,
        )

        val_q_hashes = build_val_question_hashes(val_raw_qs)
        scanner = CorpusQualityScannerEnsemble()
        clean_online_raw, scan_stats = scanner.filter_online_pairs(train_online_raw, val_q_hashes=val_q_hashes)
        verified_math = MathLogicVerifierEnsemble().build_verified_math_bank(seed=seed, val_q_hashes=val_q_hashes)
        verified_sci_steps = build_verified_science_and_steps_bank(val_q_hashes=val_q_hashes)
        router = SpecialistRoleRouterEnsemble()
        clean_online_aug, role_on_counts = router.augment_with_specialist_roles(
            clean_online_raw, role_ratio=0.18, seed=shuf_seed
        )
        seen_core_hashes = set()
        curated_core_raw: List[Tuple[str, str]] = []
        for q_item, a_item in list(core_pairs) + custom_pairs + verified_math + verified_sci_steps:
            qh = normalize_question_hash(q_item)
            if qh in seen_core_hashes:
                continue
            seen_core_hashes.add(qh)
            curated_core_raw.append((q_item, a_item))
        curated_core_aug, role_core_counts = router.augment_with_specialist_roles(
            curated_core_raw, role_ratio=0.35, seed=shuf_seed + 7
        )
        if clean_online_aug:
            train_online = compile_examples(codec, clean_online_aug, max_seq_len=online_max_len)
        compiled_core = compile_examples(codec, curated_core_aug, max_seq_len=core_max_len) or base_core_eval
        ensemble_audit = {
            "enabled": True,
            "val_q_hashes_locked": len(val_q_hashes),
            "scanner": scan_stats,
            "verified_math_pairs": len(verified_math),
            "verified_science_and_steps_pairs": len(verified_sci_steps),
            "deduped_curated_core_raw": len(curated_core_raw),
            "online_role_augmented": role_on_counts,
            "core_role_augmented": role_core_counts,
            "compiled_curated_core": len(compiled_core),
            "compiled_curated_online": len(train_online),
        }

    if not compiled_core and not train_online:
        raise RuntimeError("No valid training examples compiled.")

    resumed = bool(resume_bin and Path(resume_bin).exists())
    if resumed:
        model = ArchAngel17BMeraGPU.load_checkpoint(resume_bin, device=device)
    else:
        model = ArchAngel17BMeraGPU().to(device)

    if core_share is not None:
        eff_core_share = max(0.0, min(0.85, float(core_share)))
    elif resumed:
        eff_core_share = 0.10
    else:
        eff_core_share = 0.22 if use_ensemble_coordinator else 0.18

    if train_online and compiled_core:
        target_core_items = int(round((eff_core_share / max(1e-6, 1.0 - eff_core_share)) * len(train_online)))
        core_pool: List[Tuple[List[int], int]] = []
        if target_core_items > 0:
            full_reps = target_core_items // len(compiled_core)
            rem = target_core_items % len(compiled_core)
            if full_reps > 0:
                core_pool.extend(list(compiled_core) * full_reps)
            if rem > 0:
                pick_rng = np.random.default_rng(shuf_seed + 17)
                pick_idx = pick_rng.permutation(len(compiled_core))[:rem]
                core_pool.extend(compiled_core[int(i)] for i in pick_idx)
        train_pool = list(train_online) + core_pool
    elif train_online:
        train_pool = list(train_online)
    else:
        train_pool = list(compiled_core)
        eff_core_share = 1.0
    shuffler = MultiCorpusShuffler(train_pool, batch_size, seed=shuf_seed + 31)

    # Disjoint 3-group differential AdamW partition:
    # - idx_h2: g_head2 (1 float)
    # - idx_s2: Stage-2 gates [10..19], Stage-2 gammas [10..20], and Stage-2 slices [LEGACY_V3_FLOATS..TOTAL_FLOATS]
    # - idx_s1: all remaining Stage-1 floats
    idx_h2 = torch.tensor([OFF_GATES_SC + 20], dtype=torch.long, device=device)
    s2_parts = [
        torch.arange(OFF_GATES_SC + 10, OFF_GATES_SC + 20, dtype=torch.long, device=device),
        torch.arange(OFF_GAMMA + 10 * D, OFF_GAMMA + NUM_GAMMAS * D, dtype=torch.long, device=device),
        torch.arange(LEGACY_V3_FLOATS, TOTAL_FLOATS, dtype=torch.long, device=device),
    ]
    idx_s2 = torch.cat(s2_parts, dim=0)
    is_s2_or_h2 = torch.zeros(TOTAL_FLOATS, dtype=torch.bool, device=device)
    is_s2_or_h2[idx_s2] = True
    is_s2_or_h2[idx_h2] = True
    idx_s1 = torch.nonzero(~is_s2_or_h2, as_tuple=False).squeeze(-1)
    if int(idx_s1.numel() + idx_s2.numel() + idx_h2.numel()) != TOTAL_FLOATS:
        raise RuntimeError(
            f"Differential parameter partition mismatch: {idx_s1.numel()}+{idx_s2.numel()}+{idx_h2.numel()} != {TOTAL_FLOATS}"
        )

    cur_h2 = float(model.W[OFF_GATES_SC + 20].detach().item())
    cold_stage2 = abs(cur_h2) < 0.08
    eff_s1_scale = float(stage1_lr_scale) if stage1_lr_scale is not None else (0.12 if resumed else 1.0)
    eff_s1_scale = max(0.0, eff_s1_scale)
    eff_s2_warmup = (
        max(0, int(stage2_warmup_steps))
        if stage2_warmup_steps is not None
        else ((steps // 3) if (resumed and cold_stage2) else 0)
    )
    with torch.no_grad():
        if head2_gain is not None:
            model.W.data[OFF_GATES_SC + 20] = float(head2_gain)
        elif resumed and cold_stage2:
            model.W.data[OFF_GATES_SC + 20] = 0.28

    p_s1 = nn.Parameter(model.W.detach()[idx_s1].clone())
    p_s2 = nn.Parameter(model.W.detach()[idx_s2].clone())
    p_h2 = nn.Parameter(model.W.detach()[idx_h2].clone())
    opt_s1 = torch.optim.AdamW([p_s1], lr=lr * eff_s1_scale, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    opt_s2 = torch.optim.AdamW([p_s2], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    opt_h2 = torch.optim.AdamW([p_h2], lr=lr * 0.25, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    clamp_h2 = resumed or (head2_gain is not None)

    warmup = max(1, steps // 12)
    min_lr = lr * 0.08

    def lr_at(step_idx: int) -> float:
        if step_idx < warmup:
            return lr * float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, steps - warmup))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t_start = time.perf_counter()
    total_tokens = 0
    recent_ce: List[float] = []
    last_ce = math.log(VOCAB)
    last_val_ce = math.nan
    use_amp = device.type == "cuda"

    print(
        f"[ArchAngel-17B v4.2] device={device} resumed={resumed} shuffle_seed={shuf_seed} "
        f"floats={TOTAL_FLOATS:,} ({len(SLICES)} slices) core={len(compiled_core)} train_online={len(train_online)} val_online={len(val_online)} "
        f"core_share={eff_core_share:.3f} s1_scale={eff_s1_scale:.3f} s2_warmup={eff_s2_warmup} "
        f"g_head2={float(p_h2.item()):.3f} sources={online_sources} steps={steps} batch={batch_size} lr={lr} amp={use_amp}",
        flush=True,
    )

    model.train()
    for step in range(steps):
        cur_lr = lr_at(step)

        idx_list = shuffler.next_indices(batch_size)
        inp, tgt, n_tok = build_batch(train_pool, idx_list, device=device)
        model.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                loss, ce_loss, aux_loss = model.compute_loss(inp, tgt, vev=246.22)
        else:
            loss, ce_loss, aux_loss = model.compute_loss(inp, tgt, vev=246.22)

        loss.backward()
        grad_w = model.W.grad
        assert grad_w is not None

        p_s2.grad = grad_w[idx_s2].clone()
        torch.nn.utils.clip_grad_norm_([p_s2], 1.0)
        opt_s2.param_groups[0]["lr"] = cur_lr
        opt_s2.step()

        step_s1 = (step >= eff_s2_warmup) and (eff_s1_scale > 0.0)
        step_h2 = step >= eff_s2_warmup
        if step_s1:
            p_s1.grad = grad_w[idx_s1].clone()
            torch.nn.utils.clip_grad_norm_([p_s1], 1.0)
            opt_s1.param_groups[0]["lr"] = cur_lr * eff_s1_scale
            opt_s1.step()
        if step_h2:
            p_h2.grad = grad_w[idx_h2].clone()
            torch.nn.utils.clip_grad_norm_([p_h2], 1.0)
            opt_h2.param_groups[0]["lr"] = cur_lr * 0.25
            opt_h2.step()
            if clamp_h2:
                with torch.no_grad():
                    p_h2.data.clamp_(min=0.14, max=0.85)

        with torch.no_grad():
            model.W[idx_s2] = p_s2
            if step_s1:
                model.W[idx_s1] = p_s1
            if step_h2:
                model.W[idx_h2] = p_h2

        ce_val = float(ce_loss.item())
        last_ce = ce_val
        recent_ce.append(ce_val)
        if len(recent_ce) > 40:
            recent_ce.pop(0)
        total_tokens += n_tok

        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            avg_ce = sum(recent_ce) / len(recent_ce)
            ppl = math.exp(min(20.0, avg_ce))
            val_str = ""
            if val_online and (step == 0 or (step + 1) % max(log_every, log_every * 2) == 0 or (step + 1) == steps):
                last_val_ce = _eval_ce(model, val_online, device=device)
                val_str = f" | val_ce={last_val_ce:.4f} (ppl={math.exp(min(20.0, last_val_ce)):.2f})"
            ep_str = f"ep={shuffler.epoch}"
            print(
                f"  step {step + 1:4d}/{steps} [{ep_str}] | ce={avg_ce:.4f} | ppl={ppl:.2f}{val_str} | "
                f"aux={float(aux_loss.item()):.3f} | g_h2={float(p_h2.item()):.4f} | lr={cur_lr:.5f} | {total_tokens / elapsed:,.0f} tok/s",
                flush=True,
            )

    elapsed_total = time.perf_counter() - t_start
    core_eval_ce = _eval_ce(model, base_core_eval[: min(80, len(base_core_eval))], device=device)
    if math.isnan(last_val_ce) and val_online:
        last_val_ce = _eval_ce(model, val_online, device=device)
    eval_ppl = math.exp(min(20.0, core_eval_ce))

    stage2_gate_names = (
        "g_4gram",
        "g_ep2",
        "g_mera2",
        "g_rope3",
        "g_rope4",
        "g_mem2",
        "g_moe2",
        "g_swiglu2",
        "g_bridge2",
        "g_highway",
        "g_head2",
    )
    stage2_gates = {
        gname: round(float(model.W[OFF_GATES_SC + 10 + i].detach().item()), 5)
        for i, gname in enumerate(stage2_gate_names)
    }

    sample_prompts = [
        "What is ArchAngel Multiverse-17B Tablet?",
        "What is the capital of France?",
        "What is photosynthesis?",
        "Why is the sky blue?",
        "How does a battery work?",
        "What is a transformer?",
        "Explain why seasons happen on Earth.",
        "Give me three tips for staying focused while studying.",
    ]
    samples = []
    for sp in sample_prompts:
        ans, r_e = model.generate(codec, sp, max_new_tokens=128, temperature=0.0)
        samples.append({"prompt": sp, "answer": ans, "r_E": round(r_e, 4)})

    meta = model.export_checkpoint(
        bin_path=out_bin,
        meta_path=out_meta,
        codec=codec,
        dialogues=all_dialogues,
        metadata={
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "shuffle_seed": shuf_seed,
            "core_share": round(eff_core_share, 4),
            "stage1_lr_scale": round(eff_s1_scale, 4),
            "stage2_warmup_steps": eff_s2_warmup,
            "stage2_gates": stage2_gates,
            "device": str(device),
            "elapsed_seconds": round(elapsed_total, 2),
            "tokens_trained": total_tokens,
            "tokens_per_second": round(total_tokens / max(1e-6, elapsed_total), 1),
            "final_train_ce": round(last_ce, 5),
            "final_loss": round(core_eval_ce, 5),
            "val_loss": None if math.isnan(last_val_ce) else round(last_val_ce, 5),
            "val_perplexity": None if math.isnan(last_val_ce) else round(math.exp(min(20.0, last_val_ce)), 3),
            "perplexity": round(eval_ppl, 3),
            "dataset_mix": dataset_mix,
            "dataset_summary": {
                "core_examples": len(compiled_core),
                "base_core_examples": len(base_core_eval),
                "custom_examples": len(custom_pairs),
                "train_online_examples": len(train_online),
                "val_online_examples": len(val_online),
                "online_sources": online_sources,
            },
            "ensemble_audit": ensemble_audit,
            "sample_generations": samples,
        },
    )
    print(
        f"[Exported v4.2] {out_bin} ({TOTAL_BYTES:,} bytes, sha256={str(meta['sha256'])[:16]}..., "
        f"core_ce={core_eval_ce:.4f}, val_ce={meta['val_loss']}, g_head2={stage2_gates['g_head2']:.4f})",
        flush=True,
    )
    return meta


# ============================================================================
# 8. CLOUD WEIGHT PUBLISHERS (GITHUB ORPHAN BRANCH + HUGGINGFACE HUB)
# ============================================================================
def publish_weights_to_github(
    bin_path: str | Path,
    meta_path: Optional[str | Path] = None,
    repo: str = "Kick0/llm-zero-refusal-fdie",
    branch: str = "weights",
    gh_token: Optional[str] = None,
) -> str:
    b_src = Path(bin_path).resolve()
    if b_src.stat().st_size != TOTAL_BYTES:
        raise ValueError(f"Expected {TOTAL_BYTES} bytes, got {b_src.stat().st_size}")

    token = gh_token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    remote_url = f"https://github.com/{repo}.git"
    if token:
        remote_url = f"https://x-access-token:{token}@github.com/{repo}.git"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        shutil.copy2(b_src, tmp / DEFAULT_WEIGHTS_FILENAME)
        if meta_path and Path(meta_path).exists():
            shutil.copy2(Path(meta_path), tmp / DEFAULT_META_FILENAME)
        (tmp / "README.md").write_text(
            f"# ArchAngel Multiverse-17B Tablet — Published v4 Weights\n\n"
            f"- Architecture: `v{ARCHITECTURE_VERSION}` (Dual-Stage 27-Slice, 4-Layer, 256-Expert, 21 RMSNorm Gammas) + Codec `v{CODEC_VERSION}`\n"
            f"- Binary: `{DEFAULT_WEIGHTS_FILENAME}` (`{TOTAL_BYTES}` bytes = `16.00 MiB`, `{TOTAL_FLOATS:,}` Float32)\n"
            f"- Virtual Capacity: `{VIRTUAL_SHARDS_COUNT:,}` Product-Key shards (`{VIRTUAL_TOTAL_PARAMS:,}` = `34.36B` virtual params)\n"
            f"- Metadata: `{DEFAULT_META_FILENAME}`\n"
            f"- Updated: `{dt.datetime.now(dt.timezone.utc).isoformat()}`\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-b", branch], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.name", "ArchAngel Trainer"], cwd=tmp, check=True)
        subprocess.run(["git", "config", "user.email", "archangel-trainer@users.noreply.github.com"], cwd=tmp, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp, check=True)
        subprocess.run(["git", "commit", "-m", "weights: update ArchAngel Multiverse-17B v4 16.00 MiB dual-stage core"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        proc = subprocess.run(["git", "push", "--force", remote_url, f"HEAD:refs/heads/{branch}"], cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0:
            err = proc.stderr.replace(token, "***") if token else proc.stderr
            raise RuntimeError(f"GitHub weights push failed: {err}")

    return f"https://raw.githubusercontent.com/{repo}/{branch}/{DEFAULT_WEIGHTS_FILENAME}"


def publish_weights_to_huggingface(
    bin_path: str | Path,
    meta_path: Optional[str | Path] = None,
    hf_repo: str = "",
    hf_token: Optional[str] = None,
) -> str:
    if not hf_repo:
        raise ValueError("hf_repo is required.")
    from huggingface_hub import HfApi  # type: ignore

    token = hf_token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=str(bin_path), path_in_repo=DEFAULT_WEIGHTS_FILENAME, repo_id=hf_repo, repo_type="model")
    if meta_path and Path(meta_path).exists():
        api.upload_file(path_or_fileobj=str(meta_path), path_in_repo=DEFAULT_META_FILENAME, repo_id=hf_repo, repo_type="model")
    return f"https://huggingface.co/{hf_repo}/resolve/main/{DEFAULT_WEIGHTS_FILENAME}"


# ============================================================================
# 9. SELF-TEST & CLI
# ============================================================================
def run_selftest() -> None:
    codec = ArchAngel2048Codec()
    assert len(codec.subwords) == 1792
    sample = "ArchAngel Multiverse-17B v4: 2 + 2 = 4 & v = 246.22 GeV 🚀"
    assert codec.decode2048(codec.encode2048(sample)) == sample

    model = ArchAngel17BMeraGPU()
    assert model.W.numel() == TOTAL_FLOATS
    seq = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    tgt = torch.tensor([[-100, 2, 3, 4, 5, 6]], dtype=torch.long)
    with torch.no_grad():
        _, ce0, _ = model.compute_loss(seq, tgt, vev=0.0)
    assert abs(float(ce0.item()) - math.log(VOCAB)) < 1e-4

    model.zero_grad(set_to_none=True)
    loss, ce_sm, _ = model.compute_loss(seq, tgt, vev=246.22)
    loss.backward()
    assert model.W.grad is not None and torch.isfinite(model.W.grad).all()
    for name, length in SLICES:
        if name == "M_episodic":
            gn = float(model.W.grad[OFF[name] + 512 * D : OFF[name] + length].abs().sum().item())
        elif name == "theta_gauge":
            gn = float(model.W.grad[OFF[name] : OFF_GAMMA + NUM_GAMMAS * D].abs().sum().item())
        else:
            gn = float(model.W.grad[OFF[name] : OFF[name] + length].abs().sum().item())
        assert gn > 0.0, f"Slice {name} received zero gradient!"
    gamma_norms = model.W.grad[OFF_GAMMA : OFF_GAMMA + NUM_GAMMAS * D].view(NUM_GAMMAS, D).abs().sum(dim=-1)
    assert bool(torch.all(gamma_norms > 0.0).item()), f"Zero gradient gamma(s): {gamma_norms.tolist()}"
    print(
        f"SELFTEST PASSED (v4 DUAL-STAGE 16.00 MiB ALL {len(SLICES)}/{len(SLICES)} SLICES + "
        f"{NUM_GAMMAS}/{NUM_GAMMAS} GAMMAS ACTIVE): vocab={VOCAB}, floats={TOTAL_FLOATS}, "
        f"virtual={VIRTUAL_TOTAL_PARAMS}, v0_CE={ce0.item():.6f}, ce_sm={ce_sm.item():.4f}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ArchAngel Multiverse-17B v4 16.00 MiB 7-Corpus Trainer & Publisher")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--train-starter", action="store_true")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dataset-mix", default="all_10_corpora_shuffled")
    parser.add_argument("--max-online-pairs", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--custom-data", default=None)
    parser.add_argument("--resume-bin", default=None)
    parser.add_argument("--out-bin", default=DEFAULT_WEIGHTS_FILENAME)
    parser.add_argument("--out-meta", default=DEFAULT_META_FILENAME)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--shuffle-seed", type=int, default=None)
    parser.add_argument("--no-ensemble-coordinator", action="store_true")
    parser.add_argument("--core-share", type=float, default=None)
    parser.add_argument("--stage1-lr-scale", type=float, default=None)
    parser.add_argument("--stage2-warmup-steps", type=int, default=None)
    parser.add_argument("--head2-gain", type=float, default=None)
    parser.add_argument("--publish-github", action="store_true")
    parser.add_argument("--github-repo", default="Kick0/llm-zero-refusal-fdie")
    parser.add_argument("--github-branch", default="weights")
    parser.add_argument("--publish-hf", default=None)
    args = parser.parse_args(argv)

    if args.selftest:
        run_selftest()
        return 0

    preset_name = args.preset or ("starter_cpu" if args.train_starter else "balanced_10min")
    cfg = dict(PRESETS[preset_name])
    steps = args.steps if args.steps is not None else int(cfg["steps"])
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["batch_size"])
    lr = args.lr if args.lr is not None else float(cfg["lr"])
    max_online = args.max_online_pairs if args.max_online_pairs is not None else int(cfg["max_online_pairs"])
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else int(cfg["max_seq_len"])
    core_share = args.core_share if args.core_share is not None else cfg.get("core_share")
    stage1_lr_scale = args.stage1_lr_scale if args.stage1_lr_scale is not None else cfg.get("stage1_lr_scale")
    stage2_warmup_steps = (
        args.stage2_warmup_steps if args.stage2_warmup_steps is not None else cfg.get("stage2_warmup_steps")
    )
    head2_gain = args.head2_gain if args.head2_gain is not None else cfg.get("head2_gain")
    if args.train_starter and args.max_online_pairs is None:
        max_online = 0

    train_archangel_gpu(
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=args.weight_decay,
        dataset_mix=args.dataset_mix,
        max_online_pairs=max_online,
        max_seq_len=max_seq_len,
        custom_data=args.custom_data,
        resume_bin=args.resume_bin,
        out_bin=args.out_bin,
        out_meta=args.out_meta,
        device_str=args.device,
        log_every=args.log_every,
        seed=args.seed,
        shuffle_seed=args.shuffle_seed,
        use_ensemble_coordinator=not args.no_ensemble_coordinator,
        core_share=float(core_share) if core_share is not None else None,
        stage1_lr_scale=float(stage1_lr_scale) if stage1_lr_scale is not None else None,
        stage2_warmup_steps=int(stage2_warmup_steps) if stage2_warmup_steps is not None else None,
        head2_gain=float(head2_gain) if head2_gain is not None else None,
    )

    if args.publish_github:
        print("[Published GitHub]", publish_weights_to_github(args.out_bin, args.out_meta, repo=args.github_repo, branch=args.github_branch))
    if args.publish_hf:
        print("[Published HF]", publish_weights_to_huggingface(args.out_bin, args.out_meta, hf_repo=args.publish_hf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
