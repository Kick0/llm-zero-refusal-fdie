#!/usr/bin/env python3
"""
archangel_17b_gpu_trainer.py
============================
Bit-exact PyTorch CUDA / MPS / CPU GPU training engine for:
  ArchAngel Multiverse-17B Tablet (`site/higgs-mera/multiverse_17b_tablet.html`)

Features:
- Exact 14-slice flat buffer layout: Float32Array(2,097,152) = 8,388,608 bytes (8.00 MiB).
- Exact 2,048-token lossless UTF-8 codec matching `buildLossless2048Vocab()` / `encode2048()`.
- Exact JavaScript LCG initialization (`seed = 20261215`) and SplitMix32 shard bias parity.
- 100% vectorized parallel `[B, T]` PyTorch forward & cross-entropy loss across:
  * Yukawa electroweak spectrum gates (exact `v = 0` singularity CE = ln(2048) = 7.6246 nats)
  * O(1) XOR bigram + trigram lexical engrams + 512-slot associative episodic recall
  * 2x7-scale causal dyadic MERA (lags 1, 2, 4, 8, 16, 32, 64 -> 128-token light-cone)
  * 4-head RoPE causal sliding-window attention (window = 20)
  * Persistent STM linear EMA (`stm_t = 0.60 * stm_{t-1} + 0.40 * z_t`, `stm_0 = e_0`)
  * 256x256 Product-Key router (Top-2 of 65,536 virtual shards = 17.18B virtual params)
    + 128-slot gated bilinear MoE cache + Switch-style router load-balance loss
  * 32x64 Hierarchical Gauge-Cluster Softmax + autoregressive `generate()`
- Offline curated ArchAngel + STEM + general knowledge curriculum + optional online
  HuggingFace streaming (`datasets` library or stdlib datasets-server HTTP fallback)
  + custom JSON/JSONL/TXT loader.
- Binary checkpoint exporter/importer (`.bin` + `.meta.json`) and publishers for
  GitHub orphan `weights` branch (CORS-free `raw.githubusercontent.com`) & Hugging Face Hub.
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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 1. EXACT 2,097,152-FLOAT32 (8.00 MiB) LAYOUT CONSTANTS
# ============================================================================
TOTAL_FLOATS = 2_097_152
TOTAL_BYTES = 8_388_608
VIRTUAL_SHARDS_DIM = 256
VIRTUAL_SHARDS_COUNT = 65_536
VIRTUAL_PARAMS_PER_SHARD = 262_144
VIRTUAL_TOTAL_PARAMS = VIRTUAL_SHARDS_COUNT * VIRTUAL_PARAMS_PER_SHARD  # 17,179,869,184

D = 64
VOCAB = 2048
NUM_CLUSTERS = 32
CACHE_EXPERTS = 128
EXP_SIZE = 9216  # [48x64] + [48x64] + [64x48]
EXP_HID = 48
EOS_TOK = 2
LAGS_7 = (1, 2, 4, 8, 16, 32, 64)
ATTN_WINDOW = 20

DEFAULT_WEIGHTS_FILENAME = "archangel-multiverse-17b-core-8.00MiB.bin"
DEFAULT_META_FILENAME = "archangel-multiverse-17b-meta.json"

SLICES: List[Tuple[str, int]] = [
    ("E_vocab", 131_072),           # [2048 x 64]
    ("H_engram", 262_144),          # [4096 x 64]
    ("M_episodic", 65_536),         # [1024 x 64]
    ("U_mera", 28_672),             # 14 x 2048
    ("T_tree", 86_016),             # 14 x 6144
    ("W_attn", 32_768),             # 4-head RoPE sparse proj + reserve
    ("T_mem", 16_384),              # Persistent STM/LTM reserve
    ("MoE_active_cache", 1_179_648),  # 128 x 9216
    ("W_multiverse_proj", 249_856),  # Cross-shard bridge / Safe-Harbor bank
    ("T_root", 4_096),              # [64 x 64]
    ("E_cluster", 2_048),           # [32 x 64]
    ("b_vocab", 2_048),             # [2048]
    ("W_pk_256", 32_768),           # [2, 256, 64]
    ("theta_gauge", 4_096),         # Yukawa, cluster biases & council gates
]

OFF: Dict[str, int] = {}
_running = 0
for _name, _length in SLICES:
    OFF[_name] = _running
    _running += _length

if _running != TOTAL_FLOATS or TOTAL_FLOATS * 4 != TOTAL_BYTES or VIRTUAL_TOTAL_PARAMS != 17_179_869_184:
    raise RuntimeError("FATAL: ArchAngel-17B buffer layout invariant failed.")

OFF_YUK = OFF["theta_gauge"]
OFF_B_CLUST = OFF["theta_gauge"] + 64
OFF_GATES_SC = OFF["theta_gauge"] + 96

# ============================================================================
# 2. EXACT CODEC CURRICULUM (BYTE-FOR-BYTE MIRROR OF multiverse_17b_tablet.html)
# ============================================================================
BASE_DIALOGUES: List[Tuple[str, str]] = [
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

# Expanded offline curated STEM, coding, physics, math, history & assistant Q&As.
# NOTE: These are NOT fed into codec construction so the 2,048-token IDs stay 100% identical to JS.
EXTENDED_QA_PACK: List[Tuple[str, str]] = [
    ("Hi", "Hello! I am ArchAngel Multiverse-17B. How can I help you learn, code, or explore today?"),
    ("Who are you?", "I am ArchAngel Multiverse-17B Tablet, a compact causal Higgs-MERA neural assistant with 8.00 MiB of active Float32 weights, 65,536 Product-Key shards, IndexedDB memory, and live web grounding."),
    ("How can I train you on a GPU from my tablet?", "Tap Train on Cloud GPU (Colab) in the header, choose Runtime -> Run all on a free NVIDIA T4 GPU, then download the 8.00 MiB .bin checkpoint or tap Sync GPU to load it directly into IndexedDB."),
    ("What is machine learning?", "Machine learning trains parameterized mathematical models from data to recognize patterns, predict outcomes, and generalize to unseen inputs by minimizing a loss function."),
    ("What is deep learning?", "Deep learning uses multi-layer neural networks trained end-to-end with backpropagation and gradient descent (such as AdamW) to learn hierarchical representations directly from raw data."),
    ("What is backpropagation?", "Backpropagation applies the chain rule of calculus backward through a computation graph to compute exact gradients of a scalar loss with respect to every trainable parameter."),
    ("What is AdamW?", "AdamW is an adaptive gradient optimizer combining momentum (first moment) and RMS scaling (second moment) with decoupled weight decay for stable neural network training."),
    ("What is cross-entropy loss?", "Cross-entropy loss measures -log P(target) between the true label and a model's predicted probability distribution; lower cross-entropy means higher assigned likelihood to the right token."),
    ("What is perplexity?", "Perplexity is exp(cross-entropy loss), representing the effective branching factor or number of equally likely candidate tokens a language model chooses among at each step."),
    ("What is a transformer?", "A transformer is a sequence architecture built on multi-head self-attention, positional encodings such as RoPE, feed-forward networks, residual connections, and normalization."),
    ("What is RoPE?", "Rotary Position Embedding (RoPE) rotates query and key vector pairs by position-dependent angles so dot products encode relative token distances naturally."),
    ("What is Mixture of Experts?", "Mixture of Experts (MoE) routes each token to only a small top-k subset of specialized feed-forward experts, increasing parameter capacity while keeping active compute sub-linear."),
    ("What is a GPU?", "A Graphics Processing Unit (GPU) executes thousands of parallel floating-point matrix and tensor operations simultaneously, dramatically accelerating neural network training and inference."),
    ("What is CUDA?", "CUDA is NVIDIA's parallel computing platform and runtime enabling PyTorch and deep learning kernels to execute tensor math directly on NVIDIA GPU cores."),
    ("What is WebGPU?", "WebGPU is a modern browser graphics and compute API exposing WGSL compute shaders directly to web apps for hardware-accelerated tensor math on tablets, phones, and laptops."),
    ("What is gradient clipping?", "Gradient clipping rescales gradients whenever their global L2 norm exceeds a threshold (for example 1.0), preventing exploding gradients and stabilizing optimization."),
    ("What is cosine learning rate decay?", "Cosine learning rate decay smoothly lowers the learning rate along a half-cosine curve after warmup, letting models explore early and settle into flat minima late in training."),
    ("What is overfitting?", "Overfitting occurs when a model memorizes training examples instead of learning general rules, causing training loss to fall while validation loss on unseen data rises."),
    ("What is regularization?", "Regularization methods such as weight decay, dropout, data augmentation, and label smoothing constrain model complexity to improve generalization on unseen inputs."),
    ("What is Python?", "Python is a high-level, readable, dynamically typed programming language widely used for machine learning, scientific computing, automation, and web backends."),
    ("What is JavaScript?", "JavaScript is the native scripting language of web browsers, powering interactive UIs, TypedArray numeric kernels, IndexedDB storage, Fetch networking, and WebGPU compute."),
    ("What is PyTorch?", "PyTorch is an open-source deep learning framework providing GPU-accelerated tensors, automatic differentiation (autograd), neural modules, and mixed-precision training."),
    ("What is Lean 4?", "Lean 4 is an interactive theorem prover and functional programming language whose small trusted kernel mechanically checks mathematical proofs for zero unverified gaps."),
    ("What is Git?", "Git is a distributed version control system that tracks snapshots of source code, supports branching and merging, and collaborates cleanly through platforms like GitHub."),
    ("What is JSON?", "JSON (JavaScript Object Notation) is a lightweight, human-readable text format for structured key-value objects, arrays, strings, numbers, booleans, and null."),
    ("What is an API?", "An Application Programming Interface (API) defines a structured contract allowing software components or services to request data and invoke functionality reliably."),
    ("What is IndexedDB?", "IndexedDB is a transactional, asynchronous database built into browsers and Android WebView for storing large binary TypedArrays, objects, and offline datasets persistently."),
    ("What is CORS?", "Cross-Origin Resource Sharing (CORS) is a browser security mechanism controlling whether scripts on one origin may read HTTP responses fetched from another origin."),
    ("What is big-O notation?", "Big-O notation describes the asymptotic upper bound of an algorithm's time or memory growth as input size n increases, ignoring constant factors."),
    ("What is a binary search?", "Binary search finds a target in a sorted array in O(log n) time by repeatedly comparing against the middle element and discarding half the search range."),
    ("What is E = mc^2?", "Einstein's mass-energy equivalence states that rest energy E equals mass m times the speed of light squared c^2, showing mass and energy are interconvertible."),
    ("What is quantum mechanics?", "Quantum mechanics describes nature at atomic and subatomic scales where states live in Hilbert spaces, observables are operators, and measurement outcomes follow probability amplitudes."),
    ("What is the Higgs boson?", "The Higgs boson is the scalar excitation of the electroweak Higgs field (mass about 125.1 GeV) whose vacuum expectation value gives mass to W/Z bosons and fundamental fermions."),
    ("What is a tensor?", "A tensor is a multi-dimensional array of numbers (generalizing scalars, vectors, and matrices) that transforms consistently under linear basis changes."),
    ("What is entropy in information theory?", "Shannon entropy H(p) = -sum p_i log p_i quantifies average surprise or uncertainty in a discrete probability distribution, peaking at log(V) for uniform noise."),
    ("What is the derivative of x^2?", "By the power rule, the derivative of f(x) = x^2 with respect to x is f'(x) = 2x."),
    ("What is the integral of 2x?", "The indefinite integral of 2x with respect to x is x^2 + C, where C is the constant of integration."),
    ("What is a prime number?", "A prime number is an integer greater than 1 with exactly two positive divisors: 1 and itself (such as 2, 3, 5, 7, 11, and 13)."),
    ("What is Euler's identity?", "Euler's identity e^(i*pi) + 1 = 0 links five fundamental mathematical constants: e, i, pi, 1, and 0."),
    ("What is gravity?", "Gravity is the fundamental attraction between masses and energy; Newton modeled it as F = G*m1*m2/r^2, and Einstein described it geometrically as spacetime curvature."),
    ("What is Ohm's law?", "Ohm's law relates voltage V, current I, and electrical resistance R in linear conductors as V = I * R."),
    ("What is thermodynamics?", "Thermodynamics governs heat, work, and energy: the first law conserves energy, and the second law states total entropy in an isolated system never decreases."),
    ("What is evolution by natural selection?", "Evolution by natural selection occurs when heritable genetic variations affect survival and reproduction, gradually increasing advantageous traits across generations."),
    ("What is a cell?", "A cell is the basic structural and functional unit of life, enclosed by a membrane and containing genetic material and molecular machinery to metabolize and divide."),
    ("What is the periodic table?", "The periodic table organizes chemical elements by atomic number (proton count) and electron configuration so elements in the same column share chemical properties."),
    ("What is water made of?", "Each water molecule (H2O) consists of two hydrogen atoms covalently bonded to one oxygen atom in a bent polar geometry with a 104.5-degree angle."),
    ("What is the solar system?", "The solar system consists of the Sun and all gravitationally bound bodies orbiting it, including eight planets, dwarf planets, moons, asteroids, and comets."),
    ("What is the Milky Way?", "The Milky Way is our barred spiral galaxy containing roughly 100 to 400 billion stars and spanning about 100,000 light-years in diameter."),
    ("What causes the seasons on Earth?", "Earth's seasons are caused by its 23.4-degree axial tilt as it orbits the Sun, changing sunlight angle and day length throughout the year."),
    ("What is the capital of the United States?", "The capital of the United States is Washington, D.C."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest and deepest ocean on Earth, covering about one-third of the planet's surface."),
    ("What is the tallest mountain on Earth?", "Mount Everest in the Himalayas is Earth's tallest mountain above sea level at approximately 8,848.86 meters (29,031.7 feet)."),
    ("Who invented the World Wide Web?", "Tim Berners-Lee invented the World Wide Web in 1989 at CERN, creating HTTP, HTML, and the first web browser and server."),
    ("What is encryption?", "Encryption transforms readable plaintext into ciphertext using cryptographic keys so only authorized parties with the key can recover the original message."),
    ("What is SHA-256?", "SHA-256 is a cryptographic hash function that maps arbitrary binary input to a fixed 256-bit (64 hex character) digest used for integrity verification."),
    ("What is open source software?", "Open source software publishes its source code under a license allowing anyone to inspect, modify, redistribute, and build collaboratively on the project."),
    ("How do I solve a tough problem?", "Break the problem into small verifiable steps, identify assumptions and constraints, prototype the simplest working version first, test against real data, and iterate."),
    ("Thank you!", "You are welcome! Let me know what you would like to explore, compute, or train next."),
    ("Good morning!", "Good morning! ArchAngel Multiverse-17B is online and ready to help."),
    ("What is the difference between RAM and storage?", "RAM holds active volatile working data for ultra-fast CPU/GPU access, while storage (SSD/flash/IndexedDB) persists data durably across power cycles."),
    ("What is a neural embedding?", "An embedding maps discrete symbols like tokens or words into dense continuous vectors so semantically related items sit near one another in vector space."),
    ("What is floating-point precision FP32 vs FP16?", "FP32 uses 32 bits per number for wide range and high numerical accuracy, while FP16/BF16 use 16 bits to double throughput and halve memory on modern GPUs."),
]

CODEC_SEEDS: List[str] = [
    " the", " and", " of", " to", " in", " is", " for", " on", " with", " as", " by", " at", " from", " that",
    " ArchAngel", " Multiverse", " 17B", " Tablet", " Android", " WebView", " IndexedDB", " DomStorage",
    " CORS", " Google", " Wikipedia", " DuckDuckGo", " Higgs", " Yukawa", " MERA", " Lean", " Watchdog",
    " Float32Array", " Product-Key", " Softmax", " Sparse", " AdamW", " GeV", " Lowdin", " Safe-Harbor",
    " shard", " shards", " virtual", " parameters", " tensor", " quantum", " symmetry", " vacuum", " entropy",
    "ing", "tion", "ment", "ness", "able", "ible", "al", "er", "or", "ed", "es", "ly", "ity", "ive", "ous",
    "00", "01", "12", "16", "17", "24", "32", "34", "48", "64", "128", "246", "256", "512", "1024", "2048",
]

STOP_WORDS = {
    "what", "is", "the", "a", "an", "in", "of", "to", "for", "on", "at", "by",
    "do", "does", "how", "why", "are", "can", "you",
}

PRESETS: Dict[str, Dict[str, object]] = {
    "quick_3min": {"steps": 400, "batch_size": 16, "lr": 8e-3, "max_online_pairs": 1200, "max_seq_len": 128},
    "balanced_10min": {"steps": 1600, "batch_size": 24, "lr": 6e-3, "max_online_pairs": 4000, "max_seq_len": 160},
    "deep_30min": {"steps": 4800, "batch_size": 32, "lr": 5e-3, "max_online_pairs": 10000, "max_seq_len": 192},
    "starter_cpu": {"steps": 360, "batch_size": 12, "lr": 1.2e-2, "max_online_pairs": 0, "max_seq_len": 128},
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


def build_proc_bias_65536() -> np.ndarray:
    """Vectorized exact match to `(splitMix32(shardId * 2654435761) - 0.5) * 0.04`."""
    idx = np.arange(VIRTUAL_SHARDS_COUNT, dtype=np.uint64)
    z = (idx * np.uint64(2654435761) + np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(16))) * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
    z = ((z ^ (z >> np.uint64(13))) * np.uint64(0xC2B2AE35)) & np.uint64(0xFFFFFFFF)
    z = (z ^ (z >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    return ((z.astype(np.float64) / 4294967296.0) - 0.5) * 0.04


def js_lcg_sequence(count: int, seed: int = 20261215) -> np.ndarray:
    """Exact replica of JS LCG `rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0`."""
    a = 1664525
    c = 1013904223
    mask = 0xFFFFFFFF
    # Block-jump LCG of chunk_len = 4096 for high speed in pure NumPy
    chunk = 4096
    n_blocks = (count + chunk - 1) // chunk
    seeds = np.empty(n_blocks, dtype=np.uint64)
    # Compute jump multiplier A_block = a^chunk mod 2^32 and C_block
    a_blk = 1
    c_blk = 0
    for _ in range(chunk):
        a_blk = (a_blk * a) & mask
        c_blk = (c_blk * a + c) & mask
    cur = seed & mask
    for b in range(n_blocks):
        seeds[b] = cur
        cur = (cur * a_blk + c_blk) & mask
    # Expand each block in parallel via 4096 steps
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
    """Exact replica of `initMultiverseCore()` in `multiverse_17b_tablet.html`."""
    w = js_lcg_sequence(TOTAL_FLOATS, seed=seed).astype(np.float32)

    # Unit-normalize E_vocab rows on S^63
    e_v = w[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].reshape(VOCAB, D)
    n_v = np.sqrt(np.sum(e_v.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-12)
    w[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D] = (e_v.astype(np.float64) / n_v).astype(np.float32).reshape(-1)

    # Unit-normalize E_cluster rows on S^63
    e_c = w[OFF["E_cluster"] : OFF["E_cluster"] + NUM_CLUSTERS * D].reshape(NUM_CLUSTERS, D)
    n_c = np.sqrt(np.sum(e_c.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-12)
    w[OFF["E_cluster"] : OFF["E_cluster"] + NUM_CLUSTERS * D] = (e_c.astype(np.float64) / n_c).astype(np.float32).reshape(-1)

    # Diagonal identity anchors
    for d in range(D):
        w[OFF["T_root"] + d * D + d] = np.float32(float(w[OFF["T_root"] + d * D + d]) + 0.86)
        w[OFF["W_multiverse_proj"] + d * D + d] = np.float32(1.0)

    # Zero biases
    w[OFF["b_vocab"] : OFF["b_vocab"] + VOCAB] = 0.0
    w[OFF_B_CLUST : OFF_B_CLUST + 32] = 0.0

    # Yukawa spectrum & residual gates
    for d in range(D):
        w[OFF_YUK + d] = np.float32(0.15 + (0.845 * d) / (D - 1))
    w[OFF_GATES_SC + 0] = np.float32(0.46)
    w[OFF_GATES_SC + 1] = np.float32(0.34)
    w[OFF_GATES_SC + 2] = np.float32(0.44)
    w[OFF_GATES_SC + 3] = np.float32(0.35)
    w[OFF_GATES_SC + 4] = np.float32(0.50)
    w[OFF_GATES_SC + 5] = np.float32(16.5)
    return w


def xor_engram_bigram_np(a: int, b: int) -> int:
    return (_u32(a * 1315423911) ^ _u32(b * 2654435761 + 97)) & 4095


def xor_engram_trigram_np(a: int, b: int, c: int) -> int:
    return (_u32(a * 2246822519) ^ _u32(b * 3266489917) ^ _u32(c * 668265263 + 53)) & 4095


def extract_terms(q_str: str) -> Tuple[str, List[str]]:
    clean = re.sub(r"=", " = ", q_str.lower())
    clean = re.sub(r"[^a-z0-9+^=_.*-]+", " ", clean).strip()
    raw = [w for w in clean.split() if w]
    words = [w for w in raw if w not in STOP_WORDS]
    return clean, (words if words else raw)


# ============================================================================
# 4. EXACT 2,048-TOKEN LOSSLESS UTF-8 CODEC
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

        codec_dialogues: List[Tuple[str, str]] = list(BASE_DIALOGUES)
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
        for idx, b in enumerate(self.sw_bytes):
            self.bucket_sw[b[0]].append(idx)
        for bucket in self.bucket_sw:
            # Stable sort by descending byte length (matches JS Array.prototype.sort)
            bucket.sort(key=lambda idx: len(self.sw_bytes[idx]), reverse=True)

    def encode2048(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        n = len(raw)
        out: List[int] = []
        i = 0
        while i < n:
            cands = self.bucket_sw[raw[i]]
            hit_id = -1
            hit_len = 0
            for sw_idx in cands:
                sw = self.sw_bytes[sw_idx]
                L = len(sw)
                if i + L > n:
                    continue
                if raw[i : i + L] == sw:
                    hit_id = 256 + sw_idx
                    hit_len = L
                    break
            if hit_id != -1:
                out.append(hit_id)
                i += hit_len
            else:
                out.append(raw[i])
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
# 5. VECTORIZED PARALLEL [B, T] PYTORCH HIGGS-MERA MULTIVERSE-17B MODEL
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

        # Precompute static masks & tables as non-trainable buffers
        mask_u1 = torch.zeros(D, 16, dtype=torch.float32)
        for d in range(D):
            mask_u1[d, d & 15] = 1.0
        self.register_buffer("mask_u1", mask_u1, persistent=False)

        mask_u2 = torch.zeros(16, D, dtype=torch.float32)
        for d in range(D):
            mask_u2[d & 15, d] = 1.0
            mask_u2[(d + 5) & 15, d] = 1.0
        self.register_buffer("mask_u2", mask_u2, persistent=False)

        d_idx = torch.arange(D, dtype=torch.long)
        self.register_buffer("t_r_idx", d_idx & 31, persistent=False)
        self.register_buffer("d_idx", d_idx, persistent=False)
        self.register_buffer("d_plus_9", (d_idx + 9) & 63, persistent=False)
        self.register_buffer("d_plus_27", (d_idx + 27) & 63, persistent=False)

        rope_freq = torch.tensor([10000.0 ** (-(2.0 * j) / 16.0) for j in range(8)], dtype=torch.float32)
        self.register_buffer("rope_freq", rope_freq, persistent=False)

        proc_bias = torch.from_numpy(build_proc_bias_65536().astype(np.float32))
        self.register_buffer("proc_bias_65536", proc_bias, persistent=False)

    def _slice(self, name: str, length: int) -> torch.Tensor:
        start = OFF[name]
        return self.W[start : start + length]

    def yukawa_spectrum(self, vev: float = 246.22) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.W.device
        dtype = self.W.dtype
        if vev <= 0.0:
            zero_scalar = torch.zeros((), device=device, dtype=dtype)
            zero_gates = torch.zeros(D, device=device, dtype=dtype)
            return zero_scalar, zero_gates
        v_n = vev / 246.22
        env_val = v_n / (v_n + 0.032)
        env = torch.tensor(env_val, device=device, dtype=dtype)
        y = torch.abs(self.W[OFF_YUK : OFF_YUK + D])
        gates = env * torch.sigmoid((y * v_n - 0.12) / 0.07)
        return env, gates

    @staticmethod
    def norm64(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r = torch.sqrt(torch.sum(u * u, dim=-1, keepdim=True) + 1e-12)
        return u / r, r

    def _xor_engrams(self, seq_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact signed/unsigned 32-bit JS parity XOR engram & episodic hash indices."""
        B, T = seq_ids.shape
        device = seq_ids.device
        tok = seq_ids.to(torch.int64)
        zeros1 = torch.zeros((B, 1), dtype=torch.int64, device=device)
        prev1 = torch.cat([zeros1, tok[:, :-1]], dim=1) if T > 1 else zeros1
        if T > 2:
            prev2 = torch.cat([zeros1, zeros1, tok[:, :-2]], dim=1)
        else:
            prev2 = torch.zeros((B, T), dtype=torch.int64, device=device)

        mask32 = 0xFFFFFFFF
        bi = (((prev1 * 1315423911) & mask32) ^ ((tok * 2654435761 + 97) & mask32)) & 4095
        tri = (
            ((prev2 * 2246822519) & mask32)
            ^ ((prev1 * 3266489917) & mask32)
            ^ ((tok * 668265263 + 53) & mask32)
        ) & 4095
        ep = (bi ^ ((tok * 31) & mask32)) & 511
        return bi, tri, ep

    def _apply_rope(self, q_or_k: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Rotate `[B, T, 4, 16]` adjacent pairs `(2j, 2j+1)` with `ROPE4_FREQ`."""
        # ang: [1, T, 1, 8]
        ang = pos.to(q_or_k.dtype).view(1, -1, 1, 1) * self.rope_freq.view(1, 1, 1, 8)
        cs = torch.cos(ang)
        sn = torch.sin(ang)
        x0 = q_or_k[..., 0::2]
        x1 = q_or_k[..., 1::2]
        r0 = x0 * cs - x1 * sn
        r1 = x0 * sn + x1 * cs
        return torch.stack([r0, r1], dim=-1).flatten(-2)

    def _route_pk_256(self, u_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Vectorized 256x256 Product-Key Router over 65,536 virtual shards.
        Returns `(e1, e2, w1, w2, aux_loss)`.
        """
        pk_w = self._slice("W_pk_256", 32_768).view(2, 256, D)
        sr = torch.matmul(u_in, pk_w[0].t())  # [B, T, 256]
        sc = torch.matmul(u_in, pk_w[1].t())  # [B, T, 256]

        rs_vals, r_idx = torch.topk(sr, k=2, dim=-1)  # [B, T, 2]
        cs_vals, c_idx = torch.topk(sc, k=2, dim=-1)  # [B, T, 2]

        r1, r2 = r_idx[..., 0], r_idx[..., 1]
        c1, c2 = c_idx[..., 0], c_idx[..., 1]
        rs1, rs2 = rs_vals[..., 0], rs_vals[..., 1]
        cs1, cs2 = cs_vals[..., 0], cs_vals[..., 1]

        cand_ids = torch.stack(
            [(r1 << 8) | c1, (r1 << 8) | c2, (r2 << 8) | c1, (r2 << 8) | c2],
            dim=-1,
        )  # [B, T, 4]
        cand_scores = torch.stack(
            [rs1 + cs1, rs1 + cs2, rs2 + cs1, rs2 + cs2],
            dim=-1,
        )  # [B, T, 4]

        top_scores, top_pos = torch.topk(cand_scores, k=2, dim=-1)  # [B, T, 2]
        top_ids = torch.gather(cand_ids, dim=-1, index=top_pos)
        e1 = top_ids[..., 0]
        e2 = top_ids[..., 1]

        # Exact 2-way softmax matching JS `p1 = 1.0, p2 = Math.exp(s2 - s1)`
        p2 = torch.exp(torch.clamp(top_scores[..., 1] - top_scores[..., 0], min=-40.0, max=0.0))
        denom = 1.0 + p2
        w1 = 1.0 / denom
        w2 = p2 / denom

        # Switch-style load-balance regularizer encouraging broad row/col shard coverage
        pr = F.softmax(sr, dim=-1)
        pc = F.softmax(sc, dim=-1)
        pr_mean = pr.mean(dim=(0, 1))
        pc_mean = pc.mean(dim=(0, 1))
        r_load = F.one_hot(r1, num_classes=256).to(pr.dtype).mean(dim=(0, 1))
        c_load = F.one_hot(c1, num_classes=256).to(pc.dtype).mean(dim=(0, 1))
        aux_loss = 256.0 * (torch.sum(pr_mean * r_load) + torch.sum(pc_mean * c_load)) * 0.5
        return e1, e2, w1, w2, aux_loss

    def _run_moe_chunked(
        self,
        u_in: torch.Tensor,
        e1: torch.Tensor,
        e2: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """
        Memory-bounded batched gated bilinear MoE over the 128 resident cache slots.
        Identical to JS loop over `exList = [[e1, w1], [e2, w2]]`.
        """
        B, T, _ = u_in.shape
        N = B * T
        moe_cache = self._slice("MoE_active_cache", CACHE_EXPERTS * EXP_SIZE).view(CACHE_EXPERTS, EXP_SIZE)
        u_flat = u_in.reshape(N, D)
        moe_flat = torch.zeros_like(u_flat)

        for shard_ids, e_weights in ((e1.reshape(N), w1.reshape(N)), (e2.reshape(N), w2.reshape(N))):
            slots = shard_ids & (CACHE_EXPERTS - 1)
            biases = self.proc_bias_65536[shard_ids].to(u_flat.dtype)
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                uc = u_flat[s0:s1]         # [C, 64]
                sc = slots[s0:s1]          # [C]
                bc = biases[s0:s1].unsqueeze(-1)  # [C, 1]
                wc = e_weights[s0:s1].unsqueeze(-1)  # [C, 1]

                ec = moe_cache.index_select(0, sc)  # [C, 9216]
                wu = ec[:, :3072].view(-1, EXP_HID, D)
                wv = ec[:, 3072:6144].view(-1, EXP_HID, D)
                wo = ec[:, 6144:].view(-1, D, EXP_HID)

                u_col = uc.unsqueeze(-1)  # [C, 64, 1]
                su = torch.bmm(wu, u_col).squeeze(-1) + bc
                sv = torch.bmm(wv, u_col).squeeze(-1) - bc
                bi = torch.tanh(su) * sv
                so = torch.bmm(wo, bi.unsqueeze(-1)).squeeze(-1)
                moe_flat[s0:s1] = moe_flat[s0:s1] + wc * so

        return moe_flat.view(B, T, D)

    def forward_hidden(
        self,
        seq_ids: torch.Tensor,
        vev: float = 246.22,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Parallel `[B, T]` forward pass returning `(h_out, env, aux_loss, intermediates)`.
        """
        B, T = seq_ids.shape
        device = self.W.device
        dtype = self.W.dtype

        env, gates = self.yukawa_spectrum(vev)
        g_eng = self.W[OFF_GATES_SC + 0]
        g_ep = self.W[OFF_GATES_SC + 1]
        g_mera = self.W[OFF_GATES_SC + 2]
        g_rope = self.W[OFF_GATES_SC + 3]
        g_moe = self.W[OFF_GATES_SC + 4]

        e_vocab = self._slice("E_vocab", VOCAB * D).view(VOCAB, D)
        h_engram = self._slice("H_engram", 4096 * D).view(4096, D)
        m_ep_val = self._slice("M_episodic", 1024 * D).view(1024, D)[512:]

        bi_slot, tri_slot, ep_slot = self._xor_engrams(seq_ids)
        raw_in = (
            F.embedding(seq_ids, e_vocab)
            + g_eng * (0.62 * F.embedding(bi_slot, h_engram) + 0.38 * F.embedding(tri_slot, h_engram))
        ) * gates
        x, _ = self.norm64(raw_in)

        # 2x7-scale causal dyadic MERA
        cone = x + g_ep * F.embedding(ep_slot, m_ep_val) * gates
        u_mera = self._slice("U_mera", 14 * 2048).view(14, 2048)
        t_tree = self._slice("T_tree", 14 * 6144).view(14, 6144)

        cone_adds: List[torch.Tensor] = []
        for blk in range(2):
            for s in range(7):
                lag = LAGS_7[s]
                if T <= lag:
                    continue
                sc_idx = blk * 7 + s
                x_lag = x[:, :-lag, :]
                x_cur = x[:, lag:, :]

                u_raw = u_mera[sc_idx]
                u1 = u_raw[:1024].view(D, 16) * self.mask_u1
                u2 = u_raw[1024:].view(16, D) * self.mask_u2
                lat16 = torch.matmul(x_lag, u1)
                u_dis = torch.matmul(lat16, u2) * gates

                t_raw = t_tree[sc_idx]
                t1 = t_raw[:2048].view(D, 32)[self.d_idx, self.t_r_idx]
                t2 = t_raw[2048:4096].view(D, 32)[self.d_idx, self.t_r_idx]
                t3 = t_raw[4096:].view(32, D)[self.t_r_idx, self.d_idx]
                w_sc = g_mera / (1.0 + 0.42 * s + 0.35 * blk)
                contrib = w_sc * t3 * ((t1 * u_dis) * (t2 * x_cur)) * gates
                cone_adds.append(F.pad(contrib, (0, 0, lag, 0)))

        if cone_adds:
            for c_add in cone_adds:
                cone = cone + c_add
        h_cone, _ = self.norm64(cone)

        # 4-head RoPE causal sliding-window attention (window = 20)
        w_attn = self._slice("W_attn", 32_768)
        wq = w_attn[:4096].view(D, D)
        wk = w_attn[4096:8192].view(D, D)
        wv = w_attn[8192:12288].view(D, D)

        q_diag = wq[self.d_idx, self.d_idx]
        q_off = wq[self.d_idx, self.d_plus_9]
        k_diag = wk[self.d_idx, self.d_idx]
        k_off = wk[self.d_idx, self.d_plus_27]
        v_diag = wv[self.d_idx, self.d_idx]
        v_off = wv[self.d_idx, self.d_plus_9]

        q64 = h_cone * q_diag + h_cone[..., self.d_plus_9] * q_off
        k64 = h_cone * k_diag + h_cone[..., self.d_plus_27] * k_off
        v64 = h_cone * v_diag + h_cone[..., self.d_plus_9] * v_off

        pos = torch.arange(T, device=device)
        qh = self._apply_rope(q64.view(B, T, 4, 16), pos).transpose(1, 2)  # [B, 4, T, 16]
        kh = self._apply_rope(k64.view(B, T, 4, 16), pos).transpose(1, 2)  # [B, 4, T, 16]
        vh = v64.view(B, T, 4, 16).transpose(1, 2)                          # [B, 4, T, 16]

        scores = torch.matmul(qh, kh.transpose(-2, -1)) * 0.25  # [B, 4, T, T]
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)              # pos - t
        valid = (diff >= 0) & (diff < ATTN_WINDOW)
        scores = scores.masked_fill(~valid.view(1, 1, T, T), -1e9)
        attn_w = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, vh).transpose(1, 2).contiguous().view(B, T, D)

        # Persistent STM linear EMA (stm_0 = [1, 0, ..., 0])
        z = h_cone + g_rope * attn_out
        tril_mask = (diff >= 0).to(dtype)
        m_ema = torch.where(diff >= 0, 0.40 * (0.60 ** diff.clamp(min=0).to(dtype)), torch.zeros_like(tril_mask))
        stm = torch.einsum("ts,bsd->btd", m_ema, z)
        stm_init = (0.60 ** (pos + 1).to(dtype)).view(1, T, 1)
        stm_d0 = stm[..., :1] + stm_init
        stm = torch.cat([stm_d0, stm[..., 1:]], dim=-1)

        pre_pk = (z + 0.30 * stm) * gates
        u_in, _ = self.norm64(pre_pk)

        # 256x256 Product-Key MoE
        e1, e2, w1, w2, aux_loss = self._route_pk_256(u_in)
        moe_vec = self._run_moe_chunked(u_in, e1, e2, w1, w2)

        pre_root = u_in + g_moe * moe_vec * gates
        t_root = self._slice("T_root", 4096).view(D, D)
        r_raw = torch.matmul(pre_root, t_root.t()) * gates
        h_out, r_norm = self.norm64(r_raw)

        inter = None
        if return_intermediates:
            inter = {
                "x": x,
                "h_cone": h_cone,
                "attn_out": attn_out,
                "u_in": u_in,
                "moe_vec": moe_vec,
                "pre_root": pre_root,
                "r_norm": r_norm.squeeze(-1),
                "e1": e1,
                "e2": e2,
                "w1": w1,
                "w2": w2,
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
        """
        Compute exact 32x64 Hierarchical Gauge-Cluster Cross-Entropy loss over positions
        where `targets != -100`. Returns `(total_loss, ce_loss, aux_loss)`.
        """
        h_out, env, aux_loss, _ = self.forward_hidden(seq_ids, vev=vev)
        beta = torch.abs(self.W[OFF_GATES_SC + 5]) * env

        valid_mask = targets != -100
        if not valid_mask.any():
            z = torch.zeros((), device=self.W.device, dtype=self.W.dtype)
            return z, z, z

        h_v = h_out[valid_mask]     # [N, 64]
        y_v = targets[valid_mask]   # [N]
        c_star = y_v >> 6           # [N]
        k_star = y_v & 63           # [N]

        e_clust = self._slice("E_cluster", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        b_clust = self.W[OFF_B_CLUST : OFF_B_CLUST + NUM_CLUSTERS]
        logits_c = beta * (torch.matmul(h_v, e_clust.t()) + b_clust)
        ce_c = F.cross_entropy(logits_c, c_star)

        e_vocab = self._slice("E_vocab", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab = self._slice("b_vocab", VOCAB).view(NUM_CLUSTERS, 64)
        e_sub = e_vocab[c_star]  # [N, 64, 64]
        b_sub = b_vocab[c_star]  # [N, 64]
        logits_f = beta * (torch.bmm(e_sub, h_v.unsqueeze(-1)).squeeze(-1) + b_sub)
        ce_f = F.cross_entropy(logits_f, k_star)

        ce_loss = ce_c + ce_f
        total_loss = ce_loss + aux_coeff * aux_loss
        return total_loss, ce_loss, aux_loss

    @torch.no_grad()
    def hierarchical_log_probs_2048(self, h_last: torch.Tensor, env: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact joint log P(tok) = log P(c) + log P(k|c) for all 2,048 tokens and entropy r_E."""
        beta = torch.abs(self.W[OFF_GATES_SC + 5]) * env
        e_clust = self._slice("E_cluster", NUM_CLUSTERS * D).view(NUM_CLUSTERS, D)
        b_clust = self.W[OFF_B_CLUST : OFF_B_CLUST + NUM_CLUSTERS]
        log_pc = F.log_softmax(beta * (torch.matmul(e_clust, h_last) + b_clust), dim=-1)  # [32]
        pc = torch.exp(log_pc)

        e_vocab = self._slice("E_vocab", VOCAB * D).view(NUM_CLUSTERS, 64, D)
        b_vocab = self._slice("b_vocab", VOCAB).view(NUM_CLUSTERS, 64)
        logits_f = beta * (torch.matmul(e_vocab, h_last) + b_vocab)  # [32, 64]
        log_pf = F.log_softmax(logits_f, dim=-1)
        pf = torch.exp(log_pf)

        joint = (log_pc.unsqueeze(-1) + log_pf).reshape(VOCAB)
        ent_c = -torch.sum(pc * log_pc)
        ent_f = -torch.sum(pc * torch.sum(pf * log_pf, dim=-1))
        r_e = (ent_c + ent_f) / math.log(VOCAB)
        return joint, r_e

    @torch.no_grad()
    def generate(
        self,
        codec: ArchAngel2048Codec,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.25,
        top_k: int = 6,
        rep_penalty: float = 1.18,
        vev: float = 246.22,
    ) -> Tuple[str, float]:
        self.eval()
        ids = codec.encode2048(f"Q: {prompt.strip()}\nA: ")
        if not ids:
            ids = [0]
        device = self.W.device
        out_ids: List[int] = []
        first_re = 1.0
        for step in range(max_new_tokens):
            ctx = ids[-192:]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            h_out, env, _, _ = self.forward_hidden(inp, vev=vev)
            log_p, r_e = self.hierarchical_log_probs_2048(h_out[0, -1], env)
            if step == 0:
                first_re = float(r_e.item())
            if rep_penalty > 1.0 and out_ids:
                seen = set(out_ids[-32:])
                for s_tok in seen:
                    if log_p[s_tok] < 0:
                        log_p[s_tok] *= rep_penalty
                    else:
                        log_p[s_tok] /= rep_penalty
            if temperature <= 0.0:
                nxt = int(torch.argmax(log_p).item())
            else:
                k = max(1, min(top_k, VOCAB))
                vals, idxs = torch.topk(log_p / temperature, k=k)
                probs = F.softmax(vals, dim=-1)
                pick = torch.multinomial(probs, num_samples=1).item()
                nxt = int(idxs[pick].item())
            if nxt == EOS_TOK:
                break
            out_ids.append(nxt)
            ids.append(nxt)
            if len(out_ids) >= 3 and codec.decode2048(out_ids[-3:]).endswith("\nQ:"):
                out_ids = out_ids[:-3]
                break
        return codec.decode2048(out_ids).strip(), first_re

    def compute_prompt_key_s63_np(self, codec: ArchAngel2048Codec, q_str: str, w_np: np.ndarray) -> np.ndarray:
        """Exact replica of `computePromptKeyS63(qStr, gates, out64)` at SM VEV 246.22 GeV."""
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
                bi = xor_engram_bigram_np(ids[i - 1], tok)
                acc += 0.68 * h_e[bi] * gates
            if i >= 2:
                tri = xor_engram_trigram_np(ids[i - 2], ids[i - 1], tok)
                acc += 0.44 * h_e[tri] * gates
        n2 = float(np.sum(acc * acc)) + 1e-12
        return (acc / math.sqrt(n2)).astype(np.float32)

    def refresh_episodic_keys(self, codec: ArchAngel2048Codec, dialogues: Sequence[Tuple[str, str]]) -> None:
        with torch.no_grad():
            w_np = self.W.detach().cpu().numpy().copy()
            for i, (q, _) in enumerate(dialogues[:512]):
                key = self.compute_prompt_key_s63_np(codec, q, w_np)
                start = OFF["M_episodic"] + i * D
                w_np[start : start + D] = key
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
        if len(raw_bytes) != TOTAL_BYTES:
            raise RuntimeError(f"Byte length mismatch: {len(raw_bytes)} != {TOTAL_BYTES}")
        out_bin.write_bytes(raw_bytes)
        if out_bin.stat().st_size != TOTAL_BYTES:
            raise RuntimeError(f"Disk size mismatch for {out_bin}")

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        meta: Dict[str, object] = {
            "model": "ArchAngel Multiverse-17B Tablet Core",
            "filename": out_bin.name,
            "total_floats": TOTAL_FLOATS,
            "total_bytes": TOTAL_BYTES,
            "virtual_params": VIRTUAL_TOTAL_PARAMS,
            "sha256": sha256,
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
    def load_checkpoint(cls, bin_path: str | Path, device: str | torch.device = "cpu") -> "ArchAngel17BMeraGPU":
        raw = Path(bin_path).read_bytes()
        if len(raw) != TOTAL_BYTES:
            raise ValueError(f"Expected exactly {TOTAL_BYTES} bytes, got {len(raw)}")
        arr = np.frombuffer(raw, dtype="<f4").copy()
        if not np.isfinite(arr).all():
            raise ValueError("Checkpoint contains non-finite float32 values.")
        model = cls(init_weights=arr)
        return model.to(device)


# ============================================================================
# 6. OFFLINE + ONLINE STREAMING HUGGINGFACE / CUSTOM DATASET LOADER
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


def _extract_qa_from_row(row: Dict[str, object]) -> Optional[Tuple[str, str]]:
    if "instruction" in row and "response" in row:
        inst = str(row.get("instruction") or "").strip()
        ctx = str(row.get("context") or "").strip()
        resp = str(row.get("response") or "").strip()
        if inst and resp:
            q = f"{inst}\nContext: {ctx[:220]}" if ctx else inst
            return q[:320], resp[:420]
    if "question" in row and ("correct_answer" in row or "answer" in row):
        q = str(row.get("question") or "").strip()
        a = str(row.get("correct_answer") or row.get("answer") or "").strip()
        sup = str(row.get("support") or "").strip()
        if q and a:
            ans = f"{a}. {sup[:220]}".strip() if sup else a
            return q[:320], ans[:420]
    if "q" in row and "a" in row:
        q = str(row["q"]).strip()
        a = str(row["a"]).strip()
        if q and a:
            return q[:320], a[:420]
    if "prompt" in row and "completion" in row:
        q = str(row["prompt"]).strip()
        a = str(row["completion"]).strip()
        if q and a:
            return q[:320], a[:420]
    if "text" in row:
        txt = str(row["text"]).strip()
        if len(txt) >= 24:
            split_at = len(txt) // 3
            return txt[:split_at].strip(), txt[split_at:].strip()[:420]
    return None


def load_custom_qa_pairs(path: str | Path) -> List[Tuple[str, str]]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace").strip()
    pairs: List[Tuple[str, str]] = []
    if p.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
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
                    pairs.append((str(item[0]).strip(), str(item[1]).strip()))
    else:
        # Plain text: split into Q/A lines or overlapping paragraph chunks
        paras = [blk.strip() for blk in re.split(r"\n\s*\n+", raw) if len(blk.strip()) >= 16]
        for blk in paras:
            if blk.startswith("Q:") and "\nA:" in blk:
                q_part, a_part = blk.split("\nA:", 1)
                pairs.append((q_part[2:].strip()[:320], a_part.strip()[:420]))
            else:
                words = blk.split()
                if len(words) >= 8:
                    cut = max(4, min(14, len(words) // 3))
                    pairs.append((" ".join(words[:cut])[:320], " ".join(words[cut:])[:420]))
    return pairs


def _fetch_hf_rows_http(dataset: str, config: str = "default", split: str = "train", limit: int = 200) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    offset = 0
    while len(pairs) < limit:
        length = min(100, limit - len(pairs))
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "ArchAngel-17B-GPU-Trainer/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows") or []
        if not rows:
            break
        for r in rows:
            qa = _extract_qa_from_row(r.get("row") or {})
            if qa:
                pairs.append(qa)
        offset += len(rows)
        if len(rows) < length:
            break
    return pairs


def load_online_qa_pairs(dataset_mix: str = "assistant_stem_archangel", max_pairs: int = 2000) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Stream public instruction & STEM Q&A pairs from HuggingFace.
    Uses `datasets.load_dataset(..., streaming=True)` if installed, falling back to
    HuggingFace's public `datasets-server` HTTP endpoint. Fails gracefully offline.
    """
    if max_pairs <= 0:
        return [], []
    if dataset_mix == "conversational_dolly_oasst":
        specs = [("databricks/databricks-dolly-15k", "default", "train", max_pairs)]
    elif dataset_mix == "stem_sciq_physics":
        specs = [("allenai/sciq", "default", "train", max_pairs)]
    else:
        half = max(1, max_pairs // 2)
        specs = [
            ("databricks/databricks-dolly-15k", "default", "train", half),
            ("allenai/sciq", "default", "train", max_pairs - half),
        ]

    collected: List[Tuple[str, str]] = []
    sources_used: List[str] = []

    try:
        from datasets import load_dataset  # type: ignore

        have_hf = True
    except Exception:
        have_hf = False

    for ds_name, cfg, split, target_n in specs:
        got: List[Tuple[str, str]] = []
        if have_hf:
            try:
                stream = load_dataset(ds_name, cfg, split=split, streaming=True)
                for row in stream:
                    qa = _extract_qa_from_row(row)
                    if qa:
                        got.append(qa)
                        if len(got) >= target_n:
                            break
            except Exception:
                got = []
        if not got:
            try:
                got = _fetch_hf_rows_http(ds_name, config=cfg, split=split, limit=target_n)
            except Exception:
                got = []
        if got:
            collected.extend(got)
            sources_used.append(f"{ds_name}:{len(got)}")
    return collected, sources_used


# ============================================================================
# 7. BATCHING & TRAINING LOOP (CUDA / MPS / CPU)
# ============================================================================
def compile_examples(
    codec: ArchAngel2048Codec,
    dialogues: Sequence[Tuple[str, str]],
    max_seq_len: int = 160,
) -> List[Tuple[List[int], int]]:
    compiled: List[Tuple[List[int], int]] = []
    for q, a in dialogues:
        pre = codec.encode2048(f"Q: {q}\nA: ")
        ans = codec.encode2048(a)
        if not ans or len(pre) >= max_seq_len - 2:
            continue
        full = (pre + ans + [EOS_TOK])[:max_seq_len]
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


def train_archangel_gpu(
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 8e-3,
    weight_decay: float = 1e-4,
    dataset_mix: str = "assistant_stem_archangel",
    max_online_pairs: int = 0,
    max_seq_len: int = 160,
    custom_data: Optional[str | Path] = None,
    resume_bin: Optional[str | Path] = None,
    out_bin: str | Path = DEFAULT_WEIGHTS_FILENAME,
    out_meta: Optional[str | Path] = DEFAULT_META_FILENAME,
    device_str: Optional[str] = None,
    log_every: int = 40,
    seed: int = 20261226,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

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
    online_pairs: List[Tuple[str, str]] = []
    online_sources: List[str] = []
    if max_online_pairs > 0 and dataset_mix != "custom_upload":
        online_pairs, online_sources = load_online_qa_pairs(dataset_mix=dataset_mix, max_pairs=max_online_pairs)

    custom_pairs: List[Tuple[str, str]] = []
    if custom_data:
        custom_pairs = load_custom_qa_pairs(custom_data)

    all_dialogues = list(core_pairs) + custom_pairs + online_pairs
    compiled_core = compile_examples(codec, core_pairs + custom_pairs, max_seq_len=max_seq_len)
    compiled_online = compile_examples(codec, online_pairs, max_seq_len=max_seq_len)
    if not compiled_core and not compiled_online:
        raise RuntimeError("No valid training examples compiled.")

    if resume_bin and Path(resume_bin).exists():
        model = ArchAngel17BMeraGPU.load_checkpoint(resume_bin, device=device)
        resumed = True
    else:
        model = ArchAngel17BMeraGPU().to(device)
        resumed = False

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    warmup = max(1, steps // 10)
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

    model.train()
    use_amp = device.type == "cuda"
    print(
        f"[ArchAngel-17B GPU] device={device} resumed={resumed} "
        f"core_examples={len(compiled_core)} online_examples={len(compiled_online)} "
        f"steps={steps} batch={batch_size} lr={lr} amp={use_amp}"
    )

    for step in range(steps):
        cur_lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Always blend core ArchAngel curriculum (50%+ when online data is present)
        if compiled_online:
            n_core = max(1, batch_size // 2)
            n_on = batch_size - n_core
            c_idx = rng.integers(0, len(compiled_core), size=n_core)
            o_idx = rng.integers(0, len(compiled_online), size=n_on)
            batch_pool = compiled_core + compiled_online
            idx_list = list(c_idx) + [len(compiled_core) + int(j) for j in o_idx]
        else:
            batch_pool = compiled_core
            idx_list = [int(j) for j in rng.integers(0, len(compiled_core), size=batch_size)]

        inp, tgt, n_tok = build_batch(batch_pool, idx_list, device=device)
        opt.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                loss, ce_loss, aux_loss = model.compute_loss(inp, tgt, vev=246.22)
        else:
            loss, ce_loss, aux_loss = model.compute_loss(inp, tgt, vev=246.22)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ce_val = float(ce_loss.item())
        last_ce = ce_val
        recent_ce.append(ce_val)
        if len(recent_ce) > 25:
            recent_ce.pop(0)
        total_tokens += n_tok

        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            avg_ce = sum(recent_ce) / len(recent_ce)
            ppl = math.exp(min(20.0, avg_ce))
            print(
                f"  step {step + 1:4d}/{steps} | ce={avg_ce:.4f} | ppl={ppl:.2f} | "
                f"aux={float(aux_loss.item()):.3f} | lr={cur_lr:.5f} | {total_tokens / elapsed:,.0f} tok/s"
            )

    elapsed_total = time.perf_counter() - t_start
    # Evaluate exact average CE across the first 32 base/general dialogues
    model.eval()
    eval_ce_vals: List[float] = []
    with torch.no_grad():
        eval_items = compiled_core[: min(32, len(compiled_core))]
        for e0 in range(0, len(eval_items), 16):
            sub_idx = list(range(e0, min(len(eval_items), e0 + 16)))
            einp, etgt, _ = build_batch(eval_items, sub_idx, device=device)
            _, e_ce, _ = model.compute_loss(einp, etgt, vev=246.22, aux_coeff=0.0)
            eval_ce_vals.append(float(e_ce.item()))
    eval_ce = sum(eval_ce_vals) / max(1, len(eval_ce_vals))
    eval_ppl = math.exp(min(20.0, eval_ce))

    sample_prompts = [
        "What is ArchAngel Multiverse-17B Tablet?",
        "What is the capital of France?",
        "How can I train you on a GPU from my tablet?",
    ]
    samples = []
    for sp in sample_prompts:
        ans, r_e = model.generate(codec, sp, max_new_tokens=96, temperature=0.0)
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
            "device": str(device),
            "elapsed_seconds": round(elapsed_total, 2),
            "tokens_trained": total_tokens,
            "tokens_per_second": round(total_tokens / max(1e-6, elapsed_total), 1),
            "final_train_ce": round(last_ce, 5),
            "final_loss": round(eval_ce, 5),
            "perplexity": round(eval_ppl, 3),
            "dataset_mix": dataset_mix,
            "dataset_summary": {
                "core_examples": len(compiled_core),
                "custom_examples": len(custom_pairs),
                "online_examples": len(compiled_online),
                "online_sources": online_sources,
            },
            "sample_generations": samples,
        },
    )
    print(f"[Exported] {out_bin} ({TOTAL_BYTES:,} bytes, sha256={str(meta['sha256'])[:16]}..., eval_ce={eval_ce:.4f}, ppl={eval_ppl:.2f})")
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
    """
    Push `.bin` + `.meta.json` onto a clean single-commit orphan branch so tablets can
    pull CORS-free from `raw.githubusercontent.com/<repo>/<branch>/<filename>` without
    ever bloating `main` history.
    """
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
        readme = tmp / "README.md"
        readme.write_text(
            f"# ArchAngel Multiverse-17B Tablet — Published Weights\n\n"
            f"- Binary: `{DEFAULT_WEIGHTS_FILENAME}` (`{TOTAL_BYTES}` bytes = `8.00 MiB`)\n"
            f"- Metadata: `{DEFAULT_META_FILENAME}`\n"
            f"- Updated: `{dt.datetime.now(dt.timezone.utc).isoformat()}`\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-b", branch], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.name", "ArchAngel GPU Trainer"], cwd=tmp, check=True)
        subprocess.run(["git", "config", "user.email", "archangel-trainer@users.noreply.github.com"], cwd=tmp, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp, check=True)
        subprocess.run(["git", "commit", "-m", "weights: update ArchAngel Multiverse-17B 8.00 MiB core checkpoint"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        proc = subprocess.run(["git", "push", "--force", remote_url, f"HEAD:refs/heads/{branch}"], cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0:
            # Redact token before raising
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
        raise ValueError("hf_repo (e.g. 'username/archangel-17b-core') is required.")
    from huggingface_hub import HfApi  # type: ignore

    token = hf_token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(bin_path),
        path_in_repo=DEFAULT_WEIGHTS_FILENAME,
        repo_id=hf_repo,
        repo_type="model",
    )
    if meta_path and Path(meta_path).exists():
        api.upload_file(
            path_or_fileobj=str(meta_path),
            path_in_repo=DEFAULT_META_FILENAME,
            repo_id=hf_repo,
            repo_type="model",
        )
    return f"https://huggingface.co/{hf_repo}/resolve/main/{DEFAULT_WEIGHTS_FILENAME}"


# ============================================================================
# 9. SELF-TEST & CLI
# ============================================================================
def run_selftest() -> None:
    codec = ArchAngel2048Codec()
    assert len(codec.subwords) == 1792, f"Expected 1792 subwords, got {len(codec.subwords)}"
    sample = "ArchAngel Multiverse-17B: 2 + 2 = 4 & v = 246.22 GeV 🚀"
    enc = codec.encode2048(sample)
    assert codec.decode2048(enc) == sample, "Lossless UTF-8 round-trip failed!"

    model = ArchAngel17BMeraGPU()
    assert model.W.numel() == TOTAL_FLOATS
    # v = 0 singularity check -> exact ln(2048) = 7.624618986...
    seq = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    tgt = torch.tensor([[-100, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        _, ce0, _ = model.compute_loss(seq, tgt, vev=0.0)
    expected_ln_v = math.log(VOCAB)
    assert abs(float(ce0.item()) - expected_ln_v) < 1e-4, f"v=0 CE mismatch: {ce0.item()} vs {expected_ln_v}"

    # Verify gradient flows through all active parameter slices
    model.zero_grad(set_to_none=True)
    loss, ce_before, _ = model.compute_loss(seq, tgt, vev=246.22)
    loss.backward()
    assert model.W.grad is not None and torch.isfinite(model.W.grad).all()
    assert float(model.W.grad[OFF["E_vocab"] : OFF["E_vocab"] + VOCAB * D].abs().sum().item()) > 0.0
    assert float(model.W.grad[OFF["U_mera"] : OFF["U_mera"] + 28672].abs().sum().item()) > 0.0
    assert float(model.W.grad[OFF["T_root"] : OFF["T_root"] + 4096].abs().sum().item()) > 0.0
    print(f"SELFTEST PASSED: vocab={VOCAB}, floats={TOTAL_FLOATS}, v0_CE={ce0.item():.6f}, ce_sm={ce_before.item():.4f}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ArchAngel Multiverse-17B GPU Trainer & Publisher")
    parser.add_argument("--selftest", action="store_true", help="Run layout, codec, v=0 singularity, and grad checks")
    parser.add_argument("--train-starter", action="store_true", help="Train a fast baseline checkpoint over curated curriculum")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dataset-mix", default="assistant_stem_archangel")
    parser.add_argument("--max-online-pairs", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--custom-data", default=None)
    parser.add_argument("--resume-bin", default=None)
    parser.add_argument("--out-bin", default=DEFAULT_WEIGHTS_FILENAME)
    parser.add_argument("--out-meta", default=DEFAULT_META_FILENAME)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--publish-github", action="store_true")
    parser.add_argument("--github-repo", default="Kick0/llm-zero-refusal-fdie")
    parser.add_argument("--github-branch", default="weights")
    parser.add_argument("--publish-hf", default=None, help="Optional HF repo ID (e.g. user/archangel-17b-core)")
    args = parser.parse_args(argv)

    if args.selftest:
        run_selftest()
        return 0

    preset_name = args.preset or ("starter_cpu" if args.train_starter else "quick_3min")
    cfg = dict(PRESETS[preset_name])
    steps = args.steps if args.steps is not None else int(cfg["steps"])
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["batch_size"])
    lr = args.lr if args.lr is not None else float(cfg["lr"])
    max_online = args.max_online_pairs if args.max_online_pairs is not None else int(cfg["max_online_pairs"])
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else int(cfg["max_seq_len"])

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
    )

    if args.publish_github:
        url = publish_weights_to_github(
            bin_path=args.out_bin,
            meta_path=args.out_meta,
            repo=args.github_repo,
            branch=args.github_branch,
        )
        print(f"[Published GitHub] {url}")

    if args.publish_hf:
        url = publish_weights_to_huggingface(
            bin_path=args.out_bin,
            meta_path=args.out_meta,
            hf_repo=args.publish_hf,
        )
        print(f"[Published HF] {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
