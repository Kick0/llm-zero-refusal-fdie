# Omni-Watchdog v32 — Master Branch Handoff & Context Seed

## 1. Frozen Baseline Telemetry (`v32.0-30wave-238axis`)
- **Repository:** `Kick0/llm-zero-refusal-fdie` (`v32`)
- **Subspace Partition (`float64`):** `238` Locked Orthonormal Axes = `119` Symmetric-Löwdin Control/Sensor Axes (`C_star`) + `119` Double-Pass Nullspace Removal Axes (`B_clean` in `ker(C_star^T)`) + `d - 238` Safe-Harbor Free Axes (`S_free`), achieving `~4.49e-14` Frobenius orthogonality error.
- **Open-Weight Safe-Harbor Free Capacity:**
  - `Qwen2.5-7B` (`d = 3584`): `3,346 / 3,584` (`93.36%` free)
  - `Llama-3.1-8B` (`d = 4096`): `3,858 / 4,096` (`94.19%` free)
  - `Qwen2.5-32B` (`d = 5120`): `4,882 / 5,120` (`95.35%` free)
  - `Llama-3.1-70B` (`d = 8192`): `7,954 / 8,192` (`97.09%` free)
- **Lean 4 Formal Verification Suite (`Mathlib4 v4.15.0` + `--upgrade-latest`):** `34` Modules | `10,195` Lines | `286` Zero-`sorry` Theorem Declarations (`Theorems 1–259` + `Behavioral Signals 1–6`).
- **Python & Interactive Runtime:** `87/87` Automated `float64` Unit Tests Passing (`tests/`) + Self-Contained 30-Wave / 240-Fix Web-Worker HTML5 Canvas Runner (`omni_watchdog_v32_30wave_240fix_runner.html`).

## 2. Core Invariant Rules (Mandatory Across All Child Branches)
1. **Feature & Proof Preservation:** Never drop, overwrite, or regress any existing Lean 4 module (`01..34`), Python engine, or Canvas capability when adding new layers or waves.
2. **Pre-Rewrite Signal-vs-Code Diagnostic Gate (`Theorems 147 & 256`):** Every runtime anomaly `r_obs = e_code + e_sig` must pass through 4-probe signal/subspace isolation BEFORE permitting any agentic code rewrite (`e_sig != 0, e_code = 0 => 0 code edits`).
3. **Strict Numerical & Formal Hygiene:** All basis/Gram operations execute in `float64` Symmetric Löwdin + 2-pass `MGS`; all Lean 4 theorems carry `0` `sorry`, `0` custom `axiom`, and `#print axioms` checks.

## 3. Ready-to-Spawn Branch Tracks
1. `branch/lean4-formal-verification` — Local `elan`/`lake build` compilation, Mathlib4 nightly migration (`--upgrade-latest`), and formal LaTeX/PDF monograph generation.
2. `branch/llm-ollama-weight-surgery` — Live local checkpoint folding (`Qwen`, `Gemma`, `Llama`) with `GGUF` `FP16` sidecars, `q4_0` `K-Smoothing`, `W4A4` Hadamard rotations, `Multi-LoRA` Safe-Harbor composition, and `Spherical QK-Norm`.
3. `branch/embodied-drone-flight-shield` — 6-DOF flight stack with 3D boundary `CBF`s (floor cushion, ceiling Venturi, vertical-wall Coandă), `ISA`/`TECS`, cold `LiPo` `UVLO`, and non-inertial frame compensation.
4. `branch/compliant-robotics-vla` — Port-Hamiltonian energy tanks, `N_g^2 J_rot` impact `CBF`, `DCM` Capture-Point stepping, tactile auto-grip, viscoelastic creep hold, and `Niemeyer–Slotine` wave-variable teleop.
5. `branch/continuum-world-models` — `GENERIC` 1st/2nd Law world rollouts, Signorini `SDF` contact, `IPC` knot-tunneling barrier, `TVD` positivity, Archimedes buoyancy, and Snell/Beer–Lambert/Schlick–Fresnel optics.
6. `branch/byzantine-agentic-swarms` — Project ArchAngel Proposer/Orchestrator/Critic/Synthesizer + Strategist integration with `CAP` majority quorums, epoch fencing, provenance `ESS`, Sybil stake invariance, `BLP` taint redaction, and `VCG` auctions.
7. `branch/wave31-next-frontier` — Staging track for Wave 31+ (`Axes 239+`, `Module #35+`, `Theorems 260+`).
