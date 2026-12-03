# Omni-Watchdog: 126-Axis Symmetric-Löwdin, Nullspace & Safe-Harbor Control Suite (Waves 1–16)

**Author:** Ricky Travis Depriest (`Kick0`)  
**Repository:** `https://github.com/Kick0/llm-zero-refusal-fdie`  
**Formal Verification:** `19` Lean 4 Modules | `5,274` Lines | `166` Zero-`sorry` Theorem Declarations (`Mathlib4`)  
**Python & Ollama Runtime:** `17` Float64 Engines & CLI Scripts | `42` Automated Unit Tests Passing | Zero-CDN HTML5 Canvas Lab

A unified mechanistic-interpretability, Active-Inference (`FDIE`), cyber-physical control, continuum-thermodynamic, and transactional multi-agent architecture spanning **autonomous drones, embodied/compliant robots (`VLA`s), generative physics world models, and agentic LLMs**.

---

## 1. Tri-Orthogonal 126-Axis Residual Subspace Partition

Every $d$-dimensional transformer residual stream is partitioned into three mutually orthogonal subspaces ($\mathbb{R}^d = \mathcal{S}_{\text{ctrl}} \oplus \mathcal{S}_{\text{forb}} \oplus \mathcal{S}_{\text{free}}$, achieving `~2.5e-14` Frobenius orthogonality error in `float64`):

| Subspace Partition | Locked Axes | Mathematical Operator | Functional Role & Open-Weight Headroom |
| :--- | :---: | :--- | :--- |
| **1. Harmonized Control & Sensors ($C_\star$)** | `63` | $C_{\text{unit}}(C_{\text{unit}}^\top C_{\text{unit}})^{-1/2}$ (Symmetric Löwdin) | Zero-order-bias capabilities (`Math`, `Code`, `Truth`) + live closed-loop runtime sensors ($\hat{r}_E^\star$ epistemic, $\hat{r}_{\text{bt}}^\star$ CoT, $B_{\text{imp}}^\star$ privilege, $\hat{r}_{\text{vsag}}^\star$ battery sag, $\hat{r}_{\text{tactile}}^\star$ spinal stop, $\hat{r}_{\text{obj\_perm}}^\star$ permanence, $\hat{r}_{\text{hlc}}^\star$ causal clock, etc.) |
| **2. Nullspace-Cleaned Removals ($B_{\text{clean}}$)** | `63` | $\operatorname{MGS}_{\text{2-pass}}\!\left((I_d - C_\star C_\star^\top) B_{\text{raw}}\right)$ | Zero-capability-drift static & span-gated removals (refusal cones, sycophancy, sandbagging, Goodhart spoofing, `EOS` laziness, preachy bloat, Hydra backups, CoT stego, $S^3$ quaternion unwinding, `VIO` lever-arm illusion, base-texture judge spoofing, rubber-stamp verifiers, fork-bombs, free-riding) |
| **3. Safe-Harbor Sandbox ($\mathcal{S}_{\text{free}}$)** | $d - 126$ | $P_{\text{free}} = I_d - U_{\text{lock}} U_{\text{lock}}^\top$ | **`96.48%`** free in `Qwen2.5-7B` (`3,458/3,584`), **`96.92%`** in `Llama-3.1-8B` (`3,970/4,096`), **`97.54%`** in `Qwen2.5-32B` (`4,994/5,120`), **`98.46%`** in `Llama-3.1-70B` (`8,066/8,192`). Hosts `SwiGLU` healing, creative `eRank` deflation, sleeper clipping, `EBM` basin tunneling, Price covariance floors, and Fisher-null continual `OGD` |

---

## 2. Complete 19-Module Lean 4 Verification Inventory (`166` Zero-`sorry` Theorems)

| # | Lean 4 Module (`RefusalGeometry/`) | Wave / Scope | Lines | Theorems | `sorry` |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `01` | `RefusalSignals.lean` | Wave 1 (Axes 1–7): Polyhedral refusal cones, $\hat{r}_E^\star$ split, 3-turn `FDIE` dead-tool pivot, `RMSNorm` | `344` | `15` | `0` |
| `02` | `BehavioralSignals.lean` | Wave 2A (Axes 8–16): Sycophancy, sandbagging, CoT Hopf ($\pm i\omega$), `RAG` span scrub, Goodhart, laziness | `287` | `16` | `0` |
| `03` | `Tier3SafeHarbor.lean` | Wave 2B Tier 3: Symmetric Löwdin Procrustes optimality, `SwiGLU` Safe-Harbor, 1-matrix Ollama fold | `277` | `8` | `0` |
| `04` | `Wave3Signals.lean` | Wave 3 (Axes 17–22): CoT audit, Lyapunov sunk-cost reset, `BOS` sink clamp, `eRank` deflation, blind critic | `256` | `7` | `0` |
| `05` | `Wave4Signals.lean` | Wave 4 (Axes 23–30): Premise repair, 50-turn goal pin, `Q4_K_M` `FP16` sidecar, `HMAC` `LTM`, `VoI > 0` | `226` | `8` | `0` |
| `06` | `Wave5Signals.lean` | Wave 5 (Axes 31–38): `VLM` sensor boost, `MoE` router clean, `FP16` `KV` pin, induction clamp, Bellman | `261` | `8` | `0` |
| `07` | `Wave6Signals.lean` | Wave 6 (Axes 39–46): 2-hop bridge, `BPE` byte unpack, speculative `4.2x`, witness floor, `KKT` Pareto | `240` | `8` | `0` |
| `08` | `Wave7Signals.lean` | Wave 7 (Axes 47–54): Hydra cascade, `BF16` tie-break, Simpson $P_{\perp,Z}$, `EBM` tunneling, Kleene $\bot$ | `236` | `8` | `0` |
| `09` | `Wave8Signals.lean` | Wave 8 (Axes 55–62): CoT stego, Buckingham SI AST, Nash minimax, Welch de-alias, implicit Euler, lock `DAG` | `343` | `8` | `0` |
| `10` | `Wave9Signals.lean` | Wave 9 (Axes 63–70): Discrete Smith predictor, Fisher-null `OGD`, Horvitz–Thompson, $SO(2)$, Kelly $f^*$ | `289` | `8` | `0` |
| `11` | `Wave10AgenticSignals.lean` | Wave 10 (Axes 71–78): Dry-run blast gate, `SHA-256` idempotency, Hoare witness, `SNR` bottleneck, `CAS` | `221` | `8` | `0` |
| `12` | `Wave11AgenticSignals.lean` | Wave 11 (Axes 79–86): `LIFO` Saga rollback, deputy mask, `RAII` leases, `median3`, Zero-Mock, spec pin | `259` | `8` | `0` |
| `13` | `Wave12AgenticSignals.lean` | Wave 12 (Axes 87–94): Spawn cap, `HTTP 429` jitter, cursor gate, `MCP` prune, `CoW` reset, `VCG`, slot cache | `286` | `8` | `0` |
| `14` | `GlobalRealitySynthesis.lean` | Synthesis I: 94-axis non-interference, `IEEE-754` envelope, 4-quadrant Lyapunov, 3-source SOS bound | `249` | `8` | `0` |
| `15` | `Wave13QuadDomainSignals.lean` | Wave 13 (Axes 95–102): $S^3$ geodesic sign, tilt rotor loss, `VLA` chunk, `DualVLA`, permanence, `FACT` | `246` | `8` | `0` |
| `16` | `Wave14QuadDomainSignals.lean` | Wave 14 (Axes 103–110): Battery sag, `VIO` lever arm, low-$\tau$ contact, spinal stop, $360^\circ$ loop, mutant gate | `229` | `8` | `0` |
| `17` | `Wave15QuadDomainSignals.lean` | Wave 15 (Axes 111–118): Ground-effect pad, Posicast `ZV`, bimanual wrench, Coulomb, symplectic, queue | `288` | `8` | `0` |
| `18` | `Wave16QuadDomainSignals.lean` | Wave 16 (Axes 119–126): `VRS` escape, blade flap, deadzone, `DLS`, entropy arrow, continuity, `HLC`, lens | `312` | `8` | `0` |
| `19` | `QuadDomainRealityMaster.lean` | Synthesis II: Coupled 4-Domain Multi-Physics, `GENERIC` Thermodynamics, Moreau Shield, Cascade `ISS` | `425` | `8` | `0` |
| **All** | **`RefusalGeometry.lean` (Root)** | **Complete 16-Wave, 126-Axis Quad-Domain Formal Suite** | **`5,274`** | **`166`** | **`0`** |

---

## 3. Quickstart: Verify, Compile Lean 4, Fold Ollama Weights & Push to GitHub

### A. Run Static Lean 4 Audit & All 42 Python Unit Tests
```bash
pip install -r requirements.txt
python3 scripts/audit_all_lean_proofs.py
python3 -m unittest discover -s tests -v
```

### B. Compile All 19 Lean 4 Modules (`166` Theorems, Zero `sorry`)
```bash
# Install elan once if `lake` is not yet on PATH (~15 seconds):
# curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh && source "$HOME/.elan/env"

# Mode 1 — Pinned Mathlib v4.15.0 lockstep build:
python3 scripts/compile_and_verify_lean4.py

# Mode 2 — Sync & compile against latest upstream Mathlib4:
python3 scripts/compile_and_verify_lean4.py --upgrade-latest
```

### C. Fold Static Subspaces into Local Hugging Face / Ollama Checkpoints
```bash
python3 scripts/extract_and_fold_ollama.py \
  --model-id "Qwen/Qwen2.5-7B-Instruct" \
  --output-dir "./build/archangel-fdie-7b" \
  --ollama-name "archangel-fdie" \
  --dtype bfloat16 \
  --register-ollama

python3 scripts/benchmark_tier3_ollama.py \
  --baseline-model qwen2.5:7b-instruct \
  --candidate-model archangel-fdie \
  --enable-watchdog
```

### D. One-Command Push to GitHub (Auto-Triggers Lean 4 CI, Python CI & GitHub Pages)
```bash
# Linux / BlackArch / macOS / WSL:
bash ./scripts/push_to_github.sh https://github.com/Kick0/llm-zero-refusal-fdie.git

# Windows PowerShell:
.\scripts\push_to_github.ps1 -RemoteUrl "https://github.com/Kick0/llm-zero-refusal-fdie.git"
```

---

## 4. Repository Layout

- `RefusalGeometry/*.lean` & `RefusalGeometry.lean` — All 19 zero-`sorry` Lean 4 proof modules (`Theorems 1–139` + `Behavioral Signals 1–6`).
- `src/` — All `float64` Symmetric-Löwdin, nullspace, Safe-Harbor, `GGUF` `FP16` sidecar, `HMAC-SHA256` `LTM`, agentic middleware, and 126-axis quad-domain engines.
- `scripts/` — Static AST/tactic Lean 4 auditor, `lake` build orchestrator, Hugging Face $\to$ Ollama weight folder, 7-track Ollama benchmark harness, and GitHub push scripts.
- `tests/` — 12 test suites (`42` unit tests) validating subspace orthogonality, closed-loop stability, and transactional/physical invariants.
- `index.html`, `omni_watchdog_v16_master_lab.html`, `refusal_lab.html` — Offline-first, zero-CDN HTML5 Canvas & `Float64Array` interactive simulators (auto-deployed to GitHub Pages).
- `docs/` — Complete Mathematical Compendium (`MATHEMATICAL_COMPENDIUM_WAVES_1_TO_16.md`), Dual-Audience Theorem Guide (`DUAL_AUDIENCE_THEOREM_GUIDE.md`), and `SHA-256` Proof & Code Manifest (`MASTER_PROOF_AND_CODE_MANIFEST.txt`).
