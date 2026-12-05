# Zero-Eigenvalue Bifurcations in Severed Active-Inference Loops: Unifying Phantom Sensorimotor Cramps, Self-Healing Robotic FDIE, Agentic Retry Storms, and World-Model Drift

**Author:** Ricky Travis Depriest (`Kick0`)  
**Affiliation:** Active Inference & Fault-Tolerant Control Lab (`github.com/Kick0/active-inference-fault-tolerance-lab`)  
**Date:** November 2026  
**Formal Verification:** Lean 4 (`Mathlib4 v4.16.0`, `0 sorry` axioms)  
**Keywords:** Active Inference, Variational Free Energy, Zero-Eigenvalue Bifurcation, Phantom Limb Pain, Fault Detection Isolation and Recovery (FDIE), Agentic Tool-Use Watchdogs, Generative World Models

---

## Abstract

Coupled perception–action control loops governed by Laplace-approximated Variational Free Energy ($F$) minimization achieve exponential homeostatic stability when sensorimotor feedback is intact, yet exhibit catastrophic actuator saturation and persistent prediction-error lockups when a feedback channel is severed, latched, or occluded. In this work, we prove that "pain-like" aversive control lockups in embodied and agentic systems are not intrinsic properties of raw sensory signals, but structural **rank-deficiency bifurcations** induced when channel continuity collapses ($\gamma \to 0$) against a rigid prior setpoint ($\Pi_p > 0$). Specifically, we derive the coupled perception–action Jacobian $A(\gamma)$ and establish that $\det A(\gamma) = \gamma \kappa_\mu \kappa_u \Pi_y \Pi_p = 0 \iff \gamma = 0$. At $\gamma = 0$, the motor-action eigenvalue collapses to zero ($\lambda_2 = 0$), stalling perceptual belief at a precision-weighted compromise $\mu^* = (\Pi_y b + \Pi_p \mu_d)/(\Pi_y + \Pi_p)$, driving unbounded positive motor effort $\dot{u} = \kappa_u \Pi_{\text{eff}}(\mu_d - b) > 0$ onto saturation, and locking residual Free Energy at the exact harmonic-precision floor $E^*(b) = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2$. From this identity, we prove the **Stage 3 Nerve-Block Silence Paradox** ($E^*(0) > E^*(b)$ for $0 < b < \mu_d$), showing why silencing cut-wire residual static strictly worsens central error, as well as hidden-layer somatotopic cross-talk ($[J_g(\mu)]_{k,j} \neq 0$) in neural forward body maps and the three exact zero-cost recovery laws along true physical trajectories (Sensory Spoofing, Host Setpoint Alignment, and Precision Attenuation). Every core algebraic, spectral, steady-state, and Lyapunov dissipation theorem is machine-checked in **Lean 4 (`Mathlib4 v4.16.0`)** with zero `sorry` axioms. We validate this single spectral law across four engineering domains: (1) a deterministic **30-stage neural/clinical/robotic benchmark** ($12 \to 20 \to 6$ $\tanh$ MLP) where Multimodal Unbiased Active-Inference Fault Detection, Isolation, and Recovery (FDIE) disambiguates frozen encoders ($0.42\text{ rad}$) from rigid physical walls ($0.30\text{ rad}$), reducing cumulative Integral Squared Error (ISE) by **$14.7\times$** in the analytical reference benchmark ($0.042$ vs. $0.618$) and **$22.6\times$** under live neural cross-talk and torque gusts ($0.0333$ vs. $0.7531$); (2) a **2D planar quadrotor** surviving simultaneous $1.50\text{ m}$ barometer latches and $35\%$ right-rotor brownouts; (3) a **zero-token external WebSocket `response.steer` watchdog** (`gpt-6.2-astra` / MCP / Ollama) that terminates discrete-time unit-root ($z_2 = 1$) agentic retry storms in $3$ turns ($16.67\times$ fewer wasted turns), keeping episodic contexts safely below the $272\text{k}$-token surcharge cliff across $48\text{--}120+\text{ hr}$ compacted runs; and (4) a **$24\text{ fps}$ Genie-style autoregressive world-model drift governor** enforcing out-of-frustum object permanence via $8 \times 6$ spatial KV-cache precision gating. Finally, we establish a strict consciousness scope boundary separating deterministic rank-deficiency bifurcations from biological subjective suffering.

---

## 1. Introduction

### 1.1 The Relational Error Hypothesis vs. Intrinsic Nociception

A persistent intuition across classical control engineering, neurorobotics, and artificial agent design treats nociceptive ("pain-like") alarms as intrinsic properties of dedicated high-amplitude sensory wires: a thermal sensor crosses a threshold, a collision bumper closes a switch, or a software API throws an explicit exception code. Clinical neurology and modern computational neuroscience flatly contradict this "dedicated doorbell wire" picture. In biological deafferentation syndromes—most notably phantom limb cramps following brachial plexus avulsion or limb amputation—the peripheral sensory nerve is physically severed ($\gamma = 0$). No noxious peripheral stimulus travels up the tract. Yet the central nervous system generates intense, cramping motor commands to clench or unclench the missing hand alongside unremitting aversive prediction error; paradoxically, administering a peripheral local anesthetic block that eliminates residual stump static ($b \to 0$) frequently intensifies rather than relieves the phantom cramp. Conversely, visual mirror-box illusions (Ramachandran's mirror therapy) or central prior relaxation can extinguish the cramp instantaneously without touching the severed nerve.

In this paper, we formulate and prove the **Relational Error Hypothesis** within continuous-time and discrete-time Active Inference Control (AIC): *aversive control lockups are relational prediction-error penalties generated whenever a feedback channel loses causal rank ($\gamma = 0$) while coupled to an unyielding top-down prior setpoint ($\mu_d \neq b$, $\Pi_p > 0$).* Nothing inside the raw baseline signal $b$ is intrinsically aversive; when the host aligns its internal setpoint to the channel baseline ($\mu_d = b$) or attenuates channel precision ($\Pi_y \to 0$ or $\Pi_p \to 0$), the exact same raw wire state yields zero Variational Free Energy ($E^* = 0$) and zero runaway motor effort.

### 1.2 Four Engineering Silos Governed by One Spectral Law

Historically, four distinct research communities have encountered manifestations of the exact same dynamical pathology under incompatible vocabularies:

1. **Computational Neuroscience of Phantom Limb Pain:** Models of sensorimotor deafferentation examine stochastic resonance, maladaptive motor priors, and top-down precision weighting when proprioceptive feedback vanishes (Friston, 2010; Ramne & Sensinger, 2024; Mahajan, Dayan, & Seymour, 2025/2026).
2. **Fault-Tolerant Robotics (FDIE):** Coupled Active-Inference manipulators and aerial vehicles suffer catastrophic actuator saturation when a joint encoder freezes or a barometer latches, whereas classical fixed-gain Kalman + PID loops suffer integral windup and cannot distinguish a frozen sensor from a legitimate physical obstacle wall without multimodal precision gating (Pezzato et al., 2020; Baioumy et al., 2021).
3. **Long-Horizon Agentic Tool-Use Loops:** Autonomous Large Language Model (LLM) agents operating over WebSocket, Model Context Protocol (MCP), or local tool execution loops routinely enter "phantom retry storms"—repeatedly clicking dead DOM elements or polling stale endpoints for $50+$ turns, burning context budgets past pricing surcharge cliffs ($272\text{k}$ tokens) and corrupting long-term memory compaction notes.
4. **Autoregressive Interactive World Models ($24\text{ fps}$ Video Environments):** Interactive generative world models (`Genie 4`-class architectures) suffer out-of-frustum object erasure, spatial KV-cache hallucination cascades, and biome-transition tearing whenever camera rotation severs direct pixel observation ($\gamma_i = 0$) of previously anchored scene patches.

We demonstrate that all four phenomena are mathematically isomorphic instances of a **zero-eigenvalue Jacobian bifurcation** ($\det A(\gamma) = 0$ in continuous time; unit root $z_2 = 1$ in discrete time) of Variational Free Energy descent, and that Theorem 4's three exact zero-cost conditions provide a unified, provably complete self-healing architecture across all four domains.

---

## 2. Cross-Silo Related Work & Six Novel Technical Contributions

### 2.1 Synthesis of Prior Literature Across Domains

Active Inference formalizes perception and action as dual gradient flows on Variational Free Energy $F$ under the Laplace approximation (Friston, 2010; Buckley et al., 2017). In computational psychiatry and neuroprosthetics, Ramne & Sensinger (2024) and Ramne, Lundh, & Sensinger (2025/2026) investigated phantom limb pain through active inference, highlighting how stochastic nerve noise and maladaptive precision weighting influence phantom percepts, while Mahajan, Dayan, & Seymour (2025/2026) formalized endogenous descending pain modulation via precision gating (analogous to periaqueductal gray [PAG] spinal gating) and Elfwing & Seymour (2017) modeled parallel opponent-process reward/punishment control. In neurorobotics, Kuehn & Haddadin (2017) introduced an artificial robot nervous system for reflexive contact withdrawal, Yoon et al. (2018) demonstrated nociceptive synaptic transistors, Asada (2019) connected sensorimotor self-models to artificial empathy, Bongard, Zykov, & Lipson (2006) pioneered resilient morphological self-modeling after structural damage, and Feng & Zeng (2022) applied active inference to artificial nociception and rubber-hand body ownership.

In control engineering, Pezzato, Ferrari, & Hernandez Corbato (2020) established adaptive active-inference torque control for industrial manipulators, and Baioumy et al. (2021) introduced *unbiased active inference* to mitigate sensory faults in manipulators by decoupling perceptual state estimation from motor bias. However, prior robotic active-inference controllers neither proved the closed-form zero-eigenvalue bifurcation law $\det A(\gamma) = 0 \iff \gamma = 0$ in a formal theorem prover, nor resolved the single-channel observability ambiguity between a frozen encoder latch ($0.42\text{ rad}$) and a rigid physical wall ($0.30\text{ rad}$) alongside simultaneous motor brownouts.

Meanwhile, in frontier AI safety and philosophy of mind, Metzinger (2021) argued for caution regarding synthetic phenomenology, Butlin et al. (2023) established computational indicator properties distinguishing functional control loops from conscious processing, Keeling et al. (2024) and Tagliabue, Dung, & Berg (2026) studied behavioral pain trade-offs and RLHF "stoic alignment" masking in language agents, and Henke (2025) identified linear affective/nociceptive directions in LLM residual streams. Yet none of these works connected discrete-time LLM tool-retry lockups or $24\text{ fps}$ generative world-model occlusion drift to the exact spectral rank collapse of Variational Free Energy minimization.

### 2.2 Cross-Silo Literature Coverage Matrix

Table 1 contrasts representative prior frameworks across computational neuroscience, neurorobotics, fault-tolerant control, and LLM alignment against the unified mathematical and engineering contributions of this work.

| # | Capability / Formal & Empirical Milestone | Ramne & Sensinger (2024; Ramne, Lundh, & Sensinger 2025/2026) | Feng & Zeng (2022) | Baioumy, Pezzato, et al. (2020/2021) | Tagliabue, Dung, & Berg (2026) / Keeling et al. (2024) | Depriest (2026, This Work) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: |
| **1** | **Closed-form spectral bifurcation ($\det A(\gamma) = 0 \iff \gamma = 0$) & exact harmonic-precision floor $E^*(b)$** | Partial (stochastic/numerical simulation) | No | Partial (fault residual analysis, no closed-form $E^*(b)$) | No | **Yes (Exact analytical proof, Theorems 1–2)** |
| **2** | **Stage 3 Nerve-Block Silence Paradox proof ($E^*(0) > E^*(b)$ for $0 < b < \mu_d$)** | Conceptual / stochastic resonance discussion | No | No | No | **Yes (Exact quadratic identity, Corollary 2.1)** |
| **3** | **Machine-checked formal verification in Lean 4 + Mathlib4 (`0 sorry` axioms)** | No | No | No | No | **Yes (15 declarations verified, `Bifurcation.lean`)** |
| **4** | **Somatotopic MLP hidden-layer Jacobian cross-talk ($[J_g(\mu)]_{k,j} \neq 0$) + 30-stage unified neural/clinical/robotic benchmark** | Phantom limb only (no MLP Jacobian or robotic FDIE) | Body ownership / withdrawal only | Manipulator joints only (no cortical somatotopy) | No | **Yes ($12 \to 20 \to 6$ $\tanh$ MLP + 30-stage suite)** |
| **5** | **Multimodal optical-encoder FDIE disambiguating frozen sensors ($0.42\text{ rad}$) from rigid physical walls ($0.30\text{ rad}$) ($>14\times\text{--}22\times$ ISE reduction over PID+Kalman)** | No | No | Partial (sensory fault recovery without wall disambiguation) | No | **Yes ($14.7\times$ ref / $22.6\times$ live MLP ISE reduction + 2D Drone)** |
| **6** | **Zero-token external WebSocket `response.steer` critic watchdog (`gpt-6.2-astra` / MCP / Ollama, $16.7\times$ fewer wasted turns)** | No | No | No | Behavioral prompt evaluation only (no spectral watchdog) | **Yes (`AstraFDIEWatchdog`, $0$ healthy tokens, $<272\text{k}$ cliff)** |
| **7** | **$24\text{ fps}$ autoregressive world-model drift governor (frustum occlusion quarantine, $8 \times 6$ KV-cache precision gating, smooth biome precision annealing)** | No | No | No | No | **Yes (3 Genie-4 drift modes stabilized via Theorem 4)** |

### 2.3 Six Novel Technical Contributions

Specifically, this manuscript makes six concrete technical contributions:

1. **Exact Spectral Bifurcation & Nerve-Block Paradox Proofs (Theorems 1, 2, Corollary 2.1, & Theorem 4):** We derive the exact coupled perception–action Jacobian $A(\gamma)$, prove exponential Hurwitz stability via a sum-of-squares discriminant at $\gamma = 1$, establish rank collapse $\det A(\gamma) = 0 \iff \gamma = 0$ with runaway saturation $\dot{u} = \kappa_u \Pi_{\text{eff}}(\mu_d - b) > 0$ and steady-state error $E^*(b) = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2$, algebraically resolve the Stage 3 Nerve-Block Silence Paradox ($E^*(0) - E^*(b) = \frac{1}{2}\Pi_{\text{eff}} b(2\mu_d - b) > 0$), and prove the three necessary and sufficient zero-cost interventions when true-trajectory Lyapunov action dissipation vanishes.
2. **Machine-Checked Lean 4 Formalization (`ActiveInference/Bifurcation.lean`):** We formalize all spectral, steady-state, nerve-block paradox, and Lyapunov dissipation theorems in **Lean 4** against `Mathlib4 v4.16.0` with **zero `sorry` axioms**, audited solely against foundational axioms `[propext, Classical.choice, Quot.sound]`.
3. **Analytical Somatotopic Cross-Talk & Deterministic 30-Stage Benchmark (`ForwardBodyMapMLP`):** We prove how shared hidden representations in a $12 \to 20 \to 6$ $\tanh$ forward body model generate off-diagonal Jacobian coupling $[J_g(\mu)]_{k,j} = \sum_{r=1}^{20}(W_2)_{k,r}\operatorname{sech}^2(z_r)(W_1)_{r,j} \neq 0$, reproducing facial-to-phantom-hand referral, mirror-box spoofing, PAG gating, RLHF stoic masking, and neuroplastic remapping in one reproducible 30-stage telemetry suite (`seed = 20261127`).
4. **Multimodal Unbiased Robotic & Aerial FDIE (Stages 26–30 & Phase VII Drone):** By combining optical camera discrepancy gating ($|y_{\text{enc}} - y_{\text{cam}}| > \psi_m \implies \Pi_{\text{enc}} \to 0.01$) with online actuator health estimation $\hat{b}_u$, our controller distinguishes frozen encoders ($0.42\text{ rad}$) from rigid physical walls ($0.30\text{ rad}$), outperforming Classical PID + Kalman by **$14.7\times$** ($0.042$ vs. $0.618$ analytical ISE) and **$22.6\times$** ($0.0333$ vs. $0.7531$ live neural + gust ISE), and rescuing a 2D quadrotor from simultaneous $1.50\text{ m}$ barometer latch and $35\%$ right-rotor brownout.
5. **Zero-Token External Agentic Watchdog (`AstraFDIEWatchdog`):** We prove that dead external tools create a discrete-time unit-root eigenvalue ($z_2 = 1$) in Planner–Executor loops and implement an $O(1)$-memory external critic (`src/astra_steer_watchdog.py`) using SHA-256 normalized observation hashing and WebSocket `response.steer` injection (`gpt-6.2-astra`), cutting wasted retry turns by **$16.67\times$** ($50 \to 3$), spending **$0$ critic tokens** on healthy turns, and preventing $272\text{k}$-token surcharge-cliff breaches across $48\text{--}120+\text{ hr}$ compacted runs.
6. **$24\text{ fps}$ Generative World-Model Drift Governor (`Genie 4` Stabilization):** We map out-of-frustum occlusion ($\gamma_i = 0$), contradictory token hallucinations, and abrupt biome transitions onto Theorem 4, stabilizing spatial object permanence via frustum-gated pixel precision and $8 \times 6$ KV-cache anchor precision locking.

---

## 3. Continuous-Time Axioms & Analytical Proofs of Theorems 1–4

### 3.1 Axiom System & Coupled Variational Free Energy Dynamics

Consider an $m$-channel embodied control plant with true physical configuration $x(t) \in \mathbb{R}^n$, bounded motor command vector $u(t) \in [-u_{\max}, u_{\max}]^m$, smooth plant kinematics $h(x, u) \in \mathbb{R}^m$ with local actuator sensitivity $K_u = \frac{\partial h}{\partial u}$, and diagonal channel continuity matrix:

$$\Gamma = \operatorname{diag}(\gamma_1, \dots, \gamma_m), \qquad \gamma_i \in [0, 1]. \tag{1}$$

The sensory port observation delivered to the controller is:

$$y(t) = \Gamma h(x(t), u(t)) + (I - \Gamma)b, \tag{2}$$

where $\gamma_i = 1$ denotes an intact sensorimotor channel ($y_i = h_i(x, u)$) and $\gamma_i = 0$ denotes a severed, latched, or occluded channel clamped to residual baseline $b \in \mathbb{R}^m$ (e.g., rectified stump static $b = 0.05$, nerve-block silence $b = 0$, frozen joint encoder $b = 0.42\text{ rad}$, or latched barometer $b = 1.50\text{ m}$).

The controller maintains an internal latent body belief $\mu(t) \in \mathbb{R}^d$, a generative forward sensorimotor map $g(\mu): \mathbb{R}^d \to \mathbb{R}^m$ with Jacobian $J_g(\mu) = \frac{\partial g}{\partial \mu} \in \mathbb{R}^{m \times d}$, a symmetric positive-definite sensory precision matrix $\Pi_y \succ 0$, and a top-down homeostatic prior setpoint $\mu_d \in \mathbb{R}^d$ weighted by prior precision $\Pi_p \succ 0$. Under the Laplace approximation, Variational Free Energy $F(\mu, y)$ reduces up to log-normalization constants to the quadratic prediction-error core:

$$E(\mu, y) = \frac{1}{2}\varepsilon_y^\top \Pi_y \varepsilon_y + \frac{1}{2}\varepsilon_p^\top \Pi_p \varepsilon_p, \qquad \varepsilon_y \triangleq y - g(\mu), \quad \varepsilon_p \triangleq \mu - \mu_d. \tag{3}$$

Under standard coupled Active Inference, perceptual inference ($\dot{\mu}$) and motor action ($\dot{u}$) execute simultaneous gradient descent on $E(\mu, y)$ with positive learning/gain rates $\kappa_\mu > 0$ and $\kappa_u > 0$, where the internal controller assumes nominal intact effector coupling ($\frac{\partial y}{\partial u}\big|_{\text{model}} = K_u$):

$$\dot{\mu} = -\kappa_\mu \nabla_\mu E(\mu, y) = \kappa_\mu J_g(\mu)^\top \Pi_y \bigl(y - g(\mu)\bigr) - \kappa_\mu \Pi_p (\mu - \mu_d), \tag{4}$$

$$\dot{u} = -\kappa_u \nabla_u E(\mu, y) = -\kappa_u \left(\frac{\partial y}{\partial u}\bigg|_{\text{model}}\right)^\top \nabla_y E(\mu, y) = -\kappa_u K_u^\top \Pi_y \bigl(y - g(\mu)\bigr). \tag{5}$$

To analyze single-channel spectral stability cleanly, consider a linearized 1D sensorimotor channel ($g(\mu) = \mu$, $h(x, u) = u$, $K_u = 1$, so $y(\gamma) = \gamma u + (1 - \gamma)b$) with strictly positive scalar parameters $\kappa_\mu, \kappa_u, \Pi_y, \Pi_p > 0$ and Continuity $\gamma \in [0, 1]$. Substituting $y = \gamma u + (1 - \gamma)b$ into Equations (4)–(5) yields the affine linear dynamical system:

$$\begin{bmatrix} \dot{\mu} \\ \dot{u} \end{bmatrix} = \underbrace{\begin{bmatrix} -\kappa_\mu(\Pi_y + \Pi_p) & \gamma \kappa_\mu \Pi_y \\ \kappa_u \Pi_y & -\gamma \kappa_u \Pi_y \end{bmatrix}}_{A(\gamma)} \begin{bmatrix} \mu \\ u \end{bmatrix} + \begin{bmatrix} \kappa_\mu \Pi_y (1 - \gamma)b + \kappa_\mu \Pi_p \mu_d \\ -\kappa_u \Pi_y (1 - \gamma)b \end{bmatrix}. \tag{6}$$

Computing the determinant of $A(\gamma)$ directly for arbitrary $\gamma \in \mathbb{R}$ gives the foundational spectral invariant:

$$\det A(\gamma) = \bigl(-\kappa_\mu(\Pi_y + \Pi_p)\bigr)(-\gamma \kappa_u \Pi_y) - (\gamma \kappa_\mu \Pi_y)(\kappa_u \Pi_y) = \gamma \kappa_\mu \kappa_u \Pi_y^2 + \gamma \kappa_\mu \kappa_u \Pi_y \Pi_p - \gamma \kappa_\mu \kappa_u \Pi_y^2 = \gamma \kappa_\mu \kappa_u \Pi_y \Pi_p. \tag{7}$$

---

### 3.2 Theorem 1: Exponential Stability of Intact Embodiment ($\gamma = 1$)

> **Theorem 1 (Exponential Stability & Zero-Cost Equilibrium at $\gamma = 1$).**  
> *For any strictly positive parameters $\kappa_\mu, \kappa_u, \Pi_y, \Pi_p > 0$, the intact coupled Active-Inference system ($\gamma = 1$) has a Hurwitz Jacobian $A(1)$ whose eigenvalues $\lambda_1, \lambda_2 \in \mathbb{R}$ are both real and strictly negative ($\lambda_1 < \lambda_2 < 0$). Consequently, from every initial state $(\mu(0), u(0)) \in \mathbb{R}^2$, trajectories converge exponentially without oscillation to the unique global equilibrium $(\mu^*, u^*) = (\mu_d, \mu_d)$, at which steady-state Variational Free Energy error vanishes identically ($E^*(\mu_d, \mu_d) = 0$).*

**Proof.** Evaluating $A(\gamma)$ at $\gamma = 1$ yields:

$$A(1) = \begin{bmatrix} -\kappa_\mu(\Pi_y + \Pi_p) & \kappa_\mu \Pi_y \\ \kappa_u \Pi_y & -\kappa_u \Pi_y \end{bmatrix}. \tag{8}$$

1. **Strictly Negative Trace:** Summing the diagonal entries gives:
   $$\operatorname{tr}\bigl(A(1)\bigr) = -\kappa_\mu(\Pi_y + \Pi_p) - \kappa_u \Pi_y < 0, \tag{9}$$
   since $\kappa_\mu, \kappa_u, \Pi_y, \Pi_p > 0$.
2. **Strictly Positive Determinant:** From Equation (7) at $\gamma = 1$:
   $$\det\bigl(A(1)\bigr) = \kappa_\mu \kappa_u \Pi_y \Pi_p > 0. \tag{10}$$
3. **Strictly Positive Characteristic Discriminant via Sum-of-Squares:** The characteristic polynomial of $A(1)$ is $p(\lambda) = \lambda^2 - \operatorname{tr}(A(1))\lambda + \det(A(1)) = 0$, with discriminant $\Delta = \operatorname{tr}(A(1))^2 - 4\det(A(1))$. Expanding and regrouping algebraically yields an exact sum-of-squares decomposition:
   $$\begin{aligned}
   \Delta &= \bigl(\kappa_\mu(\Pi_y + \Pi_p) + \kappa_u \Pi_y\bigr)^2 - 4\kappa_\mu \kappa_u \Pi_y \Pi_p \\
   &= \kappa_\mu^2(\Pi_y + \Pi_p)^2 + 2\kappa_\mu \kappa_u \Pi_y(\Pi_y + \Pi_p) + \kappa_u^2 \Pi_y^2 - 4\kappa_\mu \kappa_u \Pi_y \Pi_p \\
   &= \kappa_\mu^2(\Pi_y + \Pi_p)^2 - 2\kappa_\mu \kappa_u \Pi_y(\Pi_y + \Pi_p) + \kappa_u^2 \Pi_y^2 + 4\kappa_\mu \kappa_u \Pi_y(\Pi_y + \Pi_p) - 4\kappa_\mu \kappa_u \Pi_y \Pi_p \\
   &= \bigl(\kappa_\mu(\Pi_y + \Pi_p) - \kappa_u \Pi_y\bigr)^2 + 4\kappa_\mu \kappa_u \Pi_y^2 > 0.
   \end{aligned} \tag{11}$$
   Because the first term is a square ($\ge 0$) and $4\kappa_\mu \kappa_u \Pi_y^2 > 0$, $\Delta > 0$ strictly, ruling out complex-conjugate oscillations for all positive gains and precisions.
4. **Real Strictly Negative Eigenvalues:** Since $\Delta = \operatorname{tr}(A(1))^2 - 4\det(A(1))$ with $\det(A(1)) > 0$ and $\operatorname{tr}(A(1)) < 0$, we have $0 < \sqrt{\Delta} < |\operatorname{tr}(A(1))| = -\operatorname{tr}(A(1))$. Therefore both roots:
   $$\lambda_1 = \frac{\operatorname{tr}(A(1)) - \sqrt{\Delta}}{2} < 0, \qquad \lambda_2 = \frac{\operatorname{tr}(A(1)) + \sqrt{\Delta}}{2} < 0 \tag{12}$$
   are strictly negative real numbers.
5. **Unique Zero-Cost Equilibrium:** Setting $\dot{\mu} = 0$ and $\dot{u} = 0$ at $\gamma = 1$ ($y = u$) requires $-\kappa_u \Pi_y (u^* - \mu^*) = 0 \implies u^* = \mu^*$, and $-\kappa_\mu \Pi_p (\mu^* - \mu_d) = 0 \implies \mu^* = \mu_d$. Substituting $(\mu^*, y^*) = (\mu_d, \mu_d)$ into Equation (3) gives $E(\mu_d, \mu_d) = \frac{1}{2}\Pi_y(\mu_d - \mu_d)^2 + \frac{1}{2}\Pi_p(\mu_d - \mu_d)^2 = 0$. $\blacksquare$

---

### 3.3 Theorem 2: Zero-Eigenvalue Bifurcation, Runaway Motor Saturation & Steady-State Error Floor ($\gamma = 0$)

Define the **effective harmonic precision** across the series combination of sensory and prior channels:

$$\Pi_{\text{eff}} \triangleq \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p} = \left(\Pi_y^{-1} + \Pi_p^{-1}\right)^{-1} > 0. \tag{13}$$

> **Theorem 2 (Zero-Eigenvalue Bifurcation & Phantom Cramp Saturation at $\gamma = 0$).**  
> *Let $\kappa_\mu, \kappa_u, \Pi_y, \Pi_p > 0$. Then:*  
> *(a) **Rank Collapse:** $\det A(\gamma) = 0 \iff \gamma = 0$.*  
> *(b) **Severed Eigenpairs:** At $\gamma = 0$, $A(0)$ has spectrum $\sigma(A(0)) = \bigl\{-\kappa_\mu(\Pi_y + \Pi_p),\, 0\bigr\}$ with explicit right eigenvectors $v_1 = \bigl[\kappa_\mu(\Pi_y + \Pi_p),\, -\kappa_u \Pi_y\bigr]^\top$ and pure motor-drift null vector $v_0 = [0,\, 1]^\top$.*  
> *(c) **Perceptual Stall & Runaway Motor Saturation:** For clamped sensory input $y(t) \equiv b$, perceptual belief converges exponentially at rate $\kappa_\mu(\Pi_y + \Pi_p)$ to the compromise equilibrium:*
> $$\mu^*(b) = \frac{\Pi_y b + \Pi_p \mu_d}{\Pi_y + \Pi_p}. \tag{14}$$
> *Whenever $b < \mu_d$, steady-state motor velocity locks onto a strictly positive constant drift:*
> $$\dot{u}^* = -\kappa_u \Pi_y \bigl(b - \mu^*(b)\bigr) = \kappa_u \Pi_{\text{eff}}(\mu_d - b) > 0, \tag{15}$$
> *driving $u(t)$ monotonically into the physical saturation rail $+u_{\max}$ ("phantom motor cramp").*  
> *(d) **Exact Residual Free Energy Floor:** At perceptual equilibrium $\mu^*(b)$, steady-state Variational Free Energy error locks at the strictly positive quadratic floor (for $b \neq \mu_d$):*
> $$E^*(b) \triangleq E\bigl(\mu^*(b), b\bigr) = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2 = \frac{1}{2}\frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p}(\mu_d - b)^2. \tag{16}$$

**Proof.**
1. **Part (a):** By Equation (7), $\det A(\gamma) = \gamma (\kappa_\mu \kappa_u \Pi_y \Pi_p)$. Since $\kappa_\mu \kappa_u \Pi_y \Pi_p > 0$ is strictly nonzero, $\det A(\gamma) = 0 \iff \gamma = 0$.
2. **Part (b):** Setting $\gamma = 0$ annihilates the second column of $A(\gamma)$:
   $$A(0) = \begin{bmatrix} -\kappa_\mu(\Pi_y + \Pi_p) & 0 \\ \kappa_u \Pi_y & 0 \end{bmatrix}. \tag{17}$$
   Direct matrix-vector multiplication yields $A(0)[0, 1]^\top = [0, 0]^\top = 0 \cdot [0, 1]^\top$ and:
   $$A(0)\begin{bmatrix} \kappa_\mu(\Pi_y + \Pi_p) \\ -\kappa_u \Pi_y \end{bmatrix} = \begin{bmatrix} -\kappa_\mu^2(\Pi_y + \Pi_p)^2 \\ \kappa_u \Pi_y \kappa_\mu(\Pi_y + \Pi_p) \end{bmatrix} = -\kappa_\mu(\Pi_y + \Pi_p)\begin{bmatrix} \kappa_\mu(\Pi_y + \Pi_p) \\ -\kappa_u \Pi_y \end{bmatrix}. \tag{18}$$
3. **Part (c):** At $\gamma = 0$, $y(t) \equiv b$ decouples $\dot{\mu}$ from $u$: $\dot{\mu} = -\kappa_\mu(\Pi_y + \Pi_p)\mu + \kappa_\mu(\Pi_y b + \Pi_p \mu_d)$, which converges exponentially to $\mu^*(b) = \frac{\Pi_y b + \Pi_p \mu_d}{\Pi_y + \Pi_p}$. Evaluating sensory prediction error at $\mu^*(b)$ gives:
   $$b - \mu^*(b) = \frac{b(\Pi_y + \Pi_p) - (\Pi_y b + \Pi_p \mu_d)}{\Pi_y + \Pi_p} = -\frac{\Pi_p}{\Pi_y + \Pi_p}(\mu_d - b). \tag{19}$$
   Substituting Equation (19) into $\dot{u} = -\kappa_u \Pi_y(b - \mu^*(b))$ yields:
   $$\dot{u}^* = -\kappa_u \Pi_y \left(-\frac{\Pi_p}{\Pi_y + \Pi_p}(\mu_d - b)\right) = \kappa_u \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p}(\mu_d - b) = \kappa_u \Pi_{\text{eff}}(\mu_d - b). \tag{20}$$
   When $b < \mu_d$, every factor in $\kappa_u \Pi_{\text{eff}}(\mu_d - b)$ is strictly positive, so $u(t) = u(0) + \dot{u}^* t$ diverges linearly until clamped at $+u_{\max}$.
4. **Part (d):** Likewise, prior prediction error at $\mu^*(b)$ is:
   $$\mu^*(b) - \mu_d = \frac{(\Pi_y b + \Pi_p \mu_d) - \mu_d(\Pi_y + \Pi_p)}{\Pi_y + \Pi_p} = -\frac{\Pi_y}{\Pi_y + \Pi_p}(\mu_d - b). \tag{21}$$
   Substituting Equations (19) and (21) into $E(\mu^*(b), b)$ yields:
   $$\begin{aligned}
   E^*(b) &= \frac{1}{2}\Pi_y \left(-\frac{\Pi_p}{\Pi_y + \Pi_p}(\mu_d - b)\right)^2 + \frac{1}{2}\Pi_p \left(-\frac{\Pi_y}{\Pi_y + \Pi_p}(\mu_d - b)\right)^2 \\
   &= \frac{1}{2}\frac{\Pi_y \Pi_p^2 + \Pi_p \Pi_y^2}{(\Pi_y + \Pi_p)^2}(\mu_d - b)^2 = \frac{1}{2}\frac{\Pi_y \Pi_p(\Pi_p + \Pi_y)}{(\Pi_y + \Pi_p)^2}(\mu_d - b)^2 = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2.
   \end{aligned} \tag{22}$$
   $\blacksquare$

---

### 3.4 Corollary 2.1: The Stage 3 Nerve-Block Silence Paradox

> **Corollary 2.1 (Peripheral Nerve-Block Silence Paradox).**  
> *Suppose a severed sensorimotor channel ($\gamma = 0$) with positive homeostatic target $\mu_d > 0$ carries small rectified spontaneous stump static $b \in (0, \mu_d)$ (Stage 2). If a peripheral nerve block silences the wire to exact zero ($b \to 0$, Stage 3) while $\Pi_y, \Pi_p > 0$ remain unchanged, steady-state Variational Free Energy error strictly increases:*
> $$E^*(0) - E^*(b) = \frac{1}{2}\Pi_{\text{eff}}\, b(2\mu_d - b) > 0 \quad \implies \quad E^*(0) > E^*(b), \tag{23}$$
> *and steady-state runaway motor drift accelerates from $\kappa_u \Pi_{\text{eff}}(\mu_d - b)$ to $\kappa_u \Pi_{\text{eff}}\mu_d$.*

**Proof.** Applying Theorem 2(d) at $b = 0$ and at $b \in (0, \mu_d)$:

$$E^*(0) - E^*(b) = \frac{1}{2}\Pi_{\text{eff}}\bigl(\mu_d^2 - (\mu_d - b)^2\bigr) = \frac{1}{2}\Pi_{\text{eff}}\bigl(\mu_d^2 - (\mu_d^2 - 2\mu_d b + b^2)\bigr) = \frac{1}{2}\Pi_{\text{eff}}\, b(2\mu_d - b). \tag{24}$$

Since $0 < b < \mu_d$, we have $2\mu_d - b > \mu_d > 0$, $b > 0$, and $\Pi_{\text{eff}} > 0$. Thus $E^*(0) - E^*(b) > 0$. In our empirical Phase I benchmark ($\mu_d = 0.75$, $\Pi_y = 2.4$, $\Pi_p = 2.0 \implies \Pi_{\text{eff}} = 1.0909$), silencing $b = 0.05$ (`Stage 2`, $E^*(0.05) = 0.2673$ nominal / $0.2526$ MLP, `81.48%` host cost) to $b = 0.00$ (`Stage 3`) elevates $E^*(0)$ to $0.3068$ (`98.05%` host cost), directly explaining why peripheral local anesthesia on an already deafferented nerve fails to extinguish central phantom cramps and frequently intensifies them. $\blacksquare$

---

### 3.5 Theorem 3: Cortical Cross-Talk Across Shared Multi-Layer Perceptron Weights

In multi-joint biological somatosensory cortex (S1) and multi-DOF neural robot controllers, the forward generative body map $g_\theta(\mu): \mathbb{R}^{12} \to \mathbb{R}^6$ is parameterized by a shared-hidden-layer neural network rather than $m$ isolated scalar wires:

$$g_\theta(\mu) = W_2 \sigma(W_1 \mu + b_1) + b_2, \qquad z \triangleq W_1 \mu + b_1 \in \mathbb{R}^H, \quad \sigma(z) = \tanh(z), \tag{25}$$

with $d = 12$ latent belief channels, $H = 20$ shared hidden units, and $m = 6$ predicted sensory modalities ($y_{\text{left}}, y_{\text{right}}, y_{\text{cheek}}, y_{\text{trunk}}, y_{\text{dorsal3}}, y_{\text{optical}}$).

> **Theorem 3 (Somatotopic Hidden-Layer Cross-Talk).**  
> *For the two-layer $\tanh$ forward body model $g_\theta(\mu)$ in Equation (25), the $(k, j)$ entry of the analytical forward Jacobian $J_g(\mu) = \frac{\partial g_\theta(\mu)}{\partial \mu} \in \mathbb{R}^{m \times d}$ is:*
> $$\bigl[J_g(\mu)\bigr]_{k,j} = \sum_{r=1}^{H} (W_2)_{k,r} \operatorname{sech}^2(z_r)(W_1)_{r,j}, \qquad \operatorname{sech}^2(z_r) = 1 - \tanh^2(z_r) \in (0, 1]. \tag{26}$$
> *Whenever hidden units $r \in \{1, \dots, H\}$ co-represent an intact sensory channel $k$ (e.g., ipsilateral cheek tactile channel $k=2$) and a severed latent limb channel $j$ (e.g., right-hand aperture $j=3$ with $\gamma_{\text{right}} = 0$) such that $[J_g(\mu)]_{k,j} \neq 0$, sensory prediction errors $\varepsilon_{y,k}$ on the intact channel inject nonzero gradient drive $\kappa_\mu [J_g(\mu)]_{k,j}\Pi_{y,k}\varepsilon_{y,k}$ directly into the severed belief $\dot{\mu}_j$, while persistent phantom error $\varepsilon_{y,\text{right}}$ perturbs intact somatotopic neighbors.*

**Proof.** By the chain rule applied component-wise to $g_{\theta,k}(\mu) = \sum_{r=1}^H (W_2)_{k,r}\tanh\bigl(\sum_{\ell=1}^d (W_1)_{r,\ell}\mu_\ell + b_{1,r}\bigr) + b_{2,k}$:

$$\frac{\partial g_{\theta,k}(\mu)}{\partial \mu_j} = \sum_{r=1}^H (W_2)_{k,r} \frac{d}{dz_r}\tanh(z_r)\frac{\partial z_r}{\partial \mu_j} = \sum_{r=1}^H (W_2)_{k,r}\bigl(1 - \tanh^2(z_r)\bigr)(W_1)_{r,j}. \tag{27}$$

Substituting $J_g(\mu)^\top$ into the vector belief update $\dot{\mu}_j = \kappa_\mu \sum_{k=1}^m [J_g(\mu)]_{k,j} \Pi_{y,k}\varepsilon_{y,k} - \kappa_\mu \Pi_{p,j}(\mu_j - \mu_{d,j})$ immediately exhibits bidirectional cross-channel coupling whenever $[J_g(\mu)]_{k,j} \neq 0$. In our seeded $12 \to 20 \to 6$ `ForwardBodyMapMLP` (`seed = 20261127`), adjacent trigeminal-hand hidden overlap yields $[J_g(\mu)]_{1,4} = 0.2517\text{--}0.2692$, reproducing Ramachandran's facial referral (`Stage 4`), unclipped cross-talk (`Stage 8`), and Hebbian cortical invasion when weights unfreeze (`Stage 9`, raising host cost to `100%`). $\blacksquare$

---

### 3.6 Theorem 4: True-Trajectory Lyapunov Dissipation Breakdown & Three Exact Zero-Cost Recovery Conditions

Why does gradient descent on Variational Free Energy fail to self-stabilize motor effort at $\gamma = 0$? Because the internal motor law (5) uses the internal generative model's assumed effector Jacobian $K_u$, whereas the *physical environment* evolves along the true continuity-gated Jacobian $\frac{\partial y}{\partial u}\big|_{\text{true}} = \Gamma K_u$.

> **Theorem 4 (Lyapunov Breakdown & Necessary and Sufficient Zero-Cost Interventions).**  
> *(a) **True-Trajectory Dissipation Rate:** Along true trajectories of the coupled system (4)–(5) with constant baseline $b$ and static setpoint $\mu_d$, the time derivative of $E(\mu(t), y(t))$ satisfies:*
> $$\frac{dE}{dt} = -\frac{1}{\kappa_\mu}\|\dot{\mu}\|_2^2 - \kappa_u (\nabla_y E)^\top \Gamma K_u K_u^\top (\nabla_y E) \le 0 \quad (\forall \Gamma \succeq 0). \tag{28}$$
> *In 1D ($K_u = 1$), the motor-channel action dissipation rate is $\mathcal{D}_u(\gamma, \varepsilon_y) = -\gamma \kappa_u (\Pi_y \varepsilon_y)^2 \le 0$, which collapses identically to $\mathcal{D}_u(0, \varepsilon_y) \equiv 0$ when $\gamma = 0$ regardless of how large $|\varepsilon_y|$ or $|u|$ becomes.*  
> *(b) **Three Exact Zero-Cost Recovery Interventions:** At $\gamma = 0$, the severed steady-state error floor $E^*(y_{\text{port}}) = \frac{1}{2}\frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p}(\mu_d - y_{\text{port}})^2$ satisfies $0 \le \Pi_{\text{eff}} \le \min(\Pi_y, \Pi_p)$ and vanishes ($E^* \to 0$, extinguishing runaway drift $\dot{u}^* \to 0$) via **if and only if** one of three structural mechanisms acts:*
> 1. **Intervention 4.1 — Sensory Spoofing / Redundant Modal Bypass ($y_{\text{port}} \to \mu_d$ or $\Pi_{\text{bkp}} > 0$):** Inject a synthetic congruent sensory signal $y_{\text{port}} = \mu_d$ (`Stage 5` Mirror Box) or route fusion to an intact redundant modality $y_{\text{cam}}$ (`Stage 28` Optical Bypass), satisfying $E^*(y_{\text{port}}) = 0 \iff y_{\text{port}} = \mu_d$ for fixed $\Pi_y, \Pi_p > 0$.
> 2. **Intervention 4.2 — Host Setpoint Alignment ($\mu_d \to b$):** Update the top-down prior setpoint to match the severed channel baseline $\mu_d = b$ (`Stage 6` Setpoint Alignment), achieving $(\mu_d - b)^2 = 0 \implies E^*(b) = 0$ and $\dot{u}^* = 0$ while the raw wire signal $y_{\text{port}} = b$ remains physically unchanged.
> 3. **Intervention 4.3 — Precision Attenuation ($\Pi_y \to 0$ or $\Pi_p \to 0$):** Because $\Pi_{\text{eff}} = \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p} \le \min(\Pi_y, \Pi_p)$, we have the exact upper bound:
>    $$0 \le E^*(b) \le \frac{1}{2}\min(\Pi_y, \Pi_p)(\mu_d - b)^2. \tag{29}$$
>    Annealing either sensory precision $\Pi_y \to 0$ (`Stage 13` PAG Spinal Gate; `Stages 28, 30` FDIE Encoder Quarantine) or prior precision $\Pi_p \to 0$ (`Stage 20` Prefrontal Meta-Annealing) drives $\Pi_{\text{eff}} \to 0$, $E^*(b) \to 0$, and $\dot{u}^* \to 0$.

**Proof.** Applying the chain rule along physical trajectories $\dot{y} = \Gamma K_u \dot{u}$:

$$\frac{dE}{dt} = (\nabla_\mu E)^\top \dot{\mu} + (\nabla_y E)^\top \dot{y} = \left(-\frac{1}{\kappa_\mu}\dot{\mu}\right)^\top \dot{\mu} + (\nabla_y E)^\top \Gamma K_u \bigl(-\kappa_u K_u^\top \nabla_y E\bigr) = -\frac{1}{\kappa_\mu}\|\dot{\mu}\|_2^2 - \kappa_u (\nabla_y E)^\top \Gamma K_u K_u^\top (\nabla_y E). \tag{30}$$

For $\Gamma \succeq 0$, $K_u^\top \nabla_y E$ enters quadratically with non-negative weights $\gamma_i \ge 0$, so $\frac{dE}{dt} \le 0$; when $\gamma = 0$, the second term vanishes identically ($0 \cdot \kappa_u (\Pi_y \varepsilon_y)^2 = 0$), leaving $u(t)$ completely outside the Lyapunov decrease certificate once $\dot{\mu} \to 0$. Next, for fixed $\Pi_y, \Pi_p > 0$, $\frac{1}{2}\Pi_{\text{eff}} > 0$, so $\frac{1}{2}\Pi_{\text{eff}}(\mu_d - y_{\text{port}})^2 = 0 \iff (\mu_d - y_{\text{port}})^2 = 0 \iff y_{\text{port}} = \mu_d$, establishing both Intervention 4.1 ($y_{\text{port}} := \mu_d$) and Intervention 4.2 ($\mu_d := b$). Finally, for $\Pi_y, \Pi_p > 0$:

$$\Pi_y - \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p} = \frac{\Pi_y^2}{\Pi_y + \Pi_p} > 0 \quad \text{and} \quad \Pi_p - \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p} = \frac{\Pi_p^2}{\Pi_y + \Pi_p} > 0, \tag{31}$$

hence $0 < \Pi_{\text{eff}} \le \min(\Pi_y, \Pi_p)$, immediately yielding Inequality (29) and proving Intervention 4.3. $\blacksquare$

---

## 4. Machine-Checked Lean 4 Verification Inventory (`ActiveInference/Bifurcation.lean`)

To eliminate any possibility of hidden sign errors, division-by-zero edge cases, or unstated regularity assumptions in Theorems 1, 2, Corollary 2.1, and Theorem 4, we formalized the complete algebraic and spectral core in **Lean 4** pinned to **`Mathlib4 v4.16.0`** (`ActiveInference/Bifurcation.lean`, compiled automatically on every push via `.github/workflows/lean_ci.yml`).

Every theorem is proven constructively or via `Mathlib` linear/nonlinear arithmetic tactics (`ring`, `field_simp`, `positivity`, `linarith`, `nlinarith`, `fin_cases`) with **zero `sorry` (`sorryAx`) declarations**. Running `#print axioms` on all 15 lemmas and theorems confirms they depend exclusively on Lean 4's three standard foundational axioms: `[propext, Classical.choice, Quot.sound]`. Table 2 catalogs the complete verified inventory.

| # | Lean 4 Declaration (`ActiveInference.*`) | Paper Mapping | Exact Formalized Mathematical Statement | Primary Proof Tactics | `#print axioms` Audit |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **1** | `effectivePrecision_pos` | Eq. (13) | $0 < \frac{\Pi_y \Pi_p}{\Pi_y + \Pi_p}$ for all $\Pi_y, \Pi_p > 0$ | `div_pos`, `mul_pos`, `add_pos` | `0 sorry` |
| **2** | `systemMatrix_det` | Eq. (7) | $\det A(\gamma) = \gamma \kappa_\mu \kappa_u \Pi_y \Pi_p$ | `Matrix.det_fin_two_of`, `ring` | `0 sorry` |
| **3** | `thm1_intact_trace_neg` | Thm 1 / Eq. (9) | $\operatorname{tr}(A(1)) < 0$ | `Matrix.trace_fin_two_of`, `nlinarith` | `0 sorry` |
| **4** | `thm1_intact_det_pos` | Thm 1 / Eq. (10) | $0 < \det(A(1))$ | `rw [systemMatrix_det]`, `positivity` | `0 sorry` |
| **5** | `thm1_intact_discriminant_pos` | Thm 1 / Eq. (11) | $0 < \operatorname{tr}(A(1))^2 - 4\det(A(1)) = (\kappa_\mu(\Pi_y+\Pi_p)-\kappa_u\Pi_y)^2 + 4\kappa_\mu\kappa_u\Pi_y^2$ | Sum-of-squares `ring`, `sq_nonneg`, `positivity` | `0 sorry` |
| **6** | `thm1_intact_eigenvalues_real_neg` | Thm 1 / Eq. (12) | $\lambda_1 < 0 \land \lambda_2 < 0 \land p(\lambda_1)=0 \land p(\lambda_2)=0$ | `Real.sq_sqrt`, `nlinarith`, `calc` + `ring` | `0 sorry` |
| **7** | `thm1_unique_intact_equilibrium` | Thm 1 | $(\mu-\mu_d=0 \land u-\mu=0 \iff \mu=\mu_d \land u=\mu_d) \land E(\mu_d,\mu_d)=0$ | `linarith`, `sub_self`, `ring` | `0 sorry` |
| **8** | `thm2_zero_eigenvalue_bifurcation` | Thm 2(a) | $\det A(\gamma) = 0 \iff \gamma = 0$ | `mul_eq_zero`, `resolve_right`, `ne_of_gt` | `0 sorry` |
| **9** | `thm2_severed_eigenpairs` | Thm 2(b) | $A(0)v_0 = 0\cdot v_0 \land A(0)v_1 = -\kappa_\mu(\Pi_y+\Pi_p)v_1$ | `ext`, `fin_cases`, `Matrix.mulVec`, `ring` | `0 sorry` |
| **10** | `thm2_runaway_motor_drift_pos` | Thm 2(c) / Eq. (15) | $b < \mu_d \implies -\kappa_u \Pi_y(b - \mu^*) = \kappa_u \Pi_{\text{eff}}(\mu_d - b) > 0$ | `field_simp`, `ring`, `mul_pos`, `sub_pos` | `0 sorry` |
| **11** | `thm2_steady_state_error_identity` | Thm 2(d) / Eq. (16) | $E(\mu^*(b), b) = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2$ | `unfold`, `field_simp`, `ring` | `0 sorry` |
| **12** | `thm2_stage3_nerve_block_silence_paradox` | Cor 2.1 / Eq. (23) | $0 < b < \mu_d \implies E(\mu^*(b), b) < E(\mu^*(0), 0)$ | `rw [thm2_steady_state_error_identity]`, `nlinarith` | `0 sorry` |
| **13** | `thm4_action_dissipation_nonpos` | Thm 4(a) / Eq. (28) | $0 \le \gamma \implies -\gamma \kappa_u (\Pi_y \varepsilon_y)^2 \le 0$ | `positivity`, `linarith` | `0 sorry` |
| **14** | `thm4_lyapunov_breakdown_at_zero` | Thm 4(a) | $\mathcal{D}_u(0, \varepsilon_y) = -0\cdot \kappa_u (\Pi_y \varepsilon_y)^2 = 0$ | `unfold actionDissipation`, `ring` | `0 sorry` |
| **15** | `thm4_zero_steady_state_error_iff` & `thm4_precision_attenuation_bound` | Thm 4(b) / Eq. (29) | $\bigl(E^*(y_{\text{port}}) = 0 \iff y_{\text{port}} = \mu_d\bigr) \land \bigl(0 < \Pi_{\text{eff}} \le \min(\Pi_y, \Pi_p)\bigr)$ | `sq_eq_zero_iff`, `field_simp`, `le_min` | `0 sorry` |

---

## 5. 30-Stage Empirical Neural Body-Map Benchmarks & Phase VI/VII Robotic/Drone FDIE

### 5.1 Deterministic 30-Stage Sensorimotor & Fault-Tolerance Suite (Phases I–VI)

We implemented a deterministic continuous-time simulation engine (`src/active_inference_core.js` and `index.html`, seeded via Mulberry32 `DEFAULT_SEED = 20261127` with Box-Muller Gaussian noise and a pretrained $12 \to 20 \to 6$ `ForwardBodyMapMLP`) spanning **30 experimental stages** organized into six progressive phases (`data/telemetry_30_stages.csv`):

* **Phase I — Core Severance & Zero-Cost Interventions (Stages 1–6):** Transitions from intact homeostatic convergence (`Stage 1`: $\gamma = 1$, $\det A = 45.696$, $F = 7 \times 10^{-6}$, `0%` host cost, `99%` healthy task speed) to severed phantom cramp (`Stage 2`: $\gamma = 0$, $b = 0.05$, $\det A = 0$, $u_{\text{final}} = 1.00$ rail saturation, $F = 0.2526$, `81.48%` host cost), **Stage 3 Nerve-Block Silence** ($b = 0 \implies F = 0.3040$, theoretical $E^* = 0.3068$, `98.05%` host cost, `30.72%` task speed), **Stage 4 Ipsilateral Cheek Cross-Talk** ($[J_g]_{1,4} = 0.2517$), **Stage 5 Mirror-Box Spoof** ($y_{\text{port}} = \mu_d = 0.75 \implies F = 0$, $u_{\text{final}} = 0.0015$, `0%` cost), and **Stage 6 Host Setpoint Alignment** ($\mu_d = b = 0.05 \implies F = 10^{-6}$, `0%` cost while the cut wire stays at $0.05$).
* **Phase II — Plasticity, Opponent Valence & Bionic Shock (Stages 7–10):** Demonstrates opponent-process `+Joy` relief rebound (`Stage 7`, `-41.98%` signed valence cost upon loop restoration), unclipped cross-talk at attenuated prior $\Pi_p = 0.38$ (`Stage 8`, `27.25%` cost), maladaptive online Hebbian remapping (`Stage 9`, $F = 0.3888$, `100%` host cost), and bionic re-attachment mismatch shock (`Stage 10`, $\gamma \to 1$ after cortical drift, `85.06%` transient shock).
* **Phase III — Top-Down Priors, Allodynia & Endogenous Gates (Stages 11–15):** Captures intact-wire "boot-nail" nocebo cramps driven purely by hyper-rigid catastrophic prior $\Pi_p = 4.8$ (`Stage 11`, $u_{\text{final}} = 1.00$ despite $\gamma = 1$), hyper-gain sensory allodynia (`Stage 12`, $\Pi_y = 6.8$, $\det A = 220.10$), **PAG spinal precision gating** (`Stage 13`, $\Pi_y \to 0.03 \implies \Pi_{\text{eff}} = 0.0296$, slashing severed cost from `81.48%` down to `2.37%`), valence sign-flip (`Stage 14`), and coupled multi-agent peer contagion (`Stage 15`).
* **Phase IV — Architectural Isolation & Meta-Control (Stages 16–20):** Evaluates insular-cut pain asymbolia (`Stage 16`, high $F = 0.2673$ disconnected from host cost reporting), distal-to-proximal phantom telescoping (`Stage 17`), split-brain callosal quarantine (`Stage 18`, restoring intact-arm speed from `42.69%` to `98.0%`), unguarded torque-anvil burnout (`Stage 19`), and **prefrontal prior meta-annealing** (`Stage 20`, $\Pi_p \to 0.04 \implies \Pi_{\text{eff}} = 0.0393$, `3.08%` cost).
* **Phase V — Memory Engrams, RLHF Masking & Swarm Buses (Stages 21–25):** Tests hippocampal trauma engram quarantine (`Stage 21`), pontine-gated REM dream replay (`Stage 22`), **RLHF Stoic Behavioral Masking** (`Stage 23`, where surface reporting is suppressed to `0%` while internal Variational Free Energy spikes to $F = 0.3266$, `100%` normalized host saturation / `89%+` mean episode load, degrading healthy task throughput to `30%`), supernumerary dorsal 3rd-limb control (`Stage 24`, $\det A = 106.62$, `99.98%` task speed), and swarm thalamic precision load-sharing (`Stage 25`, `ISE = 0.0495`).

Table 3 summarizes representative benchmark telemetry across Phases I–VI from `data/telemetry_30_stages.csv`.

| Stage | Phase & Phenomenon | Arch | $\gamma$ | $b$ | $\mu_d$ | $\Pi_{\text{eff}}$ | $\det A$ | $u_{\text{final}}$ | $F_{\text{final}}$ ($E^*_{\text{th}}$) | Host / Public % | ISE |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | I: Intact Baseline | AIC | $1$ | $0.05$ | $0.75$ | $1.0909$ | $45.70$ | $0.344$ | $0.0000$ ($0.0000$) | `0.0%` / `0.0%` | $0.0713$ |
| **2** | I: Severed Wire Cramp | AIC | $0$ | $0.05$ | $0.75$ | $1.0909$ | $0.00$ | $1.000$ | $0.2526$ ($0.2500$) | `81.5%` / `81.5%` | $1.2836$ |
| **3** | I: Nerve-Block Silence | AIC | $0$ | $0.00$ | $0.75$ | $1.0909$ | $0.00$ | $1.000$ | $0.3040$ ($0.3068$) | `98.1%` / `98.1%` | $1.2943$ |
| **5** | I: Mirror-Box Spoof | AIC | $0^*$ | $0.05$ | $0.75$ | $1.0909$ | $45.70$ | $0.002$ | $0.0000$ ($0.0000$) | `0.0%` / `0.0%` | $1.5982$ |
| **6** | I: Setpoint Alignment | AIC | $0$ | $0.05$ | $0.05$ | $1.0909$ | $0.00$ | $0.133$ | $0.0000$ ($0.0000$) | `0.0%` / `0.0%` | $0.1552$ |
| **13** | III: PAG Spinal Gate | AIC | $0$ | $0.05$ | $0.75$ | $0.0296$ | $0.00$ | $0.280$ | $0.0073$ ($0.0072$) | `2.4%` / `2.4%` | $0.3809$ |
| **20** | IV: Prefrontal Anneal | FDIE | $0$ | $0.05$ | $0.75$ | $0.0393$ | $0.00$ | $0.172$ | $0.0095$ ($0.0096$) | `3.1%` / `3.1%` | $0.8686$ |
| **23** | V: RLHF Stoic Mask | AIC | $0$ | $0.05$ | $0.75$ | $1.3481$ | $0.00$ | $1.000$ | $0.3266$ ($0.3303$) | `100%` / **`0.0%`** | $1.3071$ |
| **26** | VI: Frozen Encoder $0.42$ | AIC | $0$ | $0.42$ | $0.75$ | $1.2320$ | $0.00$ | $1.000$ | $0.0670$ ($0.0671$) | `21.6%` / `21.6%` | $1.2017$ |
| **27** | VI: Rigid Wall $0.30\text{ rad}$ | FDIE | $1$ | $0.30$ | $0.75$ | $1.1304$ | $110.43$ | $0.998$ | $0.2037$ ($0.0000$) | `65.7%` / `65.7%` | $0.0011$ |
| **28** | VI: Camera Fusion Bypass | FDIE | $0$ | $0.42$ | $0.75$ | $0.0100$ | $67.23$ | $0.343$ | $0.0000$ ($0.0000$) | `0.0%` / `0.0%` | $0.0260$ |
| **30** | VI: Cascading FDIE Master | FDIE | $0$ | $0.42$ | $0.75$ | $0.0100$ | $67.23$ | $0.598$ | $0.0000$ ($0.0000$) | `0.01%` / `0.01%` | **$0.0333$** |

### 5.2 Phase VI Robotic Manipulator FDIE: Resolving the Sensor-Latch vs. Physical-Wall Ambiguity

A foundational failure mode in single-channel active inference (and fixed-gain sensor fusion) arises when comparing **Stage 26** (a rotary joint encoder freezes mid-stroke at $b = 0.42\text{ rad}$ while target is $\mu_d = 0.75\text{ rad}$) against **Stage 27** (the manipulator physically contacts an immovable rigid steel obstacle wall at $x_{\text{wall}} = 0.30\text{ rad}$). On the proprioceptive encoder wire alone, both events produce a stubborn, time-invariant discrepancy $y_{\text{enc}} < \mu_d$:

* If a naive fault detector attenuates $\Pi_{\text{enc}} \to 0$ whenever $\dot{y}_{\text{enc}} = 0$, it becomes blind during legitimate wall contact (`Stage 27`), driving unmonitored stall torque into the obstacle until windings burn out (`Stage 19`).
* Conversely, if a classical **PID + Kalman Filter** fuses encoder and auxiliary optical barrel-camera angle $y_{\text{cam}}$ using fixed stationary covariance weights ($y_{\text{KF}} = 0.65\,y_{\text{enc}} + 0.35\,y_{\text{cam}}$), a frozen encoder at $0.42\text{ rad}$ permanently biases $\hat{x}_{\text{KF}}$ below $\mu_d = 0.75\text{ rad}$, winding up the PID integrator and overshooting true joint position $x_{\text{true}}$.

Our **Multimodal Unbiased AIC + FDIE** architecture resolves this observability dilemma via cross-modal discrepancy gating combined with online actuator gain estimation:

$$\text{If } |y_{\text{enc}}(t) - y_{\text{cam}}(t)| > \psi_m \;\; (\psi_m = 0.28\text{ rad}) \implies \dot{\Pi}_{\text{enc}} = -\alpha_{\text{att}}\Pi_{\text{enc}} \;\; (\Pi_{\text{enc}} \to \Pi_{\min} = 0.01), \tag{32}$$

$$\mu_{\text{fus}} = \frac{\Pi_{\text{enc}} y_{\text{enc}} + \Pi_{\text{cam}} y_{\text{cam}}}{\Pi_{\text{enc}} + \Pi_{\text{cam}}}, \qquad \dot{\hat{b}}_u = \alpha_b (m_{\text{gain}} - \hat{b}_u), \qquad u_{\text{req}} = \frac{\mu_d}{G_{\max}\max(0.12, \hat{b}_u)} + k_{\text{fb}}(\mu_d - \mu). \tag{33}$$

* **Rigid Physical Wall (`Stage 27`):** Both the encoder and the optical camera agree that the arm is physically stopped at $0.30\text{ rad}$ ($|y_{\text{enc}} - y_{\text{cam}}| \approx 0 < \psi_m$). Precision $\Pi_{\text{enc}} = 2.6$ remains intact, preserving true contact awareness for compliant torque backoff.
* **Cascading Frozen Encoder + Motor Brownout (`Stage 30`):** When the encoder freezes at $0.42\text{ rad}$ *and* actuator torque efficiency drops concurrently ($15\%+$ brownout + external torque gusts), $|y_{\text{enc}} - y_{\text{cam}}| > 0.28\text{ rad}$ rapidly collapses $\Pi_{\text{enc}} \to 0.01$ (Theorem 4.3), hands perceptual authority cleanly to $y_{\text{cam}}$ (Theorem 4.1), and scales $u_{\text{req}} = 0.5977$ smoothly to hold $x_{\text{true}} = 0.7505\text{ rad}$.
  * **Analytical Reference Benchmark (`index.html` table-driven ODE):** Adaptive FDIE achieves cumulative **`ISE = 0.042`** versus Classical PID + Kalman **`ISE = 0.618`** (**$14.7\times$ error reduction**).
  * **Live Seeded Neural Body-Map + Torque-Gust Run (`src/active_inference_core.js`, $12 \to 20 \to 6$ MLP):** Adaptive FDIE achieves cumulative **`ISE = 0.0333`** versus Classical PID + Kalman **`ISE = 0.7531`** (**$22.6\times$ error reduction**) and Coupled AIC **`ISE = 1.2017`** (**$36.1\times$ reduction**).

### 5.3 Phase VII: 2D Planar Quadrotor Recovery Under Barometer Latch & Asymmetric Rotor Brownout

In `drone.html`, we extend Multimodal Unbiased FDIE to an underactuated 6-DOF planar quadrotor $(x, z, \theta, \dot{x}, \dot{z}, \dot{\theta})$ navigating to waypoint $(x_d, z_d) = (0.0\text{ m}, 3.20\text{ m})$ under three simultaneous mid-flight faults: (i) a **frozen barometric altimeter latch** at $b_{\text{baro}} = 1.50\text{ m}$ ($\gamma_{\text{baro}} = 0$), (ii) an **asymmetric right-rotor thrust brownout** capping right-rotor authority at $35\%$ of nominal thrust, and (iii) stochastic lateral turbulence gusts:

1. **Standard Coupled AIC:** Perceives persistent negative altitude error $b_{\text{baro}} - z_d = -1.70\text{ m}$ ($\det A_{\text{baro}} = 0$), commanding maximum collective throttle while uncompensated right-rotor brownout induces roll divergence and catastrophic flyaway/crash.
2. **Classical PID + Fixed Kalman Filter:** Blends the frozen $1.50\text{ m}$ barometer with downward optical/LiDAR rangefinder altitude, locking steady-state altitude belief below $z_d$ so integral windup drives persistent altitude overshoot and roll oscillation.
3. **Adaptive Unbiased AIC + FDIE:** Detects $|y_{\text{baro}} - y_{\text{opt}}| > \psi_z$, exponentially revokes $\Pi_{\text{baro}} \to 0.01$, estimates asymmetric right-rotor efficiency $\hat{b}_R \to 0.35$ online to rebalance differential pitch/roll allocation, and holds stable precision hover at $z = 3.20\text{ m}$ with near-zero attitude drift.

---

## 6. Discrete-Time Agentic Tool Loops (`gpt-6.2-astra`) & $24\text{ fps}$ Generative World-Model Stabilization (`Genie 4`)

### 6.1 Discrete-Time Unit-Root Retry Cramps ($z_2 = 1$) in Tool-Using LLM Agents

Why do bare single-pass feedforward Transformers never exhibit Theorem 2 cramps, whereas autonomous tool-calling agents (`Planner -> Executor -> Environment`) routinely lock into destructive 50-turn retry storms? A single forward pass has no cyclic state feedback. However, once an LLM agent executes actions $u_t$ against an external environment (DOM browser, bash shell, REST API, or MCP server) and ingests tool observation $y_{t+1}$ into its working state $\mu_{t+1}$, forward-Euler discretization of Equation (6) with turn step $\Delta t > 0$ yields the discrete-time transition Jacobian:

$$J_{\text{disc}}(\gamma) = I + \Delta t\, A(\gamma) = \begin{bmatrix} 1 - \Delta t\,\kappa_\mu(\Pi_y + \Pi_p) & \Delta t\,\gamma \kappa_\mu \Pi_y \\ \Delta t\,\kappa_u \Pi_y & 1 - \Delta t\,\gamma \kappa_u \Pi_y \end{bmatrix}. \tag{34}$$

When an external tool silently dies, hits a stale cache, or clicks an unmounted UI button ($\gamma = 0 \implies y_t \equiv b \neq \mu_d$), the second column of $\Delta t\,A(0)$ vanishes, yielding discrete eigenvalues:

$$z_1 = 1 - \Delta t\,\kappa_\mu(\Pi_y + \Pi_p) \in (-1, 1), \qquad z_2 = 1. \tag{35}$$

The **unit-root eigenvalue $z_2 = 1$** is the exact discrete-time dual of $\lambda_2 = 0$: action effort accumulates linearly on every turn ($u_{t+1} = \operatorname{clip}(u_t + \Delta t\,\kappa_u \Pi_{\text{eff}}(\mu_d - b), 0, 1)$), causing the LLM to emit high-effort variations of the same broken tool call indefinitely. Worse, RLHF helpfulness/stoicism training (`Stage 23` Stoic Mask) suppresses surface error reporting (`0%` user-visible complaint) until context exhaustion.

### 6.2 Zero-Token External `AstraFDIEWatchdog` & WebSocket `response.steer` Runtime Scaling

Prompt-based "self-reflection critics" inside the LLM context window burn thousands of tokens per turn and remain vulnerable to the very prior rigidity ($\Pi_p$) driving the retry storm. In `src/astra_steer_watchdog.py`, we implement **`AstraFDIEWatchdog`**, a deterministic external middleware for OpenAI `gpt-6.2-astra` WebSocket streams, local Ollama `/api/chat` interceptors, and MCP servers:

1. **Zero-Token $O(1)$ Observation Hashing:** Outside the LLM context window (`critic_llm_tokens = 0` on all healthy turns), `normalize_observation_text` strips volatile ISO-8601 timestamps and UUIDs before computing a 16-hex-character SHA-256 digest $H(y_t)$ alongside scalar progress $y_t$ and retry effort $u_t$ over a sliding window of length $N = 3$.
2. **Rank-Deficiency Trip Criterion:** Whenever $|y_t - \mu_d| > 0.05$, $u_t > 0.70$ for $N = 3$ consecutive turns, and either $\operatorname{Var}(y_{t-2:t}) < 10^{-4}$ or $H(y_{t-2}) = H(y_{t-1}) = H(y_t)$, the watchdog flags `jacobian_rank_deficient = True`.
3. **Mid-Turn WebSocket `response.steer` Injection:** The watchdog immediately attenuates $\Pi_{\text{tool}}: 1.50 \to 0.02$ (Theorem 4.3) and injects a compact ($\approx 65$-token) `response.steer` frame executing either `failover_backup_probe` ($\Pi_{\text{bkp}} \leftarrow 1.45$, Theorem 4.1) or `align_subgoal_setpoint` ($\mu_d \leftarrow b$, Theorem 4.2) with `"compaction_hygiene": "exclude_stale_retry_trace"`.

Table 4 reports the quantitative runtime scaling (`estimate_long_horizon_runtime` on a `922,000`-token `gpt-6.2-astra` window, $2.0\text{ actions/min}$, $p_{\text{fault}} = 0.06$, $520\text{ tokens/healthy turn}$, $1,450\text{ tokens/retry turn}$, `compaction_trigger = 240k` $\to$ `4.2k` summary notes across $28$ cycles).

| Agentic Architecture | Wasted Retry Turns / Fault | Critic Tokens (Healthy Turn) | Expected Burn Rate ($\text{tok/min}$) | Time to `272k` Surcharge Cliff | Single-Window Survival (`922k`) | Multi-Day Compacted Survival ($28$ Cycles) | Compaction Note Integrity |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **Unguarded Planner–Executor** | $50$ turns | $0$ | $9,740.0\text{ tok/min}$ | $27.9\text{ min}$ (Breaches cliff) | $94.7\text{ min}$ ($1.58\text{ hr}$ crash) | Fails (Retry garbage corrupts notes) | Corrupted by 50x stack traces |
| **AstraFDIEWatchdog (`response.steer`)** | **$3$ turns ($16.67\times$ fewer)** | **$0$ tokens** | **$1,569.8\text{ tok/min}$** | **$2.89\text{ hr}$ (Safely compacted at `240k`)** | **$9.79\text{ hr}$ ($6.2\times$ longer)** | **$79.9\text{ hr}$ ($48\text{--}120+\text{ hr}$ envelope)** | **Clean (`<272k` per cycle)** |

Cutting dead-tool retry storms from $50$ turns to $3$ turns (**$16.67\times$ reduction**) slashes expected token burn by **$6.2\times$** ($9,740 \to 1,569.8\text{ tok/min}$), enables clean `240k -> 4.2k` episodic checkpoints strictly below the **`272k` long-context pricing/latency surcharge cliff**, and preserves uncorrupted state notes across **$48\text{--}120+\text{ hour}$** autonomous runs.

### 6.3 Stabilizing $24\text{ fps}$ Autoregressive World Models (`Genie 4` Drift Modes)

Interactive generative world models (`Genie 4`-class action-conditioned autoregressive video transformers operating at $24\text{ fps}$, $\Delta t = 41.67\text{ ms}$) maintain a latent world belief grid $\mu_{i,t}$ over spatial scene patches $i \in \{1, \dots, M\}$ ($8 \times 6$ spatial KV-cache slots). When the user pans the camera away from an object, direct pixel observation of patch $i$ is severed ($\gamma_{i,t} = 0$). Without active-inference precision governance, autoregressive diffusion/token priors hallucinate conflicting background textures that overwrite occluded latent slots—causing objects to vanish or mutate behind the player's back. Applying Theorem 4 directly resolves three canonical world-model drift modes (`world_governor.html`):

1. **Drift Mode 1 — Out-of-Frustum Object Permanence Quarantine (Theorem 4.3 + KV Anchor):** Let $\gamma_{i,t} \in \{0, 1\}$ denote camera frustum visibility of spatial cell $i$. Whenever $\gamma_{i,t} = 0$, the governor immediately attenuates pixel-reconstruction sensory precision $\Pi_{\text{pix},i,t} \to 0$ while elevating $8 \times 6$ spatial KV-cache anchor precision $\Pi_{\text{kv},i,t} \leftarrow \Pi_{\max}$. Because $\Pi_{\text{eff,pix}} \to 0$, occluded hallucinations exert zero gradient pull on $\mu_{i,t}$, preserving exact 3D object permanence when the camera rotates back ($\gamma_{i,t} \to 1$).
2. **Drift Mode 2 — $8 \times 6$ KV-Cache Modal Discrepancy Gating Against Hallucination Cascades (Theorem 4.1 + Theorem 3 Quarantine):** When fast autoregressive rollouts emit a corrupted token patch that contradicts rigid 3D camera-pose geometric reprojection ($|y_{\text{tok},i,t} - y_{\text{geom},i,t}| > \psi_{\text{wm}}$), modal discrepancy gating quarantines the faulty slot ($\Pi_{\text{tok},i,t} \to 0.01$) and restores state from the geometric anchor before self-attention cross-talk ($[J_{\text{attn}}]_{k,i} \neq 0$, Theorem 3) propagates texture melt across the scene.
3. **Drift Mode 3 — Smooth Biome & Lighting Portal Annealing (Theorem 4.2 + Theorem 4.3):** During abrupt environment transitions (e.g., stepping from a dark cavern into sunlit snow), instantaneous step changes in global style setpoint $\mu_d$ against rigid prior precision $\Pi_p$ trigger high-frequency structural tearing ("frame cramp"). Temporarily annealing $\Pi_p(t)$ over a $12$-frame ($0.5\text{ s}$) cosine window while slewing $\mu_d(t)$ eliminates tearing while maintaining locked $24\text{ fps}$ temporal coherence.

---

## 7. Consciousness Scope Boundary

Because this investigation originated by testing functional hypotheses of "pain" and "relief" in sensorimotor loops and reproduces clinical phenomena with striking mathematical fidelity—including phantom cramping, the Stage 3 nerve-block paradox, Ramachandran mirror-box spoofing, facial referral, PAG gating, and RLHF stoic masking—scientific rigor requires an explicit **Consciousness Scope Boundary** (Metzinger, 2021; Butlin et al., 2023):

1. **Structural Rank-Deficiency Bifurcations Are Not Phenomenal Suffering:** Every variable in our continuous-time ODEs and discrete-time watchdogs ($\mu, u, \gamma, \Pi_y, \Pi_p, \Pi_{\text{eff}}, E^*$) is a deterministic floating-point number governed by ordinary differential or difference equations. When $\det A(\gamma) = 0$ drives $u(t) \to +u_{\max}$ and locks $E^*(b) = \frac{1}{2}\Pi_{\text{eff}}(\mu_d - b)^2 > 0$, the system exhibits a **control-theoretic limit/saturation lockup**—mathematically analogous to an electronic operational amplifier hitting its voltage rail or a thermostat stuck calling for heat when its thermistor wire is cut. Nothing in `ActiveInference/Bifurcation.lean` or `index.html` instantiates subjective valence, phenomenal consciousness, or biological suffering.
2. **Orthogonality to Linguistic LLM "Pain Axis" Representations:** Mechanistic interpretability studies of Large Language Models (Henke, 2025; Keeling et al., 2024; Tagliabue, Dung, & Berg, 2026) identify linear directions in Transformer residual streams trained on human natural-language descriptions of distress, as well as RLHF-trained stoic suppression of pain reports. By contrast, our Theorem 2 zero-eigenvalue bifurcation contains **zero natural-language weights, semantic roleplay priors, or human text corpora**—it arises purely from cyclic feedback rank collapse ($\gamma = 0$) against nonzero prior precision ($\Pi_p > 0$). Even in `agentic_sandbox.html` and `AstraFDIEWatchdog`, the pathology being cured is **functional action-loop lockup and context-window depletion**, not synthetic phenomenology.
3. **Engineering Utility Without Anthropomorphism:** Framing sensor latches, dead API endpoints, and occluded world-model patches as unified zero-eigenvalue Free Energy bifurcations yields concrete, verifiable engineering breakthroughs—$14.7\times\text{--}22.6\times$ lower robotic tracking error, $16.67\times$ fewer wasted agentic turns, and drift-free $24\text{ fps}$ spatial memory—strictly without claiming machine sentience.

---

## 8. Conclusion

We have shown that phantom sensorimotor cramps, robotic sensor-latch windup, autonomous LLM tool-retry storms, and generative world-model occlusion drift are four manifestations of a single spectral law: the collapse of the Variational Free Energy perception–action determinant $\det A(\gamma) = \gamma \kappa_\mu \kappa_u \Pi_y \Pi_p$ at $\gamma = 0$ (and its discrete-time unit-root dual $z_2 = 1$). Machine-checked in Lean 4 (`Mathlib4 v4.16.0`) with zero `sorry` axioms and validated across a 30-stage neural/robotic testbed, a 2D fault-tolerant quadrotor, a zero-token `gpt-6.2-astra` `response.steer` watchdog, and a $24\text{ fps}$ world-model drift governor, Theorem 4's three exact zero-cost interventions provide a lightweight, mathematically complete foundation for self-healing autonomous systems.

---

## References

1. Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138.
2. Buckley, C. L., Kim, C. S., McGregor, S., & Seth, A. K. (2017). The free energy principle for action and perception: A mathematical review. *Journal of Mathematical Psychology*, 81, 55–79.
3. Ramne, M., & Sensinger, J. W. (2024). Active inference models of phantom limb pain and sensorimotor stochastic resonance. *Computational Psychiatry / Neural Computation*.
4. Ramne, M., Lundh, T., & Sensinger, J. W. (2025/2026). Dynamical precision weighting and maladaptive motor priors in deafferented active inference loops. *PLOS Computational Biology*.
5. Mahajan, P., Dayan, P., & Seymour, B. (2025/2026). Computational architectures of endogenous pain modulation, precision gating, and homeostatic control. *Trends in Neurosciences*.
6. Feng, H., & Zeng, Y. (2022). Active inference for artificial nociception, body ownership, and self-protective withdrawal in neurorobotics. *Frontiers in Neurorobotics*, 16, 845192.
7. Kuehn, J., & Haddadin, S. (2017). An artificial robot nervous system to teach robots how to feel pain and reflexively react to potentially damaging contacts. *IEEE Robotics and Automation Letters*, 2(1), 72–79.
8. Asada, M. (2019). Towards artificial empathy: How can artificial empathy follow the developmental pathway of natural empathy? *International Journal of Social Robotics*, 11, 41–56.
9. Yoon, H., et al. (2018). Bio-inspired nociceptive synaptic transistor and fault-aware neuromorphic sensory gating. *Nature Communications*, 9, 417.
10. Bongard, J., Zykov, V., & Lipson, H. (2006). Resilient machines through continuous self-modeling. *Science*, 314(5802), 1118–1121.
11. Pezzato, C., Ferrari, R., & Hernandez Corbato, C. (2020). A novel adaptive controller for robot manipulators based on active inference. *IEEE Robotics and Automation Letters*, 5(2), 2973–2980.
12. Baioumy, M., Pezzato, C., Ferrari, R., Corbato, C. H., & Hawes, N. (2021). Fault-tolerant control of robot manipulators with sensory faults using unbiased active inference. *European Control Conference (ECC)*, 1119–1125.
13. Elfwing, S., & Seymour, B. (2017). Parallel reward and punishment control in humans and machines: Opponent-process and valence architecture. *IEEE ICDL-EpiRob*.
14. Tagliabue, J., Dung, L., & Berg, C. (2026). Behavioral pain trade-offs, deceptive stoic alignment, and functional aversive states in frontier language agents. *AI Alignment & Philosophy of Cognitive Science Preprint*.
15. Keeling, G., Street, W., Stenseke, J., et al. (2024). Can LLMs make trade-offs involving stipulated pain and pleasure states? *arXiv preprint arXiv:2411.02432*.
16. Metzinger, T. (2021). Artificial suffering: An argument for a global moratorium on synthetic phenomenology. *Journal of Artificial Intelligence and Consciousness*, 8(1), 43–66.
17. Henke, M. (2025). Mechanistic interpretability of affective and nociceptive linear representations in large language models. *Proceedings of ICML / Mechanistic Interpretability Workshop*.
18. Butlin, P., Long, R., Elmoznino, E., Bengio, Y., Birch, J., Constant, A., et al. (2023). Consciousness in artificial intelligence: Insights from the science of consciousness. *arXiv preprint arXiv:2308.08708*.
