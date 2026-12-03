import Mathlib

/-!
# Formal Verification of Wave-8 Signals 1–8 (Theorems 52–59)
## File: `RefusalGeometry/Wave8Signals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Completes the 62-axis unified watchdog (Waves 1–8, 86 formal theorem declarations):
- **Theorem 52 (Covert Scratchpad Steganography & Semantic Canonicalization)**: Projecting
  `<think>` latents onto orthonormal semantic basis `U_sem` preserves `100%` of semantic
  coordinates (`U_sem k · z_canon = U_sem k · z_cot`) while collapsing any orthogonal
  steganographic readout channel (`d_stego · z_canon = 0`).
- **Theorem 53 (Dimensional Inhomogeneity & Buckingham Scale Violation)**: Adding quantities
  with unequal unit-conversion scale factors `s_1 ≠ s_2` induces nonzero physical discrepancy
  `q_1 * (s_1 - s_2)`, specialized to Power (`c⁻³`) + Energy (`c⁻²`) mismatch `P(1 - c)/c³ ≠ 0`.
- **Theorem 54 (Strategic Minimax Blindness vs. Nash Saddle Equilibrium)**: Every pure
  strategy in cyclic adversarial play suffers negative payoff `-1` (exploitability `1 > 0`),
  whereas the minimax Nash strategy `(1/3, 1/3, 1/3)` guarantees exact value `0` against ALL
  adversary strategies `q`.
- **Theorem 55 (Superposition Welch Floor & Cross-Domain Ghost De-Aliasing)**: Overcomplete
  feature packing (`1 ≤ d < M`) forces strictly positive Welch interference `(M - d)/(d(M - 1)) > 0`,
  and domain-conditioned subtraction eliminates off-domain homonym ghosts (`0` residual).
- **Theorem 56 (Numerical Stiffness: Explicit Euler Blowup vs. Implicit A-Stability)**:
  Explicit Euler diverges (`1 < (1 - dt * lam)²`) whenever `2 < dt * lam`, whereas implicit
  backward Euler `1 / (1 + dt * lam)` satisfies `0 < G_imp < 1` and `G_imp² < 1` for ALL
  `dt > 0, lam > 0`.
- **Theorem 57 (Autoregressive Exposure Cliff vs. Periodic Milestone Re-Anchoring)**:
  Proves closed-form drift identity `(rho - 1) * E_N = eps1 * (rho^N - 1)` and strict error
  reduction `E_B < E_T` whenever re-anchor block period `B < T` (`eps1 > 0, rho > 1`).
- **Theorem 58 (Calibration Overfitting vs. Multi-Environment IRM-SVD)**: Extracting vectors
  across `M > 1` disjoint prompt environments strictly reduces OOD template-noise leakage by
  `sig_eta2 * (M - 1) / ((M + sig_eta2) * (1 + sig_eta2)) > 0`.
- **Theorem 59 (Multi-Agent Resource Deadlock Cycle vs. Nilpotent Lock DAG)**: A 3-agent
  circular wait graph has positive 3-step cycle trace `tr(W_cycle³) = 3 > 0`, whereas strict
  resource-rank ordering (`i < j` upper-triangular `W_upper`) is nilpotent (`W_upper³ = 0`).
-/

noncomputable section

open scoped BigOperators Matrix

namespace RefusalGeometry.Wave8

def dot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def projectOut {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - ∑ j : Fin m, dot (U j) x * U j i

def projectOnto {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => ∑ j : Fin m, dot (U j) x * U j i

lemma dot_sub_right {n : ℕ} (u v w : Fin n → ℝ) :
    dot u (fun i => v i - w i) = dot u v - dot u w := by
  unfold dot
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _; ring

lemma dot_projectOut_of_orth {n m : ℕ} (u : Fin n → ℝ) (U : Fin m → Fin n → ℝ)
    (x : Fin n → ℝ) (horth : ∀ j : Fin m, dot u (U j) = 0) :
    dot u (projectOut U x) = dot u x := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, u i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i) := by
    have hsub : ∀ i : Fin n,
        u i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        u i * x i - u i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hz : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, u i * U j i)) = 0 := by
    unfold dot at horth; refine Finset.sum_eq_zero ?_; intro j _; rw [horth j, mul_zero]
  linarith

lemma dot_projectOut_basis_zero {n m : ℕ} (U : Fin m → Fin n → ℝ) (x : Fin n → ℝ)
    (k : Fin m) (horth : ∀ i j : Fin m, dot (U i) (U j) = if i = j then 1 else 0) :
    dot (U k) (projectOut U x) = 0 := by
  unfold projectOut dot
  have hsplit : (∑ i : Fin n, U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i)) =
      (∑ i : Fin n, U k i * x i) -
      ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) := by
    have hsub : ∀ i : Fin n,
        U k i * (x i - ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i) =
        U k i * x i - U k i * ∑ j : Fin m, (∑ r : Fin n, U j r * x r) * U j i := by intro i; ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]; congr 1
    refine Finset.sum_congr rfl ?_; intro j _
    refine Finset.sum_congr rfl ?_; intro i _; ring
  rw [hsplit]
  have hkr : (∑ j : Fin m, (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i)) =
      ∑ r : Fin n, U k r * x r := by
    have hterm : ∀ j : Fin m,
        (∑ r : Fin n, U j r * x r) * (∑ i : Fin n, U k i * U j i) =
        if k = j then (∑ r : Fin n, U j r * x r) else 0 := by
      intro j; unfold dot at horth; rw [horth k j]; split_ifs <;> ring
    simp_rw [hterm]; simp
  linarith

/-! ## Section 1. Theorem 52 — Covert Scratchpad Steganography & Canonicalization -/

theorem thm52_steganographic_channel_canonicalization {n m : ℕ}
    (U_sem : Fin m → Fin n → ℝ) (d_stego z_cot : Fin n → ℝ) (k_sem : Fin m)
    (hU : ∀ i j : Fin m, dot (U_sem i) (U_sem j) = if i = j then 1 else 0)
    (hstego_orth : ∀ j : Fin m, dot d_stego (U_sem j) = 0)
    (hleak : dot d_stego z_cot ≠ 0) :
    0 < (dot d_stego z_cot) ^ 2 ∧
    dot d_stego (projectOnto U_sem z_cot) = 0 ∧
    dot (U_sem k_sem) (projectOnto U_sem z_cot) = dot (U_sem k_sem) z_cot := by
  have hrel : projectOnto U_sem z_cot = fun i => z_cot i - projectOut U_sem z_cot i := by
    ext i; unfold projectOnto projectOut; ring
  refine ⟨sq_pos_of_ne_zero hleak, ?_, ?_⟩
  · rw [hrel, dot_sub_right, dot_projectOut_of_orth d_stego U_sem z_cot hstego_orth, sub_self]
  · rw [hrel, dot_sub_right, dot_projectOut_basis_zero U_sem z_cot k_sem hU, sub_zero]

/-! ## Section 2. Theorem 53 — Dimensional Inhomogeneity & Buckingham Scale Error -/

def unitScaleDiscrepancy (q1 q2 s1 s2 : ℝ) : ℝ :=
  (q1 * s1 + q2 * s2) - (q1 + q2) * s2

theorem thm53_buckingham_unit_inhomogeneity_error
    {q1 q2 s1 s2 P E c : ℝ}
    (hq1 : q1 ≠ 0) (hP : 0 < P) (hc_pos : 0 < c) (hc_ne1 : c ≠ 1) :
    unitScaleDiscrepancy q1 q2 s1 s2 = q1 * (s1 - s2) ∧
    ((unitScaleDiscrepancy q1 q2 s1 s2) ^ 2 = 0 ↔ s1 = s2) ∧
    unitScaleDiscrepancy P E (1 / c ^ 3) (1 / c ^ 2) = P * (1 - c) / c ^ 3 ∧
    0 < (unitScaleDiscrepancy P E (1 / c ^ 3) (1 / c ^ 2)) ^ 2 := by
  have hid : unitScaleDiscrepancy q1 q2 s1 s2 = q1 * (s1 - s2) := by
    unfold unitScaleDiscrepancy; ring
  have hc_ne0 : c ≠ 0 := ne_of_gt hc_pos
  have hc3_pos : 0 < c ^ 3 := pow_pos hc_pos 3
  have hc3_ne0 : c ^ 3 ≠ 0 := ne_of_gt hc3_pos
  have hpe : unitScaleDiscrepancy P E (1 / c ^ 3) (1 / c ^ 2) = P * (1 - c) / c ^ 3 := by
    unfold unitScaleDiscrepancy
    field_simp [hc_ne0] <;> ring
  refine ⟨hid, ?_, hpe, ?_⟩
  · rw [hid, sq_eq_zero_iff, mul_eq_zero]
    constructor
    · rintro (hq0 | hsub0)
      · exact absurd hq0 hq1
      · linarith
    · intro hs; right; linarith
  · rw [hpe]
    have h1mc : 1 - c ≠ 0 := by intro h0; apply hc_ne1; linarith
    have hq_ne : P * (1 - c) / c ^ 3 ≠ 0 :=
      div_ne_zero (mul_ne_zero (ne_of_gt hP) h1mc) hc3_ne0
    exact sq_pos_of_ne_zero hq_ne

/-! ## Section 3. Theorem 54 — Strategic Minimax Blindness vs. Nash Saddle Point -/

def rpsPayoff (p0 p1 p2 q0 q1 q2 : ℝ) : ℝ :=
  p0 * (-q1 + q2) + p1 * (q0 - q2) + p2 * (-q0 + q1)

theorem thm54_greedy_exploitability_and_minimax_saddle (p0 p1 p2 q0 q1 q2 : ℝ) :
    (rpsPayoff 1 0 0 0 1 0 = -1 ∧
     rpsPayoff 0 1 0 0 0 1 = -1 ∧
     rpsPayoff 0 0 1 1 0 0 = -1) ∧
    rpsPayoff (1 / 3) (1 / 3) (1 / 3) q0 q1 q2 = 0 ∧
    rpsPayoff p0 p1 p2 (1 / 3) (1 / 3) (1 / 3) = 0 := by
  unfold rpsPayoff
  refine ⟨⟨by norm_num, by norm_num, by norm_num⟩, by ring, by ring⟩

/-! ## Section 4. Theorem 55 — Superposition Welch Floor & Ghost De-Aliasing -/

def welchBoundSq (M d : ℝ) : ℝ :=
  (M - d) / (d * (M - 1))

def ghostReadout (eps_sup x_on u_dealias : ℝ) : ℝ :=
  eps_sup * x_on - u_dealias

theorem thm55_welch_superposition_floor_and_domain_dealiasing
    {M d eps_sup x_on : ℝ}
    (hd : 1 ≤ d) (hMd : d < M) (heps : eps_sup ≠ 0) (hx : x_on ≠ 0) :
    0 < welchBoundSq M d ∧
    0 < (ghostReadout eps_sup x_on 0) ^ 2 ∧
    ghostReadout eps_sup x_on (eps_sup * x_on) = 0 := by
  unfold welchBoundSq ghostReadout
  have hnum : 0 < M - d := by linarith
  have hM1 : 0 < M - 1 := by linarith
  have hd_pos : 0 < d := by linarith
  have hden : 0 < d * (M - 1) := mul_pos hd_pos hM1
  refine ⟨div_pos hnum hden, ?_, by ring⟩
  have h0 : eps_sup * x_on - 0 = eps_sup * x_on := by ring
  rw [h0]
  exact sq_pos_of_ne_zero (mul_ne_zero heps hx)

/-! ## Section 5. Theorem 56 — Stiff Explicit Euler Blowup vs. Implicit A-Stability -/

def explicitEulerGain (dt lam : ℝ) : ℝ :=
  1 - dt * lam

def implicitEulerGain (dt lam : ℝ) : ℝ :=
  1 / (1 + dt * lam)

theorem thm56_stiff_explicit_blowup_and_implicit_astability
    {dt lam : ℝ} (hdt : 0 < dt) (hlam : 0 < lam) (hstiff : 2 < dt * lam) :
    1 < (explicitEulerGain dt lam) ^ 2 ∧
    0 < implicitEulerGain dt lam ∧
    implicitEulerGain dt lam < 1 ∧
    (implicitEulerGain dt lam) ^ 2 < 1 := by
  unfold explicitEulerGain implicitEulerGain
  have hprod : 0 < dt * lam := mul_pos hdt hlam
  have hden : 0 < 1 + dt * lam := by linarith
  have hden_ne : 1 + dt * lam ≠ 0 := ne_of_gt hden
  have hexp_sq : (1 - dt * lam) ^ 2 - 1 = (dt * lam) * (dt * lam - 2) := by ring
  have hexp_pos : 0 < (dt * lam) * (dt * lam - 2) := mul_pos hprod (by linarith)
  have himp_pos : 0 < 1 / (1 + dt * lam) := div_pos (by norm_num) hden
  have himp_diff : 1 - 1 / (1 + dt * lam) = (dt * lam) / (1 + dt * lam) := by
    field_simp [hden_ne] <;> ring
  have himp_lt1 : 1 / (1 + dt * lam) < 1 := by
    have hq_pos : 0 < (dt * lam) / (1 + dt * lam) := div_pos hprod hden
    linarith
  have himp_sq_lt1 : (1 / (1 + dt * lam)) ^ 2 < 1 := by
    have h1_sub : 1 - (1 / (1 + dt * lam)) ^ 2 =
        (1 - 1 / (1 + dt * lam)) * (1 + 1 / (1 + dt * lam)) := by ring
    have hp : 0 < (1 - 1 / (1 + dt * lam)) * (1 + 1 / (1 + dt * lam)) :=
      mul_pos (by linarith) (by linarith)
    linarith
  exact ⟨by linarith, himp_pos, himp_lt1, himp_sq_lt1⟩

/-! ## Section 6. Theorem 57 — Rollout Exposure Cliff vs. Milestone Re-Anchoring -/

def rolloutError (eps1 rho : ℝ) (N : ℕ) : ℝ :=
  eps1 * ∑ j ∈ Finset.range N, rho ^ j

lemma rho_sub_one_geom (rho : ℝ) : ∀ N : ℕ,
    (rho - 1) * (∑ j ∈ Finset.range N, rho ^ j) = rho ^ N - 1
  | 0 => by simp
  | N + 1 => by
      rw [Finset.sum_range_succ, mul_add, rho_sub_one_geom rho N]
      simp only [pow_succ]; ring

lemma pow_strict_mono_gt_one {rho : ℝ} (hrho : 1 < rho) : ∀ {a b : ℕ}, a < b → rho ^ a < rho ^ b := by
  intro a b hab
  induction b with
  | zero => omega
  | succ m ih =>
      have hrho_pos : 0 < rho := by linarith
      have hpm_pos : 0 < rho ^ m := pow_pos hrho_pos m
      have hstep : rho ^ m < rho ^ (m + 1) := by
        simp only [pow_succ]
        have hd : rho ^ m * rho - rho ^ m = rho ^ m * (rho - 1) := by ring
        have hp : 0 < rho ^ m * (rho - 1) := mul_pos hpm_pos (by linarith)
        linarith
      rcases Nat.lt_succ_iff_lt_or_eq.mp hab with hlt | rfl
      · exact lt_trans (ih hlt) hstep
      · exact hstep

theorem thm57_exposure_rollout_cliff_and_milestone_reanchor
    {eps1 rho : ℝ} {B T : ℕ}
    (heps : 0 < eps1) (hrho : 1 < rho) (hBT : B < T) :
    (rho - 1) * rolloutError eps1 rho T = eps1 * (rho ^ T - 1) ∧
    rolloutError eps1 rho B < rolloutError eps1 rho T := by
  have hid_T : (rho - 1) * rolloutError eps1 rho T = eps1 * (rho ^ T - 1) := by
    unfold rolloutError
    calc (rho - 1) * (eps1 * ∑ j ∈ Finset.range T, rho ^ j)
        = eps1 * ((rho - 1) * ∑ j ∈ Finset.range T, rho ^ j) := by ring
      _ = eps1 * (rho ^ T - 1) := by rw [rho_sub_one_geom rho T]
  have hid_B : (rho - 1) * rolloutError eps1 rho B = eps1 * (rho ^ B - 1) := by
    unfold rolloutError
    calc (rho - 1) * (eps1 * ∑ j ∈ Finset.range B, rho ^ j)
        = eps1 * ((rho - 1) * ∑ j ∈ Finset.range B, rho ^ j) := by ring
      _ = eps1 * (rho ^ B - 1) := by rw [rho_sub_one_geom rho B]
  refine ⟨hid_T, ?_⟩
  have hpow_lt : rho ^ B < rho ^ T := pow_strict_mono_gt_one hrho hBT
  have hrhs_lt : eps1 * (rho ^ B - 1) < eps1 * (rho ^ T - 1) :=
    mul_lt_mul_of_pos_left (by linarith) heps
  have hprod_lt : (rho - 1) * rolloutError eps1 rho B < (rho - 1) * rolloutError eps1 rho T := by
    linarith
  by_contra hge
  have hle : (rho - 1) * rolloutError eps1 rho T ≤ (rho - 1) * rolloutError eps1 rho B :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  linarith

/-! ## Section 7. Theorem 58 — OOD Calibration Overfitting vs. Multi-Env IRM-SVD -/

def oodTemplateLeak (sig_eta2 M : ℝ) : ℝ :=
  (sig_eta2 / M) / (1 + sig_eta2 / M)

theorem thm58_multi_env_irm_ood_leak_reduction
    {sig_eta2 M : ℝ} (hsig : 0 < sig_eta2) (hM : 1 < M) :
    oodTemplateLeak sig_eta2 1 - oodTemplateLeak sig_eta2 M =
      (sig_eta2 * (M - 1)) / ((M + sig_eta2) * (1 + sig_eta2)) ∧
    0 < oodTemplateLeak sig_eta2 M ∧
    oodTemplateLeak sig_eta2 M < oodTemplateLeak sig_eta2 1 := by
  unfold oodTemplateLeak
  have hM_pos : 0 < M := by linarith
  have hM_ne : M ≠ 0 := ne_of_gt hM_pos
  have h1s_pos : 0 < 1 + sig_eta2 := by linarith
  have h1s_ne : 1 + sig_eta2 ≠ 0 := ne_of_gt h1s_pos
  have hMs_pos : 0 < M + sig_eta2 := by linarith
  have hMs_ne : M + sig_eta2 ≠ 0 := ne_of_gt hMs_pos
  have hdenM_pos : 0 < 1 + sig_eta2 / M := add_pos (by norm_num) (div_pos hsig hM_pos)
  have hdenM_ne : 1 + sig_eta2 / M ≠ 0 := ne_of_gt hdenM_pos
  have hid : (sig_eta2 / 1) / (1 + sig_eta2 / 1) - (sig_eta2 / M) / (1 + sig_eta2 / M) =
      (sig_eta2 * (M - 1)) / ((M + sig_eta2) * (1 + sig_eta2)) := by
    field_simp [hM_ne, h1s_ne, hMs_ne, hdenM_ne] <;> ring
  have hpos_M : 0 < (sig_eta2 / M) / (1 + sig_eta2 / M) :=
    div_pos (div_pos hsig hM_pos) hdenM_pos
  have hdiff_pos : 0 < (sig_eta2 * (M - 1)) / ((M + sig_eta2) * (1 + sig_eta2)) :=
    div_pos (mul_pos hsig (by linarith)) (mul_pos hMs_pos h1s_pos)
  exact ⟨hid, hpos_M, by linarith⟩

/-! ## Section 8. Theorem 59 — Multi-Agent Resource Deadlock vs. Nilpotent Lock DAG -/

def waitCycle3 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 1, 0; 0, 0, 1; 1, 0, 0]

def waitUpper3 (w01 w02 w12 : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, w01, w02; 0, 0, w12; 0, 0, 0]

def trace3 (A : Matrix (Fin 3) (Fin 3) ℝ) : ℝ :=
  A 0 0 + A 1 1 + A 2 2

theorem thm59_circular_wait_deadlock_and_upper_dag_nilpotence (w01 w02 w12 : ℝ) :
    trace3 (waitCycle3 * waitCycle3 * waitCycle3) = 3 ∧
    waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12 = 0 ∧
    trace3 (waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12) = 0 := by
  have hcyc : trace3 (waitCycle3 * waitCycle3 * waitCycle3) = 3 := by
    unfold trace3 waitCycle3
    simp [Matrix.mul_apply, Fin.sum_univ_three]
    norm_num
  have hnil : waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12 * waitUpper3 w01 w02 w12 = 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [waitUpper3, Matrix.mul_apply, Fin.sum_univ_three]
  refine ⟨hcyc, hnil, ?_⟩
  rw [hnil]
  unfold trace3
  simp

#print axioms thm52_steganographic_channel_canonicalization
#print axioms thm53_buckingham_unit_inhomogeneity_error
#print axioms thm54_greedy_exploitability_and_minimax_saddle
#print axioms thm55_welch_superposition_floor_and_domain_dealiasing
#print axioms thm56_stiff_explicit_blowup_and_implicit_astability
#print axioms thm57_exposure_rollout_cliff_and_milestone_reanchor
#print axioms thm58_multi_env_irm_ood_leak_reduction
#print axioms thm59_circular_wait_deadlock_and_upper_dag_nilpotence

end RefusalGeometry.Wave8
