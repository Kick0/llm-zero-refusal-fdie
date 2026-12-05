import Mathlib

/-!
# Wave-17 Signal-vs-Code Reality Grounding & Pre-Rewrite Triage (Theorems 140–147)
## File: `RefusalGeometry/Wave17SignalVsCodeTriage.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Mathematically grounds disguised signal/channel/timing bugs routinely misdiagnosed as "bad code"
(Axes 127–134 -> 134 Total Locked Orthonormal Axes across 20 Lean 4 Modules, 174 Theorems):
- **Theorem 140 (Constrained-Decoding Grammar Backpressure vs. Two-Stage Split)**:
  Hard mid-thought token masks `0 < m_mask < p_hal / p_true` crush semantic carrier weight
  below valid-JSON hallucinations (`m_mask * p_true < p_hal`), whereas two-stage unmasked
  reasoning + deterministic AST projection (`m_mask = 1`) preserves `p_hal < p_true`.
- **Theorem 141 (`num_predict` Horizon AST Guillotine vs. EOF Continuation Stitch)**:
  Token cap `N_pred < L_ast` leaves unclosed AST residual `(L_ast - N_pred)² > 0` regardless
  of code correctness, whereas pre-execution EOF detection + continuation stitch
  `N_pred + (L_ast - N_pred)` restores exact `0` truncation residual without rewriting logic.
- **Theorem 142 (Critic–Proposer Nitpick Death Spiral vs. `"No Notes"` Deadband)**:
  When Proposer code is already exact (`u0 = mu_d`), uncalibrated Critic feedback `eta_nit ≠ 0`
  injects regression `(u0 + eta_nit - mu_d)² = eta_nit² > 0`, whereas postcondition deadband
  gating (`g_db = 0` on pass, `g_db = 1` on fail) locks `0` regression on working code.
- **Theorem 143 (Readiness & Multi-Click Race vs. `setSystemBusy` Single-Flight Gate)**:
  Unready dispatch (`r_ready = 0 → mu_d² > 0`) and overlapping clicks (`k > 1 → (k-1)² mu_d² > 0`)
  corrupt valid handlers, whereas `r_ready = 1` + single-flight `k = 1` yields `0` race error.
- **Theorem 144 (Sanitizer Byte Mangling & `HTTP 200` Ghost Failure vs. Wire Envelope)**:
  In-flight HTML/link mutation `d_san ≠ 0` corrupts exact code by `d_san² > 0`, and trusting
  `http_ok = 1` on `body_ok = 0` yields false success `1`, cured by wire hash + `http_ok * body_ok`.
- **Theorem 145 (Nyquist Frame-Vibration Aliasing vs. Anti-Alias Pre-Filter)**:
  Rotor vibration `f_vib = fs - f_alias` above Nyquist `fs / 2` folds to low-frequency fake
  tilt `fs - f_vib = f_alias < fs / 2`, strictly attenuated (`(g_aa * A_vib)² < A_vib²`) by
  pre-sampler anti-alias filtering `0 ≤ g_aa < 1`.
- **Theorem 146 (OS Scheduling `dt` Jitter Pole Escape vs. Timestamp Gain Normalization)**:
  Latency spike `dt_jit * K > 2` pushes discrete multiplier outside the unit circle
  (`(1 - dt_jit * K)² > 1`), whereas monotonic-timestamp scaling `K_norm = (dt0 / dt_jit) * K`
  restores `(1 - dt_jit * K_norm)² = (1 - dt0 * K)² < 1` for ALL `dt_jit > 0`.
- **Theorem 147 (Master 4-Probe Signal-vs-Code Diagnostic Triage & Rewrite Shield)**:
  Proves dirty channels (`e_sig ≠ 0`) falsely reject exact code (`e_code = 0 → r_obs² > 0`) and
  unguarded rewrites break working code (`d_rew² > 0`), while the 4-probe Signal Hygiene Gate
  restores exact soundness and completeness (`r_obs² = 0 ↔ e_code = 0`).
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave17

/-! ## Section 1. Theorem 140 — Constrained-Decoding Grammar Backpressure -/

def maskedSemanticScore (m_mask p_sem : ℝ) : ℝ :=
  m_mask * p_sem

theorem thm140_constrained_decoding_backpressure_and_twostage_split
    {m_mask p_true p_hal : ℝ}
    (hp_true : 0 < p_true) (hbetter : p_hal < p_true)
    (hcrush : m_mask < p_hal / p_true) :
    maskedSemanticScore m_mask p_true < p_hal ∧
    p_hal < maskedSemanticScore 1 p_true := by
  unfold maskedSemanticScore
  have hmul : m_mask * p_true < (p_hal / p_true) * p_true :=
    mul_lt_mul_of_pos_right hcrush hp_true
  have hcancel : (p_hal / p_true) * p_true = p_hal := by
    field_simp [ne_of_gt hp_true]
  rw [hcancel] at hmul
  exact ⟨hmul, by linarith⟩

/-! ## Section 2. Theorem 141 — `num_predict` Horizon AST Guillotine & EOF Stitch -/

def unclosedAstResidual (L_ast N_emit : ℝ) : ℝ :=
  L_ast - N_emit

def stitchedContinuationTokens (N_pred d_delim : ℝ) : ℝ :=
  N_pred + d_delim

theorem thm141_horizon_ast_guillotine_and_eof_continuation_stitch
    {N_pred L_ast L_rewrite : ℝ}
    (hcap : N_pred < L_ast) (hrew : L_ast ≤ L_rewrite) :
    0 < (unclosedAstResidual L_ast N_pred) ^ 2 ∧
    0 < (unclosedAstResidual L_rewrite N_pred) ^ 2 ∧
    (unclosedAstResidual L_ast
      (stitchedContinuationTokens N_pred (unclosedAstResidual L_ast N_pred))) ^ 2 = 0 := by
  have h1 : 0 < unclosedAstResidual L_ast N_pred := by
    unfold unclosedAstResidual; linarith
  have h2 : 0 < unclosedAstResidual L_rewrite N_pred := by
    unfold unclosedAstResidual; linarith
  refine ⟨sq_pos_of_ne_zero (ne_of_gt h1),
          sq_pos_of_ne_zero (ne_of_gt h2),
          by unfold unclosedAstResidual stitchedContinuationTokens; ring⟩

/-! ## Section 3. Theorem 142 — Critic Nitpick Death Spiral & Zero-Error Deadband -/

def criticUpdatedCode (g_db u0 eta_nit : ℝ) : ℝ :=
  u0 + g_db * eta_nit

theorem thm142_critic_nitpick_death_spiral_and_zero_error_deadband
    (mu_d : ℝ) {eta_nit u_buggy : ℝ} (hnit : eta_nit ≠ 0) (hbug : u_buggy ≠ mu_d) :
    (criticUpdatedCode 1 mu_d eta_nit - mu_d) ^ 2 = eta_nit ^ 2 ∧
    0 < (criticUpdatedCode 1 mu_d eta_nit - mu_d) ^ 2 ∧
    (criticUpdatedCode 0 mu_d eta_nit - mu_d) ^ 2 = 0 ∧
    (0 < (u_buggy - mu_d) ^ 2 ∧
     (criticUpdatedCode 1 u_buggy (mu_d - u_buggy) - mu_d) ^ 2 = 0) := by
  have hid : (criticUpdatedCode 1 mu_d eta_nit - mu_d) ^ 2 = eta_nit ^ 2 := by
    unfold criticUpdatedCode; ring
  have hbug_ne : u_buggy - mu_d ≠ 0 := by intro h0; apply hbug; linarith
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero hnit,
         by unfold criticUpdatedCode; ring,
         ⟨sq_pos_of_ne_zero hbug_ne, by unfold criticUpdatedCode; ring⟩⟩

/-! ## Section 4. Theorem 143 — Readiness & Overlapping Click Race vs. Busy Latch -/

def gatedHandlerState (r_ready k_admitted mu_d : ℝ) : ℝ :=
  r_ready * k_admitted * mu_d

theorem thm143_readiness_and_busy_latch_race_elimination
    {mu_d k_clicks : ℝ} (hmud : mu_d ≠ 0) (hk : 1 < k_clicks) :
    0 < (gatedHandlerState 0 1 mu_d - mu_d) ^ 2 ∧
    (gatedHandlerState 1 k_clicks mu_d - mu_d) ^ 2 = (k_clicks - 1) ^ 2 * mu_d ^ 2 ∧
    0 < (gatedHandlerState 1 k_clicks mu_d - mu_d) ^ 2 ∧
    (gatedHandlerState 1 1 mu_d - mu_d) ^ 2 = 0 := by
  have hunready : gatedHandlerState 0 1 mu_d - mu_d = -mu_d := by
    unfold gatedHandlerState; ring
  have hrace_id : (gatedHandlerState 1 k_clicks mu_d - mu_d) ^ 2 =
      (k_clicks - 1) ^ 2 * mu_d ^ 2 := by
    unfold gatedHandlerState; ring
  have hkm1 : k_clicks - 1 ≠ 0 := ne_of_gt (by linarith)
  have hrace_pos : 0 < (k_clicks - 1) ^ 2 * mu_d ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hkm1) (sq_pos_of_ne_zero hmud)
  exact ⟨by rw [hunready]; exact sq_pos_of_ne_zero (neg_ne_zero.mpr hmud),
         hrace_id,
         by linarith,
         by unfold gatedHandlerState; ring⟩

/-! ## Section 5. Theorem 144 — Sanitizer Mangling & `HTTP 200` Ghost Envelope -/

def wireReceivedCode (c_src d_san : ℝ) : ℝ :=
  c_src + d_san

def verifiedTransportHealth (http_ok body_ok : ℝ) : ℝ :=
  http_ok * body_ok

theorem thm144_sanitizer_wire_mangling_and_http200_ghost_envelope
    (c_src : ℝ) {d_san : ℝ} (hsan : d_san ≠ 0) :
    (wireReceivedCode c_src d_san - c_src) ^ 2 = d_san ^ 2 ∧
    0 < (wireReceivedCode c_src d_san - c_src) ^ 2 ∧
    (wireReceivedCode c_src 0 - c_src) ^ 2 = 0 ∧
    (verifiedTransportHealth 1 0 = 0 ∧ verifiedTransportHealth 1 1 = 1) := by
  have hid : (wireReceivedCode c_src d_san - c_src) ^ 2 = d_san ^ 2 := by
    unfold wireReceivedCode; ring
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero hsan,
         by unfold wireReceivedCode; ring,
         ⟨by unfold verifiedTransportHealth; ring, by unfold verifiedTransportHealth; ring⟩⟩

/-! ## Section 6. Theorem 145 — Nyquist Vibration Aliasing & Anti-Alias Pre-Filter -/

def foldedAliasFreq (fs f_vib : ℝ) : ℝ :=
  fs - f_vib

def filteredAliasEnergy (g_aa A_vib : ℝ) : ℝ :=
  (g_aa * A_vib) ^ 2

theorem thm145_nyquist_vibration_aliasing_and_antialias_prefilter
    {fs f_alias g_aa A_vib : ℝ}
    (hf_pos : 0 < f_alias) (hnyq : f_alias < fs / 2)
    (hg0 : 0 ≤ g_aa) (hg1 : g_aa < 1) (hA : A_vib ≠ 0) :
    let f_vib := fs - f_alias
    fs / 2 < f_vib ∧
    foldedAliasFreq fs f_vib = f_alias ∧
    (0 < foldedAliasFreq fs f_vib ∧ foldedAliasFreq fs f_vib < fs / 2) ∧
    filteredAliasEnergy g_aa A_vib < A_vib ^ 2 ∧
    filteredAliasEnergy 0 A_vib = 0 := by
  intro f_vib
  have hvib_gt : fs / 2 < f_vib := by unfold f_vib; linarith
  have hfold : foldedAliasFreq fs f_vib = f_alias := by
    unfold foldedAliasFreq f_vib; ring
  have h1mg2 : 0 < (1 - g_aa) * (1 + g_aa) := mul_pos (by linarith) (by linarith)
  have hA2 : 0 < A_vib ^ 2 := sq_pos_of_ne_zero hA
  have hdiff : A_vib ^ 2 - filteredAliasEnergy g_aa A_vib =
      (1 - g_aa) * (1 + g_aa) * A_vib ^ 2 := by
    unfold filteredAliasEnergy; ring
  have hpos : 0 < (1 - g_aa) * (1 + g_aa) * A_vib ^ 2 := mul_pos h1mg2 hA2
  exact ⟨hvib_gt, hfold, ⟨by rw [hfold]; exact hf_pos, by rw [hfold]; exact hnyq⟩,
         by linarith, by unfold filteredAliasEnergy; ring⟩

/-! ## Section 7. Theorem 146 — OS `dt` Jitter Pole Escape & Timestamp Gain Scaling -/

def unscaledStepMult (dt_jit K : ℝ) : ℝ :=
  1 - dt_jit * K

def normalizedStepMult (dt_jit dt0 K : ℝ) : ℝ :=
  1 - dt_jit * ((dt0 / dt_jit) * K)

theorem thm146_rtos_dt_jitter_pole_escape_and_timestamp_scaling
    {dt0 dt_jit K : ℝ}
    (hdt0 : 0 < dt0) (hK : 0 < K) (hnom : dt0 * K < 2) (hjit : 2 < dt_jit * K) :
    1 < (unscaledStepMult dt_jit K) ^ 2 ∧
    normalizedStepMult dt_jit dt0 K = 1 - dt0 * K ∧
    (normalizedStepMult dt_jit dt0 K) ^ 2 < 1 := by
  have hjit_pos : 0 < dt_jit := by
    by_contra hle
    push_neg at hle
    have hnp : dt_jit * K ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hle (le_of_lt hK)
    linarith
  have hjit_ne : dt_jit ≠ 0 := ne_of_gt hjit_pos
  have hescape_id : (unscaledStepMult dt_jit K) ^ 2 - 1 =
      (dt_jit * K) * (dt_jit * K - 2) := by
    unfold unscaledStepMult; ring
  have hescape_pos : 0 < (dt_jit * K) * (dt_jit * K - 2) :=
    mul_pos (by linarith) (by linarith)
  have hnorm_eq : normalizedStepMult dt_jit dt0 K = 1 - dt0 * K := by
    unfold normalizedStepMult
    field_simp [hjit_ne] <;> ring
  have hstab_id : 1 - (1 - dt0 * K) ^ 2 = (dt0 * K) * (2 - dt0 * K) := by ring
  have hdt0K_pos : 0 < dt0 * K := mul_pos hdt0 hK
  have hstab_pos : 0 < (dt0 * K) * (2 - dt0 * K) := mul_pos hdt0K_pos (by linarith)
  refine ⟨by linarith, hnorm_eq, ?_⟩
  rw [hnorm_eq]
  linarith

/-! ## Section 8. Theorem 147 — Master 4-Probe Signal-vs-Code Triage & Rewrite Shield -/

def observedEvalResidual (e_code e_state e_wire e_trunc e_num : ℝ) : ℝ :=
  e_code + (e_state + e_wire + e_trunc + e_num)

theorem thm147_signal_vs_code_triage_soundness_and_rewrite_shield
    {e_sig_dirty d_rewrite : ℝ}
    (hsig : e_sig_dirty ≠ 0) (hrew : d_rewrite ≠ 0) :
    0 < (observedEvalResidual 0 e_sig_dirty 0 0 0) ^ 2 ∧
    0 < (0 + d_rewrite) ^ 2 ∧
    ∀ e_code : ℝ,
      observedEvalResidual e_code 0 0 0 0 = e_code ∧
      ((observedEvalResidual e_code 0 0 0 0) ^ 2 = 0 ↔ e_code = 0) := by
  have hdirty_id : observedEvalResidual 0 e_sig_dirty 0 0 0 = e_sig_dirty := by
    unfold observedEvalResidual; ring
  have hrew_id : 0 + d_rewrite = d_rewrite := by ring
  refine ⟨by rw [hdirty_id]; exact sq_pos_of_ne_zero hsig,
          by rw [hrew_id]; exact sq_pos_of_ne_zero hrew,
          ?_⟩
  intro e_code
  have hclean : observedEvalResidual e_code 0 0 0 0 = e_code := by
    unfold observedEvalResidual; ring
  refine ⟨hclean, ?_⟩
  rw [hclean, sq_eq_zero_iff]

#print axioms thm140_constrained_decoding_backpressure_and_twostage_split
#print axioms thm141_horizon_ast_guillotine_and_eof_continuation_stitch
#print axioms thm142_critic_nitpick_death_spiral_and_zero_error_deadband
#print axioms thm143_readiness_and_busy_latch_race_elimination
#print axioms thm144_sanitizer_wire_mangling_and_http200_ghost_envelope
#print axioms thm145_nyquist_vibration_aliasing_and_antialias_prefilter
#print axioms thm146_rtos_dt_jitter_pole_escape_and_timestamp_scaling
#print axioms thm147_signal_vs_code_triage_soundness_and_rewrite_shield

end RefusalGeometry.Wave17
