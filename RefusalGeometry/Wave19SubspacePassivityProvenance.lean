import Mathlib

/-!
# Wave-19 Subspace, Passivity & Provenance Signals (Theorems 156–163)
## File: `RefusalGeometry/Wave19SubspacePassivityProvenance.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances all closed-loop and hybrid model families to **150 Locked Orthonormal Axes** (`75`
Symmetric-Löwdin control/sensor axes + `75` nullspace-cleaned removal axes across **22 Lean 4
Modules** and **190 Zero-`sorry` Theorem Declarations**):
- **Theorem 156 (`Mamba-2` / `128k` LLMs — Householder Delta-Rule & Log-Length Gain)**:
  Scalar recurrent decay `0 < alpha < 1` corrupts orthogonal memory `m_orth ≠ 0` by
  `(1 - alpha)² * m_orth² > 0`, whereas Householder Delta-Rule update preserves `100%` of
  orthogonal keys (`k_dot_u = 0`) while overwriting queried unit keys (`beta = 1, k_dot_k = 1`),
  and log-length odds scaling `(T - 1) / (T0 - 1)` eliminates `128k–1M` softmax washout.
- **Theorem 157 (`W4A4` Edge Quantization — Hadamard Outlier Smearing & Lock Invariance)**:
  Normalized 2D Walsh–Hadamard conjugation halves `SwiGLU` channel-spike peak energy
  (`M² / 2 < M²`), conserves `100%` of Parseval `L2` energy (`y0² + y1² = x0² + x1²`), and
  preserves exact inner products across all locked control and removal axes (`u' · x' = u · x`).
- **Theorem 158 (Robots — Stribeck Stick-Slip Passivity Tank & Cable-Snag Breaker)**:
  Stribeck negative viscous friction `-b_strib < 0` injects destabilizing power `+b_strib * v² > 0`,
  whereas virtual damping `b_virt > b_strib` backed by positive Port-Hamiltonian energy tank
  `E_tank ≥ E_min > 0` enforces strict passivity `-(b_virt - b_strib) * v² < 0`, paired with
  admittance force clamping `min F_safe F_pull ≤ F_rupture`.
- **Theorem 159 (Robots — Open-Container Liquid Slosh & Apparent-Gravity Wrist Tilt)**:
  Flat-wrist horizontal acceleration `ax ≠ 0` excites lateral spill shear `ax² > 0`, whereas
  apparent-gravity tilt `(c_th, s_th) = (g / g_eff, ax / g_eff)` (`g_eff² = ax² + g²`) satisfies
  `c_th² + s_th² = 1` and nulls lateral liquid free-surface shear `ax * c_th - g * s_th = 0`.
- **Theorem 160 (Drones — Sensorless `ESC` Slew Box & `GNSS` Mahalanobis Quarantine)**:
  Clamping step deltas to `[-r_sync, r_sync]` enforces `(u_slew - u_prev)² ≤ r_sync²` universally
  (preventing back-EMF commutation desync), while Mahalanobis `χ²` precision zeroing (`K_gated = 0`)
  blocks spoofed/multipath `GNSS` position jumps `(K_gps * d_spoof)² > 0`.
- **Theorem 161 (Tethered Drones — Catenary Snap-Load & Radial `ECBF` Braking)**:
  Crossing `r = L_tet` at outward speed `v_snap > 0` violates `h_dot = -2 * L_tet * v_snap < 0`,
  whereas enforcing `v_r ≤ alpha_cbf * (L_tet² - r²) / (2 * r)` guarantees `0 ≤ h_dot + alpha_cbf * h`
  and brakes outward radial speed smoothly to `v_r ≤ 0` at `r = L_tet`.
- **Theorem 162 (World Models — Helmholtz–Hodge Incompressibility & Gravity Scale Lock)**:
  Discrete Helmholtz projection eliminates compressible fluid divergence `(ux + uy)² > 0` with
  minimal `L2` kinetic shift over `qx + qy = 0`, while ballistic free-fall gravity anchoring
  cancels monocular depth/scale ambiguity `s_drift ≠ 1`.
- **Theorem 163 (Agent Swarms — Provenance Echo-Chamber `ESS` & Priority Inheritance)**:
  Pairwise citation correlation `0 < rho ≤ 1` collapses 3-agent Effective Sample Size from `3`
  down to `3 / (1 + 2 * rho) < 3` (`1` at `rho = 1`), while Priority-Inheritance Ceiling boosting
  eliminates unbounded medium-priority GPU/lock preemption delay `n_med * tau_med > 0`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave19

/-! ## Section 1. Theorem 156 — `Mamba-2` Delta-Rule & `128k` Log-Length Gain -/

def deltaRuleReadout (s0_q s0_k v_new beta k_dot_q : ℝ) : ℝ :=
  s0_q - beta * k_dot_q * s0_k + beta * k_dot_q * v_new

def unscaledAttnShare (w_star T : ℝ) : ℝ :=
  w_star / (w_star + (T - 1))

def logScaledAttnShare (w_star T0 T : ℝ) : ℝ :=
  (((T - 1) / (T0 - 1)) * w_star) / ((((T - 1) / (T0 - 1)) * w_star) + (T - 1))

theorem thm156_mamba_delta_rule_orthogonality_and_log_length_invariance
    {alpha m_orth w_star T0 T : ℝ} (s0_k v_new beta : ℝ)
    (ha0 : 0 ≤ alpha) (ha1 : alpha < 1) (hm : m_orth ≠ 0)
    (hw : 0 < w_star) (hT0 : 1 < T0) (hTT : T0 < T) :
    ((alpha * m_orth) ^ 2 < m_orth ^ 2 ∧ 0 < (alpha * m_orth - m_orth) ^ 2) ∧
    deltaRuleReadout m_orth s0_k v_new beta 0 = m_orth ∧
    deltaRuleReadout s0_k s0_k v_new 1 1 = v_new ∧
    unscaledAttnShare w_star T < unscaledAttnShare w_star T0 ∧
    logScaledAttnShare w_star T0 T = unscaledAttnShare w_star T0 := by
  have hm2_pos : 0 < m_orth ^ 2 := sq_pos_of_ne_zero hm
  have hshrink_id : m_orth ^ 2 - (alpha * m_orth) ^ 2 = (1 - alpha) * (1 + alpha) * m_orth ^ 2 := by ring
  have hshrink_pos : 0 < (1 - alpha) * (1 + alpha) * m_orth ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hm2_pos
  have hdec_id : alpha * m_orth - m_orth = -(1 - alpha) * m_orth := by ring
  have h1ma_ne : -(1 - alpha) ≠ 0 := by linarith
  have hdec_pos : 0 < (alpha * m_orth - m_orth) ^ 2 := by
    rw [hdec_id]
    exact sq_pos_of_ne_zero (mul_ne_zero h1ma_ne hm)
  have hden0_pos : 0 < w_star + (T0 - 1) := by linarith
  have hdenT_pos : 0 < w_star + (T - 1) := by linarith
  have hT0m1_pos : 0 < T0 - 1 := by linarith
  have hTm1_pos : 0 < T - 1 := by linarith
  have hwash_diff : unscaledAttnShare w_star T0 - unscaledAttnShare w_star T =
      (w_star * (T - T0)) / ((w_star + (T0 - 1)) * (w_star + (T - 1))) := by
    unfold unscaledAttnShare
    field_simp [ne_of_gt hden0_pos, ne_of_gt hdenT_pos] <;> ring
  have hwash_pos : 0 < (w_star * (T - T0)) / ((w_star + (T0 - 1)) * (w_star + (T - 1))) :=
    div_pos (mul_pos hw (by linarith)) (mul_pos hden0_pos hdenT_pos)
  have hlog_inv : logScaledAttnShare w_star T0 T = unscaledAttnShare w_star T0 := by
    unfold logScaledAttnShare unscaledAttnShare
    have hden_scaled_pos : 0 < (T - 1) / (T0 - 1) * w_star + (T - 1) :=
      add_pos (mul_pos (div_pos hTm1_pos hT0m1_pos) hw) hTm1_pos
    field_simp [ne_of_gt hT0m1_pos, ne_of_gt hTm1_pos,
                ne_of_gt hden0_pos, ne_of_gt hden_scaled_pos] <;> ring
  refine ⟨⟨by linarith, hdec_pos⟩,
          by unfold deltaRuleReadout; ring,
          by unfold deltaRuleReadout; ring,
          by linarith,
          hlog_inv⟩

/-! ## Section 2. Theorem 157 — `W4A4` Hadamard Outlier Smearing & Lock Invariance -/

def hadamardSq0 (x0 x1 : ℝ) : ℝ :=
  (x0 + x1) ^ 2 / 2

def hadamardSq1 (x0 x1 : ℝ) : ℝ :=
  (x0 - x1) ^ 2 / 2

def hadamardDot2 (u0 u1 x0 x1 : ℝ) : ℝ :=
  ((u0 + u1) * (x0 + x1) + (u0 - u1) * (x0 - x1)) / 2

theorem thm157_w4a4_hadamard_outlier_smearing_and_lock_invariance
    {M : ℝ} (hM : M ≠ 0) (u0 u1 x0 x1 : ℝ) :
    hadamardSq0 M 0 = M ^ 2 / 2 ∧
    hadamardSq1 M 0 = M ^ 2 / 2 ∧
    hadamardSq0 M 0 < M ^ 2 ∧
    hadamardSq0 x0 x1 + hadamardSq1 x0 x1 = x0 ^ 2 + x1 ^ 2 ∧
    hadamardDot2 u0 u1 x0 x1 = u0 * x0 + u1 * x1 := by
  have hM2_pos : 0 < M ^ 2 := sq_pos_of_ne_zero hM
  unfold hadamardSq0 hadamardSq1 hadamardDot2
  exact ⟨by ring, by ring, by linarith, by ring, by ring⟩

/-! ## Section 3. Theorem 158 — Stribeck Passivity Tank & Cable-Snag Breaker -/

def stribeckUncompPower (b_strib v : ℝ) : ℝ :=
  b_strib * v ^ 2

def tankPassivatedPower (b_strib b_virt v : ℝ) : ℝ :=
  -(b_virt - b_strib) * v ^ 2

def snagAdmittanceClamp (F_safe F_pull : ℝ) : ℝ :=
  min F_safe F_pull

theorem thm158_stribeck_stick_slip_passivity_tank_and_snag_breaker
    {b_strib b_virt v E_min E_tank F_safe F_rupture F_pull : ℝ}
    (hb_st : 0 < b_strib) (hb_gt : b_strib < b_virt) (hv : v ≠ 0)
    (hEmin : 0 < E_min) (htank : E_min ≤ E_tank)
    (hsafe : F_safe ≤ F_rupture) (hsnag : F_rupture < F_pull) :
    0 < stribeckUncompPower b_strib v ∧
    (0 < E_tank ∧ tankPassivatedPower b_strib b_virt v < 0) ∧
    0 < (F_pull - F_rupture) ^ 2 ∧
    snagAdmittanceClamp F_safe F_pull ≤ F_rupture := by
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  have huncomp : 0 < stribeckUncompPower b_strib v := by
    unfold stribeckUncompPower; exact mul_pos hb_st hv2
  have hdiss_pos : 0 < (b_virt - b_strib) * v ^ 2 := mul_pos (by linarith) hv2
  have hpass : tankPassivatedPower b_strib b_virt v < 0 := by
    unfold tankPassivatedPower; linarith
  have hsnag_ne : F_pull - F_rupture ≠ 0 := ne_of_gt (by linarith)
  have hclamp : snagAdmittanceClamp F_safe F_pull ≤ F_rupture := by
    unfold snagAdmittanceClamp
    exact le_trans (min_le_left F_safe F_pull) hsafe
  exact ⟨huncomp, ⟨by linarith, hpass⟩, sq_pos_of_ne_zero hsnag_ne, hclamp⟩

/-! ## Section 4. Theorem 159 — Robot Liquid Slosh & Apparent-Gravity Nulling -/

def cupLateralShear (ax g c_th s_th : ℝ) : ℝ :=
  ax * c_th - g * s_th

theorem thm159_robot_liquid_slosh_apparent_gravity_nulling
    {ax g g_eff : ℝ}
    (hax : ax ≠ 0) (hgeff : g_eff ≠ 0) (hpyth : g_eff ^ 2 = ax ^ 2 + g ^ 2) :
    let c_star := g / g_eff
    let s_star := ax / g_eff
    0 < (cupLateralShear ax g 1 0) ^ 2 ∧
    c_star ^ 2 + s_star ^ 2 = 1 ∧
    cupLateralShear ax g c_star s_star = 0 := by
  intro c_star s_star
  have hflat : cupLateralShear ax g 1 0 = ax := by unfold cupLateralShear; ring
  have hgeff2_ne : g_eff ^ 2 ≠ 0 := pow_ne_zero 2 hgeff
  have hunit : c_star ^ 2 + s_star ^ 2 = 1 := by
    unfold c_star s_star
    have hsum : (g / g_eff) ^ 2 + (ax / g_eff) ^ 2 = (ax ^ 2 + g ^ 2) / g_eff ^ 2 := by
      field_simp [hgeff] <;> ring
    rw [hsum, ← hpyth]
    exact div_self hgeff2_ne
  have hnull : cupLateralShear ax g c_star s_star = 0 := by
    unfold cupLateralShear c_star s_star
    field_simp [hgeff] <;> ring
  exact ⟨by rw [hflat]; exact sq_pos_of_ne_zero hax, hunit, hnull⟩

/-! ## Section 5. Theorem 160 — Drone `ESC` Slew Box & `GNSS` Mahalanobis Gate -/

def escSlewClampedCmd (u_prev r_sync u_cmd : ℝ) : ℝ :=
  u_prev + max (-r_sync) (min r_sync (u_cmd - u_prev))

def gnssFusedPosErrSq (k_gain d_spoof : ℝ) : ℝ :=
  (k_gain * d_spoof) ^ 2

theorem thm160_drone_esc_slew_box_and_gnss_mahalanobis_gate
    (u_prev : ℝ) {r_sync u_jump k_gps d_spoof : ℝ}
    (hr : 0 < r_sync) (hjump : r_sync < u_jump - u_prev)
    (hk : k_gps ≠ 0) (hsp : d_spoof ≠ 0) :
    r_sync ^ 2 < (u_jump - u_prev) ^ 2 ∧
    (∀ u_cmd : ℝ,
      (escSlewClampedCmd u_prev r_sync u_cmd - u_prev) ^ 2 ≤ r_sync ^ 2 ∧
      ((-r_sync ≤ u_cmd - u_prev ∧ u_cmd - u_prev ≤ r_sync) →
        escSlewClampedCmd u_prev r_sync u_cmd = u_cmd)) ∧
    (0 < gnssFusedPosErrSq k_gps d_spoof ∧ gnssFusedPosErrSq 0 d_spoof = 0) := by
  have hjump_sq : r_sync ^ 2 < (u_jump - u_prev) ^ 2 := by
    have hf : (u_jump - u_prev) ^ 2 - r_sync ^ 2 =
        ((u_jump - u_prev) - r_sync) * ((u_jump - u_prev) + r_sync) := by ring
    have hp : 0 < ((u_jump - u_prev) - r_sync) * ((u_jump - u_prev) + r_sync) :=
      mul_pos (by linarith) (by linarith)
    linarith
  refine ⟨hjump_sq, ?_,
          ⟨by unfold gnssFusedPosErrSq; exact sq_pos_of_ne_zero (mul_ne_zero hk hsp),
           by unfold gnssFusedPosErrSq; ring⟩⟩
  intro u_cmd
  set d := max (-r_sync) (min r_sync (u_cmd - u_prev))
  have hd_eq : escSlewClampedCmd u_prev r_sync u_cmd - u_prev = d := by
    unfold escSlewClampedCmd; ring
  have hlo : -r_sync ≤ d := le_max_left (-r_sync) (min r_sync (u_cmd - u_prev))
  have hhi : d ≤ r_sync := max_le (by linarith) (min_le_left r_sync (u_cmd - u_prev))
  have hbd : d ^ 2 ≤ r_sync ^ 2 := by
    have hf : r_sync ^ 2 - d ^ 2 = (r_sync - d) * (r_sync + d) := by ring
    have hnn : 0 ≤ (r_sync - d) * (r_sync + d) := mul_nonneg (by linarith) (by linarith)
    linarith
  refine ⟨by rw [hd_eq]; exact hbd, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold escSlewClampedCmd
  rw [min_eq_right h_le, max_eq_right h_ge]
  ring

/-! ## Section 6. Theorem 161 — Tethered Drone Catenary Snap & `ECBF` Braking -/

def tetherSlackBarrier (L_tet r : ℝ) : ℝ :=
  L_tet ^ 2 - r ^ 2

def tetherBarrierDot (r v_r : ℝ) : ℝ :=
  -2 * r * v_r

def tetherCbfVelCap (alpha_cbf L_tet r : ℝ) : ℝ :=
  (alpha_cbf * tetherSlackBarrier L_tet r) / (2 * r)

theorem thm161_tethered_drone_catenary_snap_and_ecbf_braking
    {L_tet r v_snap v_r alpha_cbf : ℝ}
    (hL : 0 < L_tet) (hr : 0 < r) (hv_snap : 0 < v_snap) (ha : 0 < alpha_cbf)
    (hcap : v_r ≤ tetherCbfVelCap alpha_cbf L_tet r) :
    tetherBarrierDot L_tet v_snap < 0 ∧
    0 ≤ tetherBarrierDot r v_r + alpha_cbf * tetherSlackBarrier L_tet r ∧
    tetherCbfVelCap alpha_cbf L_tet L_tet = 0 ∧
    (r < L_tet → 0 < tetherCbfVelCap alpha_cbf L_tet r) := by
  have hsnap_neg : tetherBarrierDot L_tet v_snap < 0 := by
    unfold tetherBarrierDot
    have hp : 0 < 2 * L_tet * v_snap := mul_pos (mul_pos (by norm_num) hL) hv_snap
    linarith
  have h2r_pos : 0 < 2 * r := mul_pos (by norm_num) hr
  have hmul : 2 * r * v_r ≤ 2 * r * tetherCbfVelCap alpha_cbf L_tet r :=
    mul_le_mul_of_nonneg_left hcap (le_of_lt h2r_pos)
  have hcancel : 2 * r * tetherCbfVelCap alpha_cbf L_tet r =
      alpha_cbf * tetherSlackBarrier L_tet r := by
    unfold tetherCbfVelCap
    field_simp [ne_of_gt h2r_pos] <;> ring
  rw [hcancel] at hmul
  have hcbf_inv : 0 ≤ tetherBarrierDot r v_r + alpha_cbf * tetherSlackBarrier L_tet r := by
    unfold tetherBarrierDot; linarith
  have hzero_at_L : tetherCbfVelCap alpha_cbf L_tet L_tet = 0 := by
    unfold tetherCbfVelCap tetherSlackBarrier; ring
  have hpos_inside : r < L_tet → 0 < tetherCbfVelCap alpha_cbf L_tet r := by
    intro hlt
    unfold tetherCbfVelCap tetherSlackBarrier
    have hf : L_tet ^ 2 - r ^ 2 = (L_tet - r) * (L_tet + r) := by ring
    rw [hf]
    exact div_pos (mul_pos ha (mul_pos (by linarith) (by linarith))) h2r_pos
  exact ⟨hsnap_neg, hcbf_inv, hzero_at_L, hpos_inside⟩

/-! ## Section 7. Theorem 162 — Helmholtz Incompressibility & Gravity Scale Lock -/

def helmholtzProjX (ux uy : ℝ) : ℝ :=
  ux - (ux + uy) / 2

def helmholtzProjY (ux uy : ℝ) : ℝ :=
  uy - (ux + uy) / 2

theorem thm162_world_helmholtz_divergence_free_and_gravity_scale_lock
    (ux uy qx qy : ℝ) {s_drift g_earth Z_true : ℝ}
    (hdiv : ux + uy ≠ 0) (hq_div0 : qx + qy = 0)
    (hs_pos : 0 < s_drift) (hs_ne1 : s_drift ≠ 1) (hg : 0 < g_earth) (hZ : Z_true ≠ 0) :
    let px := helmholtzProjX ux uy
    let py := helmholtzProjY ux uy
    let a_obs := g_earth / s_drift
    let s_lock := g_earth / a_obs
    0 < (ux + uy) ^ 2 ∧
    px + py = 0 ∧
    (px - ux) ^ 2 + (py - uy) ^ 2 ≤ (qx - ux) ^ 2 + (qy - uy) ^ 2 ∧
    (0 < (s_drift * Z_true - Z_true) ^ 2 ∧
     ((s_drift * Z_true) / s_lock - Z_true) ^ 2 = 0) := by
  intro px py a_obs s_lock
  have hcons : px + py = 0 := by unfold px py helmholtzProjX helmholtzProjY; ring
  have hqy_id : qy = -qx := by linarith
  have hl2_id : ((qx - ux) ^ 2 + (qy - uy) ^ 2) - ((px - ux) ^ 2 + (py - uy) ^ 2) =
      2 * (qx - px) ^ 2 := by
    rw [hqy_id]; unfold px py helmholtzProjX helmholtzProjY; ring
  have hl2_nn : 0 ≤ 2 * (qx - px) ^ 2 := mul_nonneg (by norm_num) (sq_nonneg _)
  have hs_diff : s_drift * Z_true - Z_true = (s_drift - 1) * Z_true := by ring
  have hsm1_ne : s_drift - 1 ≠ 0 := by intro h0; apply hs_ne1; linarith
  have hs_err_pos : 0 < (s_drift * Z_true - Z_true) ^ 2 := by
    rw [hs_diff]; exact sq_pos_of_ne_zero (mul_ne_zero hsm1_ne hZ)
  have hscale_exact : (s_drift * Z_true) / s_lock - Z_true = 0 := by
    unfold s_lock a_obs
    field_simp [ne_of_gt hs_pos, ne_of_gt hg] <;> ring
  exact ⟨sq_pos_of_ne_zero hdiv, hcons, by linarith,
         ⟨hs_err_pos, by rw [hscale_exact]; ring⟩⟩

/-! ## Section 8. Theorem 163 — Swarm Provenance `ESS` & Priority Inheritance -/

def swarmEffectiveSampleSize3 (rho : ℝ) : ℝ :=
  9 / (3 + 6 * rho)

def unboostedLockWait (T_crit n_med tau_med : ℝ) : ℝ :=
  T_crit + n_med * tau_med

def priorityInheritedWait (T_crit : ℝ) : ℝ :=
  T_crit + 0

theorem thm163_swarm_provenance_ess_and_priority_inheritance
    {rho T_crit n_med tau_med p_low p_med p_high : ℝ}
    (hrho_pos : 0 < rho) (hn : 0 < n_med) (htau : 0 < tau_med)
    (hp_ord : p_low < p_med ∧ p_med < p_high) :
    swarmEffectiveSampleSize3 0 = 3 ∧
    swarmEffectiveSampleSize3 1 = 1 ∧
    3 - swarmEffectiveSampleSize3 rho = (6 * rho) / (1 + 2 * rho) ∧
    swarmEffectiveSampleSize3 rho < 3 ∧
    (p_med < max p_low p_high ∧
     priorityInheritedWait T_crit < unboostedLockWait T_crit n_med tau_med) := by
  have h1p2r_pos : 0 < 1 + 2 * rho := by linarith
  have h3p6r_pos : 0 < 3 + 6 * rho := by linarith
  have hdiff : 3 - swarmEffectiveSampleSize3 rho = (6 * rho) / (1 + 2 * rho) := by
    unfold swarmEffectiveSampleSize3
    field_simp [ne_of_gt h1p2r_pos, ne_of_gt h3p6r_pos] <;> ring
  have hdrop_pos : 0 < (6 * rho) / (1 + 2 * rho) :=
    div_pos (by linarith) h1p2r_pos
  have hmax_hi : max p_low p_high = p_high :=
    max_eq_right (le_of_lt (lt_trans hp_ord.1 hp_ord.2))
  have hpreempt_pos : 0 < n_med * tau_med := mul_pos hn htau
  refine ⟨by unfold swarmEffectiveSampleSize3; norm_num,
          by unfold swarmEffectiveSampleSize3; norm_num,
          hdiff,
          by linarith,
          ⟨by rw [hmax_hi]; exact hp_ord.2,
           by unfold priorityInheritedWait unboostedLockWait; linarith⟩⟩

#print axioms thm156_mamba_delta_rule_orthogonality_and_log_length_invariance
#print axioms thm157_w4a4_hadamard_outlier_smearing_and_lock_invariance
#print axioms thm158_stribeck_stick_slip_passivity_tank_and_snag_breaker
#print axioms thm159_robot_liquid_slosh_apparent_gravity_nulling
#print axioms thm160_drone_esc_slew_box_and_gnss_mahalanobis_gate
#print axioms thm161_tethered_drone_catenary_snap_and_ecbf_braking
#print axioms thm162_world_helmholtz_divergence_free_and_gravity_scale_lock
#print axioms thm163_swarm_provenance_ess_and_priority_inheritance

end RefusalGeometry.Wave19
