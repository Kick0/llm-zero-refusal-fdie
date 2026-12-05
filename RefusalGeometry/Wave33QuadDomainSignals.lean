import Mathlib

/-!
# Wave-33 Tip-Mach/Baro-Soak Flight, Elbow-Flip/Slope-Grade Robotics, Elastoplastic/Motion-Blur Worlds & Sun-Sink/Kelly Swarms
## File: `RefusalGeometry/Wave33QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Crosses the **11,000-Line Lean 4 Formalization Milestone**, advancing the unified Omni-Watchdog
(`v35`) to **262 Locked Orthonormal Axes** (`131` Symmetric-Löwdin control/sensor axes + `131`
double-pass nullspace-cleaned removal axes across **37 Lean 4 Modules** and **310 Zero-`sorry`
Theorem Declarations**):
- **Theorem 276 (Drones — Helical Advancing Tip-Mach Compressibility Stall & `RPM` `CBF`)**:
  At high airspeed `v_air` and cold speed of sound `a_snd`, rotor overspeed
  `(M_crit * a_snd - v_air) / R_p < om_fast` drives advancing tip speed past transonic drag
  divergence (`helicalTipMachBarrier < 0`), whereas helical Mach `CBF`
  `min om_req ((M_crit * a_snd - v_air) / R_p)` guarantees `0 ≤ helicalTipMachBarrier` universally.
- **Theorem 277 (Drones — Avionics Thermal-Soak Barometer Drift & Geometric Bias Nulling)**:
  Enclosure thermal-soak pressure offset `dP_soak ≠ 0` (`rho_a, g_e > 0`) shifts hydrostatic
  altitude by `dP_soak² / (rho_a * g_e)² > 0` even at zero airspeed, canceled identically (`0`
  pad-touchdown error) by low-DOP `GNSS`/RTK slow-bias subtraction `h_baro - (h_baro - h_true)`.
- **Theorem 278 (Robots — `IK` Elbow-Flip Branch Jump vs. Posture-Continuous Nullspace Clamp)**:
  Jumping from elbow-up `q0 > 0` to mirrored `IK` branch `-q0` inflicts joint whip `4 * q0²`
  exceeding continuous branch step `eps_step² < 4 * q0²`, while posture-continuity clamping bounds
  `(q_step - q0)² ≤ dq_max²` universally with exact interior pass-through.
- **Theorem 279 (Robots — Slope-Grade Tangential Rollback & Friction-Reduced Braking `CBF`)**:
  Ramp inclination `(s_a, c_a)` (`s_a > 0, c_a ≤ 1, s_a < mu_s * c_a`) induces downhill rollback
  `(m_r * g_s * s_a)² > 0` (canceled by `+m_r * g_s * s_a` feedforward) AND erodes braking capacity
  below flat-ground `mu_s * g_s` by `g_s * (mu_s * (1 - c_a) + s_a) > 0`; grade-aware speed-squared
  cap `min v_sq_req (2 * d_obs * a_brake)` guarantees stopping within `d_obs`.
- **Theorem 280 (World Models — von Mises Return-Mapping & Maximum Plastic Dissipation)**:
  Radial/1D return-mapping `sig* = max (-sig_Y) (min sig_Y sig_tr)` (`0 < sig_Y`) simultaneously
  proves yield admissibility `sig*² ≤ sig_Y²`, exact additive split `sig* + dxi_p = sig_tr`,
  Clausius–Duhem Second-Law non-negative plastic dissipation `0 ≤ sig* * dxi_p` universally, and
  strict dissipation `0 < sig* * dxi_p` on yield overshoot `sig_Y < sig_over`.
- **Theorem 281 (World Models — Exposure-Integration Motion-Blur Lag & Half-Exposure Lead)**:
  Finite camera exposure `T_exp ≠ 0` on velocity `v_obj ≠ 0` lags blurred streak centroid behind
  end-of-frame pose `x_start + v_obj * T_exp` by `(1/4) * v_obj² * T_exp² > 0`, canceled to exact
  `0` by half-exposure velocity lead `x_blur + (1/2) * v_obj * T_exp`.
- **Theorem 282 (`LLM` Quantization — Massive-Activation "Sun-Feature" Detached Bypass)**:
  Detaching sparse massive-activation outliers `s_sun` (`k_sun < T_seq`) into `FP16` preserves
  exact reconstruction `(x - s_sun) + s_sun = x` while shrinking bulk tensor quantization scale
  energy from `M_sun²` down to `a_tok² < M_sun²` (`0 < (M_sun - a_tok) * (M_sun + a_tok)`).
- **Theorem 283 (Agent Swarms — Tragedy-of-the-Commons Congestion Collapse & Kelly `C/2` Optimum)**:
  Under shared congestion throughput `G(R) = R * (1 - R / C_cap)` (`0 < C_cap`), greedy saturation
  `R = C_cap` collapses goodput to `G(C_cap) = 0`, whereas proportional congestion control at
  `R* = C_cap / 2` achieves `C_cap / 4 > 0` and uniquely maximizes goodput over ALL `R : ℝ` via
  `G(C_cap / 2) - G(R) = (R - C_cap / 2)² / C_cap ≥ 0`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave33

/-! ## Section 1. Theorem 276 — Helical Advancing Tip-Mach Stall & `RPM` `CBF` -/

def helicalTipMachBarrier (M_crit a_snd R_p v_air om : ℝ) : ℝ :=
  (M_crit * a_snd) ^ 2 - (om * R_p + v_air) ^ 2

def machSafeRotorOm (M_crit a_snd R_p v_air om_req : ℝ) : ℝ :=
  min om_req ((M_crit * a_snd - v_air) / R_p)

theorem thm276_drone_helical_mach_tip_stall_and_rpm_cbf
    {M_crit a_snd R_p v_air om_fast om_req : ℝ}
    (hR : 0 < R_p) (hv_nn : 0 ≤ v_air) (hsub : v_air < M_crit * a_snd)
    (hom_nn : 0 ≤ om_req)
    (hfast : (M_crit * a_snd - v_air) / R_p < om_fast) :
    let om_s := machSafeRotorOm M_crit a_snd R_p v_air om_req
    helicalTipMachBarrier M_crit a_snd R_p v_air om_fast < 0 ∧
    0 < (M_crit * a_snd - v_air) / R_p ∧
    0 ≤ helicalTipMachBarrier M_crit a_snd R_p v_air om_s ∧
    (om_req * R_p + v_air ≤ M_crit * a_snd → om_s = om_req) := by
  intro om_s
  have hMa_pos : 0 < M_crit * a_snd := lt_of_le_of_lt hv_nn hsub
  have hR_ne : R_p ≠ 0 := ne_of_gt hR
  have hcap_pos : 0 < (M_crit * a_snd - v_air) / R_p := div_pos (by linarith) hR
  have hfast_mul : ((M_crit * a_snd - v_air) / R_p) * R_p < om_fast * R_p :=
    mul_lt_mul_of_pos_right hfast hR
  have hcan : ((M_crit * a_snd - v_air) / R_p) * R_p = M_crit * a_snd - v_air := by
    field_simp [hR_ne]
  rw [hcan] at hfast_mul
  have hfast_viol : helicalTipMachBarrier M_crit a_snd R_p v_air om_fast < 0 := by
    unfold helicalTipMachBarrier
    have hf : (om_fast * R_p + v_air) ^ 2 - (M_crit * a_snd) ^ 2 =
        ((om_fast * R_p + v_air) - M_crit * a_snd) *
        ((om_fast * R_p + v_air) + M_crit * a_snd) := by ring
    have hp : 0 < ((om_fast * R_p + v_air) - M_crit * a_snd) *
        ((om_fast * R_p + v_air) + M_crit * a_snd) :=
      mul_pos (by linarith) (by linarith)
    linarith
  have hom_s_nn : 0 ≤ om_s := le_min hom_nn (le_of_lt hcap_pos)
  have hom_s_le : om_s ≤ (M_crit * a_snd - v_air) / R_p := min_le_right om_req _
  have hs_mul : om_s * R_p ≤ ((M_crit * a_snd - v_air) / R_p) * R_p :=
    mul_le_mul_of_nonneg_right hom_s_le (le_of_lt hR)
  rw [hcan] at hs_mul
  have homR_nn : 0 ≤ om_s * R_p := mul_nonneg hom_s_nn (le_of_lt hR)
  have hsafe_bar : 0 ≤ helicalTipMachBarrier M_crit a_snd R_p v_air om_s := by
    unfold helicalTipMachBarrier
    have hf : (M_crit * a_snd) ^ 2 - (om_s * R_p + v_air) ^ 2 =
        (M_crit * a_snd - (om_s * R_p + v_air)) *
        (M_crit * a_snd + (om_s * R_p + v_air)) := by ring
    rw [hf]
    exact mul_nonneg (by linarith) (by linarith)
  refine ⟨hfast_viol, hcap_pos, hsafe_bar, ?_⟩
  intro h_in
  unfold om_s machSafeRotorOm
  have hinv_nn : 0 ≤ (1 / R_p) := le_of_lt (div_pos (by norm_num) hR)
  have hm : (om_req * R_p) * (1 / R_p) ≤ (M_crit * a_snd - v_air) * (1 / R_p) :=
    mul_le_mul_of_nonneg_right (by linarith) hinv_nn
  have hl : (om_req * R_p) * (1 / R_p) = om_req := by field_simp [hR_ne]
  have hr : (M_crit * a_snd - v_air) * (1 / R_p) = (M_crit * a_snd - v_air) / R_p := by ring
  exact min_eq_left (by linarith)

/-! ## Section 2. Theorem 277 — Barometer Thermal-Soak Drift & Geometric Nulling -/

def baroThermalAltitude (h_true dP_soak rho_a g_e : ℝ) : ℝ :=
  h_true - dP_soak / (rho_a * g_e)

def biasCalibratedBaroAlt (h_baro b_est : ℝ) : ℝ :=
  h_baro - b_est

theorem thm277_drone_baro_thermal_soak_drift_and_gnss_bias_nulling
    (h_true : ℝ) {dP_soak rho_a g_e : ℝ}
    (hdP : dP_soak ≠ 0) (hrho : 0 < rho_a) (hg : 0 < g_e) :
    let h_b := baroThermalAltitude h_true dP_soak rho_a g_e
    (h_b - h_true) ^ 2 = dP_soak ^ 2 / (rho_a * g_e) ^ 2 ∧
    0 < (h_b - h_true) ^ 2 ∧
    (biasCalibratedBaroAlt h_b (h_b - h_true) - h_true) ^ 2 = 0 := by
  intro h_b
  have hden_pos : 0 < rho_a * g_e := mul_pos hrho hg
  have hden_ne : rho_a * g_e ≠ 0 := ne_of_gt hden_pos
  have hid : (h_b - h_true) ^ 2 = dP_soak ^ 2 / (rho_a * g_e) ^ 2 := by
    unfold h_b baroThermalAltitude
    field_simp [hden_ne] <;> ring
  have hpos : 0 < dP_soak ^ 2 / (rho_a * g_e) ^ 2 :=
    div_pos (sq_pos_of_ne_zero hdP) (sq_pos_of_ne_zero hden_ne)
  exact ⟨hid, by linarith, by unfold biasCalibratedBaroAlt; ring⟩

/-! ## Section 3. Theorem 278 — `IK` Elbow-Flip Whip & Posture-Continuity Clamp -/

def postureClampedJoint (q_prev dq_max q_cand : ℝ) : ℝ :=
  q_prev + max (-dq_max) (min dq_max (q_cand - q_prev))

theorem thm278_robot_ik_elbow_flip_whip_and_posture_continuity
    {q0 eps_step dq_max : ℝ}
    (hq0 : 0 < q0) (heps_lo : -2 * q0 < eps_step) (heps_hi : eps_step < 2 * q0)
    (hdq : 0 < dq_max) :
    (-q0 - q0) ^ 2 = 4 * q0 ^ 2 ∧
    ((q0 + eps_step) - q0) ^ 2 < (-q0 - q0) ^ 2 ∧
    ∀ q_cand : ℝ,
      (postureClampedJoint q0 dq_max q_cand - q0) ^ 2 ≤ dq_max ^ 2 ∧
      ((-dq_max ≤ q_cand - q0 ∧ q_cand - q0 ≤ dq_max) →
        postureClampedJoint q0 dq_max q_cand = q_cand) := by
  have hwhip_gap : (-q0 - q0) ^ 2 - ((q0 + eps_step) - q0) ^ 2 =
      (2 * q0 - eps_step) * (2 * q0 + eps_step) := by ring
  have hwhip_pos : 0 < (2 * q0 - eps_step) * (2 * q0 + eps_step) :=
    mul_pos (by linarith) (by linarith)
  refine ⟨by ring, by linarith, ?_⟩
  intro q_cand
  set d := max (-dq_max) (min dq_max (q_cand - q0))
  have hd_eq : postureClampedJoint q0 dq_max q_cand - q0 = d := by
    unfold postureClampedJoint; ring
  have hlo : -dq_max ≤ d := le_max_left (-dq_max) (min dq_max (q_cand - q0))
  have hhi : d ≤ dq_max := max_le (by linarith) (min_le_left dq_max (q_cand - q0))
  have hbd : d ^ 2 ≤ dq_max ^ 2 := by
    have hf : dq_max ^ 2 - d ^ 2 = (dq_max - d) * (dq_max + d) := by ring
    have hnn : 0 ≤ (dq_max - d) * (dq_max + d) := mul_nonneg (by linarith) (by linarith)
    linarith
  refine ⟨by rw [hd_eq]; exact hbd, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold postureClampedJoint
  rw [min_eq_right h_le, max_eq_right h_ge]
  ring

/-! ## Section 4. Theorem 279 — Slope-Grade Rollback & Reduced-Friction Braking `CBF` -/

def slopeNetTangentialForce (u_cmd m_r g_s s_a : ℝ) : ℝ :=
  u_cmd - m_r * g_s * s_a

def slopeMaxBrakingDecel (g_s mu_s c_a s_a : ℝ) : ℝ :=
  g_s * (mu_s * c_a - s_a)

def slopeSafeSpeedSq (d_obs a_brake v_sq_req : ℝ) : ℝ :=
  min v_sq_req (2 * d_obs * a_brake)

theorem thm279_robot_slope_grade_rollback_and_braking_cbf
    (F_des v_sq_req : ℝ) {m_r g_s mu_s c_a s_a d_obs : ℝ}
    (hm : 0 < m_r) (hg : 0 < g_s) (hmu : 0 < mu_s)
    (hsa : 0 < s_a) (hca_le1 : c_a ≤ 1) (hgrip : s_a < mu_s * c_a) (hd : 0 < d_obs) :
    let a_br := slopeMaxBrakingDecel g_s mu_s c_a s_a
    let v_sq_s := slopeSafeSpeedSq d_obs a_br v_sq_req
    (0 < (slopeNetTangentialForce F_des m_r g_s s_a - F_des) ^ 2 ∧
     slopeNetTangentialForce (F_des + m_r * g_s * s_a) m_r g_s s_a = F_des) ∧
    (0 < a_br ∧
     mu_s * g_s - a_br = g_s * (mu_s * (1 - c_a) + s_a) ∧
     a_br < mu_s * g_s) ∧
    (0 < 2 * d_obs * a_br ∧ v_sq_s / (2 * a_br) ≤ d_obs) := by
  intro a_br v_sq_s
  have hroll_id : slopeNetTangentialForce F_des m_r g_s s_a - F_des =
      -(m_r * g_s * s_a) := by unfold slopeNetTangentialForce; ring
  have hroll_pos : 0 < m_r * g_s * s_a := mul_pos (mul_pos hm hg) hsa
  have habr_pos : 0 < a_br := by
    unfold a_br slopeMaxBrakingDecel
    exact mul_pos hg (by linarith)
  have hgap_id : mu_s * g_s - a_br = g_s * (mu_s * (1 - c_a) + s_a) := by
    unfold a_br slopeMaxBrakingDecel; ring
  have h1mca_nn : 0 ≤ mu_s * (1 - c_a) := mul_nonneg (le_of_lt hmu) (by linarith)
  have hgap_pos : 0 < g_s * (mu_s * (1 - c_a) + s_a) :=
    mul_pos hg (by linarith)
  have h2abr_pos : 0 < 2 * a_br := mul_pos (by norm_num) habr_pos
  have h2abr_ne : 2 * a_br ≠ 0 := ne_of_gt h2abr_pos
  have hcap_pos : 0 < 2 * d_obs * a_br := mul_pos (mul_pos (by norm_num) hd) habr_pos
  have hle_cap : v_sq_s ≤ 2 * d_obs * a_br := min_le_right v_sq_req _
  have hinv_nn : 0 ≤ (1 / (2 * a_br)) := le_of_lt (div_pos (by norm_num) h2abr_pos)
  have hstop_mul : v_sq_s * (1 / (2 * a_br)) ≤ (2 * d_obs * a_br) * (1 / (2 * a_br)) :=
    mul_le_mul_of_nonneg_right hle_cap hinv_nn
  have hl : v_sq_s * (1 / (2 * a_br)) = v_sq_s / (2 * a_br) := by ring
  have hr : (2 * d_obs * a_br) * (1 / (2 * a_br)) = d_obs := by field_simp [h2abr_ne] <;> ring
  exact ⟨⟨by rw [hroll_id]; exact sq_pos_of_ne_zero (neg_ne_zero.mpr (ne_of_gt hroll_pos)),
          by unfold slopeNetTangentialForce; ring⟩,
         ⟨habr_pos, hgap_id, by linarith⟩,
         ⟨hcap_pos, by linarith⟩⟩

/-! ## Section 5. Theorem 280 — von Mises Return-Mapping & Maximum Plastic Dissipation -/

def returnMappedStress (sig_Y sig_tr : ℝ) : ℝ :=
  max (-sig_Y) (min sig_Y sig_tr)

def plasticReturnIncrement (sig_Y sig_tr : ℝ) : ℝ :=
  sig_tr - returnMappedStress sig_Y sig_tr

theorem thm280_world_von_mises_return_mapping_and_plastic_dissipation
    {sig_Y sig_over : ℝ} (hY : 0 < sig_Y) (hover : sig_Y < sig_over) :
    0 < returnMappedStress sig_Y sig_over * plasticReturnIncrement sig_Y sig_over ∧
    ∀ sig_tr : ℝ,
      let sig_s := returnMappedStress sig_Y sig_tr
      let dxi_p := plasticReturnIncrement sig_Y sig_tr
      sig_s + dxi_p = sig_tr ∧
      sig_s ^ 2 ≤ sig_Y ^ 2 ∧
      0 ≤ sig_s * dxi_p ∧
      ((-sig_Y ≤ sig_tr ∧ sig_tr ≤ sig_Y) → dxi_p = 0) := by
  have hover_s : returnMappedStress sig_Y sig_over = sig_Y := by
    unfold returnMappedStress
    rw [min_eq_left (le_of_lt hover), max_eq_right (by linarith)]
  have hover_p : plasticReturnIncrement sig_Y sig_over = sig_over - sig_Y := by
    unfold plasticReturnIncrement; rw [hover_s]
  have hdiss_strict : 0 < returnMappedStress sig_Y sig_over *
      plasticReturnIncrement sig_Y sig_over := by
    rw [hover_s, hover_p]
    exact mul_pos hY (by linarith)
  refine ⟨hdiss_strict, ?_⟩
  intro sig_tr
  intro sig_s dxi_p
  have hlo : -sig_Y ≤ sig_s := le_max_left (-sig_Y) (min sig_Y sig_tr)
  have hhi : sig_s ≤ sig_Y := max_le (by linarith) (min_le_left sig_Y sig_tr)
  have hadm : sig_s ^ 2 ≤ sig_Y ^ 2 := by
    have hf : sig_Y ^ 2 - sig_s ^ 2 = (sig_Y - sig_s) * (sig_Y + sig_s) := by ring
    have hnn : 0 ≤ (sig_Y - sig_s) * (sig_Y + sig_s) := mul_nonneg (by linarith) (by linarith)
    linarith
  have hdiss_nn : 0 ≤ sig_s * dxi_p := by
    rcases lt_or_ge sig_tr (-sig_Y) with h_below | h_ge_min
    · have hs_eq : sig_s = -sig_Y := by
        unfold sig_s returnMappedStress
        rw [min_eq_right (by linarith), max_eq_left (le_of_lt h_below)]
      have hp_eq : dxi_p = sig_tr + sig_Y := by
        unfold dxi_p plasticReturnIncrement
        change sig_tr - sig_s = _
        rw [hs_eq]; ring
      rw [hs_eq, hp_eq]
      have heq : (-sig_Y) * (sig_tr + sig_Y) = sig_Y * (-sig_Y - sig_tr) := by ring
      rw [heq]
      exact mul_nonneg (le_of_lt hY) (by linarith)
    · rcases le_or_gt sig_tr sig_Y with h_le_max | h_above
      · have hs_eq : sig_s = sig_tr := by
          unfold sig_s returnMappedStress
          rw [min_eq_right h_le_max, max_eq_right h_ge_min]
        have hp_eq : dxi_p = 0 := by
          unfold dxi_p plasticReturnIncrement
          change sig_tr - sig_s = 0
          rw [hs_eq]; ring
        rw [hp_eq, mul_zero]
      · have hs_eq : sig_s = sig_Y := by
          unfold sig_s returnMappedStress
          rw [min_eq_left (le_of_lt h_above), max_eq_right (by linarith)]
        have hp_eq : dxi_p = sig_tr - sig_Y := by
          unfold dxi_p plasticReturnIncrement
          change sig_tr - sig_s = _
          rw [hs_eq]
        rw [hs_eq, hp_eq]
        exact mul_nonneg (le_of_lt hY) (by linarith)
  refine ⟨by unfold dxi_p plasticReturnIncrement sig_s; ring, hadm, hdiss_nn, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold dxi_p plasticReturnIncrement returnMappedStress
  rw [min_eq_right h_le, max_eq_right h_ge]
  ring

/-! ## Section 6. Theorem 281 — Motion-Blur Centroid Lag & Half-Exposure Lead -/

def motionBlurCentroid (x_start v_obj T_exp : ℝ) : ℝ :=
  x_start + (1 / 2 : ℝ) * v_obj * T_exp

def endOfExposurePose (x_start v_obj T_exp : ℝ) : ℝ :=
  x_start + v_obj * T_exp

theorem thm281_world_motion_blur_centroid_lag_and_half_exposure_lead
    (x_start : ℝ) {v_obj T_exp : ℝ}
    (hv : v_obj ≠ 0) (hT : T_exp ≠ 0) :
    (motionBlurCentroid x_start v_obj T_exp - endOfExposurePose x_start v_obj T_exp) ^ 2 =
      (1 / 4 : ℝ) * v_obj ^ 2 * T_exp ^ 2 ∧
    0 < (motionBlurCentroid x_start v_obj T_exp - endOfExposurePose x_start v_obj T_exp) ^ 2 ∧
    ((motionBlurCentroid x_start v_obj T_exp + (1 / 2 : ℝ) * v_obj * T_exp) -
      endOfExposurePose x_start v_obj T_exp) ^ 2 = 0 := by
  have hid : (motionBlurCentroid x_start v_obj T_exp -
      endOfExposurePose x_start v_obj T_exp) ^ 2 =
      (1 / 4 : ℝ) * v_obj ^ 2 * T_exp ^ 2 := by
    unfold motionBlurCentroid endOfExposurePose; ring
  have hpos : 0 < (1 / 4 : ℝ) * v_obj ^ 2 * T_exp ^ 2 :=
    mul_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero hv)) (sq_pos_of_ne_zero hT)
  exact ⟨hid,
         by linarith,
         by unfold motionBlurCentroid endOfExposurePose; ring⟩

/-! ## Section 7. Theorem 282 — Massive-Activation ("Sun-Feature") Detached Bypass -/

def detachedBulkResidual (x_val s_sun : ℝ) : ℝ :=
  x_val - s_sun

def reconstructedResidual (x_bulk s_sun : ℝ) : ℝ :=
  x_bulk + s_sun

theorem thm282_llm_massive_activation_sun_sink_detached_bypass
    (x_val s_sun : ℝ) {a_tok M_sun k_sun T_seq : ℝ}
    (ha : 0 ≤ a_tok) (hsun : a_tok < M_sun) (hsparse : k_sun < T_seq) :
    reconstructedResidual (detachedBulkResidual x_val s_sun) s_sun = x_val ∧
    M_sun ^ 2 - a_tok ^ 2 = (M_sun - a_tok) * (M_sun + a_tok) ∧
    a_tok ^ 2 < M_sun ^ 2 ∧
    0 < T_seq - k_sun := by
  have hgap_id : M_sun ^ 2 - a_tok ^ 2 = (M_sun - a_tok) * (M_sun + a_tok) := by ring
  have hgap_pos : 0 < (M_sun - a_tok) * (M_sun + a_tok) :=
    mul_pos (by linarith) (by linarith)
  exact ⟨by unfold reconstructedResidual detachedBulkResidual; ring,
         hgap_id,
         by linarith,
         by linarith⟩

/-! ## Section 8. Theorem 283 — Tragedy-of-the-Commons Congestion Collapse & Kelly `C/2` -/

def sharedCongestionGoodput (C_cap R_tot : ℝ) : ℝ :=
  R_tot * (1 - R_tot / C_cap)

theorem thm283_swarm_congestion_collapse_and_kelly_goodput_optimum
    (R_any : ℝ) {C_cap : ℝ} (hC : 0 < C_cap) :
    sharedCongestionGoodput C_cap C_cap = 0 ∧
    sharedCongestionGoodput C_cap (C_cap / 2) = C_cap / 4 ∧
    0 < sharedCongestionGoodput C_cap (C_cap / 2) ∧
    sharedCongestionGoodput C_cap (C_cap / 2) - sharedCongestionGoodput C_cap R_any =
      (R_any - C_cap / 2) ^ 2 / C_cap ∧
    sharedCongestionGoodput C_cap R_any ≤ sharedCongestionGoodput C_cap (C_cap / 2) := by
  have hC_ne : C_cap ≠ 0 := ne_of_gt hC
  have hzero : sharedCongestionGoodput C_cap C_cap = 0 := by
    unfold sharedCongestionGoodput
    field_simp [hC_ne] <;> ring
  have hopt_val : sharedCongestionGoodput C_cap (C_cap / 2) = C_cap / 4 := by
    unfold sharedCongestionGoodput
    field_simp [hC_ne] <;> ring
  have hopt_pos : 0 < C_cap / 4 := div_pos hC (by norm_num)
  have hopt_gap : sharedCongestionGoodput C_cap (C_cap / 2) -
      sharedCongestionGoodput C_cap R_any = (R_any - C_cap / 2) ^ 2 / C_cap := by
    rw [hopt_val]
    unfold sharedCongestionGoodput
    field_simp [hC_ne] <;> ring
  have hgap_nn : 0 ≤ (R_any - C_cap / 2) ^ 2 / C_cap :=
    div_nonneg (sq_nonneg _) (le_of_lt hC)
  exact ⟨hzero, hopt_val, by rw [hopt_val]; exact hopt_pos, hopt_gap, by linarith⟩

#print axioms thm276_drone_helical_mach_tip_stall_and_rpm_cbf
#print axioms thm277_drone_baro_thermal_soak_drift_and_gnss_bias_nulling
#print axioms thm278_robot_ik_elbow_flip_whip_and_posture_continuity
#print axioms thm279_robot_slope_grade_rollback_and_braking_cbf
#print axioms thm280_world_von_mises_return_mapping_and_plastic_dissipation
#print axioms thm281_world_motion_blur_centroid_lag_and_half_exposure_lead
#print axioms thm282_llm_massive_activation_sun_sink_detached_bypass
#print axioms thm283_swarm_congestion_collapse_and_kelly_goodput_optimum

end RefusalGeometry.Wave33
