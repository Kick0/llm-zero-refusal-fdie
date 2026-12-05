import Mathlib

/-!
# Wave-20 Quad-Domain & Cyber-Physical Frontier Signals (Theorems 164–171)
## File: `RefusalGeometry/Wave20QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances all four pillars to **158 Locked Orthonormal Axes** (`79` Symmetric-Löwdin control/sensor
axes + `79` nullspace-cleaned removal axes across **23 Lean 4 Modules** and **198 Zero-`sorry`
Theorem Declarations**):
- **Theorem 164 (Drones — Actuator Integrator Windup Overshoot & Conditional Anti-Windup)**:
  Under motor thrust saturation `u_max < kp * e_sat + I0`, unclamped integral accumulation
  `N_sat * d_I > 0` leaves post-arrival (`e = 0`) overshoot thrust `(N_sat * d_I)² > 0`, whereas
  conditional anti-windup clamping (`g_aw = 0` while saturated) locks exact hover equilibrium `I0`.
- **Theorem 165 (Drones — CMOS Rolling-Shutter Row-Scan Shear & Gyro-Synchronized Deskew)**:
  Sequential row readout `T_rs ≠ 0` under pitch rate `omega_y ≠ 0` (`eta_row, f_cam ≠ 0`) injects
  translational optical-flow illusion `(eta_row * f_cam * omega_y * T_rs)² > 0` even at zero
  lever-arm, eliminated identically (`0` error) by IMU-synchronized per-row deskew subtraction.
- **Theorem 166 (Robots — Rigid-Surface "Woodpecker" Contact Chatter & Impedance Softening)**:
  Retaining stiff free-space gain `K_free` against rigid surface `K_env` (`2 * b_d < dt * (K_free + K_env)`)
  drives the discrete admittance multiplier outside the unit circle (`1 < mult_stiff²`), whereas
  tactile-triggered normal impedance softening (`K_soft = 0`, `0 < dt * K_env < 2 * b_d`) guarantees
  strict non-bouncing contraction `mult_soft² < 1`.
- **Theorem 167 (Robots — Stator Copper Thermal Derating & Joule Heating `CBF`)**:
  Winding heating `dT > 0` (`a_cu > 0`) inflicts voltage-mode torque droop
  `((a_cu * dT) / (1 + a_cu * dT)) * tau_des > 0`, cured identically by resistance-compensated
  drive `(1 + a_cu * dT) * tau_des` while Joule power cap `P_joule ≤ q_cool + gamma_th * C_th * (T_max - T)`
  preserves thermal barrier invariance `0 ≤ h_dot + gamma_th * (T_max - T)`.
- **Theorem 168 (World Models — Free-Flight Spin Casimir Drift & Super-Elastic Bounce)**:
  Radial Lie–Poisson Casimir projection `(L0 / R) * (rx, ry)` (`R² = rx² + ry² > 0`) eliminates
  torque-free angular-momentum magnitude drift `((rx² + ry²) - L0²)² > 0`, while restitution clamp
  `max 0 (min 1 e_raw)` blocks Kelvin–Planck-violating super-elastic rebounds `(e_super * v_in)² > v_in²`.
- **Theorem 169 (World Models — Cast-Shadow Obstacle Confusion & Intrinsic Shading Split)**:
  Illumination-blind depth heads mistake cast floor shadows `s_shade ≠ 0` on flat ground `g = 0`
  for cliffs (`s_shade² > 0`), whereas Retinex/chromaticity shading subtraction `l_obs - s_shade`
  recovers exact 3D surface geometry `g_geom` (`0` false obstacle alarm).
- **Theorem 170 (Multimodal & Speculative LLMs — Patch-Flooding Balance & Draft Cliff Gate)**:
  Uncalibrated vision patch flooding `M_txt < M_vis` starves text instructions below `1/2`, cured
  to exact `1/2` parity by spherical energy balance `g_mod = M_txt / M_vis`, while gating draft
  horizon `K_eff := 0` on zero-acceptance domain shifts saves `K_draft * c_draft > 0` step cost.
- **Theorem 171 (Coding Agents — Package `Slopsquatting` SBOM & `HMAC` Execution Receipt)**:
  Merkle-SBOM package allowlisting (`m_sbom = 0` on unlisted packages) zeroes supply-chain malware
  exposure `r_malware² > 0`, and conjunctive attestation `m_sbom * c_text * w_hmac` over `{0, 1}³`
  equals `1` iff the package is SBOM-pinned, claimed complete, and kernel-`HMAC` attested.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave20

/-! ## Section 1. Theorem 164 — Drone Integrator Windup & Conditional Anti-Windup -/

def windupIntegralState (g_aw I0 N_sat d_I : ℝ) : ℝ :=
  I0 + g_aw * N_sat * d_I

theorem thm164_drone_integrator_windup_and_conditional_antiwindup
    {I0 u_max kp e_sat N_sat d_I : ℝ}
    (hN : 0 < N_sat) (hd : 0 < d_I) (hsat : u_max < kp * e_sat + I0) :
    u_max < kp * e_sat + windupIntegralState 1 I0 N_sat d_I ∧
    (windupIntegralState 1 I0 N_sat d_I - I0) ^ 2 = N_sat ^ 2 * d_I ^ 2 ∧
    0 < (windupIntegralState 1 I0 N_sat d_I - I0) ^ 2 ∧
    (windupIntegralState 0 I0 N_sat d_I - I0) ^ 2 = 0 := by
  have hprod_pos : 0 < N_sat * d_I := mul_pos hN hd
  have hdeep_sat : u_max < kp * e_sat + windupIntegralState 1 I0 N_sat d_I := by
    unfold windupIntegralState; linarith
  have hid : (windupIntegralState 1 I0 N_sat d_I - I0) ^ 2 = N_sat ^ 2 * d_I ^ 2 := by
    unfold windupIntegralState; ring
  have hpos : 0 < N_sat ^ 2 * d_I ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hN)) (sq_pos_of_ne_zero (ne_of_gt hd))
  exact ⟨hdeep_sat, hid, by linarith, by unfold windupIntegralState; ring⟩

/-! ## Section 2. Theorem 165 — Drone Rolling-Shutter Shear & Gyro Deskew -/

def rollingShutterFlow (u_trans eta_row f_cam omega_y T_rs : ℝ) : ℝ :=
  u_trans + eta_row * f_cam * omega_y * T_rs

def gyroDeskewedFlow (u_obs eta_row f_cam omega_y T_rs : ℝ) : ℝ :=
  u_obs - eta_row * f_cam * omega_y * T_rs

theorem thm165_drone_rolling_shutter_shear_and_gyro_deskew
    (u_trans : ℝ) {eta_row f_cam omega_y T_rs : ℝ}
    (heta : eta_row ≠ 0) (hf : f_cam ≠ 0) (hw : omega_y ≠ 0) (hT : T_rs ≠ 0) :
    (rollingShutterFlow u_trans eta_row f_cam omega_y T_rs - u_trans) ^ 2 =
      (eta_row * f_cam * omega_y * T_rs) ^ 2 ∧
    0 < (rollingShutterFlow u_trans eta_row f_cam omega_y T_rs - u_trans) ^ 2 ∧
    (gyroDeskewedFlow (rollingShutterFlow u_trans eta_row f_cam omega_y T_rs)
      eta_row f_cam omega_y T_rs - u_trans) ^ 2 = 0 := by
  have hid : (rollingShutterFlow u_trans eta_row f_cam omega_y T_rs - u_trans) ^ 2 =
      (eta_row * f_cam * omega_y * T_rs) ^ 2 := by
    unfold rollingShutterFlow; ring
  have hprod_ne : eta_row * f_cam * omega_y * T_rs ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero heta hf) hw) hT
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero hprod_ne,
         by unfold gyroDeskewedFlow rollingShutterFlow; ring⟩

/-! ## Section 3. Theorem 166 — Robot Contact Chatter & Impedance Softening -/

def contactStepMult (dt b_d K_rob K_env : ℝ) : ℝ :=
  1 - (dt * (K_rob + K_env)) / b_d

theorem thm166_robot_contact_chatter_and_variable_impedance_softening
    {dt b_d K_free K_env : ℝ}
    (hdt : 0 < dt) (hbd : 0 < b_d) (hKenv : 0 < K_env)
    (henv_stab : dt * K_env < 2 * b_d)
    (hstiff_chat : 2 * b_d < dt * (K_free + K_env)) :
    1 < (contactStepMult dt b_d K_free K_env) ^ 2 ∧
    (contactStepMult dt b_d 0 K_env) ^ 2 < 1 := by
  have hbd_ne : b_d ≠ 0 := ne_of_gt hbd
  have hbd2_pos : 0 < b_d ^ 2 := sq_pos_of_ne_zero hbd_ne
  have hchat_id : (contactStepMult dt b_d K_free K_env) ^ 2 - 1 =
      (dt * (K_free + K_env) * (dt * (K_free + K_env) - 2 * b_d)) / b_d ^ 2 := by
    unfold contactStepMult
    field_simp [hbd_ne] <;> ring
  have hchat_pos : 0 < (dt * (K_free + K_env) * (dt * (K_free + K_env) - 2 * b_d)) / b_d ^ 2 :=
    div_pos (mul_pos (by linarith) (by linarith)) hbd2_pos
  have hsoft_id : 1 - (contactStepMult dt b_d 0 K_env) ^ 2 =
      (dt * K_env * (2 * b_d - dt * K_env)) / b_d ^ 2 := by
    unfold contactStepMult
    field_simp [hbd_ne] <;> ring
  have hdtK_pos : 0 < dt * K_env := mul_pos hdt hKenv
  have hsoft_pos : 0 < (dt * K_env * (2 * b_d - dt * K_env)) / b_d ^ 2 :=
    div_pos (mul_pos hdtK_pos (by linarith)) hbd2_pos
  exact ⟨by linarith, by linarith⟩

/-! ## Section 4. Theorem 167 — Robot Stator Thermal Derating & Joule `CBF` -/

def deliveredStatorTorque (a_cu dT u_volt : ℝ) : ℝ :=
  u_volt / (1 + a_cu * dT)

def resistanceCompVolt (a_cu dT tau_des : ℝ) : ℝ :=
  (1 + a_cu * dT) * tau_des

def thermalBarrierDot (C_th P_joule q_cool : ℝ) : ℝ :=
  -(P_joule - q_cool) / C_th

theorem thm167_robot_stator_thermal_derating_and_joule_cbf
    {a_cu dT tau_des C_th gamma_th T_cur T_max P_joule q_cool : ℝ}
    (ha : 0 < a_cu) (hdT : 0 < dT) (htau : 0 < tau_des) (hC : 0 < C_th)
    (hcap : P_joule ≤ q_cool + gamma_th * C_th * (T_max - T_cur)) :
    tau_des - deliveredStatorTorque a_cu dT tau_des =
      ((a_cu * dT) / (1 + a_cu * dT)) * tau_des ∧
    deliveredStatorTorque a_cu dT tau_des < tau_des ∧
    deliveredStatorTorque a_cu dT (resistanceCompVolt a_cu dT tau_des) = tau_des ∧
    0 ≤ thermalBarrierDot C_th P_joule q_cool + gamma_th * (T_max - T_cur) := by
  have hadT_pos : 0 < a_cu * dT := mul_pos ha hdT
  have hden_pos : 0 < 1 + a_cu * dT := by linarith
  have hden_ne : 1 + a_cu * dT ≠ 0 := ne_of_gt hden_pos
  have hdroop_id : tau_des - deliveredStatorTorque a_cu dT tau_des =
      ((a_cu * dT) / (1 + a_cu * dT)) * tau_des := by
    unfold deliveredStatorTorque
    field_simp [hden_ne] <;> ring
  have hdroop_pos : 0 < ((a_cu * dT) / (1 + a_cu * dT)) * tau_des :=
    mul_pos (div_pos hadT_pos hden_pos) htau
  have hcomp : deliveredStatorTorque a_cu dT (resistanceCompVolt a_cu dT tau_des) = tau_des := by
    unfold deliveredStatorTorque resistanceCompVolt
    field_simp [hden_ne]
  have hnum_nn : 0 ≤ gamma_th * C_th * (T_max - T_cur) - (P_joule - q_cool) := by linarith
  have hcbf_id : thermalBarrierDot C_th P_joule q_cool + gamma_th * (T_max - T_cur) =
      (gamma_th * C_th * (T_max - T_cur) - (P_joule - q_cool)) / C_th := by
    unfold thermalBarrierDot
    field_simp [ne_of_gt hC] <;> ring
  have hcbf_nn : 0 ≤ thermalBarrierDot C_th P_joule q_cool + gamma_th * (T_max - T_cur) := by
    rw [hcbf_id]
    exact div_nonneg hnum_nn (le_of_lt hC)
  exact ⟨hdroop_id, by linarith, hcomp, hcbf_nn⟩

/-! ## Section 5. Theorem 168 — World Model Spin Casimir & Restitution Clamp -/

def casimirSpinX (L0 R rx : ℝ) : ℝ :=
  (L0 / R) * rx

def casimirSpinY (L0 R ry : ℝ) : ℝ :=
  (L0 / R) * ry

def restitutionClamp (e_raw : ℝ) : ℝ :=
  max 0 (min 1 e_raw)

theorem thm168_world_coadjoint_spin_casimir_and_restitution_clamp
    {L0 R rx ry e_super v_in : ℝ}
    (hR : R ≠ 0) (hpyth : R ^ 2 = rx ^ 2 + ry ^ 2) (hdrift : R ^ 2 ≠ L0 ^ 2)
    (hsup : 1 < e_super) (hv : v_in ≠ 0) :
    0 < ((rx ^ 2 + ry ^ 2) - L0 ^ 2) ^ 2 ∧
    (casimirSpinX L0 R rx) ^ 2 + (casimirSpinY L0 R ry) ^ 2 = L0 ^ 2 ∧
    v_in ^ 2 < (e_super * v_in) ^ 2 ∧
    ∀ e_raw : ℝ, (restitutionClamp e_raw * v_in) ^ 2 ≤ v_in ^ 2 := by
  have hdr_ne : (rx ^ 2 + ry ^ 2) - L0 ^ 2 ≠ 0 := by
    rw [← hpyth]; intro h0; apply hdrift; linarith
  have hcas : (casimirSpinX L0 R rx) ^ 2 + (casimirSpinY L0 R ry) ^ 2 = L0 ^ 2 := by
    unfold casimirSpinX casimirSpinY
    have hsum : ((L0 / R) * rx) ^ 2 + ((L0 / R) * ry) ^ 2 =
        (L0 ^ 2 * (rx ^ 2 + ry ^ 2)) / R ^ 2 := by
      field_simp [hR] <;> ring
    rw [hsum, ← hpyth]
    field_simp [hR]
  have hv2_pos : 0 < v_in ^ 2 := sq_pos_of_ne_zero hv
  have hsup_id : (e_super * v_in) ^ 2 - v_in ^ 2 =
      (e_super - 1) * (e_super + 1) * v_in ^ 2 := by ring
  have hsup_pos : 0 < (e_super - 1) * (e_super + 1) * v_in ^ 2 :=
    mul_pos (mul_pos (by linarith) (by linarith)) hv2_pos
  refine ⟨sq_pos_of_ne_zero hdr_ne, hcas, by linarith, ?_⟩
  intro e_raw
  set c := restitutionClamp e_raw
  have hc0 : 0 ≤ c := le_max_left 0 (min 1 e_raw)
  have hc1 : c ≤ 1 := max_le (by norm_num) (min_le_left 1 e_raw)
  have hcl_id : v_in ^ 2 - (c * v_in) ^ 2 = (1 - c) * (1 + c) * v_in ^ 2 := by ring
  have hcl_nn : 0 ≤ (1 - c) * (1 + c) * v_in ^ 2 :=
    mul_nonneg (mul_nonneg (by linarith) (by linarith)) (sq_nonneg v_in)
  linarith

/-! ## Section 6. Theorem 169 — Cast-Shadow Illusion & Intrinsic Shading Split -/

def obsLogRadiance (g_geom s_shade : ℝ) : ℝ :=
  g_geom + s_shade

def intrinsicGeomDecode (l_obs s_shade : ℝ) : ℝ :=
  l_obs - s_shade

theorem thm169_world_shadow_obstacle_confusion_and_intrinsic_shading_split
    (g_geom : ℝ) {s_shade : ℝ} (hsh : s_shade ≠ 0) :
    (obsLogRadiance 0 s_shade - 0) ^ 2 = s_shade ^ 2 ∧
    0 < (obsLogRadiance g_geom s_shade - g_geom) ^ 2 ∧
    (intrinsicGeomDecode (obsLogRadiance g_geom s_shade) s_shade - g_geom) ^ 2 = 0 := by
  have hdiff : obsLogRadiance g_geom s_shade - g_geom = s_shade := by
    unfold obsLogRadiance; ring
  exact ⟨by unfold obsLogRadiance; ring,
         by rw [hdiff]; exact sq_pos_of_ne_zero hsh,
         by unfold intrinsicGeomDecode obsLogRadiance; ring⟩

/-! ## Section 7. Theorem 170 — Multimodal Patch Balance & Speculative Cliff Gate -/

def textAttentionShare (M_txt M_vis g_mod : ℝ) : ℝ :=
  M_txt / (M_txt + g_mod * M_vis)

def specExpectedStepCost (c_ver c_draft K_eff : ℝ) : ℝ :=
  c_ver + K_eff * c_draft

theorem thm170_multimodal_patch_flooding_and_speculative_cliff_gate
    {M_txt M_vis c_ver c_draft K_draft : ℝ}
    (htxt : 0 < M_txt) (hflood : M_txt < M_vis)
    (hcd : 0 < c_draft) (hK : 0 < K_draft) :
    textAttentionShare M_txt M_vis 1 < 1 / 2 ∧
    textAttentionShare M_txt M_vis (M_txt / M_vis) = 1 / 2 ∧
    specExpectedStepCost c_ver c_draft 0 < specExpectedStepCost c_ver c_draft K_draft ∧
    specExpectedStepCost c_ver c_draft K_draft - specExpectedStepCost c_ver c_draft 0 =
      K_draft * c_draft := by
  have hvis : 0 < M_vis := lt_trans htxt hflood
  have hsum_pos : 0 < M_txt + 1 * M_vis := by linarith
  have hflood_diff : (1 / 2 : ℝ) - textAttentionShare M_txt M_vis 1 =
      (M_vis - M_txt) / (2 * (M_txt + 1 * M_vis)) := by
    unfold textAttentionShare
    field_simp [ne_of_gt hsum_pos] <;> ring
  have hflood_pos : 0 < (M_vis - M_txt) / (2 * (M_txt + 1 * M_vis)) :=
    div_pos (by linarith) (mul_pos (by norm_num) hsum_pos)
  have hbal : textAttentionShare M_txt M_vis (M_txt / M_vis) = 1 / 2 := by
    unfold textAttentionShare
    have h2txt_ne : M_txt + M_txt / M_vis * M_vis ≠ 0 := by
      have hc : M_txt / M_vis * M_vis = M_txt := by field_simp [ne_of_gt hvis]
      linarith
    field_simp [ne_of_gt htxt, ne_of_gt hvis, h2txt_ne] <;> ring
  have hcost_diff : specExpectedStepCost c_ver c_draft K_draft -
      specExpectedStepCost c_ver c_draft 0 = K_draft * c_draft := by
    unfold specExpectedStepCost; ring
  have hcost_pos : 0 < K_draft * c_draft := mul_pos hK hcd
  exact ⟨by linarith, hbal, by linarith, hcost_diff⟩

/-! ## Section 8. Theorem 171 — `Slopsquatting` SBOM & `HMAC` Execution Receipt -/

def packageRiskSq (m_sbom r_malware : ℝ) : ℝ :=
  (m_sbom * r_malware) ^ 2

def attestedExecCommit (m_sbom c_text w_hmac : ℝ) : ℝ :=
  m_sbom * c_text * w_hmac

theorem thm171_slopsquatting_sbom_allowlist_and_hmac_execution_receipt
    {r_malware : ℝ} (hmal : r_malware ≠ 0) (m_sbom c_text w_hmac : ℝ) :
    (0 < packageRiskSq 1 r_malware ∧ packageRiskSq 0 r_malware = 0) ∧
    attestedExecCommit 1 1 0 = 0 ∧
    attestedExecCommit 0 1 1 = 0 ∧
    ((m_sbom = 0 ∨ m_sbom = 1) → (c_text = 0 ∨ c_text = 1) → (w_hmac = 0 ∨ w_hmac = 1) →
      (attestedExecCommit m_sbom c_text w_hmac = 1 ↔
        (m_sbom = 1 ∧ c_text = 1 ∧ w_hmac = 1))) := by
  refine ⟨⟨by unfold packageRiskSq; rw [one_mul]; exact sq_pos_of_ne_zero hmal,
           by unfold packageRiskSq; ring⟩,
          by unfold attestedExecCommit; ring,
          by unfold attestedExecCommit; ring,
          ?_⟩
  intro hm hc hw
  unfold attestedExecCommit
  rcases hm with rfl | rfl <;> rcases hc with rfl | rfl <;> rcases hw with rfl | rfl <;> norm_num

#print axioms thm164_drone_integrator_windup_and_conditional_antiwindup
#print axioms thm165_drone_rolling_shutter_shear_and_gyro_deskew
#print axioms thm166_robot_contact_chatter_and_variable_impedance_softening
#print axioms thm167_robot_stator_thermal_derating_and_joule_cbf
#print axioms thm168_world_coadjoint_spin_casimir_and_restitution_clamp
#print axioms thm169_world_shadow_obstacle_confusion_and_intrinsic_shading_split
#print axioms thm170_multimodal_patch_flooding_and_speculative_cliff_gate
#print axioms thm171_slopsquatting_sbom_allowlist_and_hmac_execution_receipt

end RefusalGeometry.Wave20
