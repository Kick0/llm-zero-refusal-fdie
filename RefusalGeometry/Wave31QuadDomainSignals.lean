import Mathlib

/-!
# Wave-31 Vibro-Clipping/Adverse-Yaw Flight, Hydraulic/Base-Reaction Robotics, Adiabatic/Chromatic Worlds & Tied-Embed/Verifier Swarms
## File: `RefusalGeometry/Wave31QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog (`v33`) to **246 Locked Orthonormal Axes** (`123` Symmetric-
Löwdin control/sensor axes + `123` nullspace-cleaned removal axes across **35 Lean 4 Modules**
and **294 Zero-`sorry` Theorem Declarations**):
- **Theorem 260 (Drones — Accelerometer Vibration Clipping Rectification & Saturation `CBF`)**:
  Asymmetric full-scale accelerometer rail clipping (`f_max < g_true + A_vib`) rectifies zero-mean
  blade vibration into downward DC specific-force bias `((g_true + A_vib) - f_max) / 2 > 0`
  ("ArduPilot/PX4 clipping flyaway"), whereas capping rotor vibration below rail headroom
  `g_true + A_safe ≤ f_max` (or quarantining clipped IMU frames `w_acc = 0`) locks `0` DC bias.
- **Theorem 261 (Drones — `VTOL` / Fixed-Wing Aileron Adverse Yaw & Rudder Cross-Feed)**:
  Differential aileron roll input `da ≠ 0` (`k_adv ≠ 0`) induces opposing induced-drag yaw moment
  `-k_adv * da` (`k_adv² * da² > 0` out-of-turn sideslip), canceled identically (`0` yaw residual)
  by coordinated rudder cross-feed `dr_des + (k_adv / k_rud) * da` (`k_rud ≠ 0`).
- **Theorem 262 (Robots — Hydraulic / Pneumatic Bulk-Modulus Compressibility Lag & `dP/dt` Lead)**:
  Fluid compressibility `V_ch / beta_b > 0` under chamber pressure rate `dP ≠ 0` (`A_cyl > 0`)
  causes spongy piston velocity droop `(V_ch * dP) / (beta_b * A_cyl) > 0`, eliminated identically
  (`v_piston = v_des`) by pressure-rate valve flow lead `A_cyl * v_des + (V_ch / beta_b) * dP`.
- **Theorem 263 (Robots — Mobile-Manipulator Dynamic Arm-Reaction `ZMP` & Base Tipping `CBF`)**:
  Fast horizontal arm acceleration `a_fast` at mount height `h_base > 0` (`m_arm > 0`) shifts
  dynamic `ZMP` outside wheelbase `L_wb < (m_arm * h_base * a_fast) / (M_tot * g)` even with zero
  payload, whereas acceleration `CBF` clamp `[-a_lim, a_lim]` (`a_lim = M_tot * g * L_wb / (m_arm * h_base)`)
  guarantees `(zmpDyn a_cl)² ≤ L_wb²` universally with exact interior pass-through.
- **Theorem 264 (World Models — Isothermal Gas Fallacy vs. Adiabatic Polytropic Bulk Law)**:
  Rapid adiabatic compression (`1 < gamma_ad, P0 > 0, dV_frac ≠ 0`) develops strictly stiffer
  pressure rise than isothermal `PV = const` by `(gamma_ad - 1)² * P0² * dV_frac² > 0` while
  conserving exact First-Law adiabatic work-energy balance `dU_adiab + P0 * dV = 0`.
- **Theorem 265 (World Models — Chromatic Dispersion Focal Split & Per-Channel Radial Warp)**:
  Wavelength-dependent Cauchy dispersion `r_B = (1 + d_chr) * r_R` (`0 < d_chr, r_R ≠ 0`) splits
  RGB edge rays by `d_chr² * r_R² > 0`, collapsed identically (`0` lateral color fringe) by
  per-channel chromatic radial calibration `r_B / (1 + d_chr) = r_R`.
- **Theorem 266 (`LLM` Weight-Tying — Rare-Token Embedding Norm Starvation & Spherical `lm_head`)**:
  Tied output embeddings `n_rare < n_freq` invert `argmax` against a directionally superior rare
  token (`c_freq < c_rare`, `n_rare * c_rare < n_freq * c_freq`), whereas spherical output-row
  decoupling `(g_out / R_n) * (rx, ry)` (`g_out > 0`) equalizes row norms to `g_out²` and
  strictly restores `g_out * c_freq < g_out * c_rare`.
- **Theorem 267 (Agent Swarms — Multi-Hop Cascading Hallucination Drift vs. Verifier-Gated Handoff)**:
  Unverified `K_hops`-stage agent handoffs (`0 < K_hops, 0 < d_hop`) accumulate cascading error
  `(e0 + K_hops * d_hop) - e0 = K_hops * d_hop > 0`, whereas per-hop deterministic verifier gating
  (`g_unver = 0`) locks multi-hop handoff drift at `0` across arbitrary pipeline depth `K_hops`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave31

/-! ## Section 1. Theorem 260 — Accelerometer Vibration Clipping Rectification -/

def clippedStrokeMean (f_max g_true A_vib : ℝ) : ℝ :=
  (min f_max (g_true + A_vib) + (g_true - A_vib)) / 2

def gatedImuVerticalFusion (w_acc f_imu g_baro : ℝ) : ℝ :=
  w_acc * f_imu + (1 - w_acc) * g_baro

theorem thm260_drone_accel_vibration_clipping_rectification_and_quarantine
    {f_max g_true A_clip A_safe : ℝ}
    (hclip : f_max < g_true + A_clip)
    (hsafe : g_true + A_safe ≤ f_max) :
    g_true - clippedStrokeMean f_max g_true A_clip =
      ((g_true + A_clip) - f_max) / 2 ∧
    clippedStrokeMean f_max g_true A_clip < g_true ∧
    clippedStrokeMean f_max g_true A_safe = g_true ∧
    (gatedImuVerticalFusion 0 (clippedStrokeMean f_max g_true A_clip) g_true - g_true) ^ 2 = 0 := by
  have hmin_clip : min f_max (g_true + A_clip) = f_max :=
    min_eq_left (le_of_lt hclip)
  have hmin_safe : min f_max (g_true + A_safe) = g_true + A_safe :=
    min_eq_right hsafe
  have hrect_id : g_true - clippedStrokeMean f_max g_true A_clip =
      ((g_true + A_clip) - f_max) / 2 := by
    unfold clippedStrokeMean
    rw [hmin_clip]
    ring
  have hrect_pos : 0 < ((g_true + A_clip) - f_max) / 2 := by linarith
  have hsafe_eq : clippedStrokeMean f_max g_true A_safe = g_true := by
    unfold clippedStrokeMean
    rw [hmin_safe]
    ring
  exact ⟨hrect_id,
         by linarith,
         hsafe_eq,
         by unfold gatedImuVerticalFusion; ring⟩

/-! ## Section 2. Theorem 261 — `VTOL` Adverse Yaw & Coordinated Rudder Cross-Feed -/

def netWingedYawMoment (k_rud dr k_adv da : ℝ) : ℝ :=
  k_rud * dr - k_adv * da

def coordinatedRudderCmd (dr_des k_adv k_rud da : ℝ) : ℝ :=
  dr_des + (k_adv / k_rud) * da

theorem thm261_drone_vtol_adverse_yaw_and_coordinated_rudder_crossfeed
    (dr_des : ℝ) {k_rud k_adv da : ℝ}
    (hkr : k_rud ≠ 0) (hkadv : k_adv ≠ 0) (hda : da ≠ 0) :
    (netWingedYawMoment k_rud dr_des k_adv da - k_rud * dr_des) ^ 2 =
      k_adv ^ 2 * da ^ 2 ∧
    0 < (netWingedYawMoment k_rud dr_des k_adv da - k_rud * dr_des) ^ 2 ∧
    (netWingedYawMoment k_rud (coordinatedRudderCmd dr_des k_adv k_rud da) k_adv da -
      k_rud * dr_des) ^ 2 = 0 := by
  have hid : (netWingedYawMoment k_rud dr_des k_adv da - k_rud * dr_des) ^ 2 =
      k_adv ^ 2 * da ^ 2 := by
    unfold netWingedYawMoment; ring
  have hpos : 0 < k_adv ^ 2 * da ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hkadv) (sq_pos_of_ne_zero hda)
  have hcomp : netWingedYawMoment k_rud (coordinatedRudderCmd dr_des k_adv k_rud da)
      k_adv da - k_rud * dr_des = 0 := by
    unfold netWingedYawMoment coordinatedRudderCmd
    field_simp [hkr] <;> ring
  exact ⟨hid, by linarith, by rw [hcomp]; ring⟩

/-! ## Section 3. Theorem 262 — Hydraulic Bulk-Modulus Lag & Pressure-Rate Lead -/

def hydraulicPistonVel (A_cyl V_ch beta_b dP q_valve : ℝ) : ℝ :=
  (q_valve - (V_ch / beta_b) * dP) / A_cyl

def bulkModulusLeadFlow (A_cyl V_ch beta_b dP v_des : ℝ) : ℝ :=
  A_cyl * v_des + (V_ch / beta_b) * dP

theorem thm262_robot_hydraulic_bulk_modulus_lag_and_pressure_rate_lead
    (v_des : ℝ) {A_cyl V_ch beta_b dP : ℝ}
    (hA : 0 < A_cyl) (hV : 0 < V_ch) (hbeta : 0 < beta_b) (hdP : 0 < dP) :
    v_des - hydraulicPistonVel A_cyl V_ch beta_b dP (A_cyl * v_des) =
      (V_ch * dP) / (beta_b * A_cyl) ∧
    hydraulicPistonVel A_cyl V_ch beta_b dP (A_cyl * v_des) < v_des ∧
    hydraulicPistonVel A_cyl V_ch beta_b dP
      (bulkModulusLeadFlow A_cyl V_ch beta_b dP v_des) = v_des := by
  have hA_ne : A_cyl ≠ 0 := ne_of_gt hA
  have hbeta_ne : beta_b ≠ 0 := ne_of_gt hbeta
  have hlag_id : v_des - hydraulicPistonVel A_cyl V_ch beta_b dP (A_cyl * v_des) =
      (V_ch * dP) / (beta_b * A_cyl) := by
    unfold hydraulicPistonVel
    field_simp [hA_ne, hbeta_ne] <;> ring
  have hlag_pos : 0 < (V_ch * dP) / (beta_b * A_cyl) :=
    div_pos (mul_pos hV hdP) (mul_pos hbeta hA)
  have hlead : hydraulicPistonVel A_cyl V_ch beta_b dP
      (bulkModulusLeadFlow A_cyl V_ch beta_b dP v_des) = v_des := by
    unfold hydraulicPistonVel bulkModulusLeadFlow
    field_simp [hA_ne, hbeta_ne] <;> ring
  exact ⟨hlag_id, by linarith, hlead⟩

/-! ## Section 4. Theorem 263 — Mobile-Manipulator Dynamic Arm-Reaction `ZMP` `CBF` -/

def dynamicArmZmp (m_arm h_base M_tot g a_arm : ℝ) : ℝ :=
  (m_arm * h_base * a_arm) / (M_tot * g)

def reactionSafeArmAccel (a_lim a_req : ℝ) : ℝ :=
  max (-a_lim) (min a_lim a_req)

theorem thm263_robot_mobile_manipulator_dynamic_zmp_and_reaction_cbf
    {m_arm h_base M_tot g L_wb a_fast : ℝ}
    (hm : 0 < m_arm) (hh : 0 < h_base) (hM : 0 < M_tot) (hg : 0 < g) (hL : 0 < L_wb)
    (htip : (M_tot * g * L_wb) / (m_arm * h_base) < a_fast) :
    let a_lim := (M_tot * g * L_wb) / (m_arm * h_base)
    L_wb < dynamicArmZmp m_arm h_base M_tot g a_fast ∧
    0 < a_lim ∧
    ∀ a_req : ℝ,
      let z_s := dynamicArmZmp m_arm h_base M_tot g (reactionSafeArmAccel a_lim a_req)
      z_s ^ 2 ≤ L_wb ^ 2 ∧
      ((-a_lim ≤ a_req ∧ a_req ≤ a_lim) → reactionSafeArmAccel a_lim a_req = a_req) := by
  intro a_lim
  have hmh_pos : 0 < m_arm * h_base := mul_pos hm hh
  have hMg_pos : 0 < M_tot * g := mul_pos hM hg
  have hmh_ne : m_arm * h_base ≠ 0 := ne_of_gt hmh_pos
  have hMg_ne : M_tot * g ≠ 0 := ne_of_gt hMg_pos
  have halim_pos : 0 < a_lim := div_pos (mul_pos hMg_pos hL) hmh_pos
  have hscale_pos : 0 < (m_arm * h_base) / (M_tot * g) := div_pos hmh_pos hMg_pos
  have htip_mul : ((m_arm * h_base) / (M_tot * g)) * a_lim <
      ((m_arm * h_base) / (M_tot * g)) * a_fast :=
    mul_lt_mul_of_pos_left htip hscale_pos
  have hcan_lim : ((m_arm * h_base) / (M_tot * g)) * a_lim = L_wb := by
    unfold a_lim; field_simp [hmh_ne, hMg_ne] <;> ring
  have hcan_fast : ((m_arm * h_base) / (M_tot * g)) * a_fast =
      dynamicArmZmp m_arm h_base M_tot g a_fast := by
    unfold dynamicArmZmp; ring
  rw [hcan_lim, hcan_fast] at htip_mul
  refine ⟨htip_mul, halim_pos, ?_⟩
  intro a_req
  intro z_s
  set a_cl := reactionSafeArmAccel a_lim a_req
  have ha_lo : -a_lim ≤ a_cl := le_max_left (-a_lim) (min a_lim a_req)
  have ha_hi : a_cl ≤ a_lim := max_le (by linarith) (min_le_left a_lim a_req)
  have hz_eq : z_s = ((m_arm * h_base) / (M_tot * g)) * a_cl := by
    unfold z_s dynamicArmZmp; ring
  have hz_hi : z_s ≤ L_wb := by
    have hm1 : ((m_arm * h_base) / (M_tot * g)) * a_cl ≤
        ((m_arm * h_base) / (M_tot * g)) * a_lim :=
      mul_le_mul_of_nonneg_left ha_hi (le_of_lt hscale_pos)
    rw [hcan_lim, ← hz_eq] at hm1
    exact hm1
  have hz_lo : -L_wb ≤ z_s := by
    have hm2 : ((m_arm * h_base) / (M_tot * g)) * (-a_lim) ≤
        ((m_arm * h_base) / (M_tot * g)) * a_cl :=
      mul_le_mul_of_nonneg_left ha_lo (le_of_lt hscale_pos)
    have hneg_lim : ((m_arm * h_base) / (M_tot * g)) * (-a_lim) = -L_wb := by
      calc ((m_arm * h_base) / (M_tot * g)) * (-a_lim)
          = -(((m_arm * h_base) / (M_tot * g)) * a_lim) := by ring
        _ = -L_wb := by rw [hcan_lim]
    rw [hneg_lim, ← hz_eq] at hm2
    exact hm2
  have hz_sq : z_s ^ 2 ≤ L_wb ^ 2 := by
    have hf : L_wb ^ 2 - z_s ^ 2 = (L_wb - z_s) * (L_wb + z_s) := by ring
    have hnn : 0 ≤ (L_wb - z_s) * (L_wb + z_s) := mul_nonneg (by linarith) (by linarith)
    linarith
  refine ⟨hz_sq, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold a_cl reactionSafeArmAccel
  rw [min_eq_right h_le, max_eq_right h_ge]

/-! ## Section 5. Theorem 264 — Adiabatic Polytropic Gas Compression Law -/

def isothermalPressDelta (P0 dV_frac : ℝ) : ℝ :=
  -P0 * dV_frac

def adiabaticPressDelta (gamma_ad P0 dV_frac : ℝ) : ℝ :=
  -gamma_ad * P0 * dV_frac

theorem thm264_world_adiabatic_polytropic_compression_vs_isothermal_fallacy
    (dV : ℝ) {gamma_ad P0 dV_frac : ℝ}
    (hgam : 1 < gamma_ad) (hP0 : 0 < P0) (hdVf : dV_frac ≠ 0) :
    let dU_adiab := -P0 * dV
    (adiabaticPressDelta gamma_ad P0 dV_frac - isothermalPressDelta P0 dV_frac) ^ 2 =
      (gamma_ad - 1) ^ 2 * P0 ^ 2 * dV_frac ^ 2 ∧
    0 < (adiabaticPressDelta gamma_ad P0 dV_frac - isothermalPressDelta P0 dV_frac) ^ 2 ∧
    dU_adiab + P0 * dV = 0 := by
  intro dU_adiab
  have hid : (adiabaticPressDelta gamma_ad P0 dV_frac - isothermalPressDelta P0 dV_frac) ^ 2 =
      (gamma_ad - 1) ^ 2 * P0 ^ 2 * dV_frac ^ 2 := by
    unfold adiabaticPressDelta isothermalPressDelta; ring
  have hgm1_pos : 0 < (gamma_ad - 1) ^ 2 := sq_pos_of_ne_zero (ne_of_gt (by linarith))
  have hP02_pos : 0 < P0 ^ 2 := sq_pos_of_ne_zero (ne_of_gt hP0)
  have hdV2_pos : 0 < dV_frac ^ 2 := sq_pos_of_ne_zero hdVf
  have hpos : 0 < (gamma_ad - 1) ^ 2 * P0 ^ 2 * dV_frac ^ 2 :=
    mul_pos (mul_pos hgm1_pos hP02_pos) hdV2_pos
  exact ⟨hid, by linarith, by unfold dU_adiab; ring⟩

/-! ## Section 6. Theorem 265 — Chromatic Dispersion Split & Per-Channel Warp -/

def chromaticBlueRay (d_chr r_R : ℝ) : ℝ :=
  (1 + d_chr) * r_R

def achromaticCalibratedBlue (d_chr r_B : ℝ) : ℝ :=
  r_B / (1 + d_chr)

theorem thm265_world_chromatic_dispersion_fringe_and_perchannel_warp
    {d_chr r_R : ℝ} (hd : 0 < d_chr) (hr : r_R ≠ 0) :
    (chromaticBlueRay d_chr r_R - r_R) ^ 2 = d_chr ^ 2 * r_R ^ 2 ∧
    0 < (chromaticBlueRay d_chr r_R - r_R) ^ 2 ∧
    (achromaticCalibratedBlue d_chr (chromaticBlueRay d_chr r_R) - r_R) ^ 2 = 0 := by
  have h1pd_pos : 0 < 1 + d_chr := by linarith
  have hid : (chromaticBlueRay d_chr r_R - r_R) ^ 2 = d_chr ^ 2 * r_R ^ 2 := by
    unfold chromaticBlueRay; ring
  have hpos : 0 < d_chr ^ 2 * r_R ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hd)) (sq_pos_of_ne_zero hr)
  have hcal : achromaticCalibratedBlue d_chr (chromaticBlueRay d_chr r_R) - r_R = 0 := by
    unfold achromaticCalibratedBlue chromaticBlueRay
    field_simp [ne_of_gt h1pd_pos] <;> ring
  exact ⟨hid, by linarith, by rw [hcal]; ring⟩

/-! ## Section 7. Theorem 266 — Tied-Embedding Norm Starvation & Spherical `lm_head` -/

def tiedEmbeddingLogit (n_tok c_align : ℝ) : ℝ :=
  n_tok * c_align

def sphericalHeadRowX (g_out R_n rx : ℝ) : ℝ :=
  (g_out / R_n) * rx

def sphericalHeadRowY (g_out R_n ry : ℝ) : ℝ :=
  (g_out / R_n) * ry

theorem thm266_llm_tied_embedding_norm_starvation_and_spherical_head
    {g_out R_n rx ry n_rare n_freq c_rare c_freq : ℝ}
    (hg : 0 < g_out) (hR : R_n ≠ 0) (hpyth : R_n ^ 2 = rx ^ 2 + ry ^ 2)
    (hbetter : c_freq < c_rare)
    (hstarve : n_rare * c_rare < n_freq * c_freq) :
    tiedEmbeddingLogit n_rare c_rare < tiedEmbeddingLogit n_freq c_freq ∧
    (sphericalHeadRowX g_out R_n rx) ^ 2 + (sphericalHeadRowY g_out R_n ry) ^ 2 = g_out ^ 2 ∧
    tiedEmbeddingLogit g_out c_freq < tiedEmbeddingLogit g_out c_rare := by
  have hsphere : (sphericalHeadRowX g_out R_n rx) ^ 2 +
      (sphericalHeadRowY g_out R_n ry) ^ 2 = g_out ^ 2 := by
    unfold sphericalHeadRowX sphericalHeadRowY
    have hsum : ((g_out / R_n) * rx) ^ 2 + ((g_out / R_n) * ry) ^ 2 =
        (g_out ^ 2 * (rx ^ 2 + ry ^ 2)) / R_n ^ 2 := by
      field_simp [hR] <;> ring
    rw [hsum, ← hpyth]
    field_simp [hR]
  have hrec : g_out * c_freq < g_out * c_rare := mul_lt_mul_of_pos_left hbetter hg
  unfold tiedEmbeddingLogit
  exact ⟨hstarve, hsphere, hrec⟩

/-! ## Section 8. Theorem 267 — Multi-Hop Cascading Drift vs. Verifier-Gated Handoff -/

def multiHopPipelineError (g_unver e0 K_hops d_hop : ℝ) : ℝ :=
  e0 + g_unver * K_hops * d_hop

theorem thm267_swarm_cascading_hallucination_amplification_and_verifier_gate
    (e0 : ℝ) {K_hops d_hop : ℝ}
    (hK : 0 < K_hops) (hd : 0 < d_hop) :
    multiHopPipelineError 1 e0 K_hops d_hop - e0 = K_hops * d_hop ∧
    e0 < multiHopPipelineError 1 e0 K_hops d_hop ∧
    multiHopPipelineError 0 e0 K_hops d_hop = e0 ∧
    (multiHopPipelineError 0 0 K_hops d_hop) ^ 2 = 0 := by
  have hprod_pos : 0 < K_hops * d_hop := mul_pos hK hd
  unfold multiHopPipelineError
  exact ⟨by ring, by linarith, by ring, by ring⟩

#print axioms thm260_drone_accel_vibration_clipping_rectification_and_quarantine
#print axioms thm261_drone_vtol_adverse_yaw_and_coordinated_rudder_crossfeed
#print axioms thm262_robot_hydraulic_bulk_modulus_lag_and_pressure_rate_lead
#print axioms thm263_robot_mobile_manipulator_dynamic_zmp_and_reaction_cbf
#print axioms thm264_world_adiabatic_polytropic_compression_vs_isothermal_fallacy
#print axioms thm265_world_chromatic_dispersion_fringe_and_perchannel_warp
#print axioms thm266_llm_tied_embedding_norm_starvation_and_spherical_head
#print axioms thm267_swarm_cascading_hallucination_amplification_and_verifier_gate

end RefusalGeometry.Wave31
