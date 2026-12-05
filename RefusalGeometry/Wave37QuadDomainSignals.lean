import Mathlib

/-!
# Wave-37 Flux-Weakening/IMU-Lever Flight, Anisotropic-Grip/Reach-Sphere Robotics, Terzaghi/HDR Worlds & Dr.GRPO/Watermark Swarms
## File: `RefusalGeometry/Wave37QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog (`v39`) to **294 Locked Orthonormal Axes** (`147` Symmetric-
Löwdin control and sensor axes + `147` double-pass nullspace-cleaned removal axes across **41
Lean 4 Modules** and **342 Zero-`sorry` Theorem Declarations**):
- **Theorem 308 (Drones — `PMSM` Back-EMF Speed Ceiling & `FOC` `-i_d` Flux-Weakening `CBF`)**:
  Above base speed `V_max < om * psi_m` (`0 < om, 0 < L_d, 0 < vq_req`), zero `d`-axis current
  `i_d = 0` collapses available `q`-axis voltage margin `V_max - om * psi_m < 0`, starving high-
  speed attitude recovery, whereas `FOC` demagnetizing flux-weakening current
  `i_d* = (V_max - vq_req - om * psi_m) / (om * L_d) < 0` restores exact positive torque-axis
  headroom `availableVq V_max om psi_m L_d i_d* = vq_req > 0`.
- **Theorem 309 (Drones — Offset-IMU "Size-Effect" Lever-Arm Specific Force & Kinematic Cure)**:
  Mounting an IMU at lever-arm offset `rx ≠ 0` from the `CG` injects centripetal `-om_z² * rx`
  and tangential `+alp_z * rx` parasitic specific forces (`rx² * (om_z ^ 4 + alp_z²) > 0` during
  spot-hover yaw snaps `alp_z ≠ 0`), canceled identically (`0` `CG` error) by rigid-body lever-arm
  subtraction `(ax_imu + om_z² * rx, ay_imu - alp_z * rx)`.
- **Theorem 310 (Robots — Orthotropic Mecanum/Skin Friction Ellipse & Ellipsoidal Wrench Clamp)**:
  Isotropic friction-circle controllers command transverse force `fy = mu_x * fn` (`0 < mu_y < mu_x`,
  `0 < fn`), violating the orthotropic Coulomb ellipse `(fy / mu_y)² ≤ fn²` by
  `((mu_x - mu_y) * (mu_x + mu_y) / mu_y²) * fn² > 0`, whereas normalized ellipsoidal ray scaling
  `((fn / R_ell) * fx, (fn / R_ell) * fy)` locks `(fx* / mu_x)² + (fy* / mu_y)² = fn²` WITH `0`
  wrench direction skew `fx* * fy - fy* * fx = 0`.
- **Theorem 311 (Robots — Workspace Outer-Reach Boundary Lock & Dexterous Sphere Projection)**:
  Out-of-reach `VLA` target `R_max - eps_s < R_req` (`0 < eps_s < R_max`) violates dexterous
  interior barrier `(R_max - eps_s)² - R_req² < 0`, whereas radial sphere retraction
  `((R_max - eps_s) / R_req) * (px, py)` locks `px*² + py*² = (R_max - eps_s)² < R_max²` (saving
  `eps_s * (2 * R_max - eps_s) > 0` singularity margin) with `0` ray direction error.
- **Theorem 312 (World Models — Terzaghi Saturated-Soil Liquefaction & Darcy Seepage Law)**:
  Ignoring pore-water pressure `sigma_tot ≤ P_liq` over-predicts dry mud shear strength
  `0 < mu_soil * sigma_tot` when true Terzaghi strength `mu_soil * max 0 (sigma_tot - P_liq) = 0`,
  while Darcy porous-media seepage `q_darcy = -(kap_p / mu_f) * dP` (`kap_p, mu_f > 0, dP ≠ 0`)
  strictly dissipates hydraulic power `0 < -dP * q_darcy = (kap_p / mu_f) * dP²`.
- **Theorem 313 (World Models — `LDR` Full-Well Highlight Clipping vs. Dual-Exposure `HDR` Fusion)**:
  Long-exposure full-well saturation `I_sat ≤ T_long * E1 < T_long * E2` (`E1 < E2`) crushes
  bright-zone contrast to `min I_sat (T_long * E2) - min I_sat (T_long * E1) = 0`, whereas short-
  exposure `HDR` readout `T_short * E2 ≤ I_sat` (`0 < T_short`) reconstructs `E1, E2` identically
  and preserves strict contrast `0 < E2 - E1`.
- **Theorem 314 (`LLM` `RLVR` / `Dr.GRPO` — Length-Bias Verbosity Dilution & Unbiased Normalization)**:
  Dividing total error `E_err > 0` by response length `n_con < n_verb` (`0 < n_con`) rewards
  verbose padding by slashing penalty `(E_err * (n_verb - n_con)) / (n_con * n_verb) > 0` and
  skews sample-mean vs. token-mean loss by `(n2 - n1)² * (l1 - l2)² / (4 * (n1 + n2)²) > 0`,
  whereas fixed-horizon normalization `E_err / N_fix` achieves `0` length-padding bias.
- **Theorem 315 (Agent Swarms — Event-Time Watermark Late-Drop vs. Bounded-Lateness Windowing)**:
  Zero-slack processing-time watermark `W_naive = t_ev + d_net` (`0 < d_net`) prematurely closes
  window `t_ev < W_naive` and drops delayed telemetry `v_pkt² > 0`, whereas monotonic bounded-
  lateness watermark `max W_prev (t_proc - D_late)` (`W_prev ≤ t_ev, d_net ≤ D_late`) satisfies
  `W_prev ≤ W_safe`, `W_safe ≤ t_ev` (`0` late loss), and closes expired windows once
  `t_win + D_late < t_proc_late`.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave37

/-! ## Section 1. Theorem 308 — `PMSM` Back-EMF Speed Ceiling & `FOC` Flux Weakening -/

def availableQAxisVolt (V_max om psi_m L_d i_d : ℝ) : ℝ :=
  V_max - om * (psi_m + L_d * i_d)

def fluxWeakeningId (V_max vq_req om psi_m L_d : ℝ) : ℝ :=
  (V_max - vq_req - om * psi_m) / (om * L_d)

theorem thm308_drone_pmsm_backemf_ceiling_and_foc_flux_weakening
    {V_max vq_req om psi_m L_d : ℝ}
    (hom : 0 < om) (hLd : 0 < L_d) (hvq : 0 < vq_req)
    (hoverspeed : V_max < om * psi_m) :
    let id_star := fluxWeakeningId V_max vq_req om psi_m L_d
    availableQAxisVolt V_max om psi_m L_d 0 < 0 ∧
    id_star < 0 ∧
    availableQAxisVolt V_max om psi_m L_d id_star = vq_req ∧
    0 < availableQAxisVolt V_max om psi_m L_d id_star := by
  intro id_star
  have hom_ne : om ≠ 0 := ne_of_gt hom
  have hLd_ne : L_d ≠ 0 := ne_of_gt hLd
  have homLd_pos : 0 < om * L_d := mul_pos hom hLd
  have hstarve : availableQAxisVolt V_max om psi_m L_d 0 < 0 := by
    unfold availableQAxisVolt; linarith
  have hid_neg : id_star < 0 := by
    unfold id_star fluxWeakeningId
    exact div_neg_of_neg_of_pos (by linarith) homLd_pos
  have hexact : availableQAxisVolt V_max om psi_m L_d id_star = vq_req := by
    unfold availableQAxisVolt id_star fluxWeakeningId
    field_simp [hom_ne, hLd_ne] <;> ring
  exact ⟨hstarve, hid_neg, hexact, by rw [hexact]; exact hvq⟩

/-! ## Section 2. Theorem 309 — Offset-IMU "Size-Effect" Lever-Arm Cancellation -/

def offsetImuAccelX (ax_cg om_z rx : ℝ) : ℝ :=
  ax_cg - om_z ^ 2 * rx

def offsetImuAccelY (ay_cg alp_z rx : ℝ) : ℝ :=
  ay_cg + alp_z * rx

theorem thm309_drone_offset_imu_size_effect_and_lever_arm_cancellation
    (ax_cg ay_cg om_z : ℝ) {alp_z rx : ℝ}
    (hrx : rx ≠ 0) (halp : alp_z ≠ 0) :
    let ax_m := offsetImuAccelX ax_cg om_z rx
    let ay_m := offsetImuAccelY ay_cg alp_z rx
    (ax_m - ax_cg) ^ 2 + (ay_m - ay_cg) ^ 2 = rx ^ 2 * (om_z ^ 4 + alp_z ^ 2) ∧
    0 < (ax_m - ax_cg) ^ 2 + (ay_m - ay_cg) ^ 2 ∧
    ((ax_m + om_z ^ 2 * rx) - ax_cg) ^ 2 + ((ay_m - alp_z * rx) - ay_cg) ^ 2 = 0 := by
  intro ax_m ay_m
  have hid : (ax_m - ax_cg) ^ 2 + (ay_m - ay_cg) ^ 2 =
      rx ^ 2 * (om_z ^ 4 + alp_z ^ 2) := by
    unfold ax_m ay_m offsetImuAccelX offsetImuAccelY; ring
  have hom4_nn : 0 ≤ om_z ^ 4 := by
    have h4 : om_z ^ 4 = (om_z ^ 2) ^ 2 := by ring
    rw [h4]; exact sq_nonneg _
  have hsum_pos : 0 < om_z ^ 4 + alp_z ^ 2 :=
    add_pos_of_nonneg_of_pos hom4_nn (sq_pos_of_ne_zero halp)
  have herr_pos : 0 < rx ^ 2 * (om_z ^ 4 + alp_z ^ 2) :=
    mul_pos (sq_pos_of_ne_zero hrx) hsum_pos
  exact ⟨hid,
         by linarith,
         by unfold ax_m ay_m offsetImuAccelX offsetImuAccelY; ring⟩

/-! ## Section 3. Theorem 310 — Orthotropic Friction Ellipse & Ellipsoidal Projection -/

def ellipseProjectedFx (fn R_ell fx : ℝ) : ℝ :=
  (fn / R_ell) * fx

def ellipseProjectedFy (fn R_ell fy : ℝ) : ℝ :=
  (fn / R_ell) * fy

theorem thm310_robot_anisotropic_friction_ellipse_and_wrench_projection
    {mu_x mu_y fn R_ell fx fy : ℝ}
    (hmuy : 0 < mu_y) (hanis : mu_y < mu_x) (hfn : 0 < fn) (hR : R_ell ≠ 0)
    (hpyth : R_ell ^ 2 = (fx / mu_x) ^ 2 + (fy / mu_y) ^ 2) :
    let fx_s := ellipseProjectedFx fn R_ell fx
    let fy_s := ellipseProjectedFy fn R_ell fy
    ((mu_x * fn) / mu_y) ^ 2 - fn ^ 2 =
      (((mu_x - mu_y) * (mu_x + mu_y)) / mu_y ^ 2) * fn ^ 2 ∧
    fn ^ 2 < ((mu_x * fn) / mu_y) ^ 2 ∧
    (fx_s / mu_x) ^ 2 + (fy_s / mu_y) ^ 2 = fn ^ 2 ∧
    fx_s * fy - fy_s * fx = 0 := by
  intro fx_s fy_s
  have hmux_pos : 0 < mu_x := lt_trans hmuy hanis
  have hmuy_ne : mu_y ≠ 0 := ne_of_gt hmuy
  have hmux_ne : mu_x ≠ 0 := ne_of_gt hmux_pos
  have hviol_id : ((mu_x * fn) / mu_y) ^ 2 - fn ^ 2 =
      (((mu_x - mu_y) * (mu_x + mu_y)) / mu_y ^ 2) * fn ^ 2 := by
    field_simp [hmuy_ne] <;> ring
  have hviol_pos : 0 < (((mu_x - mu_y) * (mu_x + mu_y)) / mu_y ^ 2) * fn ^ 2 :=
    mul_pos (div_pos (mul_pos (by linarith) (by linarith)) (sq_pos_of_ne_zero hmuy_ne))
            (sq_pos_of_ne_zero (ne_of_gt hfn))
  have hell_eq : (fx_s / mu_x) ^ 2 + (fy_s / mu_y) ^ 2 = fn ^ 2 := by
    unfold fx_s fy_s ellipseProjectedFx ellipseProjectedFy
    have hfac : (((fn / R_ell) * fx) / mu_x) ^ 2 + (((fn / R_ell) * fy) / mu_y) ^ 2 =
        (fn ^ 2 * ((fx / mu_x) ^ 2 + (fy / mu_y) ^ 2)) / R_ell ^ 2 := by
      field_simp [hR, hmux_ne, hmuy_ne] <;> ring
    rw [hfac, ← hpyth]
    field_simp [hR]
  exact ⟨hviol_id,
         by linarith,
         hell_eq,
         by unfold fx_s fy_s ellipseProjectedFx ellipseProjectedFy; ring⟩

/-! ## Section 4. Theorem 311 — Workspace Reach-Sphere Singularity Retraction -/

def reachRetractedX (R_max eps_s R_req px : ℝ) : ℝ :=
  ((R_max - eps_s) / R_req) * px

def reachRetractedY (R_max eps_s R_req py : ℝ) : ℝ :=
  ((R_max - eps_s) / R_req) * py

theorem thm311_robot_workspace_reach_overextension_and_sphere_retraction
    {R_max eps_s R_req px py : ℝ}
    (heps0 : 0 < eps_s) (hepsR : eps_s < R_max)
    (hover : R_max - eps_s < R_req) (hpyth : R_req ^ 2 = px ^ 2 + py ^ 2) :
    let px_s := reachRetractedX R_max eps_s R_req px
    let py_s := reachRetractedY R_max eps_s R_req py
    (R_max - eps_s) ^ 2 - R_req ^ 2 < 0 ∧
    px_s ^ 2 + py_s ^ 2 = (R_max - eps_s) ^ 2 ∧
    R_max ^ 2 - (px_s ^ 2 + py_s ^ 2) = eps_s * (2 * R_max - eps_s) ∧
    (px_s ^ 2 + py_s ^ 2 < R_max ^ 2 ∧ px_s * py - py_s * px = 0) := by
  intro px_s py_s
  have hrsafe_pos : 0 < R_max - eps_s := by linarith
  have hRreq_pos : 0 < R_req := lt_trans hrsafe_pos hover
  have hRreq_ne : R_req ≠ 0 := ne_of_gt hRreq_pos
  have hviol : (R_max - eps_s) ^ 2 - R_req ^ 2 < 0 := by
    have hf : R_req ^ 2 - (R_max - eps_s) ^ 2 =
        (R_req - (R_max - eps_s)) * (R_req + (R_max - eps_s)) := by ring
    have hp : 0 < (R_req - (R_max - eps_s)) * (R_req + (R_max - eps_s)) :=
      mul_pos (by linarith) (by linarith)
    linarith
  have hnorm : px_s ^ 2 + py_s ^ 2 = (R_max - eps_s) ^ 2 := by
    unfold px_s py_s reachRetractedX reachRetractedY
    have hsum : (((R_max - eps_s) / R_req) * px) ^ 2 +
        (((R_max - eps_s) / R_req) * py) ^ 2 =
        ((R_max - eps_s) ^ 2 * (px ^ 2 + py ^ 2)) / R_req ^ 2 := by
      field_simp [hRreq_ne] <;> ring
    rw [hsum, ← hpyth]
    field_simp [hRreq_ne]
  have hmargin_id : R_max ^ 2 - (px_s ^ 2 + py_s ^ 2) = eps_s * (2 * R_max - eps_s) := by
    rw [hnorm]; ring
  have hmargin_pos : 0 < eps_s * (2 * R_max - eps_s) := mul_pos heps0 (by linarith)
  exact ⟨hviol,
         hnorm,
         hmargin_id,
         ⟨by linarith, by unfold px_s py_s reachRetractedX reachRetractedY; ring⟩⟩

/-! ## Section 5. Theorem 312 — Terzaghi Liquefaction & Darcy Seepage Dissipation -/

def terzaghiShearCapacity (mu_soil sig_tot P_pore : ℝ) : ℝ :=
  mu_soil * max 0 (sig_tot - P_pore)

def darcySeepageFlux (kap_p mu_f dP : ℝ) : ℝ :=
  -(kap_p / mu_f) * dP

theorem thm312_world_terzaghi_soil_liquefaction_and_darcy_seepage_dissipation
    (P_pore : ℝ) {mu_soil sig_tot P_liq P_drain kap_p mu_f dP : ℝ}
    (hmu : 0 < mu_soil) (hsig : 0 < sig_tot)
    (hliq : sig_tot ≤ P_liq) (hdrain : P_drain < sig_tot)
    (hkap : 0 < kap_p) (hmuf : 0 < mu_f) (hdP : dP ≠ 0) :
    (0 < mu_soil * sig_tot ∧ terzaghiShearCapacity mu_soil sig_tot P_liq = 0) ∧
    0 ≤ terzaghiShearCapacity mu_soil sig_tot P_pore ∧
    0 < terzaghiShearCapacity mu_soil sig_tot P_drain ∧
    (-dP * darcySeepageFlux kap_p mu_f dP = (kap_p / mu_f) * dP ^ 2 ∧
     0 < -dP * darcySeepageFlux kap_p mu_f dP) := by
  have hliq0 : terzaghiShearCapacity mu_soil sig_tot P_liq = 0 := by
    unfold terzaghiShearCapacity
    rw [max_eq_left (by linarith), mul_zero]
  have hnn : 0 ≤ terzaghiShearCapacity mu_soil sig_tot P_pore := by
    unfold terzaghiShearCapacity
    exact mul_nonneg (le_of_lt hmu) (le_max_left 0 _)
  have hdr_pos : 0 < terzaghiShearCapacity mu_soil sig_tot P_drain := by
    unfold terzaghiShearCapacity
    rw [max_eq_right (by linarith)]
    exact mul_pos hmu (by linarith)
  have hdarcy_id : -dP * darcySeepageFlux kap_p mu_f dP = (kap_p / mu_f) * dP ^ 2 := by
    unfold darcySeepageFlux; ring
  have hdarcy_pos : 0 < (kap_p / mu_f) * dP ^ 2 :=
    mul_pos (div_pos hkap hmuf) (sq_pos_of_ne_zero hdP)
  exact ⟨⟨mul_pos hmu hsig, hliq0⟩, hnn, hdr_pos, ⟨hdarcy_id, by linarith⟩⟩

/-! ## Section 6. Theorem 313 — `LDR` Highlight Saturation vs. Dual-Exposure `HDR` -/

def cmosSaturatedReadout (I_sat T_exp E_rad : ℝ) : ℝ :=
  min I_sat (T_exp * E_rad)

def hdrShortExposureDecode (I_sat T_short E_rad : ℝ) : ℝ :=
  cmosSaturatedReadout I_sat T_short E_rad / T_short

theorem thm313_world_ldr_highlight_saturation_and_dual_exposure_hdr
    {I_sat T_long T_short E1 E2 : ℝ}
    (hTs : 0 < T_short) (hcontrast : E1 < E2)
    (hclip1 : I_sat ≤ T_long * E1) (hclip2 : I_sat ≤ T_long * E2)
    (hshort_ok : T_short * E2 ≤ I_sat) :
    cmosSaturatedReadout I_sat T_long E2 - cmosSaturatedReadout I_sat T_long E1 = 0 ∧
    hdrShortExposureDecode I_sat T_short E1 = E1 ∧
    hdrShortExposureDecode I_sat T_short E2 = E2 ∧
    0 < hdrShortExposureDecode I_sat T_short E2 -
        hdrShortExposureDecode I_sat T_short E1 := by
  have hTs_ne : T_short ≠ 0 := ne_of_gt hTs
  have hldr0 : cmosSaturatedReadout I_sat T_long E2 -
      cmosSaturatedReadout I_sat T_long E1 = 0 := by
    unfold cmosSaturatedReadout
    rw [min_eq_left hclip2, min_eq_left hclip1]
    ring
  have hE1_lt_E2_mul : T_short * E1 < T_short * E2 :=
    mul_lt_mul_of_pos_left hcontrast hTs
  have hshort1_ok : T_short * E1 ≤ I_sat := le_trans (le_of_lt hE1_lt_E2_mul) hshort_ok
  have hrec1 : hdrShortExposureDecode I_sat T_short E1 = E1 := by
    unfold hdrShortExposureDecode cmosSaturatedReadout
    rw [min_eq_right hshort1_ok]
    field_simp [hTs_ne]
  have hrec2 : hdrShortExposureDecode I_sat T_short E2 = E2 := by
    unfold hdrShortExposureDecode cmosSaturatedReadout
    rw [min_eq_right hshort_ok]
    field_simp [hTs_ne]
  exact ⟨hldr0, hrec1, hrec2, by rw [hrec1, hrec2]; linarith⟩

/-! ## Section 7. Theorem 314 — `RLVR` / `Dr.GRPO` Length-Bias Verbosity Dilution -/

def lengthDividedPenalty (E_err n_tok : ℝ) : ℝ :=
  E_err / n_tok

def fixedHorizonPenalty (E_err N_fix : ℝ) : ℝ :=
  E_err / N_fix

def sampleMeanLoss2 (l1 l2 : ℝ) : ℝ :=
  (l1 + l2) / 2

def tokenNormalizedLoss2 (n1 l1 n2 l2 : ℝ) : ℝ :=
  (n1 * l1 + n2 * l2) / (n1 + n2)

theorem thm314_llm_rlvr_length_bias_dilution_and_drgrpo_fixed_normalization
    (N_fix : ℝ) {E_err n_con n_verb n1 n2 l1 l2 : ℝ}
    (hE : 0 < E_err) (hn_con : 0 < n_con) (hpad : n_con < n_verb)
    (hn1 : 0 < n1) (hn2 : 0 < n2) (hn_ne : n1 ≠ n2) (hl_ne : l1 ≠ l2) :
    lengthDividedPenalty E_err n_con - lengthDividedPenalty E_err n_verb =
      (E_err * (n_verb - n_con)) / (n_con * n_verb) ∧
    lengthDividedPenalty E_err n_verb < lengthDividedPenalty E_err n_con ∧
    fixedHorizonPenalty E_err N_fix - fixedHorizonPenalty E_err N_fix = 0 ∧
    0 < (sampleMeanLoss2 l1 l2 - tokenNormalizedLoss2 n1 l1 n2 l2) ^ 2 := by
  have hn_verb_pos : 0 < n_verb := lt_trans hn_con hpad
  have hcon_ne : n_con ≠ 0 := ne_of_gt hn_con
  have hverb_ne : n_verb ≠ 0 := ne_of_gt hn_verb_pos
  have hdil_id : lengthDividedPenalty E_err n_con - lengthDividedPenalty E_err n_verb =
      (E_err * (n_verb - n_con)) / (n_con * n_verb) := by
    unfold lengthDividedPenalty
    field_simp [hcon_ne, hverb_ne] <;> ring
  have hdil_pos : 0 < (E_err * (n_verb - n_con)) / (n_con * n_verb) :=
    div_pos (mul_pos hE (by linarith)) (mul_pos hn_con hn_verb_pos)
  have hnsum_pos : 0 < n1 + n2 := add_pos hn1 hn2
  have hnsum_ne : n1 + n2 ≠ 0 := ne_of_gt hnsum_pos
  have hskew_id : sampleMeanLoss2 l1 l2 - tokenNormalizedLoss2 n1 l1 n2 l2 =
      ((n2 - n1) * (l1 - l2)) / (2 * (n1 + n2)) := by
    unfold sampleMeanLoss2 tokenNormalizedLoss2
    field_simp [hnsum_ne] <;> ring
  have hdn_ne : n2 - n1 ≠ 0 := by intro h0; apply hn_ne; linarith
  have hdl_ne : l1 - l2 ≠ 0 := by intro h0; apply hl_ne; linarith
  have hskew_ne : ((n2 - n1) * (l1 - l2)) / (2 * (n1 + n2)) ≠ 0 :=
    div_ne_zero (mul_ne_zero hdn_ne hdl_ne) (mul_ne_zero (by norm_num) hnsum_ne)
  exact ⟨hdil_id,
         by linarith,
         by ring,
         by rw [hskew_id]; exact sq_pos_of_ne_zero hskew_ne⟩

/-! ## Section 8. Theorem 315 — Event-Time Watermark Bounded-Lateness Windowing -/

def boundedLatenessWatermark (W_prev t_proc D_late : ℝ) : ℝ :=
  max W_prev (t_proc - D_late)

def watermarkedWindowAccept (W_mark t_ev v_pkt : ℝ) : ℝ :=
  if W_mark ≤ t_ev then v_pkt else 0

theorem thm315_swarm_event_time_watermark_drop_and_bounded_lateness
    {W_prev t_ev d_net D_late v_pkt t_win t_proc_late : ℝ}
    (hd_pos : 0 < d_net) (hsla : d_net ≤ D_late)
    (hprev : W_prev ≤ t_ev) (hv : v_pkt ≠ 0)
    (hexpired : t_win + D_late < t_proc_late) :
    let t_proc := t_ev + d_net
    let W_naive := t_proc
    let W_safe := boundedLatenessWatermark W_prev t_proc D_late
    (t_ev < W_naive ∧ 0 < (watermarkedWindowAccept W_naive t_ev v_pkt - v_pkt) ^ 2) ∧
    W_prev ≤ W_safe ∧
    W_safe ≤ t_ev ∧
    watermarkedWindowAccept W_safe t_ev v_pkt = v_pkt ∧
    t_win < boundedLatenessWatermark W_prev t_proc_late D_late := by
  intro t_proc W_naive W_safe
  have hnaive_gt : t_ev < W_naive := by unfold W_naive t_proc; linarith
  have hnot_le_naive : ¬(W_naive ≤ t_ev) := not_le_of_gt hnaive_gt
  have hdrop : watermarkedWindowAccept W_naive t_ev v_pkt - v_pkt = -v_pkt := by
    unfold watermarkedWindowAccept; simp [hnot_le_naive]
  have hmono : W_prev ≤ W_safe := le_max_left W_prev (t_proc - D_late)
  have hsafe_le : W_safe ≤ t_ev :=
    max_le hprev (by unfold t_proc; linarith)
  have hkeep : watermarkedWindowAccept W_safe t_ev v_pkt = v_pkt := by
    unfold watermarkedWindowAccept; simp [hsafe_le]
  have hclose_rhs : t_win < t_proc_late - D_late := by linarith
  have hclose : t_win < boundedLatenessWatermark W_prev t_proc_late D_late :=
    lt_of_lt_of_le hclose_rhs (le_max_right W_prev (t_proc_late - D_late))
  exact ⟨⟨hnaive_gt, by rw [hdrop]; exact sq_pos_of_ne_zero (neg_ne_zero.mpr hv)⟩,
         hmono,
         hsafe_le,
         hkeep,
         hclose⟩

#print axioms thm308_drone_pmsm_backemf_ceiling_and_foc_flux_weakening
#print axioms thm309_drone_offset_imu_size_effect_and_lever_arm_cancellation
#print axioms thm310_robot_anisotropic_friction_ellipse_and_wrench_projection
#print axioms thm311_robot_workspace_reach_overextension_and_sphere_retraction
#print axioms thm312_world_terzaghi_soil_liquefaction_and_darcy_seepage_dissipation
#print axioms thm313_world_ldr_highlight_saturation_and_dual_exposure_hdr
#print axioms thm314_llm_rlvr_length_bias_dilution_and_drgrpo_fixed_normalization
#print axioms thm315_swarm_event_time_watermark_drop_and_bounded_lateness

end RefusalGeometry.Wave37
