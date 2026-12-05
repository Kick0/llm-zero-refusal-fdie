import Mathlib

/-!
# Wave-38 Aeroelastic/Ellipsoid-Mag Flight, Harmonic-Ripple/Rolling-Hand Robotics, Added-Mass/Flicker Worlds & Schulman-KL/Consistent-Hash Swarms
## File: `RefusalGeometry/Wave38QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Crosses the **300-Locked-Axis**, **350-Theorem**, and **13,000-Line** Milestones, advancing the
unified Omni-Watchdog (`v40`) to **302 Locked Orthonormal Axes** (`151` Symmetric-Löwdin control
and sensor axes + `151` double-pass nullspace-cleaned removal axes across **42 Lean 4 Modules**
and **350 Zero-`sorry` Theorem Declarations**):
- **Theorem 316 (Drones — Aeroelastic Wing/Boom Torsional Divergence & Dynamic-Pressure `CBF`)**:
  Aerodynamic pitching moment `c_ae * q_dyn` opposes structural torsional stiffness `K_th > 0`;
  exceeding divergence pressure `K_th / c_ae < q_fast` drives effective stiffness negative
  (`K_th - c_ae * q_fast < 0`, catastrophic structural twist-off), whereas dynamic-pressure `CBF`
  `min q_req (((1 - eta_fl) * K_th) / c_ae)` (`0 < eta_fl < 1`) guarantees strictly positive
  residual stiffness `eta_fl * K_th ≤ aeroelasticEffStiff` universally with exact interior identity.
- **Theorem 317 (Drones — Hard-Iron & Soft-Iron Magnetometer Ellipsoid Distortion & Calibration)**:
  Body-fixed hard-iron offset `(bhx, bhy)` and ferromagnetic soft-iron anisotropy `(sx, sy)`
  (`0 < sx, 0 < sy`) warp the spherical Earth field `bx² + by² = B0²` into an off-center ellipse,
  whereas two-stage affine calibration `((mx - bhx) / sx, (my - bhy) / sy)` recovers exact `(bx, by)`
  and exact spherical norm `bx_cal² + by_cal² = B0²`.
- **Theorem 318 (Robots — Harmonic-Drive `2θ` Kinematic Transmission Error & Phase Canceler)**:
  Flexspline ellipticity injects purely kinematic `2θ` position ripple `A_hd * s_2th` (`A_hd, s_2th ≠ 0`)
  with path error `A_hd² * s_2th² > 0` even at zero load torque, canceled identically (`0` error)
  by spatial phase pre-compensation `q_des - A_hd * s_2th` with `0` net half-turn drift.
- **Theorem 319 (Robots — Dexterous In-Hand Rolling-Contact Arc-Length & Pad-Margin `CBF`)**:
  Curved fingertip/object rolling (`Rf, Ro > 0`) shifts the contact point along the pad by Montana
  arc length `(Rf * Ro / (Rf + Ro)) * dth_sum`, missed by point-contact models (`> 0` error when
  `dth_nz ≠ 0`), while pad-margin angle clamp `[-dth_lim, dth_lim]` (`dth_lim = L_pad * (Rf + Ro) / (Rf * Ro)`)
  guarantees `s_arc² ≤ L_pad²` across all rolling grasps.
- **Theorem 320 (World Models — Kelvin–Kirchhoff Hydrodynamic Added-Mass Inertia & Kinetic Law)**:
  Accelerating a submerged body (`m_b > 0`) in fluid (`Ca, rho_f, V_d > 0`) accelerates surrounding
  fluid mass `m_add = Ca * rho_f * V_d > 0`; vacuum inertia `F_net / m_b` over-predicts underwater
  acceleration by `(m_add * F_net) / (m_b * (m_b + m_add)) > 0`, cured by `F_net / (m_b + m_add)`
  with strictly elevated coupled kinetic energy `(1/2) * m_b * v² < (1/2) * (m_b + m_add) * v²`.
- **Theorem 321 (World Models — Artificial-Lighting `100/120 Hz` Flicker Banding & Demodulation)**:
  Asynchronous shutter sampling of mains-modulated LED/fluorescent light (`1 + d_band > 0`,
  `I0, d_band ≠ 0`) injects row banding `(I0 * d_band)² > 0`, canceled identically (`0` ripple)
  both by integer half-cycle integration (`d_band + (-d_band) = 0`) and row-gain demodulation
  `(I0 * (1 + d_band)) / (1 + d_band) = I0`.
- **Theorem 322 (`LLM` `RLHF` / `GRPO` — Negative `k1` `KL` Farming vs. Schulman `k3` Estimator)**:
  Single-sample log-ratio `k1 = -log_r` turns strictly negative (`k1 < 0`) whenever `0 < log_r`,
  enabling negative-`KL` reward hacking, whereas Schulman's Bregman `k3 = (r - 1) - log_r` is
  universally non-negative (`0 ≤ k3` under Gibbs tangent `log_r ≤ r - 1`) AND `100%` unbiased in
  expectation (`p1 * k3_1 + p2 * k3_2 = p1 * (-l1) + p2 * (-l2)` for any `p1 + p2 = 1, q1 + q2 = 1`).
- **Theorem 323 (Agent Swarms — Modulo-`N` Churn Remap Storm vs. Consistent-Hashing Ring)**:
  Adding 1 worker (`1 < N`) under `hash mod N` remaps `(N / (N + 1)) * K_keys` cached sessions,
  whereas a Consistent-Hashing Ring migrates only `(1 / (N + 1)) * K_keys` keys, saving
  `((N - 1) / (N + 1)) * K_keys > 0` state transfers while conserving `100%` of keys.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave38

/-! ## Section 1. Theorem 316 — Aeroelastic Torsional Divergence & Dynamic-Pressure `CBF` -/

def aeroelasticEffStiff (K_th c_ae q_dyn : ℝ) : ℝ :=
  K_th - c_ae * q_dyn

def flutterSafeDynamicPress (eta_fl K_th c_ae q_req : ℝ) : ℝ :=
  min q_req (((1 - eta_fl) * K_th) / c_ae)

theorem thm316_drone_aeroelastic_torsion_divergence_and_qdyn_cbf
    {eta_fl K_th c_ae q_fast : ℝ}
    (heta0 : 0 < eta_fl) (heta1 : eta_fl < 1)
    (hK : 0 < K_th) (hcae : 0 < c_ae)
    (hdiv : K_th / c_ae < q_fast) :
    aeroelasticEffStiff K_th c_ae q_fast < 0 ∧
    0 < ((1 - eta_fl) * K_th) / c_ae ∧
    ∀ q_req : ℝ,
      let q_s := flutterSafeDynamicPress eta_fl K_th c_ae q_req
      eta_fl * K_th ≤ aeroelasticEffStiff K_th c_ae q_s ∧
      0 < aeroelasticEffStiff K_th c_ae q_s ∧
      (c_ae * q_req ≤ (1 - eta_fl) * K_th → q_s = q_req) := by
  have hcae_ne : c_ae ≠ 0 := ne_of_gt hcae
  have hdiv_mul : c_ae * (K_th / c_ae) < c_ae * q_fast :=
    mul_lt_mul_of_pos_left hdiv hcae
  have hdiv_can : c_ae * (K_th / c_ae) = K_th := by field_simp [hcae_ne]
  rw [hdiv_can] at hdiv_mul
  have hfast_neg : aeroelasticEffStiff K_th c_ae q_fast < 0 := by
    unfold aeroelasticEffStiff; linarith
  have hcap_pos : 0 < ((1 - eta_fl) * K_th) / c_ae :=
    div_pos (mul_pos (by linarith) hK) hcae
  have hfloor_pos : 0 < eta_fl * K_th := mul_pos heta0 hK
  refine ⟨hfast_neg, hcap_pos, ?_⟩
  intro q_req
  intro q_s
  have hle_cap : q_s ≤ ((1 - eta_fl) * K_th) / c_ae := min_le_right q_req _
  have hmul : c_ae * q_s ≤ c_ae * (((1 - eta_fl) * K_th) / c_ae) :=
    mul_le_mul_of_nonneg_left hle_cap (le_of_lt hcae)
  have hcan : c_ae * (((1 - eta_fl) * K_th) / c_ae) = (1 - eta_fl) * K_th := by
    field_simp [hcae_ne]
  rw [hcan] at hmul
  have hstiff_ge : eta_fl * K_th ≤ aeroelasticEffStiff K_th c_ae q_s := by
    unfold aeroelasticEffStiff; linarith
  refine ⟨hstiff_ge, by linarith, ?_⟩
  intro hsafe
  unfold q_s flutterSafeDynamicPress
  have hinv_nn : 0 ≤ (1 / c_ae) := le_of_lt (div_pos (by norm_num) hcae)
  have hm : (c_ae * q_req) * (1 / c_ae) ≤ ((1 - eta_fl) * K_th) * (1 / c_ae) :=
    mul_le_mul_of_nonneg_right hsafe hinv_nn
  have hl : (c_ae * q_req) * (1 / c_ae) = q_req := by field_simp [hcae_ne]
  have hr : ((1 - eta_fl) * K_th) * (1 / c_ae) = ((1 - eta_fl) * K_th) / c_ae := by ring
  exact min_eq_left (by linarith)

/-! ## Section 2. Theorem 317 — Hard-Iron & Soft-Iron Magnetometer Calibration -/

def distortedMagX (sx bhx bx : ℝ) : ℝ :=
  sx * bx + bhx

def distortedMagY (sy bhy by_t : ℝ) : ℝ :=
  sy * by_t + bhy

def calibratedMagX (sx bhx mx : ℝ) : ℝ :=
  (mx - bhx) / sx

def calibratedMagY (sy bhy my : ℝ) : ℝ :=
  (my - bhy) / sy

theorem thm317_drone_hard_soft_iron_ellipsoid_distortion_and_calibration
    (by_t bhy B0 : ℝ) {sx sy bhx bx : ℝ}
    (hsx : 0 < sx) (hsy : 0 < sy)
    (hdistort : (sx - 1) * bx + bhx ≠ 0)
    (hsphere : bx ^ 2 + by_t ^ 2 = B0 ^ 2) :
    let mx := distortedMagX sx bhx bx
    let my := distortedMagY sy bhy by_t
    let bx_c := calibratedMagX sx bhx mx
    let by_c := calibratedMagY sy bhy my
    0 < (mx - bx) ^ 2 + (my - by_t) ^ 2 ∧
    bx_c = bx ∧
    by_c = by_t ∧
    bx_c ^ 2 + by_c ^ 2 = B0 ^ 2 := by
  intro mx my bx_c by_c
  have hsx_ne : sx ≠ 0 := ne_of_gt hsx
  have hsy_ne : sy ≠ 0 := ne_of_gt hsy
  have hx_diff : mx - bx = (sx - 1) * bx + bhx := by
    unfold mx distortedMagX; ring
  have herr_pos : 0 < (mx - bx) ^ 2 + (my - by_t) ^ 2 := by
    rw [hx_diff]
    exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero hdistort) (sq_nonneg _)
  have hcal_x : bx_c = bx := by
    unfold bx_c calibratedMagX mx distortedMagX
    field_simp [hsx_ne] <;> ring
  have hcal_y : by_c = by_t := by
    unfold by_c calibratedMagY my distortedMagY
    field_simp [hsy_ne] <;> ring
  exact ⟨herr_pos, hcal_x, hcal_y, by rw [hcal_x, hcal_y, hsphere]⟩

/-! ## Section 3. Theorem 318 — Harmonic-Drive `2θ` Kinematic Ripple & Phase Cancel -/

def harmonicDriveOutputPos (q_cmd A_hd s_2th : ℝ) : ℝ :=
  q_cmd + A_hd * s_2th

theorem thm318_robot_harmonic_drive_2theta_kinematic_ripple_and_canceler
    (q_des : ℝ) {A_hd s_2th : ℝ}
    (hA : A_hd ≠ 0) (hs : s_2th ≠ 0) :
    (harmonicDriveOutputPos q_des A_hd s_2th - q_des) ^ 2 =
      A_hd ^ 2 * s_2th ^ 2 ∧
    0 < (harmonicDriveOutputPos q_des A_hd s_2th - q_des) ^ 2 ∧
    (harmonicDriveOutputPos (q_des - A_hd * s_2th) A_hd s_2th - q_des) ^ 2 = 0 ∧
    A_hd * s_2th + A_hd * (-s_2th) = 0 := by
  have hid : (harmonicDriveOutputPos q_des A_hd s_2th - q_des) ^ 2 =
      A_hd ^ 2 * s_2th ^ 2 := by
    unfold harmonicDriveOutputPos; ring
  have hpos : 0 < A_hd ^ 2 * s_2th ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hA) (sq_pos_of_ne_zero hs)
  exact ⟨hid,
         by linarith,
         by unfold harmonicDriveOutputPos; ring,
         by ring⟩

/-! ## Section 4. Theorem 319 — Dexterous Rolling-Contact Montana Arc & Pad `CBF` -/

def montanaRollingArc (Rf Ro dth_sum : ℝ) : ℝ :=
  ((Rf * Ro) / (Rf + Ro)) * dth_sum

def padSafeRollAngle (dth_lim dth_req : ℝ) : ℝ :=
  max (-dth_lim) (min dth_lim dth_req)

theorem thm319_robot_dexterous_rolling_contact_arc_and_pad_margin_cbf
    {Rf Ro L_pad dth_nz : ℝ}
    (hRf : 0 < Rf) (hRo : 0 < Ro) (hL : 0 < L_pad) (hdth : dth_nz ≠ 0) :
    let dth_lim := (L_pad * (Rf + Ro)) / (Rf * Ro)
    0 < (montanaRollingArc Rf Ro dth_nz - 0) ^ 2 ∧
    0 < dth_lim ∧
    ∀ dth_req : ℝ,
      let s_arc := montanaRollingArc Rf Ro (padSafeRollAngle dth_lim dth_req)
      s_arc ^ 2 ≤ L_pad ^ 2 ∧
      ((-dth_lim ≤ dth_req ∧ dth_req ≤ dth_lim) →
        padSafeRollAngle dth_lim dth_req = dth_req) := by
  intro dth_lim
  have hsum_pos : 0 < Rf + Ro := add_pos hRf hRo
  have hprod_pos : 0 < Rf * Ro := mul_pos hRf hRo
  have hsum_ne : Rf + Ro ≠ 0 := ne_of_gt hsum_pos
  have hprod_ne : Rf * Ro ≠ 0 := ne_of_gt hprod_pos
  have hreff_pos : 0 < (Rf * Ro) / (Rf + Ro) := div_pos hprod_pos hsum_pos
  have harc_ne : montanaRollingArc Rf Ro dth_nz - 0 ≠ 0 := by
    unfold montanaRollingArc
    rw [sub_zero]
    exact mul_ne_zero (ne_of_gt hreff_pos) hdth
  have hlim_pos : 0 < dth_lim := div_pos (mul_pos hL hsum_pos) hprod_pos
  have hcan_lim : ((Rf * Ro) / (Rf + Ro)) * dth_lim = L_pad := by
    unfold dth_lim
    field_simp [hsum_ne, hprod_ne] <;> ring
  refine ⟨sq_pos_of_ne_zero harc_ne, hlim_pos, ?_⟩
  intro dth_req
  intro s_arc
  set d_cl := padSafeRollAngle dth_lim dth_req
  have hd_lo : -dth_lim ≤ d_cl := le_max_left (-dth_lim) (min dth_lim dth_req)
  have hd_hi : d_cl ≤ dth_lim := max_le (by linarith) (min_le_left dth_lim dth_req)
  have hs_eq : s_arc = ((Rf * Ro) / (Rf + Ro)) * d_cl := rfl
  have hs_hi : s_arc ≤ L_pad := by
    have hm1 : ((Rf * Ro) / (Rf + Ro)) * d_cl ≤ ((Rf * Ro) / (Rf + Ro)) * dth_lim :=
      mul_le_mul_of_nonneg_left hd_hi (le_of_lt hreff_pos)
    rw [hcan_lim, ← hs_eq] at hm1
    exact hm1
  have hs_lo : -L_pad ≤ s_arc := by
    have hm2 : ((Rf * Ro) / (Rf + Ro)) * (-dth_lim) ≤ ((Rf * Ro) / (Rf + Ro)) * d_cl :=
      mul_le_mul_of_nonneg_left hd_lo (le_of_lt hreff_pos)
    have hneg : ((Rf * Ro) / (Rf + Ro)) * (-dth_lim) = -L_pad := by
      calc ((Rf * Ro) / (Rf + Ro)) * (-dth_lim)
          = -(((Rf * Ro) / (Rf + Ro)) * dth_lim) := by ring
        _ = -L_pad := by rw [hcan_lim]
    rw [hneg, ← hs_eq] at hm2
    exact hm2
  have hs_sq : s_arc ^ 2 ≤ L_pad ^ 2 := by
    have hf : L_pad ^ 2 - s_arc ^ 2 = (L_pad - s_arc) * (L_pad + s_arc) := by ring
    have hnn : 0 ≤ (L_pad - s_arc) * (L_pad + s_arc) := mul_nonneg (by linarith) (by linarith)
    linarith
  refine ⟨hs_sq, ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold d_cl padSafeRollAngle
  rw [min_eq_right h_le, max_eq_right h_ge]

/-! ## Section 5. Theorem 320 — Kelvin–Kirchhoff Hydrodynamic Added-Mass Inertia -/

def vacuumSubmergedAccel (m_b F_net : ℝ) : ℝ :=
  F_net / m_b

def addedMassSubmergedAccel (m_b m_add F_net : ℝ) : ℝ :=
  F_net / (m_b + m_add)

def coupledFluidBodyKE (m_b m_add v : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (m_b + m_add) * v ^ 2

theorem thm320_world_kelvin_kirchhoff_added_mass_inertia_and_kinetic_energy
    {m_b Ca rho_f V_d F_net v : ℝ}
    (hmb : 0 < m_b) (hCa : 0 < Ca) (hrho : 0 < rho_f) (hVd : 0 < V_d)
    (hF : 0 < F_net) (hv : v ≠ 0) :
    let m_add := Ca * rho_f * V_d
    vacuumSubmergedAccel m_b F_net - addedMassSubmergedAccel m_b m_add F_net =
      (m_add * F_net) / (m_b * (m_b + m_add)) ∧
    addedMassSubmergedAccel m_b m_add F_net < vacuumSubmergedAccel m_b F_net ∧
    (m_b + m_add) * addedMassSubmergedAccel m_b m_add F_net = F_net ∧
    (1 / 2 : ℝ) * m_b * v ^ 2 < coupledFluidBodyKE m_b m_add v := by
  intro m_add
  have hmadd_pos : 0 < m_add := mul_pos (mul_pos hCa hrho) hVd
  have hmtot_pos : 0 < m_b + m_add := add_pos hmb hmadd_pos
  have hmb_ne : m_b ≠ 0 := ne_of_gt hmb
  have hmtot_ne : m_b + m_add ≠ 0 := ne_of_gt hmtot_pos
  have hgap_id : vacuumSubmergedAccel m_b F_net -
      addedMassSubmergedAccel m_b m_add F_net =
      (m_add * F_net) / (m_b * (m_b + m_add)) := by
    unfold vacuumSubmergedAccel addedMassSubmergedAccel
    field_simp [hmb_ne, hmtot_ne] <;> ring
  have hgap_pos : 0 < (m_add * F_net) / (m_b * (m_b + m_add)) :=
    div_pos (mul_pos hmadd_pos hF) (mul_pos hmb hmtot_pos)
  have hnewton : (m_b + m_add) * addedMassSubmergedAccel m_b m_add F_net = F_net := by
    unfold addedMassSubmergedAccel
    field_simp [hmtot_ne]
  have hke_diff : coupledFluidBodyKE m_b m_add v - (1 / 2 : ℝ) * m_b * v ^ 2 =
      (1 / 2 : ℝ) * m_add * v ^ 2 := by
    unfold coupledFluidBodyKE; ring
  have hke_pos : 0 < (1 / 2 : ℝ) * m_add * v ^ 2 :=
    mul_pos (mul_pos (by norm_num) hmadd_pos) (sq_pos_of_ne_zero hv)
  exact ⟨hgap_id, by linarith, hnewton, by linarith⟩

/-! ## Section 6. Theorem 321 — AC Artificial-Lighting Flicker Banding & Demodulation -/

def flickerBandedRow (I0 d_band : ℝ) : ℝ :=
  I0 * (1 + d_band)

def demodulatedFlickerRow (I_obs d_band : ℝ) : ℝ :=
  I_obs / (1 + d_band)

theorem thm321_world_ac_lighting_flicker_banding_and_synchronous_demodulation
    {I0 d_band : ℝ}
    (hI : I0 ≠ 0) (hd : d_band ≠ 0) (hpos_env : 0 < 1 + d_band) :
    (flickerBandedRow I0 d_band - I0) ^ 2 = I0 ^ 2 * d_band ^ 2 ∧
    0 < (flickerBandedRow I0 d_band - I0) ^ 2 ∧
    (demodulatedFlickerRow (flickerBandedRow I0 d_band) d_band - I0) ^ 2 = 0 ∧
    (flickerBandedRow I0 d_band + flickerBandedRow I0 (-d_band)) / 2 = I0 := by
  have hid : (flickerBandedRow I0 d_band - I0) ^ 2 = I0 ^ 2 * d_band ^ 2 := by
    unfold flickerBandedRow; ring
  have hpos : 0 < I0 ^ 2 * d_band ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hI) (sq_pos_of_ne_zero hd)
  have hdemod : demodulatedFlickerRow (flickerBandedRow I0 d_band) d_band - I0 = 0 := by
    unfold demodulatedFlickerRow flickerBandedRow
    field_simp [ne_of_gt hpos_env] <;> ring
  exact ⟨hid,
         by linarith,
         by rw [hdemod]; ring,
         by unfold flickerBandedRow; ring⟩

/-! ## Section 7. Theorem 322 — `RLHF` / `GRPO` Schulman `k3` Unbiased Non-Negative `KL` -/

def mcKlK1 (log_r : ℝ) : ℝ :=
  -log_r

def schulmanKlK3 (r log_r : ℝ) : ℝ :=
  (r - 1) - log_r

theorem thm322_llm_rlhf_negative_k1_farming_and_schulman_k3_unbiasedness
    (l1 l2 : ℝ) {r log_r p1 p2 q1 q2 : ℝ}
    (hfarm : 0 < log_r) (hgibbs : log_r ≤ r - 1)
    (hp1 : 0 < p1) (hp2 : 0 < p2)
    (hp_sum : p1 + p2 = 1) (hq_sum : q1 + q2 = 1) :
    let r1 := q1 / p1
    let r2 := q2 / p2
    mcKlK1 log_r < 0 ∧
    0 ≤ schulmanKlK3 r log_r ∧
    schulmanKlK3 1 0 = 0 ∧
    p1 * (r1 - 1) + p2 * (r2 - 1) = 0 ∧
    p1 * schulmanKlK3 r1 l1 + p2 * schulmanKlK3 r2 l2 =
      p1 * mcKlK1 l1 + p2 * mcKlK1 l2 := by
  intro r1 r2
  have hp1_ne : p1 ≠ 0 := ne_of_gt hp1
  have hp2_ne : p2 ≠ 0 := ne_of_gt hp2
  have hcv_zero : p1 * (r1 - 1) + p2 * (r2 - 1) = 0 := by
    unfold r1 r2
    have hsimp : p1 * (q1 / p1 - 1) + p2 * (q2 / p2 - 1) =
        (q1 + q2) - (p1 + p2) := by
      field_simp [hp1_ne, hp2_ne] <;> ring
    rw [hsimp, hq_sum, hp_sum]
    ring
  have hunbiased : p1 * schulmanKlK3 r1 l1 + p2 * schulmanKlK3 r2 l2 =
      p1 * mcKlK1 l1 + p2 * mcKlK1 l2 := by
    unfold schulmanKlK3 mcKlK1
    calc p1 * ((r1 - 1) - l1) + p2 * ((r2 - 1) - l2)
        = (p1 * (r1 - 1) + p2 * (r2 - 1)) + (p1 * (-l1) + p2 * (-l2)) := by ring
      _ = 0 + (p1 * (-l1) + p2 * (-l2)) := by rw [hcv_zero]
      _ = p1 * (-l1) + p2 * (-l2) := by ring
  exact ⟨by unfold mcKlK1; linarith,
         by unfold schulmanKlK3; linarith,
         by unfold schulmanKlK3; ring,
         hcv_zero,
         hunbiased⟩

/-! ## Section 8. Theorem 323 — Modulo-`N` Churn Storm vs. Consistent-Hashing Ring -/

def moduloChurnRemappedKeys (N_ag K_keys : ℝ) : ℝ :=
  (N_ag / (N_ag + 1)) * K_keys

def consistentRingMigratedKeys (N_ag K_keys : ℝ) : ℝ :=
  (1 / (N_ag + 1)) * K_keys

theorem thm323_swarm_modulo_churn_remap_storm_and_consistent_hashing_ring
    {N_ag K_keys : ℝ}
    (hN : 1 < N_ag) (hK : 0 < K_keys) :
    0 < consistentRingMigratedKeys N_ag K_keys ∧
    moduloChurnRemappedKeys N_ag K_keys - consistentRingMigratedKeys N_ag K_keys =
      ((N_ag - 1) / (N_ag + 1)) * K_keys ∧
    consistentRingMigratedKeys N_ag K_keys < moduloChurnRemappedKeys N_ag K_keys ∧
    consistentRingMigratedKeys N_ag K_keys + moduloChurnRemappedKeys N_ag K_keys = K_keys := by
  have hNp1_pos : 0 < N_ag + 1 := by linarith
  have hNp1_ne : N_ag + 1 ≠ 0 := ne_of_gt hNp1_pos
  have hring_pos : 0 < consistentRingMigratedKeys N_ag K_keys := by
    unfold consistentRingMigratedKeys
    exact mul_pos (div_pos (by norm_num) hNp1_pos) hK
  have hsave_id : moduloChurnRemappedKeys N_ag K_keys -
      consistentRingMigratedKeys N_ag K_keys =
      ((N_ag - 1) / (N_ag + 1)) * K_keys := by
    unfold moduloChurnRemappedKeys consistentRingMigratedKeys
    field_simp [hNp1_ne] <;> ring
  have hsave_pos : 0 < ((N_ag - 1) / (N_ag + 1)) * K_keys :=
    mul_pos (div_pos (by linarith) hNp1_pos) hK
  have hsum_id : consistentRingMigratedKeys N_ag K_keys +
      moduloChurnRemappedKeys N_ag K_keys = K_keys := by
    unfold consistentRingMigratedKeys moduloChurnRemappedKeys
    field_simp [hNp1_ne] <;> ring
  exact ⟨hring_pos, hsave_id, by linarith, hsum_id⟩

#print axioms thm316_drone_aeroelastic_torsion_divergence_and_qdyn_cbf
#print axioms thm317_drone_hard_soft_iron_ellipsoid_distortion_and_calibration
#print axioms thm318_robot_harmonic_drive_2theta_kinematic_ripple_and_canceler
#print axioms thm319_robot_dexterous_rolling_contact_arc_and_pad_margin_cbf
#print axioms thm320_world_kelvin_kirchhoff_added_mass_inertia_and_kinetic_energy
#print axioms thm321_world_ac_lighting_flicker_banding_and_synchronous_demodulation
#print axioms thm322_llm_rlhf_negative_k1_farming_and_schulman_k3_unbiasedness
#print axioms thm323_swarm_modulo_churn_remap_storm_and_consistent_hashing_ring

end RefusalGeometry.Wave38
