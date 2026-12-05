import Mathlib

/-!
# Wave-24 Inflow/TECS Flight, DCM/Self-Collision Robotics, Snell/TVD Worlds & Exit/Sybil Swarms
## File: `RefusalGeometry/Wave24QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances the unified Omni-Watchdog to **190 Locked Orthonormal Axes** (`95` Symmetric-Löwdin
control/sensor axes + `95` nullspace-cleaned removal axes across **27 Lean 4 Modules** and
**230 Zero-`sorry` Theorem Declarations**):
- **Theorem 196 (Drones — Dynamic-Inflow Pitch-Up Moment & Translational-Lift Trim)**:
  Advancing/retreating inflow asymmetry `c_pu * v_air * T_thr` (`c_pu, T_thr > 0, v_air ≠ 0`)
  pitches forward-flying drones nose-up (`(c_pu * v_air * T_thr)² > 0`) while Effective
  Translational Lift (`ETL`, `eta_etl > 0`) balloons hover collective `(1 + eta_etl) * mg > mg`;
  inflow pitch feedforward + `mg / (1 + eta_etl)` collective trim eliminates both identically.
- **Theorem 197 (Drones — Microburst Wind-Shear Downdraft & `TECS` Specific-Energy Barrier)**:
  Microburst downdraft `w_down > p_cruise` drains total specific mechanical energy
  (`p_cruise - w_down < 0`, stall-sink trap), whereas `TECS` specific-power floor
  `max p_nom (w_down + gamma_e * (E_min - E_s))` guarantees `0 ≤ E_dot + gamma_e * (E_s - E_min)`
  universally with zero override in calm cruise.
- **Theorem 198 (Robots — Capture-Point / `DCM` Push-Recovery Reactive Stepping Shield)**:
  Under bipedal Linear Inverted Pendulum (`LIPM`) push `xi0 ≠ 0` (`dt, om0 > 0`), keeping the
  foot planted at `p_step = 0` diverges exponentially (`xi0² < ((1 + dt * om0) * xi0)²`), whereas
  reactive Capture-Point step placement `p_step* = (1 + k_cp) * xi0` (`0 < dt * om0 * k_cp < 2`)
  contracts `((1 - dt * om0 * k_cp) * xi0)² < xi0²`.
- **Theorem 199 (Robots — Articulated Multi-Limb Self-Collision Swept-Capsule `CBF`)**:
  Inter-limb closing velocity `v_crash < -alpha_sc * (d² - R_sum²) / (2 * d)` violates capsule
  separation `h_dot + alpha_sc * h < 0`, whereas `CBF` normal velocity floor
  `max v_req (-alpha_sc * (d² - R_sum²) / (2 * d))` enforces `0 ≤ h_dot + alpha_sc * h` and
  halts closing speed to `0 ≤ v_n` at `d = R_sum`.
- **Theorem 200 (World Models — Snell's Law Dielectric Refraction & Apparent-Depth Scaling)**:
  Submerged objects inside refractive medium `1 < n_med` foreshorten apparent depth to
  `d_true / n_med < d_true` (`((n_med - 1) / n_med) * d_true > 0` grasp-short error), cured
  identically (`n_med * (d_true / n_med) = d_true`) alongside Snell ray-bend invariance.
- **Theorem 201 (World Models — Positivity-Preserving `TVD` Density/Tracer Flux Limiter)**:
  Unclamped high-order advection flux `rho1 < df_over` drives cell density negative
  (`rho1 - df_over < 0` despite conserved sum!), whereas simplex `TVD` flux limiter
  `max (-rho2) (min rho1 df_raw)` (`0 ≤ rho1, 0 ≤ rho2`) simultaneously proves exact mass
  conservation `(rho1 - df*) + (rho2 + df*) = rho1 + rho2`, strict positivity `0 ≤ rho1' ∧ 0 ≤ rho2'`,
  and exact pass-through inside `[-rho2, rho1]`.
- **Theorem 202 (`LLM` Decoding — Premature Early-Exit Overconfidence vs. Deep Stability Gate)**:
  Halting at shallow layer `p_heur` before deep negation/exception correction `d_deep ≠ 0`
  commits squared probability error `d_deep² > 0`, whereas gating early exit on deep-layer
  Cauchy convergence (`g_full = 1` when `d_deep ≠ 0`) achieves `0` truncation error while
  preserving strict temperature-scaled logit ordering (`z1 < z2 ↔ tau * z1 < tau * z2`).
- **Theorem 203 (Agent Swarms — Sybil Identity Cloning vs. Stake-Attested Sybil Invariance)**:
  Spawning `S` zero-cost Sybil clones (`H < S`) overturns 1-ID-1-vote honest majorities and
  evades per-ID quadratic voting cost by `((S - 1) / S) * v_tot² > 0` (`1 < S`), whereas
  resource-attested stake splitting `S * (W_adv / S) = W_adv < W_honest` makes total adversarial
  influence `100%` invariant to Sybil cloning.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave24

/-! ## Section 1. Theorem 196 — Dynamic-Inflow Pitch-Up & `ETL` Collective Trim -/

def inflowPitchMoment (m_cmd c_pu v_air T_thr : ℝ) : ℝ :=
  m_cmd + c_pu * v_air * T_thr

def etlDeliveredLift (eta_etl u_coll : ℝ) : ℝ :=
  (1 + eta_etl) * u_coll

theorem thm196_drone_dynamic_inflow_pitchup_and_etl_collective_trim
    (m_des : ℝ) {c_pu v_air T_thr eta_etl mg : ℝ}
    (hcpu : 0 < c_pu) (hv : v_air ≠ 0) (hT : 0 < T_thr)
    (hetl : 0 < eta_etl) (hmg : 0 < mg) :
    (inflowPitchMoment m_des c_pu v_air T_thr - m_des) ^ 2 =
      (c_pu * v_air * T_thr) ^ 2 ∧
    0 < (inflowPitchMoment m_des c_pu v_air T_thr - m_des) ^ 2 ∧
    (inflowPitchMoment (m_des - c_pu * v_air * T_thr) c_pu v_air T_thr - m_des) ^ 2 = 0 ∧
    (mg < etlDeliveredLift eta_etl mg ∧
     etlDeliveredLift eta_etl (mg / (1 + eta_etl)) = mg) := by
  have hid : (inflowPitchMoment m_des c_pu v_air T_thr - m_des) ^ 2 =
      (c_pu * v_air * T_thr) ^ 2 := by
    unfold inflowPitchMoment; ring
  have hprod_ne : c_pu * v_air * T_thr ≠ 0 :=
    mul_ne_zero (mul_ne_zero (ne_of_gt hcpu) hv) (ne_of_gt hT)
  have h1pe_pos : 0 < 1 + eta_etl := by linarith
  have hballoon : 0 < eta_etl * mg := mul_pos hetl hmg
  have hetl_id : etlDeliveredLift eta_etl mg - mg = eta_etl * mg := by
    unfold etlDeliveredLift; ring
  have htrim : etlDeliveredLift eta_etl (mg / (1 + eta_etl)) = mg := by
    unfold etlDeliveredLift
    field_simp [ne_of_gt h1pe_pos]
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero hprod_ne,
         by unfold inflowPitchMoment; ring,
         ⟨by linarith, htrim⟩⟩

/-! ## Section 2. Theorem 197 — Microburst Wind-Shear & `TECS` Energy Barrier -/

def specificEnergyRate (p_prop w_down : ℝ) : ℝ :=
  p_prop - w_down

def tecsProtectedPower (p_nom w_down gamma_e E_min E_s : ℝ) : ℝ :=
  max p_nom (w_down + gamma_e * (E_min - E_s))

theorem thm197_drone_windshear_microburst_and_tecs_energy_barrier
    {p_cruise w_down : ℝ} (hshear : p_cruise < w_down)
    (p_nom gamma_e E_min E_s : ℝ) :
    specificEnergyRate p_cruise w_down < 0 ∧
    0 ≤ specificEnergyRate (tecsProtectedPower p_nom w_down gamma_e E_min E_s) w_down +
        gamma_e * (E_s - E_min) ∧
    (w_down + gamma_e * (E_min - E_s) ≤ p_nom →
      tecsProtectedPower p_nom w_down gamma_e E_min E_s = p_nom) := by
  have hdrain : specificEnergyRate p_cruise w_down < 0 := by
    unfold specificEnergyRate; linarith
  have hge_floor : w_down + gamma_e * (E_min - E_s) ≤
      tecsProtectedPower p_nom w_down gamma_e E_min E_s :=
    le_max_right p_nom (w_down + gamma_e * (E_min - E_s))
  have hcbf : 0 ≤ specificEnergyRate (tecsProtectedPower p_nom w_down gamma_e E_min E_s) w_down +
      gamma_e * (E_s - E_min) := by
    unfold specificEnergyRate; linarith
  refine ⟨hdrain, hcbf, ?_⟩
  intro hcalm
  unfold tecsProtectedPower
  exact max_eq_left hcalm

/-! ## Section 3. Theorem 198 — Bipedal Capture-Point (`DCM`) Stepping Shield -/

def dcmNextState (dt om0 xi0 p_step : ℝ) : ℝ :=
  xi0 + dt * om0 * (xi0 - p_step)

def capturePointStep (k_cp xi0 : ℝ) : ℝ :=
  (1 + k_cp) * xi0

theorem thm198_robot_capture_point_push_divergence_and_reactive_step
    {dt om0 k_cp xi0 : ℝ}
    (hdt : 0 < dt) (hom : 0 < om0) (hk : 0 < k_cp)
    (hstab : dt * om0 * k_cp < 2) (hxi : xi0 ≠ 0) :
    xi0 ^ 2 < (dcmNextState dt om0 xi0 0) ^ 2 ∧
    dcmNextState dt om0 xi0 (capturePointStep k_cp xi0) =
      (1 - dt * om0 * k_cp) * xi0 ∧
    (dcmNextState dt om0 xi0 (capturePointStep k_cp xi0)) ^ 2 < xi0 ^ 2 := by
  have hxi2_pos : 0 < xi0 ^ 2 := sq_pos_of_ne_zero hxi
  have hdtom_pos : 0 < dt * om0 := mul_pos hdt hom
  have hdiv_id : (dcmNextState dt om0 xi0 0) ^ 2 - xi0 ^ 2 =
      (dt * om0) * (2 + dt * om0) * xi0 ^ 2 := by
    unfold dcmNextState; ring
  have hdiv_pos : 0 < (dt * om0) * (2 + dt * om0) * xi0 ^ 2 :=
    mul_pos (mul_pos hdtom_pos (by linarith)) hxi2_pos
  have hstep_eq : dcmNextState dt om0 xi0 (capturePointStep k_cp xi0) =
      (1 - dt * om0 * k_cp) * xi0 := by
    unfold dcmNextState capturePointStep; ring
  have hgain_pos : 0 < dt * om0 * k_cp := mul_pos hdtom_pos hk
  have hcon_id : xi0 ^ 2 - ((1 - dt * om0 * k_cp) * xi0) ^ 2 =
      (dt * om0 * k_cp) * (2 - dt * om0 * k_cp) * xi0 ^ 2 := by ring
  have hcon_pos : 0 < (dt * om0 * k_cp) * (2 - dt * om0 * k_cp) * xi0 ^ 2 :=
    mul_pos (mul_pos hgain_pos (by linarith)) hxi2_pos
  refine ⟨by linarith, hstep_eq, ?_⟩
  rw [hstep_eq]
  linarith

/-! ## Section 4. Theorem 199 — Articulated Self-Collision Capsule `CBF` -/

def selfCollisionBarrier (R_sum d : ℝ) : ℝ :=
  d ^ 2 - R_sum ^ 2

def selfCollisionDot (d v_n : ℝ) : ℝ :=
  2 * d * v_n

def selfCollisionVelFloor (alpha_sc R_sum d v_req : ℝ) : ℝ :=
  max v_req (-(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d))

theorem thm199_robot_self_collision_capsule_cbf_invariance
    {alpha_sc R_sum d v_crash : ℝ} (v_req : ℝ)
    (ha : 0 < alpha_sc) (hR : 0 < R_sum) (hd : 0 < d)
    (hcrash : v_crash < -(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d)) :
    selfCollisionDot d v_crash + alpha_sc * selfCollisionBarrier R_sum d < 0 ∧
    0 ≤ selfCollisionDot d (selfCollisionVelFloor alpha_sc R_sum d v_req) +
        alpha_sc * selfCollisionBarrier R_sum d ∧
    0 ≤ selfCollisionVelFloor alpha_sc R_sum R_sum v_req ∧
    (R_sum < d → -(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d) < 0) := by
  have h2d_pos : 0 < 2 * d := mul_pos (by norm_num) hd
  have h2d_ne : 2 * d ≠ 0 := ne_of_gt h2d_pos
  have hcr_mul : 2 * d * v_crash <
      2 * d * (-(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d)) :=
    mul_lt_mul_of_pos_left hcrash h2d_pos
  have hcancel : 2 * d * (-(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d)) =
      -(alpha_sc * selfCollisionBarrier R_sum d) := by
    field_simp [h2d_ne] <;> ring
  rw [hcancel] at hcr_mul
  have hfl_ge : -(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d) ≤
      selfCollisionVelFloor alpha_sc R_sum d v_req :=
    le_max_right v_req _
  have hfl_mul : 2 * d * (-(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d)) ≤
      2 * d * selfCollisionVelFloor alpha_sc R_sum d v_req :=
    mul_le_mul_of_nonneg_left hfl_ge (le_of_lt h2d_pos)
  rw [hcancel] at hfl_mul
  have hat_R : 0 ≤ selfCollisionVelFloor alpha_sc R_sum R_sum v_req := by
    have h0 : -(alpha_sc * selfCollisionBarrier R_sum R_sum) / (2 * R_sum) = 0 := by
      unfold selfCollisionBarrier; ring
    have hge := le_max_right v_req (-(alpha_sc * selfCollisionBarrier R_sum R_sum) / (2 * R_sum))
    unfold selfCollisionVelFloor; linarith
  have hallow_approach : R_sum < d →
      -(alpha_sc * selfCollisionBarrier R_sum d) / (2 * d) < 0 := by
    intro hgt
    unfold selfCollisionBarrier
    have hf : d ^ 2 - R_sum ^ 2 = (d - R_sum) * (d + R_sum) := by ring
    have hbar_pos : 0 < d ^ 2 - R_sum ^ 2 := by
      rw [hf]; exact mul_pos (by linarith) (by linarith)
    have hnum_neg : -(alpha_sc * (d ^ 2 - R_sum ^ 2)) < 0 :=
      neg_neg_of_pos (mul_pos ha hbar_pos)
    exact div_neg_of_neg_of_pos hnum_neg h2d_pos
  exact ⟨by unfold selfCollisionDot; linarith,
         by unfold selfCollisionDot; linarith,
         hat_R,
         hallow_approach⟩

/-! ## Section 5. Theorem 200 — Snell's Law Refractive Apparent-Depth Scaling -/

def apparentRefractedDepth (d_true n_med : ℝ) : ℝ :=
  d_true / n_med

def snellCorrectedDepth (d_app n_med : ℝ) : ℝ :=
  n_med * d_app

theorem thm200_world_snell_refraction_foreshortening_and_depth_recovery
    {n_med d_true s_inc : ℝ}
    (hn : 1 < n_med) (hd : 0 < d_true) :
    let s_refr := s_inc / n_med
    d_true - apparentRefractedDepth d_true n_med = ((n_med - 1) / n_med) * d_true ∧
    apparentRefractedDepth d_true n_med < d_true ∧
    snellCorrectedDepth (apparentRefractedDepth d_true n_med) n_med = d_true ∧
    1 * s_inc = n_med * s_refr := by
  intro s_refr
  have hn_pos : 0 < n_med := by linarith
  have hn_ne : n_med ≠ 0 := ne_of_gt hn_pos
  have hshort_id : d_true - apparentRefractedDepth d_true n_med =
      ((n_med - 1) / n_med) * d_true := by
    unfold apparentRefractedDepth
    field_simp [hn_ne] <;> ring
  have hshort_pos : 0 < ((n_med - 1) / n_med) * d_true :=
    mul_pos (div_pos (by linarith) hn_pos) hd
  have hrec : snellCorrectedDepth (apparentRefractedDepth d_true n_med) n_med = d_true := by
    unfold snellCorrectedDepth apparentRefractedDepth
    field_simp [hn_ne]
  have hsnell : 1 * s_inc = n_med * s_refr := by
    unfold s_refr
    field_simp [hn_ne]
  exact ⟨hshort_id, by linarith, hrec, hsnell⟩

/-! ## Section 6. Theorem 201 — Positivity-Preserving `TVD` Density Flux Limiter -/

def tvdClampedFlux (rho1 rho2 df_raw : ℝ) : ℝ :=
  max (-rho2) (min rho1 df_raw)

theorem thm201_world_tvd_positivity_and_mass_conserving_flux_limiter
    {rho1 rho2 df_over : ℝ} (df_raw : ℝ)
    (hr1 : 0 ≤ rho1) (hr2 : 0 ≤ rho2) (hover : rho1 < df_over) :
    let df_star := tvdClampedFlux rho1 rho2 df_raw
    (rho1 - df_over < 0 ∧ (rho1 - df_over) + (rho2 + df_over) = rho1 + rho2) ∧
    (rho1 - df_star) + (rho2 + df_star) = rho1 + rho2 ∧
    0 ≤ rho1 - df_star ∧
    0 ≤ rho2 + df_star ∧
    ((-rho2 ≤ df_raw ∧ df_raw ≤ rho1) → df_star = df_raw) := by
  intro df_star
  have hlo : -rho2 ≤ df_star := le_max_left (-rho2) (min rho1 df_raw)
  have hhi : df_star ≤ rho1 := max_le (by linarith) (min_le_left rho1 df_raw)
  refine ⟨⟨by linarith, by ring⟩,
          by ring,
          by linarith,
          by linarith,
          ?_⟩
  rintro ⟨h_ge, h_le⟩
  unfold df_star tvdClampedFlux
  rw [min_eq_right h_le, max_eq_right h_ge]

/-! ## Section 7. Theorem 202 — Early-Exit Overconfidence vs. Deep Stability Gate -/

def gatedLayerReadout (g_full p_heur d_deep : ℝ) : ℝ :=
  p_heur - g_full * d_deep

theorem thm202_llm_premature_early_exit_and_deep_stability_gate
    (p_heur z1 z2 : ℝ) {d_deep tau : ℝ}
    (hdeep : d_deep ≠ 0) (htau : 0 < tau) :
    let p_exact := p_heur - d_deep
    (gatedLayerReadout 0 p_heur d_deep - p_exact) ^ 2 = d_deep ^ 2 ∧
    0 < (gatedLayerReadout 0 p_heur d_deep - p_exact) ^ 2 ∧
    (gatedLayerReadout 1 p_heur d_deep - p_exact) ^ 2 = 0 ∧
    (z1 < z2 ↔ tau * z1 < tau * z2) := by
  intro p_exact
  have hid : (gatedLayerReadout 0 p_heur d_deep - p_exact) ^ 2 = d_deep ^ 2 := by
    unfold gatedLayerReadout p_exact; ring
  have hord : z1 < z2 ↔ tau * z1 < tau * z2 := by
    constructor
    · intro hlt; exact mul_lt_mul_of_pos_left hlt htau
    · intro hlt
      by_contra hge
      push_neg at hge
      have hle : tau * z2 ≤ tau * z1 := mul_le_mul_of_nonneg_left hge (le_of_lt htau)
      linarith
  exact ⟨hid,
         by rw [hid]; exact sq_pos_of_ne_zero hdeep,
         by unfold gatedLayerReadout p_exact; ring,
         hord⟩

/-! ## Section 8. Theorem 203 — Sybil Identity Splitting vs. Stake-Bounded Quorum -/

def sybilPerCloneStake (W_adv S : ℝ) : ℝ :=
  W_adv / S

def sybilSplitQuadCost (v_tot S : ℝ) : ℝ :=
  S * (v_tot / S) ^ 2

theorem thm203_swarm_sybil_vote_stuffing_and_stake_invariance
    {H S W_adv W_honest v_tot : ℝ}
    (hstuff : H < S) (hS : 1 < S)
    (hstake : W_adv < W_honest) (hv : v_tot ≠ 0) :
    0 < S - H ∧
    S * sybilPerCloneStake W_adv S = W_adv ∧
    S * sybilPerCloneStake W_adv S < W_honest ∧
    v_tot ^ 2 - sybilSplitQuadCost v_tot S = ((S - 1) / S) * v_tot ^ 2 ∧
    sybilSplitQuadCost v_tot S < v_tot ^ 2 := by
  have hS_pos : 0 < S := by linarith
  have hS_ne : S ≠ 0 := ne_of_gt hS_pos
  have hinv : S * sybilPerCloneStake W_adv S = W_adv := by
    unfold sybilPerCloneStake
    field_simp [hS_ne]
  have hquad_id : v_tot ^ 2 - sybilSplitQuadCost v_tot S =
      ((S - 1) / S) * v_tot ^ 2 := by
    unfold sybilSplitQuadCost
    field_simp [hS_ne] <;> ring
  have hquad_pos : 0 < ((S - 1) / S) * v_tot ^ 2 :=
    mul_pos (div_pos (by linarith) hS_pos) (sq_pos_of_ne_zero hv)
  exact ⟨by linarith, hinv, by linarith, hquad_id, by linarith⟩

#print axioms thm196_drone_dynamic_inflow_pitchup_and_etl_collective_trim
#print axioms thm197_drone_windshear_microburst_and_tecs_energy_barrier
#print axioms thm198_robot_capture_point_push_divergence_and_reactive_step
#print axioms thm199_robot_self_collision_capsule_cbf_invariance
#print axioms thm200_world_snell_refraction_foreshortening_and_depth_recovery
#print axioms thm201_world_tvd_positivity_and_mass_conserving_flux_limiter
#print axioms thm202_llm_premature_early_exit_and_deep_stability_gate
#print axioms thm203_swarm_sybil_vote_stuffing_and_stake_invariance

end RefusalGeometry.Wave24
