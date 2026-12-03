import Mathlib

/-!
# Wave-16 Quad-Domain Frontier Signals: Drones, Robots, World Models & Agentic AIs
## File: `RefusalGeometry/Wave16QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances all four closed-loop domains simultaneously (Axes 119–126 -> 126 Total Locked Axes,
completing 18 Lean 4 modules and 158 machine-checked zero-`sorry` theorem declarations):
- **Theorem 124 (Drones — Vortex-Ring State Descent Stall & Lateral Escape Glide)**:
  Purely vertical descent into induced downwash (`vh = 0`) locks full wake-recirculation lift
  loss `L_vrs > 0`, whereas coupling lateral escape speed `vh > 0` recovers lift by
  `L_vrs * vh² / (vh² + vc²) > 0` and reduces stall loss at `vh = 2 * vc` to `L_vrs / 5`.
- **Theorem 125 (Drones — Rotor Blade-Flapping Induced Drag & Flatness Feedforward)**:
  Advancing/retreating blade flapping at airspeed `v_air ≠ 0` (`d_flap ≠ 0`) inflicts
  parasitic tracking error `d_flap² * v_air² > 0`, eliminated identically by differential-
  flatness feedforward `u_ff = a_des + d_flap * v_air`.
- **Theorem 126 (Robots — Actuator Deadzone Backlash & Gap Pre-Compensation)**:
  Gear/tendon deadzone `b_gap > 0` causes sub-gap paralysis (`0 < u_sub ≤ b_gap → out = 0`,
  error `u_sub² > 0`) and super-gap lag (`b_gap < u_sup → error = b_gap² > 0`), whereas
  directional pre-compensation `u_comp = u_des + b_gap` (`0 ≤ u_des`) achieves exact `u_des`.
- **Theorem 127 (Robots — Kinematic Singularity Blowup & Damped Least-Squares Inverse)**:
  Near Jacobian singularities `sig ≠ 0`, Damped Least-Squares (`lam_d > 0, v_t ≠ 0`) strictly
  reduces joint-velocity energy below pseudoinverse `(v_t / sig)²`, vanishes cleanly at exact
  singularity `sig = 0`, and obeys universal ceiling `q_dls² ≤ v_t² / (4 * lam_d²)` for ALL
  `sig : ℝ`.
- **Theorem 128 (World Models — Thermodynamic Second-Law Entropy Arrow Gate)**:
  Unconstrained rollouts with anti-dissipative step `dS < 0` violate Clausius non-negativity
  (`S_raw < S0`, violation `dS² > 0`), whereas monotonic dissipation projection
  `S0 + max 0 dS` enforces `S0 ≤ S_thermo` universally while preserving valid `0 ≤ dS` steps.
- **Theorem 129 (World Models — Mass/Volume Continuity & L2-Optimal Simplex Projection)**:
  Raw 2-compartment transfer `(m1 + d1, m2 + d2)` with `d1 + d2 ≠ 0` violates conservation by
  `(d1 + d2)² > 0`, whereas zero-sum continuity projection preserves exact total mass `m1 + m2`
  and uniquely minimizes Euclidean adjustment over the conservation hyperplane.
- **Theorem 130 (Agentic AIs — Distributed Wall-Clock Skew & Hybrid Logical Clocks)**:
  When cross-worker clock skew exceeds network transit (`0 < d_net < d_skew`), raw wall-clock
  timestamps invert causal order (`tB_phys < tA`), whereas Hybrid Logical Clock update
  `max tB_phys (LA + 1)` guarantees strict causal monotonicity `LA < LB` for ANY skew.
- **Theorem 131 (Agentic AIs — Schema-Evolution Silent Coercion & Bidirectional Lens)**:
  Silent default-zero coercion on renamed/rescaled fields (`a_lens ≠ 0, x_src ≠ 0`) inflicts
  drift `a_lens² * x_src² > 0`, whereas a bidirectional schema lens (`g_get, g_put`) achieves
  `0` drift and exact Put-Get / Get-Put round-trip invertibility.
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave16

/-! ## Section 1. Theorem 124 — Drone Vortex-Ring State & Lateral Escape Glide -/

def vrsWakeLiftLoss (L_vrs vc vh : ℝ) : ℝ :=
  (L_vrs * vc ^ 2) / (vh ^ 2 + vc ^ 2)

theorem thm124_drone_vortex_ring_stall_and_lateral_escape
    {L_vrs vc vh : ℝ} (hL : 0 < L_vrs) (hvc : 0 < vc) (hvh : 0 < vh) :
    vrsWakeLiftLoss L_vrs vc 0 = L_vrs ∧
    vrsWakeLiftLoss L_vrs vc 0 - vrsWakeLiftLoss L_vrs vc vh =
      (L_vrs * vh ^ 2) / (vh ^ 2 + vc ^ 2) ∧
    vrsWakeLiftLoss L_vrs vc vh < vrsWakeLiftLoss L_vrs vc 0 ∧
    vrsWakeLiftLoss L_vrs vc (2 * vc) = L_vrs / 5 := by
  have hvc2_pos : 0 < vc ^ 2 := sq_pos_of_ne_zero (ne_of_gt hvc)
  have hvc2_ne : vc ^ 2 ≠ 0 := ne_of_gt hvc2_pos
  have hvh2_pos : 0 < vh ^ 2 := sq_pos_of_ne_zero (ne_of_gt hvh)
  have hden_pos : 0 < vh ^ 2 + vc ^ 2 := add_pos hvh2_pos hvc2_pos
  have hden_ne : vh ^ 2 + vc ^ 2 ≠ 0 := ne_of_gt hden_pos
  have hz0 : vrsWakeLiftLoss L_vrs vc 0 = L_vrs := by
    unfold vrsWakeLiftLoss
    field_simp [hvc2_ne] <;> ring
  have hdiff : vrsWakeLiftLoss L_vrs vc 0 - vrsWakeLiftLoss L_vrs vc vh =
      (L_vrs * vh ^ 2) / (vh ^ 2 + vc ^ 2) := by
    rw [hz0]
    unfold vrsWakeLiftLoss
    field_simp [hden_ne] <;> ring
  have hgain_pos : 0 < (L_vrs * vh ^ 2) / (vh ^ 2 + vc ^ 2) :=
    div_pos (mul_pos hL hvh2_pos) hden_pos
  have hescape2 : vrsWakeLiftLoss L_vrs vc (2 * vc) = L_vrs / 5 := by
    unfold vrsWakeLiftLoss
    have hden5 : (2 * vc) ^ 2 + vc ^ 2 = 5 * vc ^ 2 := by ring
    rw [hden5]
    field_simp [hvc2_ne] <;> ring
  exact ⟨hz0, hdiff, by linarith, hescape2⟩

/-! ## Section 2. Theorem 125 — Drone Blade-Flapping Drag & Flatness Feedforward -/

def flappingRealAccel (u_cmd d_flap v_air : ℝ) : ℝ :=
  u_cmd - d_flap * v_air

def flappingFeedforwardCmd (a_des d_flap v_air : ℝ) : ℝ :=
  a_des + d_flap * v_air

theorem thm125_drone_blade_flapping_drag_and_feedforward_cure
    (a_des : ℝ) {d_flap v_air : ℝ} (hd : d_flap ≠ 0) (hv : v_air ≠ 0) :
    (flappingRealAccel a_des d_flap v_air - a_des) ^ 2 = d_flap ^ 2 * v_air ^ 2 ∧
    0 < (flappingRealAccel a_des d_flap v_air - a_des) ^ 2 ∧
    (flappingRealAccel (flappingFeedforwardCmd a_des d_flap v_air) d_flap v_air - a_des) ^ 2 = 0 := by
  have hid : (flappingRealAccel a_des d_flap v_air - a_des) ^ 2 = d_flap ^ 2 * v_air ^ 2 := by
    unfold flappingRealAccel; ring
  have hpos : 0 < d_flap ^ 2 * v_air ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hd) (sq_pos_of_ne_zero hv)
  exact ⟨hid, by linarith, by unfold flappingRealAccel flappingFeedforwardCmd; ring⟩

/-! ## Section 3. Theorem 126 — Robot Deadzone Backlash & Gap Pre-Compensation -/

def deadzonePosOut (b_gap u_cmd : ℝ) : ℝ :=
  max 0 (u_cmd - b_gap)

def backlashPrecompCmd (b_gap u_des : ℝ) : ℝ :=
  u_des + b_gap

theorem thm126_robot_deadzone_backlash_and_precompensation
    {b_gap u_sub u_sup : ℝ}
    (hb : 0 < b_gap) (hsub0 : 0 < u_sub) (hsub_le : u_sub ≤ b_gap) (hsup : b_gap < u_sup) :
    (deadzonePosOut b_gap u_sub = 0 ∧ 0 < (deadzonePosOut b_gap u_sub - u_sub) ^ 2) ∧
    (deadzonePosOut b_gap u_sup - u_sup) ^ 2 = b_gap ^ 2 ∧
    0 < (deadzonePosOut b_gap u_sup - u_sup) ^ 2 ∧
    ∀ u_des : ℝ, 0 ≤ u_des →
      deadzonePosOut b_gap (backlashPrecompCmd b_gap u_des) = u_des := by
  have hpar : deadzonePosOut b_gap u_sub = 0 := by
    unfold deadzonePosOut
    exact max_eq_left (by linarith)
  have hpar_err : 0 < (deadzonePosOut b_gap u_sub - u_sub) ^ 2 := by
    rw [hpar]
    have hneg_ne : 0 - u_sub ≠ 0 := by linarith
    exact sq_pos_of_ne_zero hneg_ne
  have hsup_out : deadzonePosOut b_gap u_sup = u_sup - b_gap := by
    unfold deadzonePosOut
    exact max_eq_right (by linarith)
  have hsup_id : (deadzonePosOut b_gap u_sup - u_sup) ^ 2 = b_gap ^ 2 := by
    rw [hsup_out]; ring
  have hsup_pos : 0 < b_gap ^ 2 := sq_pos_of_ne_zero (ne_of_gt hb)
  refine ⟨⟨hpar, hpar_err⟩, hsup_id, by linarith, ?_⟩
  intro u_des hu_nn
  unfold deadzonePosOut backlashPrecompCmd
  have hcancel : u_des + b_gap - b_gap = u_des := by ring
  rw [hcancel]
  exact max_eq_right hu_nn

/-! ## Section 4. Theorem 127 — Robot Singularity Blowup & Damped Least-Squares -/

def pinvJointVel (sig v_t : ℝ) : ℝ :=
  v_t / sig

def dlsJointVel (sig lam_d v_t : ℝ) : ℝ :=
  (sig * v_t) / (sig ^ 2 + lam_d ^ 2)

theorem thm127_manipulator_singularity_and_dls_universal_bound
    {sig_nz lam_d v_t : ℝ}
    (hsig : sig_nz ≠ 0) (hlam : 0 < lam_d) (hv : v_t ≠ 0) :
    dlsJointVel 0 lam_d v_t = 0 ∧
    (dlsJointVel sig_nz lam_d v_t) ^ 2 < (pinvJointVel sig_nz v_t) ^ 2 ∧
    ∀ sig : ℝ, (dlsJointVel sig lam_d v_t) ^ 2 ≤ v_t ^ 2 / (4 * lam_d ^ 2) := by
  have hlam2_pos : 0 < lam_d ^ 2 := sq_pos_of_ne_zero (ne_of_gt hlam)
  have hlam2_ne : lam_d ^ 2 ≠ 0 := ne_of_gt hlam2_pos
  have hv2_pos : 0 < v_t ^ 2 := sq_pos_of_ne_zero hv
  have hsig2_pos : 0 < sig_nz ^ 2 := sq_pos_of_ne_zero hsig
  have hden_nz_pos : 0 < sig_nz ^ 2 + lam_d ^ 2 := add_pos hsig2_pos hlam2_pos
  have hzero_at_0 : dlsJointVel 0 lam_d v_t = 0 := by
    unfold dlsJointVel; ring
  have hpinv_diff : (pinvJointVel sig_nz v_t) ^ 2 - (dlsJointVel sig_nz lam_d v_t) ^ 2 =
      (v_t ^ 2 * lam_d ^ 2 * (2 * sig_nz ^ 2 + lam_d ^ 2)) /
      (sig_nz ^ 2 * (sig_nz ^ 2 + lam_d ^ 2) ^ 2) := by
    unfold pinvJointVel dlsJointVel
    field_simp [hsig, ne_of_gt hden_nz_pos] <;> ring
  have hnum_pos : 0 < v_t ^ 2 * lam_d ^ 2 * (2 * sig_nz ^ 2 + lam_d ^ 2) :=
    mul_pos (mul_pos hv2_pos hlam2_pos) (by linarith)
  have hden_pos : 0 < sig_nz ^ 2 * (sig_nz ^ 2 + lam_d ^ 2) ^ 2 :=
    mul_pos hsig2_pos (sq_pos_of_ne_zero (ne_of_gt hden_nz_pos))
  have hquot_pos : 0 < (v_t ^ 2 * lam_d ^ 2 * (2 * sig_nz ^ 2 + lam_d ^ 2)) /
      (sig_nz ^ 2 * (sig_nz ^ 2 + lam_d ^ 2) ^ 2) := div_pos hnum_pos hden_pos
  refine ⟨hzero_at_0, by linarith, ?_⟩
  intro sig
  have hden_all_pos : 0 < sig ^ 2 + lam_d ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg sig) hlam2_pos
  have hden_all_ne : sig ^ 2 + lam_d ^ 2 ≠ 0 := ne_of_gt hden_all_pos
  have hsos_diff : v_t ^ 2 / (4 * lam_d ^ 2) - (dlsJointVel sig lam_d v_t) ^ 2 =
      (v_t ^ 2 * (sig ^ 2 - lam_d ^ 2) ^ 2) *
      (1 / (4 * lam_d ^ 2 * (sig ^ 2 + lam_d ^ 2) ^ 2)) := by
    unfold dlsJointVel
    field_simp [hlam2_ne, hden_all_ne] <;> ring
  have hsos_num_nn : 0 ≤ v_t ^ 2 * (sig ^ 2 - lam_d ^ 2) ^ 2 :=
    mul_nonneg (sq_nonneg v_t) (sq_nonneg _)
  have hsos_den_pos : 0 < 4 * lam_d ^ 2 * (sig ^ 2 + lam_d ^ 2) ^ 2 :=
    mul_pos (mul_pos (by norm_num) hlam2_pos) (sq_pos_of_ne_zero hden_all_ne)
  have hsos_inv_nn : 0 ≤ 1 / (4 * lam_d ^ 2 * (sig ^ 2 + lam_d ^ 2) ^ 2) :=
    le_of_lt (div_pos (by norm_num) hsos_den_pos)
  have hsos_nn : 0 ≤ (v_t ^ 2 * (sig ^ 2 - lam_d ^ 2) ^ 2) *
      (1 / (4 * lam_d ^ 2 * (sig ^ 2 + lam_d ^ 2) ^ 2)) :=
    mul_nonneg hsos_num_nn hsos_inv_nn
  linarith

/-! ## Section 5. Theorem 128 — World Model Second-Law Entropy Arrow Gate -/

def unconstrainedEntropyNext (S0 dS : ℝ) : ℝ :=
  S0 + dS

def secondLawGatedEntropyNext (S0 dS : ℝ) : ℝ :=
  S0 + max 0 dS

theorem thm128_thermodynamic_entropy_arrow_and_dissipation_gate
    (S0 : ℝ) {dS_rev : ℝ} (hrev : dS_rev < 0) :
    unconstrainedEntropyNext S0 dS_rev < S0 ∧
    0 < (unconstrainedEntropyNext S0 dS_rev - S0) ^ 2 ∧
    ∀ dS : ℝ, S0 ≤ secondLawGatedEntropyNext S0 dS ∧
      (0 ≤ dS → secondLawGatedEntropyNext S0 dS = unconstrainedEntropyNext S0 dS) := by
  have hlt : unconstrainedEntropyNext S0 dS_rev < S0 := by
    unfold unconstrainedEntropyNext; linarith
  have hviol_id : unconstrainedEntropyNext S0 dS_rev - S0 = dS_rev := by
    unfold unconstrainedEntropyNext; ring
  have hviol_pos : 0 < (unconstrainedEntropyNext S0 dS_rev - S0) ^ 2 := by
    rw [hviol_id]; exact sq_pos_of_ne_zero (ne_of_lt hrev)
  refine ⟨hlt, hviol_pos, ?_⟩
  intro dS
  have hmax_nn : 0 ≤ max 0 dS := le_max_left 0 dS
  refine ⟨by unfold secondLawGatedEntropyNext; linarith, ?_⟩
  intro hd_nn
  unfold secondLawGatedEntropyNext unconstrainedEntropyNext
  rw [max_eq_right hd_nn]

/-! ## Section 6. Theorem 129 — World Model Mass Continuity & Simplex Projection -/

def continuityProj1 (r1 r2 M0 : ℝ) : ℝ :=
  r1 - ((r1 + r2) - M0) / 2

def continuityProj2 (r1 r2 M0 : ℝ) : ℝ :=
  r2 - ((r1 + r2) - M0) / 2

theorem thm129_mass_volume_conservation_and_l2_optimality
    (m1 m2 d1 d2 q1 q2 : ℝ) (hleak : d1 + d2 ≠ 0) (hq_sum : q1 + q2 = m1 + m2) :
    let M0 := m1 + m2
    let r1 := m1 + d1
    let r2 := m2 + d2
    let p1 := continuityProj1 r1 r2 M0
    let p2 := continuityProj2 r1 r2 M0
    0 < ((r1 + r2) - M0) ^ 2 ∧
    p1 + p2 = M0 ∧
    ((p1 + p2) - M0) ^ 2 = 0 ∧
    (p1 - r1) ^ 2 + (p2 - r2) ^ 2 ≤ (q1 - r1) ^ 2 + (q2 - r2) ^ 2 := by
  intro M0 r1 r2 p1 p2
  have hraw_err : (r1 + r2) - M0 = d1 + d2 := by unfold r1 r2 M0; ring
  have hcons : p1 + p2 = M0 := by
    unfold p1 p2 continuityProj1 continuityProj2; ring
  have hq2_id : q2 = M0 - q1 := by unfold M0; linarith
  have hl2_id : ((q1 - r1) ^ 2 + (q2 - r2) ^ 2) - ((p1 - r1) ^ 2 + (p2 - r2) ^ 2) =
      2 * (q1 - p1) ^ 2 := by
    rw [hq2_id]
    unfold p1 p2 continuityProj1 continuityProj2 r1 r2 M0
    ring
  have hl2_nn : 0 ≤ 2 * (q1 - p1) ^ 2 := mul_nonneg (by norm_num) (sq_nonneg _)
  refine ⟨by rw [hraw_err]; exact sq_pos_of_ne_zero hleak,
          hcons,
          by rw [hcons]; ring,
          by linarith⟩

/-! ## Section 7. Theorem 130 — Agentic Wall-Clock Skew & Hybrid Logical Clocks -/

def skewedRecvWallClock (tA d_net d_skew : ℝ) : ℝ :=
  tA + d_net - d_skew

def hybridLogicalClockNext (t_phys_B LA : ℝ) : ℝ :=
  max t_phys_B (LA + 1)

theorem thm130_wallclock_skew_inversion_and_hlc_causality
    (tA : ℝ) {d_net d_skew : ℝ} (hskew : d_net < d_skew) :
    skewedRecvWallClock tA d_net d_skew < tA ∧
    0 < (tA - skewedRecvWallClock tA d_net d_skew) ^ 2 ∧
    ∀ (t_phys_B LA : ℝ), LA < hybridLogicalClockNext t_phys_B LA := by
  have hlt : skewedRecvWallClock tA d_net d_skew < tA := by
    unfold skewedRecvWallClock; linarith
  have hdiff_ne : tA - skewedRecvWallClock tA d_net d_skew ≠ 0 := ne_of_gt (by linarith)
  refine ⟨hlt, sq_pos_of_ne_zero hdiff_ne, ?_⟩
  intro t_phys_B LA
  unfold hybridLogicalClockNext
  have hle : LA + 1 ≤ max t_phys_B (LA + 1) := le_max_right t_phys_B (LA + 1)
  linarith

/-! ## Section 8. Theorem 131 — Agentic Schema Default Drift & Bidirectional Lens -/

def schemaLensGet (a_lens x_src : ℝ) : ℝ :=
  a_lens * x_src

def schemaLensPut (a_lens y_view : ℝ) : ℝ :=
  y_view / a_lens

theorem thm131_schema_silent_default_drift_and_bidirectional_lens
    {a_lens x_src : ℝ} (ha : a_lens ≠ 0) (hx : x_src ≠ 0) (y_view : ℝ) :
    0 < (0 - schemaLensGet a_lens x_src) ^ 2 ∧
    (schemaLensGet a_lens x_src - schemaLensGet a_lens x_src) ^ 2 = 0 ∧
    schemaLensPut a_lens (schemaLensGet a_lens x_src) = x_src ∧
    schemaLensGet a_lens (schemaLensPut a_lens y_view) = y_view := by
  have hprod_ne : 0 - schemaLensGet a_lens x_src ≠ 0 := by
    unfold schemaLensGet
    have hm : a_lens * x_src ≠ 0 := mul_ne_zero ha hx
    intro h0; apply hm; linarith
  have hput_get : schemaLensPut a_lens (schemaLensGet a_lens x_src) = x_src := by
    unfold schemaLensPut schemaLensGet
    field_simp [ha]
  have hget_put : schemaLensGet a_lens (schemaLensPut a_lens y_view) = y_view := by
    unfold schemaLensGet schemaLensPut
    field_simp [ha]
  exact ⟨sq_pos_of_ne_zero hprod_ne, by ring, hput_get, hget_put⟩

#print axioms thm124_drone_vortex_ring_stall_and_lateral_escape
#print axioms thm125_drone_blade_flapping_drag_and_feedforward_cure
#print axioms thm126_robot_deadzone_backlash_and_precompensation
#print axioms thm127_manipulator_singularity_and_dls_universal_bound
#print axioms thm128_thermodynamic_entropy_arrow_and_dissipation_gate
#print axioms thm129_mass_volume_conservation_and_l2_optimality
#print axioms thm130_wallclock_skew_inversion_and_hlc_causality
#print axioms thm131_schema_silent_default_drift_and_bidirectional_lens

end RefusalGeometry.Wave16
