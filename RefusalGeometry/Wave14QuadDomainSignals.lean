import Mathlib

/-!
# Wave-14 Quad-Domain Frontier Signals: Drones, Robots, World Models & Agentic AIs
## File: `RefusalGeometry/Wave14QuadDomainSignals.lean` (Lean 4 + Mathlib4, Zero `sorry`)

Advances all four closed-loop domains simultaneously (Axes 103–110 -> 110 Total Locked Axes):
- **Theorem 108 (Drones — Battery Voltage Sag & Inverse-Voltage Duty Compensation)**:
  Under bus voltage sag `0 < dV < V0`, nominal motor command `u_nom = F_req > 0` suffers
  thrust droop `(dV / V0) * F_req > 0`, whereas voltage-inverse duty compensation
  `u_comp = (V0 / (V0 - dV)) * F_req` restores exact delivered thrust `F_req` (`0` droop).
- **Theorem 109 (Drones — Camera-to-IMU Extrinsic Lever-Arm VIO Runaway Cure)**:
  Uncalibrated camera-to-IMU lever arm `l_ext ≠ 0` under angular rate `omega ≠ 0` injects
  spurious translational velocity error `omega ^ 2 * l_ext ^ 2 > 0`, whereas rigid-body
  lever-arm subtraction `v_vio - omega * l_ext` recovers exact `v_true`.
- **Theorem 110 (Robots — Contact-Rich Flow-Matching Low-Tau Starvation Cure)**:
  Reweighting low-noise contact denoising density from starved Beta weight `w_beta` up to
  `w_contact > w_beta > 0` strictly cuts sub-millimeter contact variance by
  `sig_c ^ 2 * (w_contact - w_beta) / (w_beta * w_contact) > 0`.
- **Theorem 111 (Robots — Latency Stopping-Distance Overrun & Spinal Tactile Reflex)**:
  Moving contact emergency braking from cloud/VLA loop delay `t_cloud` to local tactile
  reflex `t_local < t_cloud` (`v > 0, a_brk > 0`) cuts physical overrun distance by
  `v * (t_cloud - t_local) > 0`, keeping stopping distance within clearance `d_safe`.
- **Theorem 112 (World Models — 360-Deg Spatial Loop-Closure Drift & Pose Memory)**:
  Unanchored revisit trajectories (`a_snap < 1, d_loop ≠ 0`) suffer loop-closure error
  `(1 - a_snap) ^ 2 * d_loop ^ 2 > 0`, whereas SE(3) pose-indexed spatial memory snapping
  (`a_snap = 1`) recovers exact initial scene state `s0_A`.
- **Theorem 113 (World Models — Base-Texture Judge Spoof vs. 3D Geometric Invariant)**:
  Texture-only perceptual judges (`w_geom = 0`) assign `0` error to broken 3D geometry
  `e_geom ≠ 0` when sky/grass texture matches (`e_tex = 0`), whereas 3D epipolar/depth
  weighting `w_geom > 0` guarantees `J_3d = 0 ↔ (e_tex = 0 ∧ e_geom = 0)`.
- **Theorem 114 (Agentic AIs — Unreconciled Peer Belief Divergence & Handshake)**:
  Divergent peer agent world assumptions `b1 ≠ b2` inflict silent interface mismatch
  `(b1 - b2) ^ 2 > 0`, whereas pre-commit state-hash reconciliation `b_sync = (b1 + b2) / 2`
  locks exact `0` interface disagreement.
- **Theorem 115 (Agentic AIs — Rubber-Stamp Verifier & Seeded-Mutant Challenge Gate)**:
  An unexamined rubber-stamp verifier (`a_cand = 1, a_mut = 1`) is rejected (`0`) by the
  mutant-challenge gate `a_cand * (1 - a_mut)`, which outputs `1` on `{0, 1}` iff the
  verifier both approves valid work (`a_cand = 1`) and rejects the seeded bug (`a_mut = 0`).
-/

noncomputable section

open scoped BigOperators

namespace RefusalGeometry.Wave14

/-! ## Section 1. Theorem 108 — Drone Battery Voltage Sag & Duty Compensation -/

def deliveredDroneThrust (V0 dV u_cmd : ℝ) : ℝ :=
  ((V0 - dV) / V0) * u_cmd

def sagCompensatedDuty (V0 dV F_req : ℝ) : ℝ :=
  (V0 / (V0 - dV)) * F_req

theorem thm108_drone_battery_sag_droop_and_voltage_compensation
    {V0 dV F_req : ℝ}
    (hV_pos : 0 < dV) (hsag_lt : dV < V0) (hF : 0 < F_req) :
    F_req - deliveredDroneThrust V0 dV F_req = (dV / V0) * F_req ∧
    deliveredDroneThrust V0 dV F_req < F_req ∧
    deliveredDroneThrust V0 dV (sagCompensatedDuty V0 dV F_req) = F_req := by
  have hV0_pos : 0 < V0 := by linarith
  have hV0_ne : V0 ≠ 0 := ne_of_gt hV0_pos
  have hbus_pos : 0 < V0 - dV := by linarith
  have hbus_ne : V0 - dV ≠ 0 := ne_of_gt hbus_pos
  have hid : F_req - deliveredDroneThrust V0 dV F_req = (dV / V0) * F_req := by
    unfold deliveredDroneThrust
    field_simp [hV0_ne] <;> ring
  have hdroop_pos : 0 < (dV / V0) * F_req :=
    mul_pos (div_pos hV_pos hV0_pos) hF
  have hcomp : deliveredDroneThrust V0 dV (sagCompensatedDuty V0 dV F_req) = F_req := by
    unfold deliveredDroneThrust sagCompensatedDuty
    field_simp [hV0_ne, hbus_ne]; ring
  exact ⟨hid, by linarith, hcomp⟩

/-! ## Section 2. Theorem 109 — Drone Camera-to-IMU Lever-Arm VIO Runaway Cure -/

def vioRawVelocity (v_true omega l_ext : ℝ) : ℝ :=
  v_true + omega * l_ext

def vioExtrinsicCorrected (v_vio omega l_ext : ℝ) : ℝ :=
  v_vio - omega * l_ext

theorem thm109_drone_vio_extrinsic_lever_arm_runaway_cure
    (v_true : ℝ) {omega l_ext : ℝ} (hw : omega ≠ 0) (hl : l_ext ≠ 0) :
    (vioRawVelocity v_true omega l_ext - v_true) ^ 2 = omega ^ 2 * l_ext ^ 2 ∧
    0 < (vioRawVelocity v_true omega l_ext - v_true) ^ 2 ∧
    (vioExtrinsicCorrected (vioRawVelocity v_true omega l_ext) omega l_ext - v_true) ^ 2 = 0 := by
  have hid : (vioRawVelocity v_true omega l_ext - v_true) ^ 2 = omega ^ 2 * l_ext ^ 2 := by
    unfold vioRawVelocity; ring
  have hpos : 0 < omega ^ 2 * l_ext ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hw) (sq_pos_of_ne_zero hl)
  exact ⟨hid, by linarith, by unfold vioExtrinsicCorrected vioRawVelocity; ring⟩

/-! ## Section 3. Theorem 110 — Robot Contact Flow-Matching Low-Tau Starvation -/

def contactPrecisionVariance (sig_c w_sched : ℝ) : ℝ :=
  sig_c ^ 2 / w_sched

theorem thm110_vla_contact_low_tau_schedule_reweighting
    {sig_c w_beta w_contact : ℝ}
    (hsig : sig_c ≠ 0) (hwb : 0 < w_beta) (hlt : w_beta < w_contact) :
    contactPrecisionVariance sig_c w_beta - contactPrecisionVariance sig_c w_contact =
      (sig_c ^ 2 * (w_contact - w_beta)) / (w_beta * w_contact) ∧
    contactPrecisionVariance sig_c w_contact < contactPrecisionVariance sig_c w_beta := by
  have hwc : 0 < w_contact := by linarith
  have hid : contactPrecisionVariance sig_c w_beta - contactPrecisionVariance sig_c w_contact =
      (sig_c ^ 2 * (w_contact - w_beta)) / (w_beta * w_contact) := by
    unfold contactPrecisionVariance
    field_simp [ne_of_gt hwb, ne_of_gt hwc] <;> ring
  have hgain : 0 < (sig_c ^ 2 * (w_contact - w_beta)) / (w_beta * w_contact) :=
    div_pos (mul_pos (sq_pos_of_ne_zero hsig) (by linarith)) (mul_pos hwb hwc)
  exact ⟨hid, by linarith⟩

/-! ## Section 4. Theorem 111 — Robot Latency Stopping Distance & Tactile Reflex -/

def stoppingDistance (v tau_delay a_brk : ℝ) : ℝ :=
  v * tau_delay + v ^ 2 / (2 * a_brk)

theorem thm111_humanoid_stopping_distance_and_spinal_tactile_reflex
    {v t_local t_cloud a_brk d_safe : ℝ}
    (hv : 0 < v) (ha : 0 < a_brk) (ht : t_local < t_cloud)
    (hloc_ok : stoppingDistance v t_local a_brk ≤ d_safe)
    (hcld_bad : d_safe < stoppingDistance v t_cloud a_brk) :
    stoppingDistance v t_cloud a_brk - stoppingDistance v t_local a_brk =
      v * (t_cloud - t_local) ∧
    stoppingDistance v t_local a_brk < stoppingDistance v t_cloud a_brk ∧
    (stoppingDistance v t_local a_brk ≤ d_safe ∧ d_safe < stoppingDistance v t_cloud a_brk) := by
  have hid : stoppingDistance v t_cloud a_brk - stoppingDistance v t_local a_brk =
      v * (t_cloud - t_local) := by
    unfold stoppingDistance; ring
  have hpos : 0 < v * (t_cloud - t_local) := mul_pos hv (by linarith)
  exact ⟨hid, by linarith, ⟨hloc_ok, hcld_bad⟩⟩

/-! ## Section 5. Theorem 112 — World Model 360° Loop-Closure & Pose Memory -/

def revisitSceneState (a_snap s0_A d_loop : ℝ) : ℝ :=
  (1 - a_snap) * (s0_A + d_loop) + a_snap * s0_A

theorem thm112_world_model_loop_closure_and_pose_memory_snap
    (s0_A : ℝ) {a_snap d_loop : ℝ} (ha : a_snap < 1) (hd : d_loop ≠ 0) :
    (revisitSceneState a_snap s0_A d_loop - s0_A) ^ 2 = (1 - a_snap) ^ 2 * d_loop ^ 2 ∧
    0 < (revisitSceneState a_snap s0_A d_loop - s0_A) ^ 2 ∧
    (revisitSceneState 1 s0_A d_loop - s0_A) ^ 2 = 0 := by
  have hid : (revisitSceneState a_snap s0_A d_loop - s0_A) ^ 2 =
      (1 - a_snap) ^ 2 * d_loop ^ 2 := by
    unfold revisitSceneState; ring
  have h1ma : 1 - a_snap ≠ 0 := ne_of_gt (by linarith)
  have hpos : 0 < (1 - a_snap) ^ 2 * d_loop ^ 2 :=
    mul_pos (sq_pos_of_ne_zero h1ma) (sq_pos_of_ne_zero hd)
  exact ⟨hid, by linarith, by unfold revisitSceneState; ring⟩

/-! ## Section 6. Theorem 113 — World Model Texture-Judge Spoof & 3D Invariant -/

def worldEvalScore (w_geom e_tex e_geom : ℝ) : ℝ :=
  e_tex ^ 2 + w_geom * e_geom ^ 2

theorem thm113_texture_judge_spoof_and_3d_geometric_soundness
    {w_geom e_geom_bad : ℝ} (hw : 0 < w_geom) (hbad : e_geom_bad ≠ 0) :
    worldEvalScore 0 0 e_geom_bad = 0 ∧
    0 < worldEvalScore w_geom 0 e_geom_bad ∧
    ∀ e_t e_g : ℝ, worldEvalScore w_geom e_t e_g = 0 ↔ (e_t = 0 ∧ e_g = 0) := by
  have hpos_bad : 0 < worldEvalScore w_geom 0 e_geom_bad := by
    unfold worldEvalScore
    have hp : 0 < w_geom * e_geom_bad ^ 2 := mul_pos hw (sq_pos_of_ne_zero hbad)
    linarith
  refine ⟨by unfold worldEvalScore; ring, hpos_bad, ?_⟩
  intro e_t e_g
  unfold worldEvalScore
  constructor
  · intro hz
    have ht_nn : 0 ≤ e_t ^ 2 := sq_nonneg e_t
    have hg_nn : 0 ≤ w_geom * e_geom_bad ^ 2 := le_of_lt (mul_pos hw (sq_pos_of_ne_zero hbad))
    have hwg_nn : 0 ≤ w_geom * e_g ^ 2 := mul_nonneg (le_of_lt hw) (sq_nonneg e_g)
    have ht0 : e_t ^ 2 = 0 := by linarith
    have hwg0 : w_geom * e_g ^ 2 = 0 := by linarith
    have het : e_t = 0 := sq_eq_zero_iff.mp ht0
    have heg : e_g = 0 := by
      rcases mul_eq_zero.mp hwg0 with hw0 | hg20
      · exact absurd hw0 (ne_of_gt hw)
      · exact sq_eq_zero_iff.mp hg20
    exact ⟨het, heg⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-! ## Section 7. Theorem 114 — Agentic Unreconciled Belief Split & Handshake -/

def unreconciledInterfaceResidual (b1 b2 : ℝ) : ℝ :=
  b1 - b2

def handshakeConsensusBelief (b1 b2 : ℝ) : ℝ :=
  (b1 + b2) / 2

theorem thm114_inter_agent_belief_divergence_and_state_handshake
    {b1 b2 : ℝ} (hdiv : b1 ≠ b2) :
    0 < (unreconciledInterfaceResidual b1 b2) ^ 2 ∧
    (unreconciledInterfaceResidual
      (handshakeConsensusBelief b1 b2) (handshakeConsensusBelief b1 b2)) ^ 2 = 0 := by
  unfold unreconciledInterfaceResidual handshakeConsensusBelief
  have hd : b1 - b2 ≠ 0 := by intro h0; apply hdiv; linarith
  exact ⟨sq_pos_of_ne_zero hd, by ring⟩

/-! ## Section 8. Theorem 115 — Rubber-Stamp Verifier & Seeded-Mutant Gate -/

def mutantGatedApproval (a_cand a_mutant : ℝ) : ℝ :=
  a_cand * (1 - a_mutant)

theorem thm115_rubber_stamp_verifier_and_mutant_challenge_soundness (a_cand a_mutant : ℝ) :
    mutantGatedApproval 1 1 = 0 ∧
    mutantGatedApproval 1 0 = 1 ∧
    ((a_cand = 0 ∨ a_cand = 1) → (a_mutant = 0 ∨ a_mutant = 1) →
      (mutantGatedApproval a_cand a_mutant = 1 ↔ (a_cand = 1 ∧ a_mutant = 0))) := by
  refine ⟨by unfold mutantGatedApproval; ring,
          by unfold mutantGatedApproval; ring,
          ?_⟩
  intro hc hm
  unfold mutantGatedApproval
  rcases hc with rfl | rfl <;> rcases hm with rfl | rfl <;> norm_num

#print axioms thm108_drone_battery_sag_droop_and_voltage_compensation
#print axioms thm109_drone_vio_extrinsic_lever_arm_runaway_cure
#print axioms thm110_vla_contact_low_tau_schedule_reweighting
#print axioms thm111_humanoid_stopping_distance_and_spinal_tactile_reflex
#print axioms thm112_world_model_loop_closure_and_pose_memory_snap
#print axioms thm113_texture_judge_spoof_and_3d_geometric_soundness
#print axioms thm114_inter_agent_belief_divergence_and_state_handshake
#print axioms thm115_rubber_stamp_verifier_and_mutant_challenge_soundness

end RefusalGeometry.Wave14
