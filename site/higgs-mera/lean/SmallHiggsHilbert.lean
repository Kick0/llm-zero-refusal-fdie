/-
  SmallHiggsHilbert.lean
  ======================
  Zero-Dependency Lean 4 Core Formalization of the Finite Higgs Hilbert Space Foundation:
  1. Scaled Standard Model constants (v = 246.22 GeV, lambda = 0.129) and exact kernel-checked
     experimental bounds 125 GeV < m_H < 126 GeV.
  2. Discrete Mexican-hat symmetry-breaking potential V(phi) = lam * (|phi^2 - v^2|)^2 with
     zero-energy vacuum minimum at phi = v, strict restoring barrier for radial excitations
     phi = v + delta, and unstable false-vacuum peak at phi = 0.
  3. UV/Bekenstein local excitation cap d = nMax + 1 and M-cell Hilbert space ceiling D_max = d^M,
     positivity, monotonicity in nMax and M, and seed certificates D_max in {1, 2, 8, 16}.
-/

namespace SmallHiggsHilbert

/-! ## 1. Standard Model Higgs Mass Grounding -/

/-- Electroweak VEV scaled by 100: v = 246.22 GeV -> 24622. -/
def vevScaled : Nat := 24622

/-- Quartic self-coupling scaled by 1000: lambda = 0.129 -> 129. -/
def lambdaScaled : Nat := 129

/-- Scaled squared Higgs mass: m_H^2 * 10^7 = 2 * (lambda * 10^3) * (v * 10^2)^2. -/
def higgsMassSqScaled : Nat := 2 * lambdaScaled * (vevScaled ^ 2)

/-- Combined scale denominator 1000 * (100^2) = 10,000,000. -/
def massScaleDenom : Nat := 10000000

/-- Kernel-decided Standard Model certificate: 125 GeV < m_H < 126 GeV (m_H ≈ 125.064 GeV). -/
theorem higgs_mass_experimental_bounds :
    (125 ^ 2) * massScaleDenom < higgsMassSqScaled ∧
    higgsMassSqScaled < (126 ^ 2) * massScaleDenom := by
  decide

/-! ## 2. Discrete Mexican-Hat Symmetry-Breaking Potential -/

/-- Symmetric unsigned distance |a - b| on Nat. -/
def absDiff (a b : Nat) : Nat :=
  if a ≥ b then a - b else b - a

/-- Discrete quartic Mexican-hat potential V(phi) = lam * |phi^2 - v^2|^2. -/
def mexicanHat (lam v phi : Nat) : Nat :=
  lam * ((absDiff (phi * phi) (v * v)) ^ 2)

theorem absDiff_self (a : Nat) : absDiff a a = 0 := by
  unfold absDiff
  rw [if_pos (Nat.le_refl a)]
  exact Nat.sub_self a

/-- Exact spontaneous symmetry-breaking minimum at the true vacuum phi = v. -/
theorem mexican_hat_vacuum_minimum (lam v : Nat) :
    mexicanHat lam v v = 0 := by
  unfold mexicanHat
  rw [absDiff_self (v * v)]
  simp

private theorem mul_pos_of_pos {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) : 1 ≤ a * b := by
  have h1 : 1 * b ≤ a * b := Nat.mul_le_mul_right b ha
  omega

private theorem add_sq_gt_sq (v delta : Nat) (hDelta : 1 ≤ delta) :
    v * v + 1 ≤ (v + delta) * (v + delta) := by
  have hExpand : (v + delta) * (v + delta) = v * v + v * delta + delta * v + delta * delta := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, ← Nat.add_assoc]
  have hDeltaSq : 1 ≤ delta * delta := mul_pos_of_pos hDelta hDelta
  omega

/-- Strict positive restoring energy for any radial excitation phi = v + delta (delta >= 1). -/
theorem mexican_hat_restoring_energy_pos (lam v delta : Nat)
    (hLam : 1 ≤ lam) (hDelta : 1 ≤ delta) :
    0 < mexicanHat lam v (v + delta) := by
  unfold mexicanHat absDiff
  have hGt : v * v + 1 ≤ (v + delta) * (v + delta) := add_sq_gt_sq v delta hDelta
  have hGe : (v + delta) * (v + delta) ≥ v * v := by omega
  rw [if_pos hGe]
  have hDiff : 1 ≤ (v + delta) * (v + delta) - v * v := by omega
  have hSq : 1 ≤ ((v + delta) * (v + delta) - v * v) ^ 2 := by
    have hPow : ((v + delta) * (v + delta) - v * v) ^ 2 =
        ((v + delta) * (v + delta) - v * v) * ((v + delta) * (v + delta) - v * v) :=
      Nat.pow_two _
    rw [hPow]
    exact mul_pos_of_pos hDiff hDiff
  have hProd : 1 ≤ lam * (((v + delta) * (v + delta) - v * v) ^ 2) :=
    mul_pos_of_pos hLam hSq
  omega

/-- Exact false-vacuum potential height at the symmetric origin phi = 0. -/
theorem mexican_hat_origin_value (lam v : Nat) :
    mexicanHat lam v 0 = lam * ((v * v) ^ 2) := by
  unfold mexicanHat absDiff
  have hZero : ¬ (0 * 0 ≥ v * v) ∨ v * v = 0 := by omega
  cases hZero with
  | inl hLt =>
    rw [if_neg hLt]
    simp
  | inr hEq =>
    have hv0 : 0 * 0 = 0 := rfl
    rw [hv0, hEq]
    simp

/-- Unstable symmetric false-vacuum peak at phi = 0 has strictly positive potential energy. -/
theorem mexican_hat_origin_pos (lam v : Nat) (hLam : 1 ≤ lam) (hV : 1 ≤ v) :
    0 < mexicanHat lam v 0 := by
  rw [mexican_hat_origin_value]
  have hVSq : 1 ≤ v * v := mul_pos_of_pos hV hV
  have hV4 : 1 ≤ (v * v) ^ 2 := by
    rw [Nat.pow_two]
    exact mul_pos_of_pos hVSq hVSq
  have hProd : 1 ≤ lam * ((v * v) ^ 2) := mul_pos_of_pos hLam hV4
  omega

/-! ## 3. UV / Bekenstein Finite Local Excitation Cap & Hilbert Space Ceiling -/

/-- Local Fock-mode cutoff dimension: excitations n in {0, ..., nMax} give d = nMax + 1 states. -/
def localDim (nMax : Nat) : Nat := nMax + 1

/-- Full M-site tensor-product Hilbert space dimension D_max = (nMax + 1)^M. -/
def fullHilbertDim (nMax M : Nat) : Nat := (localDim nMax) ^ M

theorem pow_pos_of_pos (base exp : Nat) (hb : 1 ≤ base) : 1 ≤ base ^ exp := by
  induction exp with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ]
    exact mul_pos_of_pos ih hb

/-- Every finite Higgs lattice Hilbert space is non-empty (1 <= D_max). -/
theorem full_hilbert_dim_pos (nMax M : Nat) :
    1 ≤ fullHilbertDim nMax M := by
  unfold fullHilbertDim localDim
  apply pow_pos_of_pos
  omega

theorem pow_mono_base {a b : Nat} (h : a ≤ b) (k : Nat) : a ^ k ≤ b ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul ih h

theorem pow_mono_exp (base : Nat) (hb : 1 ≤ base) {m1 m2 : Nat} (h : m1 ≤ m2) :
    base ^ m1 ≤ base ^ m2 := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step k _ ih =>
    rw [Nat.pow_succ]
    have h1 : (base ^ k) * 1 ≤ (base ^ k) * base := Nat.mul_le_mul_left (base ^ k) hb
    omega

/-- Monotonicity of Hilbert capacity in the UV excitation cutoff nMax. -/
theorem full_hilbert_mono_nMax {n1 n2 : Nat} (hN : n1 ≤ n2) (M : Nat) :
    fullHilbertDim n1 M ≤ fullHilbertDim n2 M := by
  unfold fullHilbertDim localDim
  apply pow_mono_base
  omega

/-- Monotonicity of Hilbert capacity in the spatial cell count M. -/
theorem full_hilbert_mono_cells (nMax : Nat) {M1 M2 : Nat} (hM : M1 ≤ M2) :
    fullHilbertDim nMax M1 ≤ fullHilbertDim nMax M2 := by
  unfold fullHilbertDim localDim
  exact pow_mono_exp (nMax + 1) (by omega) hM

/-- Kernel-checked seed Hilbert dimension certificates: D_max in {1, 2, 8, 16}. -/
theorem seed_hilbert_dimension_certificates :
    fullHilbertDim 0 4 = 1 ∧
    fullHilbertDim 1 1 = 2 ∧
    fullHilbertDim 1 3 = 8 ∧
    fullHilbertDim 1 4 = 16 := by
  decide

end SmallHiggsHilbert
