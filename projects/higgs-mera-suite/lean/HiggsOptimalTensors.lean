/-
  HiggsOptimalTensors.lean
  ========================
  Zero-Dependency Lean 4 Core Formalization of the Optimal 2M MPS/MPO Tensor Count:
  1. Theorem 1 (under_factorization_leg_blowup): K < M tensors force maxLocalSites >= 2 and d < d^maxLocalSites.
  2. Theorem 2 (over_factorization_pure_gauge_waste): m >= 1 pure-bond rank-chi matrices add m*chi^2 > 0
     raw entries while gauge-quotiented intrinsic DOF gains zero capacity.
  3. Theorem 3 (exact_mps_completeness): 2-step boundary-peeling induction (M -> M + 2) proving
     rawParamsExact M d = gaugeParamsExact M d + d^M for all d >= 1, M >= 1.
  4. Theorem 4 (area_law_linear_param_bound): rawParamsCapped chi M d <= 2*d*chi + (M - 2)*d*chi^2 (M >= 2).
  5. Theorem 5 (higgs_mpo_exact_factorization): D_MPO = 3 exact nearest-neighbor lattice Higgs MPO
     contraction identity for all M >= 2, plus crossover decide certificates (M = 4, 5, 6, 16).
-/

namespace HiggsOptimalTensors

/-! ## Helper Functions -/

def natMin (a b : Nat) : Nat :=
  if a ≤ b then a else b

theorem natMin_le_left (a b : Nat) : natMin a b ≤ a := by
  unfold natMin
  split <;> omega

theorem natMin_le_right (a b : Nat) : natMin a b ≤ b := by
  unfold natMin
  split <;> omega

theorem natMin_eq_left {a b : Nat} (h : a ≤ b) : natMin a b = a := by
  unfold natMin
  rw [if_pos h]

theorem natMin_eq_right {a b : Nat} (h : b ≤ a) : natMin a b = b := by
  unfold natMin
  by_cases hab : a ≤ b
  · have hEq : a = b := by omega
    rw [if_pos hab, hEq]
  · rw [if_neg hab]

theorem natMin_mul_left (c a b : Nat) :
    natMin (c * a) (c * b) = c * natMin a b := by
  cases c with
  | zero => simp [natMin]
  | succ c' =>
    unfold natMin
    by_cases h : a ≤ b
    · have hMul : (c' + 1) * a ≤ (c' + 1) * b := Nat.mul_le_mul_left (c' + 1) h
      rw [if_pos hMul, if_pos h]
    · have hGt : b < a := by omega
      have hMulGt : (c' + 1) * b < (c' + 1) * a :=
        Nat.mul_lt_mul_of_pos_left hGt (by omega)
      have hNotLe : ¬ ((c' + 1) * a ≤ (c' + 1) * b) := by omega
      rw [if_neg hNotLe, if_neg h]

private theorem pow_pos {d : Nat} (hd : 1 ≤ d) (k : Nat) : 1 ≤ d ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [Nat.pow_succ]
    have h1 : 1 * d ≤ (d ^ n) * d := Nat.mul_le_mul_right d ih
    omega

/-! ## Theorem 1: Under-Factorization Leg Blowup (K < M) -/

theorem pow_gt_base_of_ge_two {d s : Nat} (hd : 2 ≤ d) (hs : 2 ≤ s) :
    d < d ^ s := by
  cases s with
  | zero => omega
  | succ s1 =>
    cases s1 with
    | zero => omega
    | succ s2 =>
      have hPos : 1 ≤ d ^ s2 := pow_pos (by omega) s2
      have h1 : d ^ (s2 + 2) = (d ^ s2) * d * d := by
        rw [Nat.pow_succ, Nat.pow_succ]
      rw [h1]
      have h2 : d ≤ (d ^ s2) * d := by
        have h2' : 1 * d ≤ (d ^ s2) * d := Nat.mul_le_mul_right d hPos
        omega
      have h3 : d * 2 ≤ ((d ^ s2) * d) * d := Nat.mul_le_mul h2 hd
      omega

/-- Theorem 1: Partitioning M sites into K < M tensors forces at least one tensor to carry
    maxLocalSites >= 2 physical legs, blowing up its local Hilbert dimension strictly above d. -/
theorem under_factorization_leg_blowup (M K maxLocalSites d : Nat)
    (hK1 : 1 ≤ K) (hKM : K < M) (hCover : M ≤ K * maxLocalSites) (hd : 2 ≤ d) :
    2 ≤ maxLocalSites ∧ d < d ^ maxLocalSites := by
  have hMax : 2 ≤ maxLocalSites := by
    cases maxLocalSites with
    | zero =>
      simp at hCover
      omega
    | succ m =>
      cases m with
      | zero =>
        simp at hCover
        omega
      | succ _ => omega
  have _ := hK1
  exact ⟨hMax, pow_gt_base_of_ge_two hd hMax⟩

/-! ## Theorem 2: Over-Factorization Pure-Gauge Waste (> M Tensors) -/

/-- Theorem 2: Inserting m >= 1 pure-bond rank-chi >= 1 tensors inflates raw storage by
    m * chi^2 > 0 while gauge-quotiented physical DOF gains zero representational capacity. -/
theorem over_factorization_pure_gauge_waste (pRaw pGauge m chi : Nat)
    (hm : 1 ≤ m) (hChi : 1 ≤ chi) :
    0 < m * (chi ^ 2) ∧
    (pRaw + m * (chi ^ 2)) - (pGauge + m * (chi ^ 2)) = pRaw - pGauge := by
  have hChiSq : 1 ≤ chi ^ 2 := by
    rw [Nat.pow_two]
    have h1 : 1 * chi ≤ chi * chi := Nat.mul_le_mul_right chi hChi
    omega
  have hWaste : 1 ≤ m * (chi ^ 2) := by
    have h1 : 1 * (chi ^ 2) ≤ m * (chi ^ 2) := Nat.mul_le_mul_right (chi ^ 2) hm
    omega
  refine ⟨by omega, ?_⟩
  omega

/-! ## Theorem 3: Exact MPS Completeness via 2-Step Boundary-Peeling Induction (M -> M + 2) -/

/-- Exact bipartite Schmidt rank across cut k in an M-site chain of local dimension d. -/
def schmidtRank (d M k : Nat) : Nat :=
  natMin (d ^ k) (d ^ (M - k))

/-- Sum f(0) + f(1) + ... + f(n - 1). -/
def sumRange (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumRange k f + f k

/-- Exact MPS raw parameter count: sum_{k=0}^{M-1} r_k * d * r_{k+1}. -/
def rawParamsExact (M d : Nat) : Nat :=
  sumRange M (fun k => schmidtRank d M k * d * schmidtRank d M (k + 1))

/-- Exact MPS internal bond gauge parameter count: sum_{k=1}^{M-1} r_k^2. -/
def gaugeParamsExact (M d : Nat) : Nat :=
  match M with
  | 0 => 0
  | m + 1 => sumRange m (fun j => (schmidtRank d (m + 1) (j + 1)) ^ 2)

theorem sumRange_succ_left (n : Nat) (f : Nat → Nat) :
    sumRange (n + 1) f = f 0 + sumRange n (fun j => f (j + 1)) := by
  induction n with
  | zero =>
    simp [sumRange]
  | succ k ih =>
    have hL : sumRange (k + 2) f = sumRange (k + 1) f + f (k + 1) := rfl
    have hR : sumRange (k + 1) (fun j => f (j + 1)) =
        sumRange k (fun j => f (j + 1)) + f (k + 1) := rfl
    rw [hL, hR, ih]
    omega

theorem sumRange_mul (c n : Nat) (f : Nat → Nat) :
    sumRange n (fun j => c * f j) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
    simp only [sumRange]
    rw [ih, Nat.mul_add]

theorem sumRange_congr (n : Nat) (f g : Nat → Nat)
    (h : ∀ j, j < n → f j = g j) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumRange]
    rw [ih (fun j hj => h j (by omega)), h k (by omega)]

theorem schmidtRank_zero (d M : Nat) (hd : 1 ≤ d) :
    schmidtRank d M 0 = 1 := by
  unfold schmidtRank
  have h0 : d ^ 0 = 1 := rfl
  rw [h0]
  exact natMin_eq_left (pow_pos hd (M - 0))

theorem schmidtRank_self (d M : Nat) (hd : 1 ≤ d) :
    schmidtRank d M M = 1 := by
  unfold schmidtRank
  have hSub : M - M = 0 := Nat.sub_self M
  rw [hSub]
  have h0 : d ^ 0 = 1 := rfl
  rw [h0]
  exact natMin_eq_right (pow_pos hd M)

/-- Key boundary-peeling shift: interior cut j+1 of an (M+2)-site chain scales by d. -/
theorem schmidtRank_peel (d M j : Nat) (hj : j ≤ M) :
    schmidtRank d (M + 2) (j + 1) = d * schmidtRank d M j := by
  unfold schmidtRank
  have hSub : (M + 2) - (j + 1) = (M - j) + 1 := by omega
  rw [hSub, Nat.pow_succ, Nat.pow_succ]
  rw [Nat.mul_comm (d ^ j) d, Nat.mul_comm (d ^ (M - j)) d]
  exact natMin_mul_left d (d ^ j) (d ^ (M - j))

theorem rawParamsExact_step2 (M d : Nat) (hM : 1 ≤ M) (hd : 1 ≤ d) :
    rawParamsExact (M + 2) d = 2 * (d ^ 2) + (d ^ 2) * rawParamsExact M d := by
  unfold rawParamsExact
  have hSplit1 :
      sumRange (M + 2) (fun k => schmidtRank d (M + 2) k * d * schmidtRank d (M + 2) (k + 1)) =
      sumRange (M + 1) (fun k => schmidtRank d (M + 2) k * d * schmidtRank d (M + 2) (k + 1)) +
      (schmidtRank d (M + 2) (M + 1) * d * schmidtRank d (M + 2) (M + 2)) := rfl
  rw [hSplit1, sumRange_succ_left M]
  simp only [Nat.zero_add]
  have hL0 : schmidtRank d (M + 2) 0 = 1 := schmidtRank_zero d (M + 2) hd
  have hL1 : schmidtRank d (M + 2) 1 = d := by
    have hp : schmidtRank d (M + 2) 1 = d * schmidtRank d M 0 :=
      schmidtRank_peel d M 0 (by omega)
    rw [schmidtRank_zero d M hd, Nat.mul_one] at hp
    exact hp
  have hR1 : schmidtRank d (M + 2) (M + 1) = d := by
    have hp : schmidtRank d (M + 2) (M + 1) = d * schmidtRank d M M :=
      schmidtRank_peel d M M (Nat.le_refl M)
    rw [schmidtRank_self d M hd, Nat.mul_one] at hp
    exact hp
  have hR2 : schmidtRank d (M + 2) (M + 2) = 1 := schmidtRank_self d (M + 2) hd
  rw [hL0, hL1, hR1, hR2]
  have hMid :
      sumRange M (fun j => schmidtRank d (M + 2) (j + 1) * d * schmidtRank d (M + 2) (j + 1 + 1)) =
      (d ^ 2) * sumRange M (fun j => schmidtRank d M j * d * schmidtRank d M (j + 1)) := by
    rw [← sumRange_mul (d ^ 2) M]
    apply sumRange_congr M
    intro j hj
    have hp1 : schmidtRank d (M + 2) (j + 1) = d * schmidtRank d M j :=
      schmidtRank_peel d M j (by omega)
    have hp2 : schmidtRank d (M + 2) (j + 1 + 1) = d * schmidtRank d M (j + 1) :=
      schmidtRank_peel d M (j + 1) (by omega)
    rw [hp1, hp2, Nat.pow_two]
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  rw [hMid]
  simp only [Nat.one_mul, Nat.mul_one, ← Nat.pow_two]
  have _ := hM
  omega

theorem gaugeParamsExact_step2 (M d : Nat) (hM : 1 ≤ M) (hd : 1 ≤ d) :
    gaugeParamsExact (M + 2) d = 2 * (d ^ 2) + (d ^ 2) * gaugeParamsExact M d := by
  cases M with
  | zero => omega
  | succ m =>
    have hDef :
        gaugeParamsExact (m + 1 + 2) d =
        sumRange (m + 2) (fun j => (schmidtRank d (m + 3) (j + 1)) ^ 2) := rfl
    rw [hDef]
    have hSplitR :
        sumRange (m + 2) (fun j => (schmidtRank d (m + 3) (j + 1)) ^ 2) =
        sumRange (m + 1) (fun j => (schmidtRank d (m + 3) (j + 1)) ^ 2) +
        (schmidtRank d (m + 3) (m + 2)) ^ 2 := rfl
    rw [hSplitR, sumRange_succ_left m]
    simp only [Nat.zero_add]
    have hB0 : schmidtRank d (m + 3) 1 = d := by
      have hp : schmidtRank d ((m + 1) + 2) (0 + 1) = d * schmidtRank d (m + 1) 0 :=
        schmidtRank_peel d (m + 1) 0 (by omega)
      rw [schmidtRank_zero d (m + 1) hd, Nat.mul_one] at hp
      exact hp
    have hBR : schmidtRank d (m + 3) (m + 2) = d := by
      have hp : schmidtRank d ((m + 1) + 2) ((m + 1) + 1) = d * schmidtRank d (m + 1) (m + 1) :=
        schmidtRank_peel d (m + 1) (m + 1) (Nat.le_refl _)
      rw [schmidtRank_self d (m + 1) hd, Nat.mul_one] at hp
      exact hp
    rw [hB0, hBR]
    have hMid :
        sumRange m (fun j => (schmidtRank d (m + 3) (j + 1 + 1)) ^ 2) =
        (d ^ 2) * sumRange m (fun j => (schmidtRank d (m + 1) (j + 1)) ^ 2) := by
      rw [← sumRange_mul (d ^ 2) m]
      apply sumRange_congr m
      intro j hj
      have hp : schmidtRank d ((m + 1) + 2) ((j + 1) + 1) = d * schmidtRank d (m + 1) (j + 1) :=
        schmidtRank_peel d (m + 1) (j + 1) (by omega)
      change (schmidtRank d ((m + 1) + 2) ((j + 1) + 1)) ^ 2 =
          (d ^ 2) * ((schmidtRank d (m + 1) (j + 1)) ^ 2)
      rw [hp, Nat.pow_two, Nat.pow_two, Nat.pow_two]
      simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    rw [hMid]
    have hGaugeM : gaugeParamsExact (m + 1) d =
        sumRange m (fun j => (schmidtRank d (m + 1) (j + 1)) ^ 2) := rfl
    rw [hGaugeM]
    have _ := hM
    omega

/-- Helper proving Theorem 3 simultaneously for M and M+1 (2-step parity induction). -/
private theorem exact_mps_pair (n d : Nat) (hd : 1 ≤ d) :
    rawParamsExact (n + 1) d = gaugeParamsExact (n + 1) d + d ^ (n + 1) ∧
    rawParamsExact (n + 2) d = gaugeParamsExact (n + 2) d + d ^ (n + 2) := by
  induction n with
  | zero =>
    constructor
    · simp only [rawParamsExact, gaugeParamsExact, sumRange]
      rw [schmidtRank_zero d 1 hd, schmidtRank_self d 1 hd]
      simp
    · simp only [rawParamsExact, gaugeParamsExact, sumRange]
      rw [schmidtRank_zero d 2 hd, schmidtRank_self d 2 hd]
      have hMid : schmidtRank d 2 1 = d := by
        unfold schmidtRank
        simp [natMin]
      rw [hMid, Nat.pow_two]
      simp [Nat.mul_assoc]
  | succ k ih =>
    refine ⟨ih.2, ?_⟩
    have hR := rawParamsExact_step2 (k + 1) d (by omega) hd
    have hG := gaugeParamsExact_step2 (k + 1) d (by omega) hd
    change rawParamsExact ((k + 1) + 2) d =
        gaugeParamsExact ((k + 1) + 2) d + d ^ ((k + 1) + 2)
    rw [hR, hG, ih.1, Nat.mul_add]
    have hPow : (d ^ 2) * (d ^ (k + 1)) = d ^ ((k + 1) + 2) := by
      rw [← Nat.pow_add]
      congr 1
      omega
    rw [hPow]
    omega

/-- Theorem 3: Exact MPS Hilbert Space Completeness for all d >= 1, M >= 1. -/
theorem exact_mps_completeness (M d : Nat) (hM : 1 ≤ M) (hd : 1 ≤ d) :
    rawParamsExact M d = gaugeParamsExact M d + d ^ M := by
  cases M with
  | zero => omega
  | succ n =>
    have _ := hM
    exact (exact_mps_pair n d hd).1

/-! ## Theorem 4: Area-Law Linear Parameter Bound (Bond Cap chi) -/

/-- Bond-capped rank min(chi, schmidtRank d M k). -/
def cappedRank (chi d M k : Nat) : Nat :=
  natMin chi (schmidtRank d M k)

/-- Raw parameter count of a chi-capped M-site MPS. -/
def rawParamsCapped (chi M d : Nat) : Nat :=
  sumRange M (fun k => cappedRank chi d M k * d * cappedRank chi d M (k + 1))

/-- Gauge parameter count of a chi-capped M-site MPS. -/
def gaugeParamsCapped (chi M d : Nat) : Nat :=
  match M with
  | 0 => 0
  | m + 1 => sumRange m (fun j => (cappedRank chi d (m + 1) (j + 1)) ^ 2)

theorem cappedRank_le_chi (chi d M k : Nat) : cappedRank chi d M k ≤ chi :=
  natMin_le_left chi (schmidtRank d M k)

theorem cappedRank_zero_le_one (chi d M : Nat) : cappedRank chi d M 0 ≤ 1 := by
  unfold cappedRank schmidtRank
  have h1 : natMin chi (natMin (d ^ 0) (d ^ (M - 0))) ≤ natMin (d ^ 0) (d ^ (M - 0)) :=
    natMin_le_right _ _
  have h2 : natMin (d ^ 0) (d ^ (M - 0)) ≤ d ^ 0 := natMin_le_left _ _
  have h0 : d ^ 0 = 1 := rfl
  omega

theorem cappedRank_self_le_one (chi d M : Nat) : cappedRank chi d M M ≤ 1 := by
  unfold cappedRank schmidtRank
  have h1 : natMin chi (natMin (d ^ M) (d ^ (M - M))) ≤ natMin (d ^ M) (d ^ (M - M)) :=
    natMin_le_right _ _
  have h2 : natMin (d ^ M) (d ^ (M - M)) ≤ d ^ (M - M) := natMin_le_right _ _
  have hEq : d ^ (M - M) = 1 := by
    rw [Nat.sub_self M]
    rfl
  exact hEq ▸ Nat.le_trans h1 h2

theorem sumRange_le_const (n c : Nat) (f : Nat → Nat)
    (h : ∀ j, j < n → f j ≤ c) :
    sumRange n f ≤ n * c := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
    simp only [sumRange]
    have h1 := ih (fun j hj => h j (by omega))
    have h2 := h k (by omega)
    rw [Nat.succ_mul]
    omega

/-- Theorem 4: Area-law capped MPS scales linearly as O(M * d * chi^2) instead of O(d^M). -/
theorem area_law_linear_param_bound (chi M d : Nat) (hM : 2 ≤ M) :
    rawParamsCapped chi M d ≤ 2 * d * chi + (M - 2) * d * (chi ^ 2) := by
  cases M with
  | zero => omega
  | succ m1 =>
    cases m1 with
    | zero => omega
    | succ n =>
      unfold rawParamsCapped
      have hSplitR :
          sumRange (n + 2) (fun k => cappedRank chi d (n + 2) k * d * cappedRank chi d (n + 2) (k + 1)) =
          sumRange (n + 1) (fun k => cappedRank chi d (n + 2) k * d * cappedRank chi d (n + 2) (k + 1)) +
          (cappedRank chi d (n + 2) (n + 1) * d * cappedRank chi d (n + 2) (n + 2)) := rfl
      rw [hSplitR, sumRange_succ_left n]
      simp only [Nat.zero_add]
      have hLeft : cappedRank chi d (n + 2) 0 * d * cappedRank chi d (n + 2) 1 ≤ d * chi := by
        have h0 := cappedRank_zero_le_one chi d (n + 2)
        have h1 := cappedRank_le_chi chi d (n + 2) 1
        have ha : cappedRank chi d (n + 2) 0 * d ≤ 1 * d := Nat.mul_le_mul_right d h0
        have hb : (cappedRank chi d (n + 2) 0 * d) * cappedRank chi d (n + 2) 1 ≤ (1 * d) * chi :=
          Nat.mul_le_mul ha h1
        rw [Nat.one_mul] at hb
        exact hb
      have hRight :
          cappedRank chi d (n + 2) (n + 1) * d * cappedRank chi d (n + 2) (n + 2) ≤ d * chi := by
        have h0 := cappedRank_le_chi chi d (n + 2) (n + 1)
        have h1 := cappedRank_self_le_one chi d (n + 2)
        have ha : cappedRank chi d (n + 2) (n + 1) * d ≤ chi * d := Nat.mul_le_mul_right d h0
        have hb : (cappedRank chi d (n + 2) (n + 1) * d) * cappedRank chi d (n + 2) (n + 2) ≤
            (chi * d) * 1 := Nat.mul_le_mul ha h1
        rw [Nat.mul_one, Nat.mul_comm chi d] at hb
        exact hb
      have hBulk :
          sumRange n (fun j =>
            cappedRank chi d (n + 2) (j + 1) * d * cappedRank chi d (n + 2) (j + 1 + 1)) ≤
          n * (d * (chi ^ 2)) := by
        apply sumRange_le_const
        intro j _
        have ha := cappedRank_le_chi chi d (n + 2) (j + 1)
        have hb := cappedRank_le_chi chi d (n + 2) (j + 1 + 1)
        have h1 : cappedRank chi d (n + 2) (j + 1) * d ≤ chi * d := Nat.mul_le_mul_right d ha
        have h2 : (cappedRank chi d (n + 2) (j + 1) * d) * cappedRank chi d (n + 2) (j + 1 + 1) ≤
            (chi * d) * chi := Nat.mul_le_mul h1 hb
        have hEq : (chi * d) * chi = d * (chi ^ 2) := by
          rw [Nat.pow_two]
          simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
        rw [hEq] at h2
        exact h2
      have hSub : (n + 2) - 2 = n := by omega
      have h2d : 2 * d * chi = d * chi + d * chi := by
        rw [Nat.succ_mul 1 d, Nat.one_mul, Nat.add_mul]
      rw [hSub, Nat.mul_assoc n d (chi ^ 2), h2d]
      have _ := hM
      omega

/-! ## Theorem 5: Exact D_MPO = 3 Lattice Higgs Hamiltonian MPO Factorization -/

/-- 3-component operator-valued MPO bond state [v0, v1, v2] (D_MPO = 3). -/
structure MPOBondVec where
  v0 : Int
  v1 : Int
  v2 : Int
  deriving Repr, DecidableEq

/-- Left boundary vector at site 0: [h(0), phi(0), 1]. -/
def mpoLeft (h0 phi0 : Int) : MPOBondVec :=
  { v0 := h0, v1 := phi0, v2 := 1 }

/-- Bulk transfer matrix W_k = [[1, 0, 0], [-kappa * phi(k), 0, 0], [h(k), phi(k), 1]]
    acting on row vector v from the right. -/
def mpoBulkStep (kappa hk phik : Int) (v : MPOBondVec) : MPOBondVec :=
  { v0 := v.v0 - kappa * v.v1 * phik + v.v2 * hk
    v1 := v.v2 * phik
    v2 := v.v2 }

/-- Right boundary column contraction at site M - 1: [1, -kappa * phi(M-1), h(M-1)]^T. -/
def mpoRightContract (kappa hLast phiLast : Int) (v : MPOBondVec) : Int :=
  v.v0 - kappa * v.v1 * phiLast + v.v2 * hLast

/-- Prefix contraction over sites 0 .. m (m + 1 sites total before right boundary). -/
def mpoPrefix (m : Nat) (kappa : Int) (h phi : Nat → Int) : MPOBondVec :=
  match m with
  | 0 => mpoLeft (h 0) (phi 0)
  | k + 1 => mpoBulkStep kappa (h (k + 1)) (phi (k + 1)) (mpoPrefix k kappa h phi)

/-- Full M-site MPO contraction across sites 0 .. M - 1 (for M >= 2). -/
def mpoContractAll (M : Nat) (kappa : Int) (h phi : Nat → Int) : Int :=
  mpoRightContract kappa (h (M - 1)) (phi (M - 1)) (mpoPrefix (M - 2) kappa h phi)

/-- Integer range sum f(0) + ... + f(n - 1). -/
def intSumRange (n : Nat) (f : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | k + 1 => intSumRange k f + f k

theorem mpoPrefix_invariant (m : Nat) (kappa : Int) (h phi : Nat → Int) :
    mpoPrefix m kappa h phi =
    { v0 := intSumRange (m + 1) h - kappa * intSumRange m (fun k => phi k * phi (k + 1))
      v1 := phi m
      v2 := 1 } := by
  induction m with
  | zero =>
    simp [mpoPrefix, mpoLeft, intSumRange]
  | succ k ih =>
    simp only [mpoPrefix, ih, mpoBulkStep, intSumRange]
    congr 1
    · rw [Int.one_mul, Int.mul_add, Int.mul_assoc]
      omega
    · rw [Int.one_mul]

/-- Theorem 5: Exact D_MPO = 3 Matrix Product Operator factorization of the 1D Lattice
    Higgs Hamiltonian H = sum_{k=0}^{M-1} h(k) - kappa * sum_{k=0}^{M-2} phi(k) * phi(k+1). -/
theorem higgs_mpo_exact_factorization (M : Nat) (hM : 2 ≤ M)
    (kappa : Int) (h phi : Nat → Int) :
    mpoContractAll M kappa h phi =
    intSumRange M h - kappa * intSumRange (M - 1) (fun k => phi k * phi (k + 1)) := by
  cases M with
  | zero => omega
  | succ m1 =>
    cases m1 with
    | zero => omega
    | succ n =>
      unfold mpoContractAll
      have hSub2 : (n + 2) - 2 = n := by omega
      have hSub1 : (n + 2) - 1 = n + 1 := by omega
      rw [hSub2, hSub1, mpoPrefix_invariant n kappa h phi]
      unfold mpoRightContract
      simp only [intSumRange]
      rw [Int.one_mul, Int.mul_add, Int.mul_assoc]
      have _ := hM
      omega

/-! ## Crossover Certificates (M = 4, 5, 6, 16 at d = 2, chi = 2) -/

/-- Kernel-checked parameter crossover certificates:
    - M = 4: 24 raw / 12 intrinsic vs 16 Hilbert
    - M = 5: 32 raw == 32 Hilbert (exact raw crossover)
    - M = 6: 40 raw < 64 Hilbert (strict compression)
    - M = 16: 120 raw / 60 gauge / 60 intrinsic vs 65,536 Hilbert amplitudes. -/
theorem mps_crossover_certificates :
    rawParamsCapped 2 4 2 = 24 ∧
    rawParamsCapped 2 5 2 = 2 ^ 5 ∧
    rawParamsCapped 2 6 2 < 2 ^ 6 ∧
    rawParamsCapped 2 16 2 = 120 ∧
    gaugeParamsCapped 2 16 2 = 60 ∧
    rawParamsCapped 2 16 2 - gaugeParamsCapped 2 16 2 = 60 ∧
    (2 : Nat) ^ 16 = 65536 := by
  decide

end HiggsOptimalTensors
