import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  DeterministicPRNG,
  ForwardBodyMapMLP,
  DiscreteAgenticStepper,
  STAGES_30,
  computeDetA,
  computeEigenvaluesA,
  computeTheoreticalSteadyStateError,
  simulateStage,
  runAll30Stages,
  stagesToCSV
} from "../src/active_inference_core.js";

const repoRoot = path.resolve(import.meta.dirname, "..");

console.log("=== Verifying src/active_inference_core.js ===");

// 1. Deterministic PRNG repeatability
const rngA = new DeterministicPRNG(20261127);
const rngB = new DeterministicPRNG(20261127);
for (let i = 0; i < 20; i++) {
  assert.equal(rngA.next(), rngB.next(), "Mulberry32 deterministic match");
  assert.equal(rngA.nextGaussian(), rngB.nextGaussian(), "Box-Muller deterministic match");
}

// 2. ForwardBodyMapMLP 12 -> 20 -> 6 analytical Jacobian & Theorem 3 cross-talk
const mlp = new ForwardBodyMapMLP({ seed: 20261127 });
const sampleMu = new Float64Array([0.7, 0.6, 0.5, 0.5, 0.4, 0.0, 0.3, 0.1, 0.2, 0.2, 0.5, 0.0]);
const maxJacErr = mlp.verifyAnalyticalJacobian(sampleMu);
console.log(`MLP pretrain MSE=${mlp.pretrainLoss.toFixed(6)}, max |J_analytical - J_fd|=${maxJacErr.toExponential(3)}`);
assert.ok(maxJacErr < 1e-7, `Analytical Jacobian error too large: ${maxJacErr}`);
const jCheekHand = Math.abs(mlp.computeCheekToHandCrossTalk(sampleMu));
console.log(`Theorem 3 Cheek->RightHand Jacobian |J_{1,4}| = ${jCheekHand.toFixed(5)}`);
assert.ok(jCheekHand > 0.02, "Theorem 3 somatotopic cheek-to-hand cross-talk must be non-zero");

// 3. Batch-run all 30 stages
const { results, abComparisons } = runAll30Stages();
assert.equal(results.length, 30, "Must compute all 30 stages");

const s1 = results[0];
const s2 = results[1];
const s3 = results[2];
const s30Fdie = abComparisons[30].fdie;
const s30Pid = abComparisons[30].pid;

// Theorem 1 intact convergence (gamma = 1 -> E* < 1e-4)
const s1Clean = simulateStage({ ...STAGES_30[0], id: 101 }, { durationSec: 5.0 });
console.log(`Theorem 1 (Stage 1): E_empirical=${s1.freeEnergy.toExponential(3)}, E_5s=${s1Clean.freeEnergy.toExponential(3)}, E*_theoretical=${s1.eStarTheoretical}`);
assert.ok(s1.eStarTheoretical < 1e-4 && s1.freeEnergy < 1e-4, `Theorem 1 intact convergence failed: ${s1.freeEnergy}`);
const eig1 = computeEigenvaluesA(1.0, 3.4, 2.8, 2.4, 2.0);
assert.ok(eig1.lambda1 < 0 && eig1.lambda2 < 0 && eig1.det > 0, "Theorem 1 Hurwitz negative real eigenvalues");

// Theorem 2 severed saturation (gamma = 0, b = 0.05 -> u -> 1.0, E* > 0)
console.log(`Theorem 2 (Stage 2): det(A)=${s2.detA}, uFinal=${s2.uFinal}, E*=${s2.eStarTheoretical}, FE=${s2.freeEnergy}`);
assert.equal(computeDetA(0.0, 3.4, 2.8, 2.4, 2.0), 0.0);
assert.ok(s2.uFinal >= 0.999, `Expected u -> 1.0 saturation, got ${s2.uFinal}`);
assert.ok(s2.eStarTheoretical > 0.2 && s2.freeEnergy > 0.2, "Expected positive steady-state error at gamma=0");

// Stage 3 Silence Paradox Corollary: E*(b = 0.00) > E*(b = 0.05)
const eStar00 = computeTheoreticalSteadyStateError(2.4, 2.0, 0.75, 0.0);
const eStar05 = computeTheoreticalSteadyStateError(2.4, 2.0, 0.75, 0.05);
console.log(`Stage 3 Corollary: E*(0.00)=${eStar00.toFixed(6)} > E*(0.05)=${eStar05.toFixed(6)} | Empirical FE(S3)=${s3.freeEnergy} > FE(S2)=${s2.freeEnergy}`);
assert.ok(eStar00 > eStar05, "Theoretical E*(0.00) must exceed E*(0.05)");
assert.ok(s3.freeEnergy > s2.freeEnergy, "Empirical Stage 3 Free Energy must exceed Stage 2");

// Stage 30 Fault-Tolerance Benchmark: Adaptive FDIE ISE < 0.10 and >= 10x lower than PID+Kalman
const ratio30 = s30Pid.ise / Math.max(1e-9, s30Fdie.ise);
console.log(`Stage 30 Benchmark: Adaptive FDIE ISE=${s30Fdie.ise} vs Classical PID+Kalman ISE=${s30Pid.ise} (${ratio30.toFixed(2)}x reduction)`);
for (const k of [19, 21, 29, 30]) {
  console.log(`  A/B Stage ${k}: FDIE ISE=${abComparisons[k].fdie.ise} vs PID ISE=${abComparisons[k].pid.ise}`);
}
assert.ok(s30Fdie.ise < 0.10, `Expected Stage 30 FDIE ISE < 0.10, got ${s30Fdie.ise}`);
assert.ok(ratio30 >= 10.0, `Expected Stage 30 PID/FDIE ISE ratio >= 10x, got ${ratio30.toFixed(2)}x`);

// Discrete-time Agentic Watchdog check
const agent = new DiscreteAgenticStepper({ gamma: 0.0, criticOn: true, stoicMask: true });
let lastSnap = null;
for (let t = 0; t < 8; t++) lastSnap = agent.stepTurn();
console.log(`Discrete Agentic Watchdog (8 turns): tripped=${lastSnap.tripped}, piTool=${lastSnap.piTool}, piBackup=${lastSnap.piBackup}`);
assert.ok(lastSnap.tripped && lastSnap.piTool <= 0.05 && lastSnap.piBackup > 1.0, "Critic circuit-breaker must trip and failover");

// Export data/telemetry_30_stages.csv
const dataDir = path.join(repoRoot, "data");
fs.mkdirSync(dataDir, { recursive: true });
const csvPath = path.join(dataDir, "telemetry_30_stages.csv");
fs.writeFileSync(csvPath, stagesToCSV(results), "utf8");
console.log(`Wrote 30-stage telemetry CSV to ${csvPath} (${results.length} stages).`);
console.log("ALL CORE ASSERTIONS PASSED!");
