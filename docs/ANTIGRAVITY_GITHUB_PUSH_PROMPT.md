# Antigravity Task: Verify, Compile & Push `Kick0/llm-zero-refusal-fdie` (v17)

1. Verify all 19 Lean 4 modules (166 zero-sorry theorems):
   `python3 scripts/audit_all_lean_proofs.py`
2. Run all 42 float64 unit tests + Ollama weight-folding & benchmark self-tests:
   `python3 -m unittest discover -s tests -v`
   `python3 scripts/extract_and_fold_ollama.py --selftest`
   `python3 scripts/benchmark_tier3_ollama.py --selftest`
3. Compile Lean 4 suite (if `lake` is installed):
   `python3 scripts/compile_and_verify_lean4.py`
4. Commit, tag `v1.7.0`, and push to `https://github.com/Kick0/llm-zero-refusal-fdie.git`:
   `bash ./scripts/push_to_github.sh https://github.com/Kick0/llm-zero-refusal-fdie.git`
