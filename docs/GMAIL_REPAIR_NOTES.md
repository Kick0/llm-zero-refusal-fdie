# Archive Consolidation & Code Repair Log

This repository consolidates all mathematics, Lean 4 proofs, runtime watchdog modules, and PyTorch-to-Ollama weight-folding code covering LLM refusal-signal isolation and zero-refusal FDIE constructive pivoting.

## Source Code Repairs Applied Before Packaging
Plain-text code transmitted via email suffered automatic TLD link-rewriting on method calls ending in `.to`, `.cat`, and `.pt`. All 11 corrupted occurrences in `scripts/extract_and_fold_ollama.py` (`mat_d_by_k.to`, `centered_n_by_d.to`, `acts_*.to`, `torch.cat`, `v.to`, `mod.weight.data.to`, `post_norm_g.to`, `mod.bias.data.to`, `b_new.to`, `model.to`, and `"fdie_subspaces.pt"`) were stripped and restored to clean Python syntax, then verified via `python scripts/extract_and_fold_ollama.py --selftest` (`fp64` orthogonality error `9.42e-17`, cone leak `< 2.8e-16`).

## References
- Gmail search query: `"Refusal" OR "B_clean" OR "RefusalSignals"`
