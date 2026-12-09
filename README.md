# Classical Spectral Deflation of Dense Hierarchical Operators for QSVT (QST-106003)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hardware: CPU-Only](https://img.shields.io/badge/hardware-CPU--only-lightgrey.svg)](#quick-start)

Reproducible numerical pipeline, independent release verifier, and 13-test adversarial corruption suite accompanying the IOP *Quantum Science and Technology* submission (**QST-106003**):
> **Classical Spectral Deflation of Dense Hierarchical Operators for Quantum Singular Value Transformation**

---

## Scope & Scientific Framing

This repository provides a **classical numerical simulation** of a hybrid spectral-deflation architecture for Quantum Singular Value Transformation (QSVT), including explicit Symmetric-QSP phase synthesis, ideal-oracle unitary evaluation, and finite-shot binomial/multinomial readout simulation.

- **What this study establishes:** Multi-level HODLR off-diagonal rank preservation under spectral deflation (Theorem 1), encoding-aware normalization separation (ideal spectral norm vs. LCU), algebraic product block-encoding no-go bounds for static-pattern SPAI preconditioning, conservative end-to-end error decomposition (Theorem 2), dual hybrid/complement QSVT convergence diagnostics, and explicit Symmetric-QSP phase synthesis up to odd degree $d = 19{,}869$ with Ehlich–Zeller sup-norm certification.
- **What this study does *not* claim:** It is **not** a quantum hardware execution, a compiled gate-level hierarchical block-encoding resource estimate, or an end-to-end quantum speedup claim. Plain Hadamard-test scalar readout at $\epsilon = 0.01$ absolute accuracy requires $10^8$–$10^{14}$ ideal-oracle signal calls on the nontrivial test cases; structured classical baselines (Toeplitz and Woodbury) are explicitly benchmarked alongside dense LU.

---

## Repository Layout

```text
.
├── qsvt_study.py          # Core numerical pipeline: experiments E1–E8, figures Fig1–Fig9, KEY_NUMBERS.txt
├── verify_release.py      # Primary artifact & full-sequence QSP operator verifier
├── strict_checks.py       # Independent reverse-traversal QSP replay, E3/E5/E6/E8 consistency checks
├── negative_tests.py      # 13 deliberate corruption regression tests on disposable copies
├── run_release.py         # Single-command orchestrator (single-threaded BLAS, provenance, archival ZIP)
├── requirements.txt       # Minimal CPU-only dependencies (NumPy, SciPy, Pandas, Matplotlib; optional Numba)
├── CITATION.cff           # Machine-readable citation metadata (GitHub "Cite this repository")
├── LICENSE                # MIT License
└── notebooks/
    └── QST_106003_Final_Kaggle.ipynb   # 1-click Kaggle CPU notebook (Accelerator: None)
```

---

## Experiments Overview (`E1`–`E8`)

| ID | Focus | Key Artifacts Generated |
| :---: | :--- | :--- |
| **E1** | Theorem 1: Multi-level HODLR rank budget ($r' \le r + k$) across both spectral ends & Schur vs. $PAP$ rank comparison | `E1_rank_hodlr.csv`, `E1_rank_hodlr_blocks.csv`, `E1_schur_vs_projection_rank.csv`, `Fig1_RankBudget.pdf` |
| **E2** | Conditioning scaling ($N = 128$–$2048$), spectral vs. LCU normalization, dense LU & structured (Toeplitz/Woodbury) baselines | `E2_scaling_timing.csv`, `E2_exponent_fits.csv`, `E2_structured_baselines.csv`, `Fig5_Scaling_Timing.pdf` |
| **E3** | 30-trial odd-QSVT convergence under **dual criteria**: total hybrid fidelity ($F_{\text{tot}} \ge 0.99$) & quantum-only complement fidelity ($F_\perp \ge 0.99$) | `E3_convergence.csv`, `E3_*.csv` per-trial logs, `Fig6_Convergence.pdf` |
| **E4** | Static-pattern SPAI support sweep ($s \in [5\%, 100\%]$) & algebraic product block-encoding no-go check ($\kappa_Q / \kappa(A) \ge 1$) | `E4_spai.csv`, `Fig7_SPAI.pdf` |
| **E5** | Theorem 2 isolated checks (`NUMERICAL_BOUND_PASS` / `ROUNDOFF_LIMITED` / `ASSUMPTION_FAILED`), exterior ZNE weights, and 216-run combined sweep with saved draws | `E5_zne_weights.csv`, `E5_isolated_terms.csv`, `E5_combined_216.csv`, `E5_combined_draws.npz`, `Fig2`–`Fig4` |
| **E6** | Explicit Symmetric-QSP synthesis ($d \le 20{,}001$), Ehlich–Zeller DCT-I certification, ideal-unitary LCU simulation, $10^3$–$10^6$ shot sweeps, and direct binomial Hadamard demonstration at $N_{\text{prosp}}$ (200 reps) | `E6_qsp_circuit.csv`, `E6_shot_noise.csv`, `E6_fixed_accuracy_cost.csv`, `E6_prospective_trials.csv`, `E6_*.npz`, `Fig8_QSP_Shots.pdf` |
| **E7** | Ideal spectral-norm condition-number gain by spectral end across 6 operator classes | `E7_deflation_gain.csv`, `Fig9_Gain_and_Perturbation.pdf` |
| **E8** | Quadratic perturbation sensitivity (aligned generic perturbation & 10 random draws per $\nu_A$) | `E8_perturbation.csv`, `E8_random_draws.csv`, `Fig9_Gain_and_Perturbation.pdf` |

---

## Quick Start (CPU Only)

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional (recommended for full mode; accelerates high-degree QSP phase synthesis):
pip install numba
```

### 2. Fast Smoke Test (~1 minute on CPU)
Runs `E1`–`E8` on smaller grids, verifies every artifact, and executes all 13 corruption tests:
```bash
python run_release.py --mode quick --phase-cap 3501 --engine auto --self-test
```

### 3. Full Manuscript Reproduction (~10–12 minutes on Kaggle CPU with Numba)
```bash
python run_release.py --mode full --phase-cap 20001 --engine auto --self-test
```

### 4. Independently Audit an Existing Release Directory
```bash
python verify_release.py <release_dir>
python negative_tests.py <release_dir>
```

> **Kaggle Notebook:** Upload `notebooks/QST_106003_Final_Kaggle.ipynb` to Kaggle with **Accelerator: None (CPU)** and click **Run All**. Read `LAST_RUN.json` to locate the verified release directory and archival `.zip`.

---

## Independent Verification & 13 Adversarial Tests

Every release is checked automatically by `verify_release.py`, `strict_checks.py`, and `negative_tests.py`:
- **Provenance:** Source SHA-256 hashes, exact package versions (`requirements-lock.txt`), single-threaded BLAS metadata, and ARPACK-to-dense fallback disclosure (`manifest.json`).
- **Operator & Statistical Replay:** Regenerates all test matrices, multiplies the **full** stored QSP phase sequence from both directions (`verify_release.py` and `strict_checks.py`) across every eigenvalue, verifies Ehlich–Zeller certificates ($M > d$), reconstructs all E3 dual-criterion flags, E5 raw noise draws, E6 outcome histograms, E6 prospective binomial replicates (`E6_prospective_trials.csv`), and E8 random-perturbation medians.
- **13 Corruption Tests:** Automatically mutates disposable copies (phase symmetry breaks, symmetric endpoint tampering, dropped scalar-budget shots, duplicate circuit IDs, CSV path traversal, zeroed E5 bounds, NaN scalars, unitarity failures, fabricated p95 percentiles, zeroed deterministic budgets, wrong query totals, fabricated E3 complement convergence, and fabricated prospective empirical coverage) and asserts each fails with its intended `ValueError`.

---

## Methodological & Numerical Notes

1. **Query Convention:** Polynomial degree $d$ counts shared ideal-oracle signal applications per shot in a coherent phase-controlled LCU implementation (not compiled primitive gates).
2. **Normalization Accounting:** Tables separate spectral normalization (`alpha_spectral`), invariant-subspace LCU (`alpha_LCU_invariant`), and approximate-subspace projected LCU (`alpha_LCU_PAP`). Largest-magnitude deflation gains are tagged `ideal_spectral_norm_only` because LCU subtraction increases normalization above $\|A\|_2$.
3. **Oracle Calibration & Float64 Budget:** $W_\perp$ and active gaps are computed via dense eigendecomposition to validate error-budget allocation; deterministic scalar budgets include an explicit float64 engineering allowance (not an interval-arithmetic enclosure).
4. **ARPACK Fallbacks:** Clustered-spectrum cases where ARPACK falls back to dense `eigh` are logged in `manifest.json` and `KEY_NUMBERS.txt`, and their E2 timings are excluded (`NaN`) from Lanczos timing curves.

---

## Citation

If you use this code or data archive, please use GitHub's **"Cite this repository"** button (powered by `CITATION.cff`) or cite:

```bibtex
@article{QST106003_2026,
  title   = {Classical Spectral Deflation of Dense Hierarchical Operators for Quantum Singular Value Transformation},
  author  = {Author Name(s)},
  journal = {Quantum Science and Technology},
  year    = {2026},
  note    = {Manuscript ID: QST-106003 (update with final DOI upon publication)}
}
```

## License

Released under the [MIT License](LICENSE).
