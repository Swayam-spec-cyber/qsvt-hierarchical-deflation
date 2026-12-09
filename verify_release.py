# -*- coding: utf-8 -*-
"""
verify_release.py -- Independent tamper-resistant verifier for qsvt_study.py releases.

Performs:
  - Source SHA-256 & manifest completeness verification
  - Path-traversal protection on all CSV-referenced artifacts
  - E1-E8 table completeness, uniqueness & mathematical invariant checks
  - E5 full reconstruction of all 216 combined coverage/median/p95 stats from saved draws
  - E6 full stored phase-sequence evaluation (both +1/-1 branches) on every matrix eigenvalue,
    phase symmetry, Q orthonormality, matrix regeneration, independent scalar & p0 reconstruction,
    full outcome histogram reconstruction, and prospective fixed-accuracy formula verification
  - Optional --self-test mode verifying that 5 tampering scenarios are rejected on disposable copies
"""

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.fft import dct


def safe_child(base_dir: Path, rel_name: str) -> Path:
    """Resolve a relative artifact path safely inside base_dir (blocks path traversal)."""
    if not isinstance(rel_name, str) or not rel_name.strip():
        raise ValueError(f"Empty or invalid artifact filename: {rel_name!r}")
    base = base_dir.resolve()
    target = (base / rel_name).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: {rel_name!r} escapes {base}") from exc
    if not target.exists():
        raise FileNotFoundError(f"Referenced artifact does not exist: {target}")
    return target


def read_exact_csv(base_dir: Path, rel_name: str) -> pd.DataFrame:
    return pd.read_csv(safe_child(base_dir, rel_name), float_precision="round_trip")


def ehlich_zeller_cert(c_odd, oversample=16):
    c_odd = np.asarray(c_odd, dtype=np.float64)
    d = 2 * len(c_odd) - 1
    M = int(2 ** np.ceil(np.log2(max(2048, oversample * d))))
    M = min(M, 2 ** 20)
    if M <= d:
        raise ValueError(f"Ehlich-Zeller guard violated: M={M} <= d={d}")
    a = np.zeros(M + 1, dtype=np.float64)
    a[1 : d + 1 : 2] = 0.5 * c_odd
    vals = dct(a, type=1, norm=None)
    return float(np.max(np.abs(vals[:M])) / np.cos(np.pi * d / (2.0 * M)))


def eval_full_lcu_qsp(phi_full, x):
    """Independently multiply the ENTIRE stored phase sequence on both (+1, -1) LCU branches."""
    x = np.asarray(x, dtype=np.float64)
    ss = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    branches = []
    for sign in (1.0, -1.0):
        u = np.full(len(x), np.exp(sign * 1j * phi_full[-1]), dtype=np.complex128)
        v = np.zeros_like(u)
        for ph in phi_full[-2::-1]:
            ep = np.exp(sign * 1j * ph)
            em = np.conj(ep)
            u_new = (x * u + 1j * ss * v) * ep
            v_new = (1j * ss * u + x * v) * em
            u, v = u_new, v_new
        branches.append(u)
    return (branches[0] - branches[1]) / 2j


def load_study_module(directory: Path):
    """Load matrix generators & E6 plan from qsvt_study.py alongside verifier or release."""
    candidates = [directory / "qsvt_study.py", Path(__file__).with_name("qsvt_study.py")]
    for cand in candidates:
        if cand.exists():
            spec = importlib.util.spec_from_file_location("qsvt_study_ref", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, cand
    raise FileNotFoundError("Could not find qsvt_study.py to verify source SHA-256 and matrix generators.")


def verify(directory: Path, verbose=True):
    directory = directory.resolve()
    manifest = json.loads(safe_child(directory, "manifest.json").read_text())
    requested = set(manifest["requested"])
    completed = set(manifest["completed"])
    mode = manifest["config"]["mode"]
    skipped_notes = []

    if manifest.get("failures") or requested != completed:
        raise ValueError(f"Incomplete or failed run in manifest: {manifest.get('failures')}")

    study_mod, study_path = load_study_module(directory)
    actual_sha = hashlib.sha256(study_path.read_bytes()).hexdigest()
    if actual_sha != manifest["source_sha256"]:
        raise ValueError(f"Source SHA-256 mismatch: {study_path} vs manifest.json")

    if verbose:
        print(f"[verify_release] Auditing {directory.name} (mode={mode}, engine={manifest.get('actual_engine')})")

    # E1: Multi-level HODLR + per-block table + Schur vs PAP
    if "E1" in requested:
        e1 = read_exact_csv(directory, "E1_rank_hodlr.csv")
        e1b = read_exact_csv(directory, "E1_rank_hodlr_blocks.csv")
        e1s = read_exact_csv(directory, "E1_schur_vs_projection_rank.csv")
        if e1.empty or e1b.empty or e1s.empty:
            raise ValueError("E1 tables missing or empty")
        if not e1["all_blocks_within_bound"].all() or not e1b["within_bound"].all():
            raise ValueError("E1 Theorem 1 bound (r' <= r + k) violated")
        if (e1s["update_rank_schur"] > e1s["k"]).any() or (e1s["update_rank_projection"] > 2 * e1s["k"]).any():
            raise ValueError("E1 approximate-Q rank bound (Schur<=k, PAP<=2k) violated")

    # E2: Scaling, normalization & structured classical baselines
    if "E2" in requested:
        e2 = read_exact_csv(directory, "E2_scaling_timing.csv")
        fits = read_exact_csv(directory, "E2_exponent_fits.csv")
        base = read_exact_csv(directory, "E2_structured_baselines.csv")
        if e2.empty or fits.empty or base.empty:
            raise ValueError("E2 tables missing or empty")
        exp_e2 = 10 if mode == "full" else 6
        if len(e2) != exp_e2 or e2.duplicated(["family", "N"]).any():
            raise ValueError(f"E2 completeness/uniqueness failed: len={len(e2)} (exp {exp_e2})")
        req_fin = ["kappa", "kappa_k8", "kappa_k5pct", "kappa_top5_ideal",
                   "kappa_lcu_pap_k8", "kappa_lcu_pap_k5pct", "kappa_lcu_pap_top5"]
        if not np.all(np.isfinite(e2[req_fin].values)):
            raise ValueError("E2 contains non-finite conditioning or LCU values")
        # Ensure dense fallbacks are never mislabeled as finite Lanczos timings
        for tag in ("k8", "k5pct"):
            fb = e2[f"dense_fallback_{tag}"].astype(bool)
            if fb.any() and np.isfinite(e2.loc[fb, f"t_lanczos_{tag}"]).any():
                raise ValueError(f"E2 reported finite Lanczos time on dense_fallback_{tag}=True row")
        if (base["max_residual"] > 1e-6).any():
            raise ValueError(f"E2 structured baseline residual too high: {base['max_residual'].max()}")

    # E3: Convergence + per-trial flag reconstruction
    if "E3" in requested:
        e3 = read_exact_csv(directory, "E3_convergence.csv")
        if e3.empty:
            raise ValueError("E3_convergence.csv is empty")
        exp_e3 = 114 if mode == "full" else 48
        if len(e3) != exp_e3 or e3.duplicated(["family", "seed", "N", "method"]).any():
            raise ValueError(f"E3 completeness/uniqueness failed: len={len(e3)} (exp {exp_e3})")
        target_fid = float(manifest["config"]["target_fidelity"])
        for row in e3.itertuples():
            tr = read_exact_csv(directory, f"E3_{row.family}_seed{row.seed}_N{row.N}_{row.method}.csv")
            if len(tr) != row.n_trials or tr["trial"].nunique() != row.n_trials:
                raise ValueError(f"E3 trial completeness error: {row.family} N={row.N} {row.method}")
            if not np.array_equal((tr["fidelity"] >= target_fid).values, tr["converged"].values):
                raise ValueError(f"E3 converged flag mismatch: {row.family} {row.method}")
            if not np.isclose(tr["converged"].mean(), row.conv_rate, atol=1e-12):
                raise ValueError(f"E3 conv_rate mismatch: {row.family} {row.method}")

    # E4: SPAI controls + product-encoding no-go bound
    if "E4" in requested:
        e4 = read_exact_csv(directory, "E4_spai.csv")
        exp_e4 = 234 if mode == "full" else 60
        if len(e4) != exp_e4 or e4.duplicated(["family", "N", "variant", "support_budget_frac"]).any():
            raise ValueError(f"E4 completeness/uniqueness failed: len={len(e4)} (exp {exp_e4})")
        full = e4[np.isclose(e4["support_budget_frac"], 1.0)]
        if full.empty or not np.allclose(full["kappa_spai"], 1.0, atol=1e-5):
            raise ValueError("E4 full-support inverse control failed")
        singular = e4["numerical_rank"] < e4["N"]
        if not np.isinf(e4.loc[singular, "kappa_spai"]).all():
            raise ValueError("E4 singular preconditioned system reported finite kappa")
        if (e4["kappa_Q_ratio"] < 1.0 - 1e-9).any():
            raise ValueError("E4 product block-encoding no-go bound (<1) violated")

    # E5: Strict 4-status isolated checks + full draw reconstruction of combined 216-run sweep
    if "E5" in requested:
        wt = read_exact_csv(directory, "E5_zne_weights.csv")
        iso = read_exact_csv(directory, "E5_isolated_terms.csv")
        comb = read_exact_csv(directory, "E5_combined_216.csv")
        if wt.empty or iso.empty or comb.empty:
            raise ValueError("E5 tables missing or empty")
        allowed_iso = {"NUMERICAL_BOUND_PASS", "NUMERICAL_BOUND_FAIL", "ROUNDOFF_LIMITED", "ASSUMPTION_FAILED"}
        if not set(iso["status"].unique()).issubset(allowed_iso):
            raise ValueError(f"E5 unknown status values: {set(iso['status'].unique())}")
        if (iso["status"] == "NUMERICAL_BOUND_FAIL").any():
            raise ValueError("E5 isolated certified Theorem-2 inequality failed")
        cp = iso[iso["status"] == "NUMERICAL_BOUND_PASS"]
        non_cp = iso[iso["status"] != "NUMERICAL_BOUND_PASS"]
        floor = float(manifest["config"].get("roundoff_floor", 1e-12))
        if (cp["measured"] < floor).any() or (cp["bound"] < floor).any():
            raise ValueError("E5 NUMERICAL_BOUND_PASS contains roundoff-limited rows")
        if (cp["measured"] > cp["bound"] * (1.0 + 1e-9)).any():
            raise ValueError("E5 NUMERICAL_BOUND_PASS violates literal inequality")
        if not cp["holds"].all() or non_cp["holds"].any():
            raise ValueError("E5 holds flag inconsistent with NUMERICAL_BOUND_PASS status")

        if mode == "full" and len(comb) != 216:
            raise ValueError(f"E5 full mode expected 216 rows, found {len(comb)}")
        if not (comb["reconstruction"] == "orthogonal_projection").all():
            raise ValueError("E5 combined sweep did not use orthogonal_projection")
        if not comb["poly_converged"].all() or comb["coverage"].min() < 0.95:
            raise ValueError(f"E5 combined convergence/coverage failed: min cov={comb['coverage'].min()}")

        # Independently reconstruct median, p95 and coverage from saved raw noise draws
        with np.load(safe_child(directory, "E5_combined_draws.npz"), allow_pickle=False) as dr:
            err_draws = dr["err_draws"]
            det_errs = dr["det_errs"]
            noise_draws = dr["noise_draws"]
            bounds = dr["bounds"]
            if err_draws.shape[0] != len(comb):
                raise ValueError("E5_combined_draws.npz row count mismatch")
            if not np.allclose(np.abs(det_errs[:, None] + noise_draws), err_draws, rtol=1e-12, atol=1e-14):
                raise ValueError("E5 saved err_draws disagree with |det_errs + noise_draws|")
            rec_med = np.median(err_draws, axis=1)
            rec_p95 = np.quantile(err_draws, 0.95, axis=1)
            rec_cov = np.mean(err_draws <= bounds[:, None], axis=1)
            if not np.allclose(rec_med, comb["err_med"].values, rtol=1e-10, atol=1e-13):
                raise ValueError("E5 reconstructed err_med disagrees with CSV")
            if not np.allclose(rec_p95, comb["err_p95"].values, rtol=1e-10, atol=1e-13):
                raise ValueError("E5 reconstructed err_p95 disagrees with CSV")
            if not np.allclose(rec_cov, comb["coverage"].values, rtol=1e-10, atol=1e-13):
                raise ValueError("E5 reconstructed coverage disagrees with CSV")

    # E6: Full plan completeness, full stored phase multiplication, operator & histogram reconstruction
    if "E6" in requested:
        circuits = read_exact_csv(directory, "E6_qsp_circuit.csv")
        shots = read_exact_csv(directory, "E6_shot_noise.csv")
        costs = read_exact_csv(directory, "E6_fixed_accuracy_cost.csv")

        if circuits["exp_id"].duplicated().any():
            raise ValueError("Duplicate exp_id in E6_qsp_circuit.csv")
        if shots.duplicated(["exp_id", "n_shots"]).any():
            raise ValueError("Duplicate (exp_id, n_shots) in E6_shot_noise.csv")
        if costs.duplicated(["exp_id", "absolute_tolerance"]).any():
            raise ValueError("Duplicate (exp_id, absolute_tolerance) in E6_fixed_accuracy_cost.csv")

        # Verify exact planned experiment set (including scalar-budget runs)
        state_plan, scalar_plan = study_mod.build_e6_plan(mode)
        expected_ids = set()
        for fam, sizes in state_plan:
            for N in sizes:
                if fam == "BIE_log_kernel_SPD":
                    regs = [("k=0 (Undeflated)", 0), ("Largest-mag. 5% (ideal norm.)", max(3, int(round(0.05 * N)))),
                            ("Largest-mag. 10% (ideal norm.)", max(6, int(round(0.10 * N))))]
                else:
                    regs = [("k=0 (Undeflated)", 0), ("Fixed k=8", 8),
                            ("5% Deflation", max(3, int(round(0.05 * N)))),
                            ("10% Deflation", max(6, int(round(0.10 * N))))]
                    if fam == "Financial_hierarchical":
                        regs.append(("Largest-mag. 5% (ideal norm.)", max(3, int(round(0.05 * N)))))
                for lbl, k in regs:
                    expected_ids.add(study_mod.slugify(f"sp_{fam}_N{N}_k{k}_{lbl}"))
        for fam, N, lbl, k, _, eps_tol in scalar_plan:
            expected_ids.add(study_mod.slugify(f"sb_{fam}_N{N}_k{k}_{lbl}_tol{eps_tol:g}"))
        actual_ids = set(circuits["exp_id"].astype(str))
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            raise ValueError(f"E6 experiment plan mismatch: missing={missing[:5]}, extra={extra[:5]}")

        allowed_st = {"SYNTHESIZED", "ESTIMATED_OVER_CAP", "POLYNOMIAL_SEARCH_FAILED", "CLASSICAL_ONLY"}
        if not set(circuits["status"].unique()).issubset(allowed_st):
            raise ValueError(f"E6 invalid status present: {set(circuits['status'].unique())}")

        valid = circuits[circuits["status"] == "SYNTHESIZED"]
        if valid.empty or shots.empty or len(costs) != 2 * len(circuits):
            raise ValueError("E6 missing synthesized circuits, shots, or fixed-accuracy rows")

        # Unitarity NaN rule: skipped check must be NaN, never 0.0
        not_chk = ~circuits["unitarity_checked"].astype(bool)
        if not_chk.any() and np.isfinite(circuits.loc[not_chk, "unitarity_err"]).any():
            raise ValueError("E6 recorded finite unitarity_err when unitarity_checked=False")
        if not_chk.any():
            skipped_notes.append(f"E6 unitarity not checked on {int(not_chk.sum())} unsynthesized/skipped rows")

        reconstructed_map = {}
        for row in valid.itertuples():
            art_path = safe_child(directory, row.phase_file)
            with np.load(art_path, allow_pickle=False) as art:
                phi = art["phases"]
                coeff = art["coefficients"]
                Q = art["Q"]
                b = art["b"]
                lam = art["lam"]
                alpha = float(art["alpha"])
                gamma = float(art["gamma"])

            if not (np.isfinite(phi).all() and np.isfinite(coeff).all() and np.isfinite(Q).all() and np.isfinite(b).all()):
                raise ValueError(f"Non-finite values in {row.phase_file}")
            if len(phi) != int(row.poly_degree_d) + 1 or len(phi) != 2 * len(coeff):
                raise ValueError(f"Phase/coefficient/degree mismatch in {row.phase_file}")
            if not np.array_equal(phi, phi[::-1]):
                raise ValueError(f"Stored phases are not symmetric in {row.phase_file}")
            if Q.shape[1] > 0:
                orth_err = float(la.norm(Q.T @ Q - np.eye(Q.shape[1]), 2))
                if orth_err > 1e-8:
                    raise ValueError(f"Saved Q not orthonormal (err={orth_err:.2e}) in {row.phase_file}")

            cert = ehlich_zeller_cert(coeff)
            if cert > 1.0 or not np.isclose(cert, row.ez_sup_cert, rtol=1e-6):
                raise ValueError(f"Ehlich-Zeller certificate mismatch in {row.phase_file}: {cert}")

            # Independent matrix regeneration & full-sequence operator check on every eigenvalue
            A = study_mod.make_matrix(row.family, int(row.N))
            if float(la.norm(A - A.T, 2)) > 1e-14:
                raise ValueError(f"Regenerated matrix not symmetric: {row.family} N={row.N}")
            P = np.eye(int(row.N)) - Q @ Q.T
            Ap = 0.5 * (P @ A @ P + (P @ A @ P).T)
            H = Ap / alpha
            x_ev, V_ev = la.eigh(H)
            x_clip = np.clip(x_ev, -1.0, 1.0)
            k_def = int(row.k_defl)
            order = np.argsort(np.abs(x_ev))
            if k_def > 0:
                null_max = float(np.max(np.abs(x_ev[order[:k_def]])))
                if null_max > 1e-8:
                    raise ValueError(f"Nullspace check failed (max={null_max:.2e}) for {row.exp_id}")
            keep = order[k_def:]
            gap_rec = float(np.min(np.abs(x_ev[keep])) * alpha)
            if not np.isclose(gap_rec, row.active_gap_min, rtol=1e-7, atol=1e-12):
                raise ValueError(f"Active gap mismatch for {row.exp_id}")

            # Multiply ENTIRE stored phase sequence (both branches) on full matrix spectrum
            f_full = eval_full_lcu_qsp(phi, x_clip)
            cc = np.zeros(2 * len(coeff), dtype=np.float64)
            cc[1::2] = coeff
            poly_ev = np.polynomial.chebyshev.chebval(x_clip, cc)
            full_op_err = float(np.max(np.abs(f_full - poly_ev)))
            if full_op_err > 1e-8:
                raise ValueError(f"Full-sequence QSP operator error {full_op_err:.2e} > 1e-8 in {row.exp_id}")
            act_inv_err = float(np.max(np.abs(x_clip[keep] * poly_ev[keep] / gamma - 1.0)))
            if act_inv_err > row.target_rel_err + 1e-7:
                raise ValueError(f"Actual spectral inverse residual {act_inv_err:.3e} exceeds target for {row.exp_id}")

            # Independently reconstruct F_true, F_null, scale, P_succ, F_estimate, p0
            bp = P @ b
            bn = float(la.norm(bp))
            bh = bp / bn
            wt_v = V_ev.T @ bh
            F_null = float(np.sum((Q.T @ b) ** 2 / lam)) if k_def > 0 else 0.0
            scale = (bn ** 2) / (gamma * alpha)
            signal = float(np.real(np.sum((wt_v ** 2) * f_full)))
            F_est_rec = F_null + scale * signal
            F_true_rec = float(b @ la.solve(A, b))
            p_succ_rec = float(np.sum((wt_v ** 2) * (np.abs(f_full) ** 2)))
            p0_rec = 0.5 * (1.0 + signal)

            if abs(F_true_rec - row.F_true) > 1e-7 * max(1.0, abs(F_true_rec)):
                raise ValueError(f"F_true mismatch for {row.exp_id}")
            if abs(F_est_rec - row.F_estimate) > 1e-6 * max(1.0, abs(F_est_rec)):
                raise ValueError(f"F_estimate mismatch for {row.exp_id}")
            if not np.isclose(scale, row.scalar_scale, rtol=1e-8, atol=1e-12):
                raise ValueError(f"scalar_scale mismatch for {row.exp_id}")
            if abs(p_succ_rec - row.P_succ) > 1e-7:
                raise ValueError(f"P_succ mismatch for {row.exp_id}")
            if row.rank_excess_minus_k > 0:
                raise ValueError(f"E6 Theorem 1 violation for {row.exp_id}")

            reconstructed_map[row.exp_id] = dict(
                F_null=F_null, scale=scale, p0=p0_rec, F_true=F_true_rec, N=int(row.N),
                poly_degree_d=int(row.poly_degree_d),
            )

        # Every shot row must map to a valid synthesized exp_id
        if not set(shots["exp_id"]).issubset(reconstructed_map.keys()):
            raise ValueError("E6_shot_noise.csv contains exp_id not in synthesized circuits")

        # Require all 4 shot budgets on ALL required sampled state_prep AND ALL scalar_budget runs
        expected_sampled = valid[
            (valid["run_kind"] == "scalar_budget")
            | (
                (valid["run_kind"] == "state_prep")
                & (valid["N"].isin([64, 128]))
                & (valid["family"].isin(["BIE_log_kernel", "Financial_hierarchical", "BIE_log_kernel_SPD"]))
            )
        ]
        req_budgets = {1000, 10000, 100000, 1000000}
        expected_reps = 30 if mode == "full" else 10

        for row in expected_sampled.itertuples():
            sh_sub = shots[shots["exp_id"] == row.exp_id]
            if set(sh_sub["n_shots"].astype(int)) != req_budgets:
                raise ValueError(f"Missing required shot budget for {row.exp_id}: got {set(sh_sub['n_shots'])}")

            info = reconstructed_map[row.exp_id]
            tf = sh_sub["trial_file"].iloc[0]
            hf = sh_sub["hist_file"].iloc[0]
            tr = read_exact_csv(directory, tf)
            with np.load(safe_child(directory, hf), allow_pickle=False) as hnpz:
                h_budgets = hnpz["shot_budgets"]
                h_counts = hnpz["hist_counts"]
                p_cond = hnpz["p_cond"]

            for srow in sh_sub.itertuples():
                if abs(srow.hadamard_p0 - info["p0"]) > 1e-8:
                    raise ValueError(f"Hadamard p0 mismatch for {row.exp_id}")
                g = tr[tr["shots"] == int(srow.n_shots)]
                if len(g) != expected_reps or g["replicate"].nunique() != expected_reps:
                    raise ValueError(f"Replicate completeness failed for {row.exp_id} shots={srow.n_shots}")
                if ((g["hadamard_hits"] < 0) | (g["hadamard_hits"] > g["shots"]) |
                        (g["postselected"] < 0) | (g["postselected"] > g["shots"])).any():
                    raise ValueError(f"Invalid shot counts in {tf}")
                F_rec = info["F_null"] + info["scale"] * (2.0 * (g["hadamard_hits"] / g["shots"]) - 1.0)
                if not np.allclose(F_rec.values, g["F_estimate"].values, rtol=1e-8, atol=1e-8):
                    raise ValueError(f"Trial F_estimate disagrees with independently reconstructed operator in {tf}")
                if not np.isclose(np.mean(np.abs(F_rec - info["F_true"])), srow.F_abs_error_mean, rtol=1e-8, atol=1e-8):
                    raise ValueError(f"Aggregate F_abs_error_mean mismatch for {row.exp_id}")
                if not np.isclose(np.std(F_rec), srow.F_std_emp, rtol=1e-8, atol=1e-8):
                    raise ValueError(f"Aggregate F_std_emp mismatch for {row.exp_id}")

                # Independently reconstruct distribution fidelity from saved full histograms
                bi = int(np.where(h_budgets == int(srow.n_shots))[0][0])
                cmat = h_counts[bi]
                if not np.array_equal(cmat.sum(axis=1), g["postselected"].values):
                    raise ValueError(f"Histogram totals disagree with postselected counts in {hf}")
                dfids = []
                for rep_i in range(cmat.shape[0]):
                    ns = int(cmat[rep_i].sum())
                    dfids.append(float(np.sum(np.sqrt((cmat[rep_i] / ns) * p_cond)) ** 2) if ns > 0 else np.nan)
                if not np.isclose(float(np.nanmean(dfids)), srow.dist_fidelity_mean, rtol=1e-9, atol=1e-11):
                    raise ValueError(f"Reconstructed dist_fidelity_mean disagrees with CSV for {row.exp_id}")

        # Verify cost table links 1-to-1 with circuits and matches independently reconstructed scale
        if set(costs["exp_id"].astype(str)) != actual_ids:
            raise ValueError("E6_fixed_accuracy_cost.csv exp_id set disagrees with E6_qsp_circuit.csv")
        for crow in costs.itertuples():
            if crow.exp_id in reconstructed_map:
                info_c = reconstructed_map[crow.exp_id]
                if not np.isclose(float(crow.scalar_scale), info_c["scale"], rtol=1e-8, atol=1e-12):
                    raise ValueError(f"Cost-table scalar_scale disagrees with reconstructed operator for {crow.exp_id}")
            if crow.prospective_status == "PROSPECTIVE_BUDGET_COMPUTED":
                tol = float(crow.absolute_tolerance)
                headroom = tol - float(crow.deterministic_budget)
                if headroom <= 0.0:
                    raise ValueError(f"Non-positive headroom on PROSPECTIVE_BUDGET_COMPUTED: {crow.exp_id}")
                exp_sh = max(1, math.ceil(2.0 * (float(crow.scalar_scale) ** 2) * math.log(40.0) / (headroom ** 2)))
                exp_calls = float(exp_sh) * float(crow.ideal_oracle_queries_per_shot)
                rtol_eff = max(1e-9, 1e-11 * (tol / headroom))
                if (not np.isclose(float(crow.prospective_shots), float(exp_sh), rtol=rtol_eff, atol=1.0)
                        or not np.isclose(float(crow.prospective_signal_calls), exp_calls, rtol=rtol_eff, atol=float(crow.ideal_oracle_queries_per_shot))):
                    raise ValueError(f"Prospective fixed-accuracy budget mismatch for {crow.exp_id}")
            elif crow.prospective_status == "DETERMINISTIC_BUDGET_EXCEEDS_TARGET":
                if float(crow.deterministic_budget) + 1e-15 < float(crow.absolute_tolerance):
                    raise ValueError(f"False POLY_BIAS_BOUND_EXCEEDS_TARGET on {crow.exp_id}")

    # E7 & E8
    if "E7" in requested:
        e7 = read_exact_csv(directory, "E7_deflation_gain.csv")
        exp_e7 = 12 if mode == "full" else 6
        if len(e7) != exp_e7 or e7.duplicated(["matrix", "N"]).any():
            raise ValueError(f"E7 completeness/uniqueness failed: len={len(e7)} (exp {exp_e7})")
        if not np.all(np.isfinite(e7[["kappa", "gain_smallest", "gain_largest_ideal"]].values)):
            raise ValueError("E7 table contains non-finite values")
    if "E8" in requested:
        e8 = read_exact_csv(directory, "E8_perturbation.csv")
        e8r = read_exact_csv(directory, "E8_random_draws.csv")
        if len(e8) != 8 or len(e8r) != 80 or e8.duplicated(["family", "nu_A"]).any():
            raise ValueError(f"E8 completeness failed: summary={len(e8)}, draws={len(e8r)}")
        if not (np.allclose(e8["ratio_A"], 1.0, atol=1e-2) and np.allclose(e8["ratio_Ap"], 1.0, atol=1e-2)):
            raise ValueError("E8 aligned perturbation attainment ratio departed from 1.0")
        for row in e8.itertuples():
            g = e8r[(e8r["family"] == row.family) & np.isclose(e8r["nu_A"], row.nu_A)]
            if len(g) != 10 or not np.isclose(g["err_A"].median(), row.typical_random_A, rtol=1e-10):
                raise ValueError(f"E8 random-draw median reconstruction failed for {row.family} nu={row.nu_A}")

    # Figures check when full E1-E8 suite was requested
    if requested == {f"E{i}" for i in range(1, 9)}:
        for stem in (
            "Fig1_RankBudget", "Fig2_ZNE_Weights", "Fig3_Theorem2_IsolatedTerms",
            "Fig4_Theorem2_Combined216", "Fig5_Scaling_Timing", "Fig6_Convergence",
            "Fig7_SPAI", "Fig8_QSP_Shots", "Fig9_Gain_and_Perturbation",
        ):
            safe_child(directory, f"{stem}.pdf")
            safe_child(directory, f"{stem}.png")

    from strict_checks import check_release
    check_release(directory, study_mod, manifest)
    if verbose:
        print("Requested numerical consistency checks passed:", ", ".join(sorted(requested)))
        if skipped_notes:
            print("  Notes / non-applicable checks:", "; ".join(skipped_notes))
        print("  Scope: validates saved numerical artifacts and ideal-oracle operator action; "
              "does not certify gate-level block-encoding compilation or hardware execution.")


def run_negative_tests(directory: Path):
    """Run 5 adversarial tamper tests on disposable temp copies and assert every one is rejected."""
    print("\n[verify_release --self-test] Running 5 adversarial negative tests on disposable copies...")

    def expect_reject(label, mutator):
        with tempfile.TemporaryDirectory(prefix="qst_neg_") as tmp:
            dst = Path(tmp) / "copy"
            shutil.copytree(directory, dst)
            mutator(dst)
            try:
                verify(dst, verbose=False)
            except Exception as ex:
                print(f"  [PASS - REJECTED] {label}: {type(ex).__name__}: {ex}")
                return
            raise AssertionError(f"Negative test FAILED (verifier accepted tampered copy): {label}")

    # Test 1: Alter the last stored phase in the first synthesized .npz
    def mut_last_phase(d):
        c = pd.read_csv(d / "E6_qsp_circuit.csv")
        pf = d / c[c.status == "SYNTHESIZED"].iloc[0]["phase_file"]
        data = dict(np.load(pf, allow_pickle=False))
        ph = data["phases"].copy()
        ph[-1] += 0.3
        data["phases"] = ph
        np.savez_compressed(pf, **data)

    # Test 2: Delete all scalar_budget shot rows
    def mut_drop_scalar_shots(d):
        sh = pd.read_csv(d / "E6_shot_noise.csv")
        sh[sh["run_kind"] != "scalar_budget"].to_csv(d / "E6_shot_noise.csv", index=False)

    # Test 3: Duplicate an E6 circuit row
    def mut_dup_row(d):
        c = pd.read_csv(d / "E6_qsp_circuit.csv")
        pd.concat([c, c.iloc[[0]]], ignore_index=True).to_csv(d / "E6_qsp_circuit.csv", index=False)

    # Test 4: Path traversal in phase_file column
    def mut_path_traversal(d):
        c = pd.read_csv(d / "E6_qsp_circuit.csv")
        idx = c[c.status == "SYNTHESIZED"].index[0]
        c.loc[idx, "phase_file"] = "../../etc/passwd"
        c.to_csv(d / "E6_qsp_circuit.csv", index=False)

    # Test 5: Symmetric tampering of both endpoints (+0.3 rad) -> caught by full operator check
    def mut_sym_phases(d):
        c = pd.read_csv(d / "E6_qsp_circuit.csv")
        pf = d / c[c.status == "SYNTHESIZED"].iloc[0]["phase_file"]
        data = dict(np.load(pf, allow_pickle=False))
        ph = data["phases"].copy()
        ph[0] += 0.3
        ph[-1] += 0.3
        data["phases"] = ph
        np.savez_compressed(pf, **data)

    expect_reject("Altered last stored QSP phase (+0.3 rad)", mut_last_phase)
    expect_reject("Symmetrically altered QSP endpoints (+0.3 rad)", mut_sym_phases)
    expect_reject("Removed scalar-budget shot rows", mut_drop_scalar_shots)
    expect_reject("Duplicated E6 circuit configuration", mut_dup_row)
    expect_reject("CSV path-traversal injection (../../etc/passwd)", mut_path_traversal)
    print("All 5 negative tests passed (every tampered release was rejected).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Independent verifier for qsvt_study.py releases.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--self-test", action="store_true", help="Also run 5 adversarial tamper tests on disposable copies.")
    args = parser.parse_args()
    verify(args.directory, verbose=True)
    if args.self_test:
        run_negative_tests(args.directory)
