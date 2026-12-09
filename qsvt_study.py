# -*- coding: utf-8 -*-
"""
qsvt_study.py -- Auditable ideal-oracle numerical pipeline for IOP QST (QST-106003).
Classical spectral deflation of dense hierarchical operators for QSVT (E1-E8).

Usage:
    python qsvt_study.py --mode full --out QST_full_results --phase-cap 20001 --engine auto
    python qsvt_study.py --mode quick --out QST_quick_smoke --phase-cap 3501 --engine auto
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import time
import traceback
import warnings
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scipy
import scipy.linalg as la
from scipy.fft import dct
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh

CONFIG = {
    "seed": 42,
    "mode": "full",
    "out_dir": "qst_results",
    "rank_tol": 1e-6,
    "lanczos_tol": 1e-10,
    "target_fidelity": 0.99,
    "deg_cap": 16385,
    "phase_cap": 20001,
    "engine": "auto",
    "n_trials": 30,
    "financial_seeds": (1, 2, 3),
    "poly_M_cap": 2 ** 20,
    "t2_poly_cap": 200001,
    "roundoff_floor": 1e-12,
}
RUN = {f"E{i}": True for i in range(1, 9)}
_FALLBACK_EVENTS = []

try:
    import numba
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
    _NUMBA_VERSION = numba.__version__
except (ImportError, AttributeError):
    _NUMBA_AVAILABLE = False
    _NUMBA_VERSION = None

USE_NUMBA = _NUMBA_AVAILABLE

PAL = {
    "blue": "#0072B2", "red": "#D55E00", "green": "#009E73", "purple": "#7E2F8E",
    "orange": "#E69F00", "sky": "#56B4E9", "gray": "#555555", "black": "#111111",
}

PAPER_FAMILIES = ["BIE_log_kernel", "Helmholtz_like", "Financial_hierarchical"]
LIMIT_FAMILY = "BIE_log_kernel_SPD"
FAM_TITLES = {
    "BIE_log_kernel": "BIE log kernel (regularized, indefinite)",
    "BIE_log_kernel_SPD": "BIE log kernel (diagonal-corrected, SPD)",
    "Helmholtz_like": "Helmholtz-like (control)",
    "Financial_hierarchical": "Financial hierarchical cov.",
}


def pick(full, quick):
    return quick if CONFIG["mode"] == "quick" else full


def out_path(name):
    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    return os.path.join(CONFIG["out_dir"], name)


def save_csv(df, name, verbose=True):
    path = out_path(name)
    df.to_csv(path, index=False)
    if verbose:
        print(f"  [SAVED] {path}")


def slugify(text):
    s = re.sub(r"(?<=\d)\.(?=\d)", "p", str(text))
    s = s.replace("%", "pct")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")


def set_pub_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "font.size": 9.0, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.85, "lines.linewidth": 1.6, "lines.markersize": 5.2,
        "grid.linestyle": ":", "grid.alpha": 0.45,
        "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#cccccc",
        "figure.dpi": 120, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, stem):
    fig.savefig(out_path(stem + ".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(out_path(stem + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_path(stem)}.pdf/.png")


def _timeit(fn):
    t0 = time.perf_counter()
    res = fn()
    return time.perf_counter() - t0, res


# ------------------------------------------------------------------------------
# Matrix generators (real symmetric test families)
# ------------------------------------------------------------------------------
def bie_log_kernel(N, eta=1e-4, spd=False):
    x = np.arange(N, dtype=np.float64) / N
    d = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(d, 1.0)
    K = -np.log(d)
    np.fill_diagonal(K, np.log(N) + (1.5 if spd else eta))
    return 0.5 * (K + K.T)


def helmholtz_like(N, wavenumber=4.0, eta=1e-3):
    x = np.arange(N, dtype=np.float64) / N
    d = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(d, 1.0)
    K = np.cos(wavenumber * d) / (d + 0.1)
    np.fill_diagonal(K, np.max(np.abs(K)) * 2.0 + eta)
    return 0.5 * (K + K.T)


def financial_corr(N, n_sectors=8, seed=1, factors_only=False):
    r = np.random.default_rng(seed)
    sector_size = N // n_sectors
    n_global = 2
    L = np.zeros((N, n_global + n_sectors), dtype=np.float64)
    L[:, :n_global] = r.standard_normal((N, n_global)) * 0.5
    for s in range(n_sectors):
        idx = slice(s * sector_size, (s + 1) * sector_size if s < n_sectors - 1 else N)
        L[idx, n_global + s] = r.standard_normal(L[idx, n_global + s].shape) * 1.2
    diagonal = r.uniform(0.05, 0.15, N)
    if factors_only:
        variance = np.sum(L ** 2, axis=1) + diagonal
        return diagonal / variance, L / np.sqrt(variance[:, None])
    Sigma = L @ L.T + np.diag(diagonal)
    dd = np.sqrt(np.diag(Sigma))
    A = Sigma / np.outer(dd, dd)
    return 0.5 * (A + A.T)


def make_matrix(fam, N, seed=1):
    if fam == "BIE_log_kernel":
        return bie_log_kernel(N, spd=False)
    if fam == "BIE_log_kernel_SPD":
        return bie_log_kernel(N, spd=True)
    if fam == "Helmholtz_like":
        return helmholtz_like(N)
    if fam == "Financial_hierarchical":
        return financial_corr(N, seed=seed)
    raise ValueError(f"Unknown matrix family: {fam}")


# ------------------------------------------------------------------------------
# Subspace extraction, spectral deflation, normalization budgets & HODLR helpers
# ------------------------------------------------------------------------------
def smallest_modes(A, k, context="", record_fallback=True):
    """Extract k smallest-|lambda| eigenpairs; returns (V, ev, residual, method)."""
    N = A.shape[0]
    if k <= 0:
        return np.zeros((N, 0)), np.zeros(0), 0.0, "none"
    k = int(min(k, N - 2))
    maxit = int(min(max(15 * k, 120), N - 1))
    v0 = np.random.default_rng(CONFIG["seed"]).standard_normal(N)
    method = "shift_invert_lanczos"
    try:
        ev, V = eigsh(A, k=k, sigma=0.0, which="LM", maxiter=maxit, tol=CONFIG["lanczos_tol"], v0=v0)
    except Exception:
        try:
            method = "sm_lanczos"
            ev, V = eigsh(A, k=k, which="SM", maxiter=maxit, tol=CONFIG["lanczos_tol"], v0=v0)
        except Exception:
            method = "dense_eigh_fallback"
            if record_fallback:
                _FALLBACK_EVENTS.append({"context": context, "N": int(N), "k": int(k)})
            warnings.warn(f"ARPACK fallback to dense eigh ({context}, N={N}, k={k})", RuntimeWarning)
            w, U = la.eigh(A)
            o = np.argsort(np.abs(w))[:k]
            ev, V = w[o], U[:, o]
    o = np.argsort(np.abs(ev))
    ev, V = ev[o], V[:, o]
    V, _ = np.linalg.qr(V)
    ev = np.einsum("ij,ij->j", V, A @ V)
    R = A @ V - V * ev[None, :]
    return V, ev, float(la.norm(R, 2)), method


def largest_modes(A, k):
    """Extract k largest-|lambda| eigenpairs via plain matvec Lanczos."""
    N = A.shape[0]
    if k <= 0:
        return np.zeros((N, 0)), np.zeros(0), 0.0, "none"
    k = int(min(k, N - 2))
    v0 = np.random.default_rng(CONFIG["seed"]).standard_normal(N)
    ev, V = eigsh(A, k=k, which="LM", tol=CONFIG["lanczos_tol"], v0=v0)
    o = np.argsort(-np.abs(ev))
    ev, V = ev[o], V[:, o]
    V, _ = np.linalg.qr(V)
    ev = np.einsum("ij,ij->j", V, A @ V)
    R = A @ V - V * ev[None, :]
    return V, ev, float(la.norm(R, 2)), "matvec_lanczos"


def normalization_budgets(A, Q, alpha_A):
    """
    Compute encoding-aware normalization budgets (Proposition 3):
      - alpha_LCU_invariant : alpha_A + ||T||_* (exact invariant subspace A - Q T Q^T)
      - alpha_LCU_PAP       : alpha_A + ||T||_* + 2||R||_* (valid for approximate-Q PAP)
      - alpha_LCU_Schur     : alpha_A + sum ||A Q w_j||^2 / |t_j| (Schur update S)
    """
    if Q.shape[1] == 0:
        return dict(alpha_LCU_invariant=alpha_A, alpha_LCU_PAP=alpha_A,
                    alpha_LCU_Schur=alpha_A, T_nuc=0.0, R_nuc=0.0)
    T = 0.5 * (Q.T @ A @ Q + (Q.T @ A @ Q).T)
    t, W = la.eigh(T)
    AQ = A @ Q
    R = AQ - Q @ T
    T_nuc = float(np.sum(np.abs(t)))
    R_nuc = float(np.sum(la.svdvals(R)))
    if np.min(np.abs(t)) > 1e-12 * max(1.0, float(np.max(np.abs(t)))):
        schur_mass = float(np.sum(la.norm(AQ @ W, axis=0) ** 2 / np.abs(t)))
        alpha_schur = alpha_A + schur_mass
    else:
        alpha_schur = np.nan
    return dict(
        alpha_LCU_invariant=alpha_A + T_nuc,
        alpha_LCU_PAP=alpha_A + T_nuc + 2.0 * R_nuc,
        alpha_LCU_Schur=alpha_schur,
        T_nuc=T_nuc,
        R_nuc=R_nuc,
    )


def deflate(A, k, end="smallest", evA=None, context="", record_fallback=True):
    """Return projected deflated operator A' = P A P and exact spectral/encoding metrics."""
    N = A.shape[0]
    if evA is None:
        evA = la.eigvalsh(A)
    aA = np.sort(np.abs(evA))
    alpha_A = float(aA[-1])
    if k <= 0 or end == "none":
        return dict(
            Q=np.zeros((N, 0)), lam=np.zeros(0), Ap=A.copy(), eps_L=0.0,
            subspace_method="none", dense_fallback=False,
            alpha=alpha_A, alpha_spectral=alpha_A, active_gap_min=float(aA[0]),
            nullspace_max_eig=0.0, inv_Ap=float(1.0 / aA[0]),
            kappa=float(alpha_A / aA[0]), kappa_spectral=float(alpha_A / aA[0]),
            n_neg=int(np.sum(evA < 0.0)), null_ok=True,
            **normalization_budgets(A, np.zeros((N, 0)), alpha_A),
        )
    if end == "smallest":
        Qm, lam, eps_L, method = smallest_modes(A, k, context=context, record_fallback=record_fallback)
    else:
        Qm, lam, eps_L, method = largest_modes(A, k)
    P = np.eye(N) - Qm @ Qm.T
    Ap = 0.5 * (P @ A @ P + (P @ A @ P).T)
    ap = np.sort(np.abs(la.eigvalsh(Ap)))
    alpha_spec = float(ap[-1])
    gap_min = float(ap[k])
    null_max = float(ap[k - 1])
    inv_Ap = float(1.0 / gap_min)
    budgets = normalization_budgets(A, Qm, alpha_A)
    return dict(
        Q=Qm, lam=lam, Ap=Ap, eps_L=eps_L,
        subspace_method=method, dense_fallback=(method == "dense_eigh_fallback"),
        alpha=alpha_A, alpha_spectral=alpha_spec, active_gap_min=gap_min,
        nullspace_max_eig=null_max, inv_Ap=inv_Ap,
        kappa=float(alpha_A / aA[0]), kappa_spectral=float(alpha_spec * inv_Ap),
        n_neg=int(np.sum(evA < 0.0)), null_ok=bool(null_max < 1e-8 * alpha_spec),
        **budgets,
    )


def hodlr_truncate(A, rank, leaf=16):
    N = A.shape[0]
    out = A.copy()

    def rec(lo, hi):
        n = hi - lo
        if n < 2 * leaf:
            return
        mid = lo + n // 2
        U, S, Vt = la.svd(A[lo:mid, mid:hi], full_matrices=False)
        r = min(rank, len(S))
        B = (U[:, :r] * S[:r]) @ Vt[:r, :]
        out[lo:mid, mid:hi] = B
        out[mid:hi, lo:mid] = B.T
        rec(lo, mid)
        rec(mid, hi)

    rec(0, N)
    return out


def hodlr_block_ranks(A, Ad, tol, leaf=16):
    """Return per-block (level, lo, mid, hi, rank_orig, rank_defl) for every HODLR off-diagonal block."""
    N = A.shape[0]
    rows = []

    def rec(lo, hi, lvl):
        n = hi - lo
        if n < 2 * leaf:
            return
        mid = lo + n // 2
        r0 = int(np.sum(la.svdvals(A[lo:mid, mid:hi]) > tol))
        r1 = int(np.sum(la.svdvals(Ad[lo:mid, mid:hi]) > tol))
        rows.append((lvl, lo, mid, hi, r0, r1))
        rec(lo, mid, lvl + 1)
        rec(mid, hi, lvl + 1)

    rec(0, N, 1)
    return rows


# ------------------------------------------------------------------------------
# Odd Chebyshev polynomials, Ehlich-Zeller certificate & ZNE weights
# ------------------------------------------------------------------------------
def eval_odd_cheb(c_odd, x):
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    out = np.zeros_like(x)
    chunk = 256
    for s in range(0, len(c_odd), chunk):
        e = min(len(c_odd), s + chunk)
        m = (2 * np.arange(s, e) + 1)[:, None]
        out += c_odd[s:e] @ np.cos(m * theta[None, :])
    return out


def ehlich_zeller_odd_sup_bound(c_odd, oversample=16):
    """Proposition 8: global sup-norm bound on [-1,1] for real odd Chebyshev poly via DCT-I (M > d)."""
    c_odd = np.asarray(c_odd, dtype=np.float64)
    d = 2 * len(c_odd) - 1
    M = int(2 ** np.ceil(np.log2(max(2048, oversample * d))))
    M = min(M, CONFIG["poly_M_cap"])
    if M <= d:
        raise ValueError(f"Ehlich-Zeller certificate requires M > d (got M={M}, d={d})")
    a = np.zeros(M + 1, dtype=np.float64)
    a[1 : d + 1 : 2] = 0.5 * c_odd
    vals = dct(a, type=1, norm=None)
    sampled_max = float(np.max(np.abs(vals[:M])))
    cos_factor = float(np.cos(np.pi * d / (2.0 * M)))
    return sampled_max / cos_factor, sampled_max, cos_factor, M


_POLY_CACHE = {}


def poly_fixed_degree(kappa, d):
    d = int(d)
    assert d >= 1 and d % 2 == 1, "Polynomial degree must be positive and odd."
    key = (round(float(kappa), 8), d)
    if key in _POLY_CACHE:
        return _POLY_CACHE[key]
    delta = 1.0 / max(1.0 + 1e-9, float(kappa))
    sigma = max(2.6 / d, np.sqrt(2.0 * delta / d))
    M = int(2 ** np.ceil(np.log2(max(2048, 8 * (d + 1)))))
    M = min(M, CONFIG["poly_M_cap"])
    j = np.arange(M, dtype=np.float64)
    x = np.cos((2.0 * j + 1.0) * np.pi / (2.0 * M))
    u = x / sigma
    xs = np.where(np.abs(x) > 1e-300, x, 1.0)
    g = np.where(np.abs(u) > 1e-7, -np.expm1(-(u * u)) / xs, x / (sigma * sigma))
    c_odd = (dct(g, type=2, norm=None) / M)[1 : d + 1 : 2].copy()
    if len(_POLY_CACHE) > 40:
        _POLY_CACHE.pop(next(iter(_POLY_CACHE)))
    _POLY_CACHE[key] = c_odd
    return c_odd


def inv_error_on_points(kappa, d, x_pts):
    c = poly_fixed_degree(kappa, d)
    return float(np.max(np.abs(x_pts * eval_odd_cheb(c, x_pts) - 1.0)))


def min_degree(kappa, x_pts, target, d_cap, d_start=5):
    d = d_start
    err = inv_error_on_points(kappa, d, x_pts)
    lo = None
    while err > target:
        lo = d
        if d >= d_cap:
            return d, err, False
        d = min(2 * d + 1, d_cap)
        err = inv_error_on_points(kappa, d, x_pts)
    if lo is None:
        return d, err, True
    hi, lo_ = d, lo
    while hi - lo_ > 2:
        mid = (lo_ + hi) // 2
        if mid % 2 == 0:
            mid += 1
        if mid >= hi:
            break
        if inv_error_on_points(kappa, mid, x_pts) <= target:
            hi = mid
        else:
            lo_ = mid
    return hi, inv_error_on_points(kappa, hi, x_pts), True


def calibrate_degree_constant(target, kappas=(30, 100, 300, 1000, 3000)):
    cs = []
    for kap in kappas:
        grid = np.unique(np.concatenate([
            np.geomspace(1.0 / kap, 1.0, 500),
            np.linspace(1.0 / kap, 1.0, 300),
        ]))
        d, _, ok = min_degree(kap, grid, target, d_cap=int(40 * kap) | 1)
        if ok:
            cs.append(d / kap)
    return (float(np.median(cs)) if cs else np.nan), cs


def cgl_nodes(a, b, m):
    i = np.arange(m, dtype=np.float64)
    return np.sort(0.5 * (a + b) - 0.5 * (b - a) * np.cos(np.pi * i / (m - 1)))


def uniform_nodes(a, b, m):
    return np.linspace(a, b, m)


def extrap_weights(x, x0=0.0):
    x = np.asarray(x, dtype=np.float64)
    m = len(x)
    w = np.ones(m, dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if j != i:
                w[i] *= (x0 - x[j]) / (x[i] - x[j])
    return w


# ------------------------------------------------------------------------------
# Symmetric-QSP phase synthesis & ideal spectral-norm 2-ancilla LCU circuit
# ------------------------------------------------------------------------------
def estimate_odd_degree(kappa_eff, target_rel_err=0.05):
    raw = int(np.ceil(5.55 * kappa_eff * np.sqrt(np.log(2.5 / target_rel_err) / np.log(50.0))))
    return raw | 1


def build_odd_inversion_poly_qsp(kappa_eff, target_rel_err=0.05, beta=0.50, max_degree=20001):
    """Selected odd Chebyshev inversion polynomial certified via Ehlich-Zeller DCT-I."""
    delta = 1.0 / kappa_eff
    sigma = delta / np.sqrt(np.log(2.5 / target_rel_err))
    d_est = estimate_odd_degree(kappa_eff, target_rel_err)
    if d_est > int(1.15 * max_degree):
        return None, d_est, np.nan, np.nan, np.nan, False
    M = int(2 ** np.ceil(np.log2(max(4096, 8 * min(max_degree, max(512, d_est))))))
    M = min(M, CONFIG["poly_M_cap"])
    j = np.arange(M, dtype=np.float64)
    x_cg = np.cos((2.0 * j + 1.0) * np.pi / (2.0 * M))
    u = x_cg / sigma
    g_vals = np.where(np.abs(u) > 1e-7, -np.expm1(-(u * u)) / x_cg, x_cg / (sigma * sigma))
    c_all = dct(g_vals, type=2, norm=None) / M
    max_j = (max_degree - 1) // 2
    c_odd_full = c_all[1 : 2 * max_j + 2 : 2]
    x_active = np.unique(np.concatenate([
        np.geomspace(delta, 1.0, 1200),
        np.linspace(delta, 1.0, 800),
    ]))

    def check_trunc(j_cut):
        v_act = eval_odd_cheb(c_odd_full[: j_cut + 1], x_active)
        return float(np.max(np.abs(x_active * v_act - 1.0)))

    j_hi = min(max_j, len(c_odd_full) - 1)
    sig = np.where(np.abs(c_odd_full) > 1e-13 * np.max(np.abs(c_odd_full)))[0]
    if len(sig) > 0:
        j_hi = min(j_hi, int(sig[-1]))
    if check_trunc(j_hi) > target_rel_err:
        return None, d_est, np.nan, np.nan, np.nan, False
    lo, hi = 2, j_hi
    while lo < hi:
        mid = (lo + hi) // 2
        if check_trunc(mid) <= target_rel_err:
            hi = mid
        else:
            lo = mid + 1
    c_raw = c_odd_full[: lo + 1].copy()
    d = 2 * lo + 1

    ez_raw, _, _, _ = ehlich_zeller_odd_sup_bound(c_raw, oversample=16)
    gamma = (0.995 * beta) / ez_raw
    c_odd = gamma * c_raw
    ez_cert, _, _, _ = ehlich_zeller_odd_sup_bound(c_odd, oversample=16)
    vals_active = eval_odd_cheb(c_odd, x_active)
    rel_err_active = float(np.max(np.abs((x_active * vals_active) / gamma - 1.0)))
    return c_odd, d, gamma, rel_err_active, ez_cert, True


if _NUMBA_AVAILABLE:
    @njit(parallel=True, fastmath=False)
    def _qsp_loss_and_grad_numba(phi_half, x_nodes, s_nodes, f_target):
        K = x_nodes.shape[0]
        d_half = phi_half.shape[0]
        losses = np.zeros(K, dtype=np.float64)
        grads = np.zeros((K, d_half), dtype=np.float64)
        cos_p = np.cos(phi_half)
        sin_p = np.sin(phi_half)
        for k in prange(K):
            x = x_nodes[k]
            s = s_nodes[k]
            u = complex(cos_p[0], sin_p[0])
            v = complex(0.0, 0.0)
            for j in range(1, d_half):
                u_t = x * u + 1j * s * v
                v_t = 1j * s * u + x * v
                ep = complex(cos_p[j], sin_p[j])
                em = complex(cos_p[j], -sin_p[j])
                u = u_t * ep
                v = v_t * em
            P = x * (u * u + v * v) + 2j * s * u * v
            r = P.imag - f_target[k]
            losses[k] = 0.5 * r * r
            P_bar = complex(0.0, r)
            u_bar = np.conj(2.0 * x * u + 2j * s * v) * P_bar
            v_bar = np.conj(2.0 * x * v + 2j * s * u) * P_bar
            for j in range(d_half - 1, 0, -1):
                grads[k, j] = (np.conj(u_bar) * (1j * u) - np.conj(v_bar) * (1j * v)).real
                ep = complex(cos_p[j], sin_p[j])
                em = complex(cos_p[j], -sin_p[j])
                u_t = u * em
                v_t = v * ep
                u = x * u_t - 1j * s * v_t
                v = -1j * s * u_t + x * v_t
                ub_t = u_bar * em
                vb_t = v_bar * ep
                u_bar = x * ub_t - 1j * s * vb_t
                v_bar = -1j * s * ub_t + x * vb_t
            grads[k, 0] = (np.conj(u_bar) * (1j * u)).real
        return np.sum(losses), np.sum(grads, axis=0)


def _qsp_loss_and_grad_numpy(phi_half, x_nodes, s_nodes, f_target):
    d_half = len(phi_half)
    ep = np.exp(1j * phi_half)
    em = np.conj(ep)
    u = np.full(len(x_nodes), ep[0], dtype=np.complex128)
    v = np.zeros(len(x_nodes), dtype=np.complex128)
    for j in range(1, d_half):
        u_t = x_nodes * u + 1j * s_nodes * v
        v_t = 1j * s_nodes * u + x_nodes * v
        u = u_t * ep[j]
        v = v_t * em[j]
    P = x_nodes * (u * u + v * v) + 2j * s_nodes * u * v
    r = P.imag - f_target
    loss = 0.5 * float(np.sum(r * r))
    P_bar = 1j * r
    u_bar = np.conj(2.0 * x_nodes * u + 2j * s_nodes * v) * P_bar
    v_bar = np.conj(2.0 * x_nodes * v + 2j * s_nodes * u) * P_bar
    grad = np.zeros(d_half, dtype=np.float64)
    for j in range(d_half - 1, 0, -1):
        grad[j] = float(np.sum((np.conj(u_bar) * (1j * u) - np.conj(v_bar) * (1j * v)).real))
        u_t = u * em[j]
        v_t = v * ep[j]
        u = x_nodes * u_t - 1j * s_nodes * v_t
        v = -1j * s_nodes * u_t + x_nodes * v_t
        ub_t = u_bar * em[j]
        vb_t = v_bar * ep[j]
        u_bar = x_nodes * ub_t - 1j * s_nodes * vb_t
        v_bar = -1j * s_nodes * ub_t + x_nodes * vb_t
    grad[0] = float(np.sum((np.conj(u_bar) * (1j * u)).real))
    return loss, grad


def qsp_eval_im(phi_half, x_grid):
    x_grid = np.asarray(x_grid, dtype=np.float64)
    s_grid = np.sqrt(np.maximum(0.0, 1.0 - x_grid * x_grid))
    ep = np.exp(1j * phi_half)
    em = np.conj(ep)
    u = np.full(len(x_grid), ep[0], dtype=np.complex128)
    v = np.zeros(len(x_grid), dtype=np.complex128)
    for j in range(1, len(phi_half)):
        u_t = x_grid * u + 1j * s_grid * v
        v_t = 1j * s_grid * u + x_grid * v
        u = u_t * ep[j]
        v = v_t * em[j]
    P = x_grid * (u * u + v * v) + 2j * s_grid * u * v
    return P.imag


def synthesize_qsp_phases(c_odd, tol=1e-11, maxiter=400):
    d_half = len(c_odd)
    k_idx = np.arange(d_half, dtype=np.float64)
    theta = (2.0 * k_idx + 1.0) * np.pi / (4.0 * d_half)
    x_nodes, s_nodes = np.cos(theta), np.sin(theta)
    f_target = eval_odd_cheb(c_odd, x_nodes)
    fn = _qsp_loss_and_grad_numba if (USE_NUMBA and _NUMBA_AVAILABLE) else _qsp_loss_and_grad_numpy
    init_guesses = [0.5 * c_odd[::-1].copy(), np.zeros(d_half, dtype=np.float64)]
    best_phi, best_err, best_info = None, np.inf, {}
    t0 = time.perf_counter()
    for gi, phi0 in enumerate(init_guesses):
        res = minimize(
            fn, phi0, args=(x_nodes, s_nodes, f_target), method="L-BFGS-B", jac=True,
            options={"ftol": 0.0, "gtol": 1e-14, "maxiter": maxiter, "maxcor": 20},
        )
        max_err = float(np.max(np.abs(qsp_eval_im(res.x, x_nodes) - f_target)))
        if max_err < best_err:
            best_err, best_phi = max_err, res.x.copy()
            best_info = {"init": gi, "nit": int(res.nit), "hit_maxiter": bool(res.nit >= maxiter)}
        if best_err < tol:
            break
    synth_time = time.perf_counter() - t0
    x_test = np.linspace(-1.0, 1.0, 500)
    off_node_err = float(np.max(np.abs(qsp_eval_im(best_phi, x_test) - eval_odd_cheb(c_odd, x_test))))
    phi_full = np.concatenate([best_phi, best_phi[::-1]])
    return phi_full, off_node_err, synth_time, best_info


def execute_lcu_qsvt_circuit(H, b_hat, phi_full, check_unitarity=True):
    """Ideal spectral-norm 2-ancilla LCU-QSVT circuit (4N statevector)."""
    N = H.shape[0]
    w, U = la.eigh(H)
    w = np.clip(w, -1.0, 1.0)
    s_vals = np.sqrt(np.maximum(0.0, 1.0 - w * w))
    S_raw = (U * s_vals[None, :]) @ U.T
    S = 0.5 * (S_raw + S_raw.T)
    if check_unitarity:
        u_err = float(max(la.norm(H @ H + S @ S - np.eye(N), 2), la.norm(H @ S - S @ H, 2)))
    else:
        u_err = np.nan

    def run_branch(phases):
        psi0 = b_hat.astype(np.complex128).copy()
        psi1 = np.zeros(N, dtype=np.complex128)
        d = len(phases) - 1
        ep = np.exp(1j * phases[d])
        psi0 *= ep
        psi1 *= np.conj(ep)
        for j in range(d - 1, -1, -1):
            new0 = H @ psi0 + 1j * (S @ psi1)
            new1 = 1j * (S @ psi0) + H @ psi1
            ep = np.exp(1j * phases[j])
            psi0 = new0 * ep
            psi1 = new1 * np.conj(ep)
        return psi0, psi1

    p0_pos, p1_pos = run_branch(+phi_full)
    p0_neg, p1_neg = run_branch(-phi_full)
    block_00 = (p0_pos - p0_neg) / 2j
    block_10 = (p0_pos + p0_neg) / 2.0
    block_01 = (p1_pos - p1_neg) / 2j
    block_11 = (p1_pos + p1_neg) / 2.0
    psi = np.concatenate([block_00, block_10, block_01, block_11])
    norm_err = abs(float(la.norm(psi)) - 1.0)
    p_succ = float(np.sum(np.abs(block_00) ** 2))
    return block_00, psi, p_succ, u_err, norm_err, bool(check_unitarity)


def finite_shot_sampling(exp_id, block_00, psi, b_hat, b_norm, gamma, alpha_d,
                         F_null, F_exact, x_norm, poly_degree_d,
                         shot_budgets=(10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6),
                         n_reps=30, seed=12345):
    """Simulate plain Hadamard-test scalar estimation and Born-rule postselected histograms."""
    rng = np.random.default_rng(seed)
    N = len(b_hat)
    inner = float(np.real(np.vdot(b_hat, block_00)))
    if abs(inner) > 1.0 + 1e-10:
        raise ArithmeticError(f"Hadamard signal exceeds unity: {inner}")
    p0 = float(np.clip(0.5 * (1.0 + inner), 0.0, 1.0))
    scale = (b_norm ** 2) / (gamma * alpha_d)
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    p_succ = float(probs[:N].sum())
    p_cond = probs[:N] / p_succ if p_succ > 0 else np.zeros(N)

    trial_file = f"E6_trials_{exp_id}.csv"
    hist_file = f"E6_histograms_{exp_id}.npz"
    hist_counts = np.zeros((len(shot_budgets), n_reps, N), dtype=np.int64)
    rows, trial_rows = [], []

    for bi, n in enumerate(shot_budgets):
        rel, nrm, Fs, ps, hf, ns = [], [], [], [], [], []
        for rep in range(n_reps):
            hits = int(rng.binomial(n, p0))
            F_est = F_null + scale * (2.0 * (hits / n) - 1.0)
            Fs.append(F_est)
            rel.append(abs(F_est - F_exact) / abs(F_exact) if abs(F_exact) > 1e-14 * x_norm else np.nan)
            nrm.append(abs(F_est - F_exact) / x_norm)
            counts = rng.multinomial(n, probs)
            c00 = counts[:N]
            hist_counts[bi, rep, :] = c00
            n_s = int(c00.sum())
            trial_rows.append(dict(
                exp_id=exp_id, shots=int(n), replicate=rep,
                hadamard_hits=hits, postselected=n_s,
                F_estimate=F_est, F_true=F_exact,
                F_null=F_null, scalar_scale=scale,
            ))
            ns.append(n_s)
            ps.append(n_s / n)
            hf.append(float(np.sum(np.sqrt((c00 / n_s) * p_cond)) ** 2) if n_s > 0 else np.nan)
        Fs_arr = np.asarray(Fs, dtype=np.float64)
        rows.append({
            "exp_id": exp_id, "n_shots": int(n), "n_reps": int(n_reps),
            "hadamard_p0": p0, "F_exact": F_exact, "x_norm_exact": x_norm,
            "scalar_scale": scale,
            "F_abs_error_mean": float(np.mean(np.abs(Fs_arr - F_exact))),
            "F_abs_error_std": float(np.std(np.abs(Fs_arr - F_exact))),
            "F_abs_error_p95": float(np.quantile(np.abs(Fs_arr - F_exact), 0.95)),
            "bias_abs": abs(F_null + scale * inner - F_exact),
            "F_rel_err_mean": float(np.nanmean(rel)), "F_rel_err_std": float(np.nanstd(rel)),
            "F_err_over_xnorm_mean": float(np.mean(nrm)), "F_err_over_xnorm_std": float(np.std(nrm)),
            "F_std_emp": float(np.std(Fs_arr)),
            "F_std_pred": float(2.0 * scale * np.sqrt(max(p0 * (1.0 - p0), 0.0) / n)),
            "p_succ_exact": p_succ, "p_succ_emp_mean": float(np.mean(ps)),
            "n_succ_mean": float(np.mean(ns)),
            "dist_fidelity_mean": float(np.nanmean(hf)), "dist_fidelity_std": float(np.nanstd(hf)),
            "signal_queries_per_budget": int(n) * int(poly_degree_d),
            "trial_file": trial_file, "hist_file": hist_file,
        })

    save_csv(pd.DataFrame(trial_rows), trial_file, verbose=False)
    np.savez_compressed(
        out_path(hist_file),
        shot_budgets=np.asarray(shot_budgets, dtype=np.int64),
        hist_counts=hist_counts,
        p_cond=p_cond,
    )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# Startup mathematical self-tests
# ------------------------------------------------------------------------------
def run_startup_self_tests():
    print("=" * 90)
    print("STARTUP SELF-TESTS (EHLICH-ZELLER DCT-I + QSP ADJOINT GRADIENT + ENGINE PARITY)")
    print("=" * 90)
    rng = np.random.default_rng(7)
    c_t = rng.uniform(-0.15, 0.15, size=25)
    ez_b, ez_s, ez_c, M_ez = ehlich_zeller_odd_sup_bound(c_t, oversample=16)
    x_lob = np.cos(np.pi * np.arange(M_ez) / M_ez)
    direct_max = float(np.max(np.abs(eval_odd_cheb(c_t, x_lob))))
    assert abs(ez_s - direct_max) < 1e-13, f"DCT-I mismatch: {ez_s} vs {direct_max}"
    fine_max = float(np.max(np.abs(eval_odd_cheb(c_t, np.linspace(-1.0, 1.0, 5000)))))
    assert fine_max <= ez_b + 1e-14, f"Ehlich-Zeller bound violated: {fine_max} > {ez_b}"
    print(f"  [PASS] Ehlich-Zeller DCT-I exact (diff={abs(ez_s - direct_max):.1e}, M={M_ez}, cos={ez_c:.5f})")

    d_half = 8
    phi_t = rng.uniform(-0.2, 0.2, size=d_half)
    theta = (2.0 * np.arange(d_half) + 1.0) * np.pi / (4.0 * d_half)
    x_n, s_n = np.cos(theta), np.sin(theta)
    f_t = rng.uniform(-0.3, 0.3, size=d_half)
    loss_np, g_np = _qsp_loss_and_grad_numpy(phi_t, x_n, s_n, f_t)
    g_fd = np.zeros(d_half, dtype=np.float64)
    eps = 1e-7
    for idx in range(d_half):
        pp, pm = phi_t.copy(), phi_t.copy()
        pp[idx] += eps
        pm[idx] -= eps
        g_fd[idx] = (_qsp_loss_and_grad_numpy(pp, x_n, s_n, f_t)[0] -
                     _qsp_loss_and_grad_numpy(pm, x_n, s_n, f_t)[0]) / (2.0 * eps)
    g_err_np = float(la.norm(g_np - g_fd) / la.norm(g_fd))
    assert g_err_np < 1e-7, f"NumPy QSP gradient mismatch: {g_err_np}"

    if _NUMBA_AVAILABLE:
        loss_nb, g_nb = _qsp_loss_and_grad_numba(phi_t, x_n, s_n, f_t)
        grad_diff = float(la.norm(g_nb - g_np) / max(1e-15, la.norm(g_np)))
        assert abs(loss_nb - loss_np) < 1e-13 and grad_diff < 1e-13
        print(f"  [PASS] QSP adjoint gradient & Numba-vs-NumPy parity (fd={g_err_np:.1e}, nb_diff={grad_diff:.1e})")
    else:
        print(f"  [PASS] QSP adjoint gradient on NumPy (fd={g_err_np:.1e}, numba_installed=False)")


# ------------------------------------------------------------------------------
# E1: Theorem 1 multi-level HODLR rank budget (both spectral ends + Schur vs PAP)
# ------------------------------------------------------------------------------
def run_E1():
    print("\n" + "=" * 90 + "\nE1: THEOREM 1 -- MULTI-LEVEL HODLR RANK BUDGET (BOTH ENDS + SCHUR VS PAP)\n" + "=" * 90)
    N = pick(256, 128)
    lvl_rows, blk_rows, svd_data = [], [], {}
    for fam in PAPER_FAMILIES + [LIMIT_FAMILY]:
        A = make_matrix(fam, N)
        k5 = max(4, int(0.05 * N))
        configs = [("k=8 (smallest)", 8, "smallest"), ("k=5%N (smallest)", k5, "smallest")]
        if fam in (LIMIT_FAMILY, "Financial_hierarchical"):
            configs.append(("k=5%N (largest)", k5, "largest"))
        for tag, k, end in configs:
            D = deflate(A, k, end=end, context=f"E1_{fam}_{tag}")
            blocks = hodlr_block_ranks(A, D["Ap"], CONFIG["rank_tol"])
            df = pd.DataFrame(blocks, columns=["level", "lo", "mid", "hi", "r0", "r1"])
            for b in df.itertuples():
                blk_rows.append(dict(
                    family=fam, N=N, k_tag=tag, end=end, k=k,
                    subspace_method=D["subspace_method"], ritz_residual=D["eps_L"],
                    level=int(b.level), lo=int(b.lo), mid=int(b.mid), hi=int(b.hi),
                    rank_orig=int(b.r0), rank_defl=int(b.r1),
                    excess=int(b.r1 - b.r0), within_bound=bool(b.r1 <= b.r0 + k),
                ))
            for lvl, g in df.groupby("level"):
                lvl_rows.append(dict(
                    family=fam, N=N, k_tag=tag, end=end, k=k,
                    subspace_method=D["subspace_method"], ritz_residual=D["eps_L"],
                    level=int(lvl), n_blocks=len(g),
                    max_rank_orig=int(g.r0.max()), max_rank_defl=int(g.r1.max()),
                    max_excess=int((g.r1 - g.r0).max()), bound_r_plus_k=int(g.r0.max() + k),
                    all_blocks_within_bound=bool(np.all(g.r1 <= g.r0 + k)),
                ))
            print(f"  {fam:24s} {tag:17s}: blocks={len(df):2d} | max excess={int((df.r1-df.r0).max()):2d} "
                  f"(k={k:2d}) | r'<=r+k: {bool(np.all(df.r1 <= df.r0 + k))}")
            if tag == "k=8 (smallest)":
                h = N // 2
                svd_data[fam] = (la.svdvals(A[:h, h:]), la.svdvals(D["Ap"][:h, h:]))

    out = pd.DataFrame(lvl_rows)
    save_csv(out, "E1_rank_hodlr.csv")
    save_csv(pd.DataFrame(blk_rows), "E1_rank_hodlr_blocks.csv")

    rng = np.random.default_rng(CONFIG["seed"])
    r2 = []
    rk = lambda X: int(np.sum(la.svdvals(X) > 1e-9 * la.norm(X, 2)))
    for fam in PAPER_FAMILIES + [LIMIT_FAMILY]:
        A = make_matrix(fam, N)
        k = max(4, int(0.05 * N))
        Q0, _, _, _ = smallest_modes(A, k, context=f"E1_approx_{fam}")
        Qa, _ = np.linalg.qr(Q0 + 1e-2 * rng.standard_normal(Q0.shape))
        T = 0.5 * (Qa.T @ A @ Qa + (Qa.T @ A @ Qa).T)
        AQ = A @ Qa
        S_raw = A - AQ @ la.solve(T, AQ.T)
        S = 0.5 * (S_raw + S_raw.T)
        P = np.eye(N) - Qa @ Qa.T
        PAP = 0.5 * (P @ A @ P + (P @ A @ P).T)
        bS = hodlr_block_ranks(A, S, CONFIG["rank_tol"])
        bP = hodlr_block_ranks(A, PAP, CONFIG["rank_tol"])
        r2.append(dict(
            family=fam, N=N, k=k,
            update_rank_schur=rk(A - S), update_rank_projection=rk(A - PAP),
            max_block_excess_schur=max(b[5] - b[4] for b in bS),
            max_block_excess_projection=max(b[5] - b[4] for b in bP),
        ))
    save_csv(pd.DataFrame(r2), "E1_schur_vs_projection_rank.csv")
    return out, svd_data


# ------------------------------------------------------------------------------
# E2: Scaling, encoding-aware normalization budgets & classical timings
# ------------------------------------------------------------------------------
def structured_baselines():
    rows = []
    for N in pick((64, 128, 256, 512, 1024), (64, 128)):
        B = np.random.default_rng(42 + N).standard_normal((N, 8))
        B /= la.norm(B, axis=0)
        for fam in PAPER_FAMILIES:
            A = make_matrix(fam, N)
            dense_setup, lu = _timeit(lambda: la.lu_factor(A))
            dense_batch, X = _timeit(lambda: la.lu_solve(lu, B))
            if fam == "Financial_hierarchical":
                t0 = time.perf_counter()
                diag, U = financial_corr(N, factors_only=True)
                V = U / diag[:, None]
                fac = la.cho_factor(np.eye(U.shape[1]) + U.T @ V)
                setup = time.perf_counter() - t0
                batch, Y = _timeit(lambda: B / diag[:, None] - V @ la.cho_solve(fac, V.T @ B))
                method = "Woodbury"
            else:
                t0 = time.perf_counter()
                col = A[:, 0].copy()
                setup = time.perf_counter() - t0
                batch, Y = _timeit(lambda: la.solve_toeplitz((col, col), B))
                method = "Toeplitz"
            rows.append(dict(
                family=fam, N=N, method=method, rhs_count=B.shape[1],
                setup_sec=setup, batch_sec=batch,
                dense_setup_sec=dense_setup, dense_batch_sec=dense_batch,
                max_F_abs_error=float(np.max(np.abs(np.sum(B * (X - Y), axis=0)))),
                max_residual=float(np.max(la.norm(A @ Y - B, axis=0))),
            ))
    save_csv(pd.DataFrame(rows), "E2_structured_baselines.csv")


def run_E2():
    print("\n" + "=" * 90 + "\nE2: SCALING, ENCODING-AWARE NORMALIZATION & CLASSICAL TIMINGS\n" + "=" * 90)
    sizes = pick((128, 256, 512, 1024, 2048), (128, 256, 512))
    structured_baselines()
    eps = 1e-3
    c_cal, _ = calibrate_degree_constant(eps)
    print(f"  Calibrated odd-poly constant (eps={eps:g}): d ~ {c_cal:.2f} * kappa")
    rng = np.random.default_rng(CONFIG["seed"])
    rows = []

    for fam in ("BIE_log_kernel", "BIE_log_kernel_SPD"):
        for N in sizes:
            A = make_matrix(fam, N)
            b = rng.standard_normal(N)
            b /= la.norm(b)
            evA = la.eigvalsh(A)
            a = np.sort(np.abs(evA))
            kappa = float(a[-1] / a[0])
            h = N // 2
            r_orig = int(np.sum(la.svdvals(A[:h, h:]) > CONFIG["rank_tol"]))
            reps = 3 if N <= 1024 else 1
            t_lu = min(_timeit(lambda: la.lu_factor(A))[0] for _ in range(reps))
            lu, piv = la.lu_factor(A)
            t_solve_reuse = float(np.median([_timeit(lambda: la.lu_solve((lu, piv), b))[0] for _ in range(5)]))
            t_direct = min(_timeit(lambda: la.solve(A, b))[0] for _ in range(reps))

            row = dict(
                family=fam, N=N, operator_model="PAP_projection",
                kappa=kappa, alpha_spectral_orig=float(a[-1]), n_neg=int(np.sum(evA < 0)),
                r_orig=r_orig, d_cal_std=int(np.ceil(c_cal * kappa)),
                t_lu=t_lu, t_solve_reuse=t_solve_reuse, t_direct_solve=t_direct,
                t_100rhs_lu_reuse=t_lu + 100.0 * t_solve_reuse,
                t_100rhs_naive=100.0 * t_direct,
            )
            k5 = max(4, int(0.05 * N))
            for tag, k in (("k8", 8), ("k5pct", k5)):
                times_k = []
                last_method = None
                for ri in range(reps):
                    dt, out_m = _timeit(lambda: smallest_modes(A, k, context=f"E2_{fam}_{tag}", record_fallback=(ri == 0)))
                    times_k.append(dt)
                    last_method = out_m[3]
                t_wall = min(times_k)
                D = deflate(A, k, end="smallest", evA=evA, context=f"E2_{fam}_{tag}", record_fallback=False)
                r_def = int(np.sum(la.svdvals(D["Ap"][:h, h:]) > CONFIG["rank_tol"]))
                is_fb = (last_method == "dense_eigh_fallback") or D["dense_fallback"]
                row.update({
                    f"k_{tag}": k, f"subspace_method_{tag}": last_method,
                    f"dense_fallback_{tag}": is_fb, f"ritz_residual_{tag}": D["eps_L"],
                    f"kappa_{tag}": D["kappa_spectral"],
                    f"kappa_lcu_inv_{tag}": D["alpha_LCU_invariant"] * D["inv_Ap"],
                    f"kappa_lcu_pap_{tag}": D["alpha_LCU_PAP"] * D["inv_Ap"],
                    f"t_wall_{tag}": t_wall,
                    f"t_lanczos_{tag}": np.nan if is_fb else t_wall,
                    f"r_defl_{tag}": r_def, f"d_cal_{tag}": int(np.ceil(c_cal * D["kappa_spectral"])),
                    f"reduction_{tag}": kappa / D["kappa_spectral"],
                    f"alpha_ratio_{tag}": D["alpha_spectral"] / D["alpha"],
                    f"alpha_LCU_inv_ratio_{tag}": D["alpha_LCU_invariant"] / D["alpha"],
                    f"alpha_LCU_PAP_ratio_{tag}": D["alpha_LCU_PAP"] / D["alpha"],
                })

            t_top, _ = _timeit(lambda: largest_modes(A, k5))
            Dt = deflate(A, k5, end="largest", evA=evA, context=f"E2_{fam}_top5", record_fallback=False)
            row.update(dict(
                t_lanczos_top5=t_top, kappa_top5_ideal=Dt["kappa_spectral"],
                kappa_lcu_inv_top5=Dt["alpha_LCU_invariant"] * Dt["inv_Ap"],
                kappa_lcu_pap_top5=Dt["alpha_LCU_PAP"] * Dt["inv_Ap"],
                reduction_top5_ideal=kappa / Dt["kappa_spectral"],
                alpha_ratio_top5=Dt["alpha_spectral"] / Dt["alpha"],
                alpha_LCU_inv_ratio_top5=Dt["alpha_LCU_invariant"] / Dt["alpha"],
                alpha_LCU_PAP_ratio_top5=Dt["alpha_LCU_PAP"] / Dt["alpha"],
            ))
            rows.append(row)
            t_l8_str = f"{row['t_lanczos_k8']:.3f}s" if np.isfinite(row["t_lanczos_k8"]) else f"FALLBACK({row['t_wall_k8']:.2f}s)"
            print(
                f"  {fam:19s} N={N:4d} | k={kappa:8.2e} | small5% k'={row['kappa_k5pct']:8.2e} "
                f"(k_LCU={row['kappa_lcu_pap_k5pct']:8.2e}) | top5% ideal={row['kappa_top5_ideal']:7.1e} "
                f"(k_LCU={row['kappa_lcu_pap_top5']:8.2e}) | t_LU={t_lu:.3f}s t_Lan8={t_l8_str}"
            )

    df = pd.DataFrame(rows)
    fits = []
    for fam, g in df.groupby("family"):
        for col in ("kappa", "kappa_k8", "kappa_k5pct", "kappa_top5_ideal"):
            p = np.polyfit(np.log(g.N.values), np.log(g[col].values), 1)[0]
            fits.append(dict(
                family=fam, quantity=col, finite_range_loglog_slope=float(p),
                note="finite-range fit only; not an asymptotic scaling law for indefinite BIE",
            ))
    fits = pd.DataFrame(fits)
    save_csv(df, "E2_scaling_timing.csv")
    save_csv(fits, "E2_exponent_fits.csv")
    return df, fits, c_cal


# ------------------------------------------------------------------------------
# E3: 30-trial odd-QSVT convergence benchmark (orthogonal projection split)
# ------------------------------------------------------------------------------
def make_degree_grid(cap, ratio=1.25, start=5):
    g, d = [], start
    while d < cap:
        g.append(d)
        nxt = int(2 * round((d * ratio - 1) / 2) + 1)
        d = nxt if nxt > d else d + 2
    g.append(cap)
    return g


def compute_odd_cheb_matrix(x, n0):
    x = np.asarray(x, dtype=np.float64)
    T = np.zeros((len(x), n0), dtype=np.float64)
    if n0 == 0:
        return T
    Tp, Tc = np.ones(len(x)), x.copy()
    T[:, 0] = Tc
    for l in range(1, n0):
        Te = 2.0 * x * Tc - Tp
        To = 2.0 * x * Te - Tc
        T[:, l] = To
        Tp, Tc = Te, To
    return T


def spectral_correction_odd(known_norm, c_odd_base, rcond=1e-12):
    lam = np.asarray(known_norm, dtype=np.float64)
    K, n0 = len(lam), len(c_odd_base)
    r = 1.0 - lam * eval_odd_cheb(c_odd_base, lam)
    T = compute_odd_cheb_matrix(lam, n0)
    if n0 >= K:
        rn = np.linalg.norm(T, axis=1)
        rn = np.where(rn > 1e-300, rn, 1.0)
        dc, *_ = la.lstsq(T / rn[:, None], (r / lam) / rn, cond=rcond)
    else:
        dc, *_ = la.lstsq(lam[:, None] * T, r, cond=rcond)
    return c_odd_base + dc


def _fid(Ya, Yb):
    num = np.sum(Ya * Yb, axis=0)
    den = np.linalg.norm(Ya, axis=0) * np.linalg.norm(Yb, axis=0) + 1e-300
    return (num / den) ** 2


def _search_method(spec, B, X_true, grid, target):
    """
    Search odd degree grid under TWO independent convergence criteria:
      1. Hybrid total-vector fidelity: F(x_true, x_c + x_q) >= target
      2. Complement (quantum-only) fidelity: F(x_perp_true, x_q) >= target
    """
    T = B.shape[1]
    lam_n = spec["ev"] / spec["alpha_scale"]
    VtB = spec["V"].T @ B
    d_conv_hyb = np.full(T, np.nan)
    conv_hyb = np.zeros(T, dtype=bool)
    fid_hyb_f = np.zeros(T)
    fq_at_hyb = np.zeros(T)
    scalar_hyb = np.full(T, np.nan)

    d_conv_comp = np.full(T, np.nan)
    conv_comp = np.zeros(T, dtype=bool)
    fq_final = np.zeros(T)

    for d in grid:
        c_base = poly_fixed_degree(spec["kappa"], d)
        c_use = spectral_correction_odd(spec["sc_known"], c_base) if spec["sc_known"] is not None else c_base
        p = eval_odd_cheb(c_use, lam_n) / spec["alpha_scale"]
        if not np.all(np.isfinite(p)):
            continue
        Yq = spec["V"] @ (p[:, None] * VtB)
        fid = _fid(X_true, spec["Yc"] + Yq)
        fq = _fid(spec["Ycomp"], Yq)

        open_h = ~conv_hyb
        if open_h.any():
            fid_hyb_f[open_h] = fid[open_h]
            fq_at_hyb[open_h] = fq[open_h]
            scalar_hyb[open_h] = np.sum(B * (spec["Yc"] + Yq - X_true), axis=0)[open_h]
            newly_h = open_h & (fid >= target)
            d_conv_hyb[newly_h] = d
            conv_hyb[newly_h] = True

        open_c = ~conv_comp
        if open_c.any():
            fq_final[open_c] = fq[open_c]
            newly_c = open_c & (fq >= target)
            d_conv_comp[newly_c] = d
            conv_comp[newly_c] = True

        if conv_hyb.all() and conv_comp.all():
            break

    return conv_hyb, d_conv_hyb, fid_hyb_f, fq_at_hyb, scalar_hyb, conv_comp, d_conv_comp, fq_final


def run_E3():
    print("\n" + "=" * 90 + f"\nE3: CONVERGENCE BENCHMARK (fidelity >= {CONFIG['target_fidelity']:.2f}, cap d <= {CONFIG['deg_cap']})\n" + "=" * 90)
    sizes = pick((64, 128, 256), (64, 128))
    n_trials = pick(CONFIG["n_trials"], 8)
    cap, target = CONFIG["deg_cap"], CONFIG["target_fidelity"]
    grid = make_degree_grid(cap)
    c_cal, _ = calibrate_degree_constant(5e-2)
    rows = []
    fam_list = [(f, None) for f in ("BIE_log_kernel", LIMIT_FAMILY, "Helmholtz_like")] + \
               [("Financial_hierarchical", s) for s in pick(CONFIG["financial_seeds"], (1,))]

    for fam, seed in fam_list:
        for N in sizes:
            t0 = time.perf_counter()
            A = make_matrix(fam, N, seed=seed or 1)
            rng = np.random.default_rng(CONFIG["seed"] + 7 * N + (seed or 0))
            ev, V = la.eigh(A)
            alpha = float(np.max(np.abs(ev)))
            if not (np.abs(ev) > 1e-12 * alpha).all():
                raise ArithmeticError(f"Numerically singular matrix in E3: {fam} N={N}")
            kappa = float(alpha / np.min(np.abs(ev)))
            B = rng.standard_normal((N, n_trials))
            B /= np.linalg.norm(B, axis=0, keepdims=True)
            X_true = V @ ((V.T @ B) / ev[:, None])
            Zero = np.zeros_like(B)

            specs = [("Standard_QSVT", 0, "none", "ideal_spectral_norm", dict(
                Yc=Zero, V=V, ev=ev, kappa=kappa, alpha_scale=alpha, sc_known=None, Ycomp=X_true,
            ))]
            K_sc = max(6, int(round(0.10 * N)))
            _, lam_sc, _, _ = smallest_modes(A, K_sc, context=f"E3_SC_{fam}_N{N}")
            specs.append(("Spectral_Correction_10pct", K_sc, "smallest", "ideal_spectral_norm", dict(
                Yc=Zero, V=V, ev=ev, kappa=kappa, alpha_scale=alpha, sc_known=lam_sc / alpha, Ycomp=X_true,
            )))

            defl_plan = [
                ("Deflated_Fixed_k8", 8, "smallest", "ideal_spectral_norm"),
                ("Deflated_5pct", max(3, int(round(0.05 * N))), "smallest", "ideal_spectral_norm"),
                ("Deflated_10pct", max(6, int(round(0.10 * N))), "smallest", "ideal_spectral_norm"),
            ]
            if fam in (LIMIT_FAMILY, "Financial_hierarchical"):
                defl_plan.extend([
                    ("Deflated_Largest_5pct_ideal", max(3, int(round(0.05 * N))), "largest", "ideal_spectral_norm_only"),
                    ("Deflated_Largest_10pct_ideal", max(6, int(round(0.10 * N))), "largest", "ideal_spectral_norm_only"),
                ])

            for lbl, k, end, enc in defl_plan:
                if end == "smallest":
                    Qk, lam_k, _, _ = smallest_modes(A, k, context=f"E3_{fam}_N{N}_{lbl}")
                else:
                    Qk, lam_k, _, _ = largest_modes(A, k)
                P = np.eye(N) - Qk @ Qk.T
                Ap = 0.5 * (P @ A @ P + (P @ A @ P).T)
                evp, Vp = la.eigh(Ap)
                keep = np.argsort(np.abs(evp))[k:]
                evk, Vk = evp[keep], Vp[:, keep]
                alpha_p = float(np.max(np.abs(evk)))
                Yc = Qk @ ((Qk.T @ B) / lam_k[:, None])
                Ycomp = Vk @ ((Vk.T @ B) / evk[:, None])
                specs.append((lbl, k, end, enc, dict(
                    Yc=Yc, V=Vk, ev=evk, kappa=float(alpha_p / np.min(np.abs(evk))),
                    alpha_scale=alpha_p, sc_known=None, Ycomp=Ycomp,
                )))

            for name, k, end, enc, sp in specs:
                conv, d_conv, fid_f, fq_at_hyb, scalar, comp_conv, d_comp, fq_final = _search_method(
                    sp, B, X_true, grid, target
                )
                cls_fid = _fid(X_true, sp["Yc"]) if np.any(sp["Yc"]) else np.zeros(n_trials)
                q_share = np.sum(sp["Ycomp"] ** 2, axis=0) / np.sum(X_true ** 2, axis=0)
                trials = pd.DataFrame(dict(
                    trial=np.arange(n_trials),
                    converged=conv, first_grid_degree=d_conv, fidelity=fid_f,
                    complement_fidelity=fq_at_hyb, comp_fid_at_hybrid_stop=fq_at_hyb,
                    comp_converged=comp_conv, comp_first_grid_degree=d_comp, comp_fid_final=fq_final,
                    classical_fidelity=cls_fid,
                    F_true=np.sum(B * X_true, axis=0), F_abs_error=np.abs(scalar),
                ))
                save_csv(trials, f"E3_{fam}_seed{seed or 0}_N{N}_{name}.csv", verbose=False)
                dc = d_conv[conv]
                dc_comp = d_comp[comp_conv]
                need_q = conv & (cls_fid < target)
                rows.append(dict(
                    family=fam, seed=seed if seed else 0, N=N, method=name, end=end,
                    encoding_model=enc, operator_model="PAP_projection" if k > 0 else "original_A",
                    reconstruction="orthogonal_projection",
                    k=k, k_frac=k / N, kappa_orig=kappa, kappa_spectral=sp["kappa"],
                    n_trials=n_trials, target_fidelity=target,
                    conv_rate=float(conv.mean()),
                    comp_conv_rate=float(comp_conv.mean()),
                    cap=cap,
                    d_median_if_conv=float(np.median(dc)) if len(dc) else np.nan,
                    d_median_comp_if_conv=float(np.median(dc_comp)) if len(dc_comp) else np.nan,
                    frac_classical_sufficient=float(np.mean(cls_fid >= target)),
                    d_median_quantum_needed=float(np.median(d_conv[need_q])) if need_q.any() else np.nan,
                    d_est_needed=float(c_cal * sp["kappa"]),
                    fid_final_mean=float(fid_f.mean()), fid_final_min=float(fid_f.min()),
                    fid_quantum_only_mean=float(fq_at_hyb.mean()),
                    fid_comp_at_hybrid_stop_mean=float(fq_at_hyb.mean()),
                    fid_comp_final_mean=float(fq_final.mean()),
                    fid_comp_final_min=float(fq_final.min()),
                    fid_classical_only_mean=float(cls_fid.mean()),
                    quantum_norm_share=float(q_share.mean()),
                ))
            r = pd.DataFrame(rows[-len(specs):])
            short = lambda m: m.replace("Deflated_", "D_").replace("_QSVT", "").replace("Spectral_Correction_10pct", "SC10").replace("Largest_", "Lrg").replace("_ideal", "")
            print(f"  {fam:22s} s={seed or '-'} N={N:3d} ({time.perf_counter()-t0:4.1f}s) | hyb/comp%: " +
                  " | ".join(f"{short(m)}:{100*ch:3.0f}/{100*cc:3.0f}%" for m, ch, cc in zip(r.method, r.conv_rate, r.comp_conv_rate)))

    df = pd.DataFrame(rows)
    save_csv(df, "E3_convergence.csv")
    return df


# ------------------------------------------------------------------------------
# E4: Fixed-support SPAI sweep & product block-encoding no-go bound (Prop. 4)
# ------------------------------------------------------------------------------
def spai_matrix(A, budget, variant):
    N = A.shape[0]
    budget = int(np.clip(budget, 1, N))
    M = np.zeros((N, N), dtype=np.float64)
    Amask = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        pat = np.argsort(np.abs(A[:, j]))[-budget:]
        Amask[pat, j] = A[pat, j]
        if variant == "local_inverse":
            Ah = A[np.ix_(pat, pat)]
            eh = np.zeros(len(pat), dtype=np.float64)
            li = np.where(pat == j)[0]
            if len(li):
                eh[li[0]] = 1.0
            try:
                m = la.solve(Ah, eh)
            except la.LinAlgError:
                m, *_ = la.lstsq(Ah, eh)
        else:
            e = np.zeros(N, dtype=np.float64)
            e[j] = 1.0
            m, *_ = la.lstsq(A[:, pat], e, lapack_driver="gelsy")
        M[pat, j] = m
    return M, float(la.norm(A - Amask, "fro") / la.norm(A, "fro"))


def _kap_from_sv(sv, rtol=1e-12):
    rank = int(np.count_nonzero(sv > rtol * sv[0]))
    return (float(sv[0] / sv[-1]) if rank == len(sv) else np.inf), rank


def run_E4():
    print("\n" + "=" * 90 + "\nE4: SPAI SUPPORT SWEEP & PRODUCT BLOCK-ENCODING NO-GO BOUND\n" + "=" * 90)
    sizes = pick((64, 128, 256), (64, 128))
    s_grid = pick(
        [0.05, 0.0625, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.75, 0.85, 0.95, 1.00],
        [0.0625, 0.25, 0.50, 0.85, 1.00],
    )
    rows = []
    for fam in PAPER_FAMILIES:
        for N in sizes:
            A = make_matrix(fam, N)
            sv = la.svdvals(A)
            alpha_A, kappa = float(sv[0]), float(sv[0] / sv[-1])
            for variant in ("local_inverse", "ls_spai"):
                recs = []
                for s in s_grid:
                    b = max(1, int(round(s * N)))
                    M, rho = spai_matrix(A, b, variant)
                    sv_r, sv_l = la.svdvals(A @ M), la.svdvals(M @ A)
                    k_r, rk_r = _kap_from_sv(sv_r)
                    k_l, rk_l = _kap_from_sv(sv_l)
                    if np.isfinite(k_r) and np.isfinite(k_l) and abs(k_r - k_l) <= 1e-6 * min(k_r, k_l):
                        orient = "TIE"
                        use_r = True
                    else:
                        use_r = k_r <= k_l
                        orient = "AM" if use_r else "MA"
                    svb = sv_r if use_r else sv_l
                    kb, rkb = (k_r, rk_r) if use_r else (k_l, rk_l)
                    aM = float(la.norm(M, 2))
                    kQ = np.inf if rkb < N else (aM * alpha_A / float(svb[-1]))
                    recs.append(dict(
                        family=fam, N=N, variant=variant, support_budget_frac=b / N,
                        actual_fill=float(np.count_nonzero(M) / (N * N)),
                        numerical_rank=rkb, orientation=orient, rho_off=rho,
                        kappa_orig=kappa, kappa_spai=kb,
                        ratio_right=k_r / kappa, ratio_left=k_l / kappa,
                        ratio=kb / kappa, degrades=kb > kappa, alpha_M=aM,
                        kappa_Q_ratio=kQ / kappa,
                        subnorm_penalty=aM * alpha_A / max(1e-15, float(svb[0])),
                    ))
                df = pd.DataFrame(recs)
                r = df.ratio.values
                s_star = np.nan
                for i in range(len(r)):
                    if np.all(r[i:] < 1.0):
                        s_star = float(df.support_budget_frac.iloc[i])
                        break
                df["sustained_crossing_support"] = s_star
                rows.extend(df.to_dict("records"))
                lo = df.iloc[(df.support_budget_frac - 0.0625).abs().argmin()]
                print(f"  {fam:22s} N={N:3d} {variant:13s} | s=6.25%: cl={lo.ratio:8.2e} ({lo.orientation:3s}) | "
                      f"kQ/k={lo.kappa_Q_ratio:8.1f} | subnorm={lo.subnorm_penalty:7.1f}x | s*={s_star}")
    df = pd.DataFrame(rows)
    print(f"  Product-encoding no-go check: min kappa_Q/kappa(A) = {df.kappa_Q_ratio.min():.6f} (>= 1.0)")
    save_csv(df, "E4_spai.csv")
    return df


# ------------------------------------------------------------------------------
# E5: Theorem 2 validation (strict ROUNDOFF_LIMITED status + full saved draws)
# ------------------------------------------------------------------------------
def t2_prep(fam, N, seed=1):
    A = make_matrix(fam, N, seed=seed)
    ev, V = la.eigh(A)
    return dict(fam=fam, N=N, A=A, ev=ev, V=V,
                alpha_orig=float(np.max(np.abs(ev))), inv_A=float(1.0 / np.min(np.abs(ev))))


def t2_defl(prep, k, delta=0.0, dseed=0, loose=False):
    A, N = prep["A"], prep["N"]
    Qm, lam, _, base_method = smallest_modes(A, k, context=f"E5_{prep['fam']}_N{N}_k{k}")
    subspace_path = base_method
    if loose:
        try:
            _, Vl = eigsh(A, k=k, sigma=0.0, which="LM", tol=1e-2, maxiter=1,
                          ncv=min(N - 1, k + 2), v0=np.random.default_rng(0).standard_normal(N))
        except Exception as ex:
            Vl = getattr(ex, "eigenvectors", None)
        if Vl is not None and Vl.shape[1] == k:
            Qm, _ = np.linalg.qr(Vl)
            subspace_path = "loose_arpack_partial"
        else:
            Qm, _ = np.linalg.qr(Qm + 1e-3 * np.random.default_rng(1).standard_normal(Qm.shape))
            subspace_path = "loose_perturbed_fallback"
        lam = np.einsum("ij,ij->j", Qm, A @ Qm)
    elif delta > 0:
        G = np.random.default_rng(dseed).standard_normal(Qm.shape)
        Qm, _ = np.linalg.qr(Qm + delta * G)
        lam = np.einsum("ij,ij->j", Qm, A @ Qm)
        subspace_path = f"perturbed_Q_{delta:g}"

    R = A @ Qm - Qm * lam[None, :]
    eps_L = float(la.norm(R, 2))
    P = np.eye(N) - Qm @ Qm.T
    Ap = 0.5 * (P @ A @ P + (P @ A @ P).T)
    At = (Qm * lam[None, :]) @ Qm.T + Ap
    E = 0.5 * ((A - At) + (A - At).T)
    eps_E = float(la.norm(E, 2))

    evp, Vp = la.eigh(Ap)
    keep = np.argsort(np.abs(evp))[k:]
    lamAp, VAp = evp[keep], Vp[:, keep]
    alpha_p = float(np.max(np.abs(lamAp)))
    inv_Ap = float(1.0 / np.min(np.abs(lamAp)))
    inv_At = max(float(1.0 / np.min(np.abs(lam))), inv_Ap)

    T = 0.5 * (Qm.T @ A @ Qm + (Qm.T @ A @ Qm).T)
    AQ = A @ Qm
    Rm = AQ - Qm @ T
    t_sv = la.svdvals(T)
    T_cond = float(t_sv[0] / t_sv[-1]) if t_sv[-1] > 0 else np.inf
    if T_cond < 1e12:
        T_ok = True
        Tinv_RmT = la.solve(T, Rm.T, assume_a="sym")
        delta_R = float(la.norm(Rm @ Tinv_RmT, 2))
    else:
        T_ok = False
        delta_R = np.inf

    return dict(
        k=k, Q=Qm, lam=lam, P=P, Ap=Ap, eps_L=eps_L, eps_E=eps_E,
        subspace_path=subspace_path, lamAp=lamAp, VAp=VAp, alpha_p=alpha_p,
        inv_Ap=inv_Ap, eps_dec_bound=prep["inv_A"] * inv_At * eps_E,
        kappa_p=float(alpha_p * inv_Ap), T=T, AQ=AQ, T_ok=T_ok, T_cond=T_cond,
        delta_R=delta_R, gap=float(np.min(np.abs(lamAp))),
    )


def t2_htrunc(defl, r_h, leaf=16):
    if r_h is None:
        return dict(r_h=None, epsH=0.0, lamH=defl["lamAp"], VH=defl["VAp"],
                    alphaH=defl["alpha_p"], inv_AH=defl["inv_Ap"], kappaH=defl["kappa_p"])
    P = defl["P"]
    AH = P @ hodlr_truncate(defl["Ap"], r_h, leaf) @ P
    AH = 0.5 * (AH + AH.T)
    epsH = float(la.norm(defl["Ap"] - AH, 2))
    evh, Vh = la.eigh(AH)
    keep = np.argsort(np.abs(evh))[defl["k"]:]
    lamH, VH = evh[keep], Vh[:, keep]
    alphaH = float(np.max(np.abs(lamH)))
    inv_AH = float(1.0 / np.min(np.abs(lamH)))
    return dict(r_h=r_h, epsH=epsH, lamH=lamH, VH=VH, alphaH=alphaH, inv_AH=inv_AH, kappaH=alphaH * inv_AH)


def t2_eval(prep, defl, hm, b, poly="exact", d=None, g=0.0, m=3, sigma=0.0, node="cgl",
            R=200, rng=None, lam_range=(1.0, 3.0), corrected=False):
    rng = np.random.default_rng(0) if rng is None else rng
    F_true = float(np.sum((prep["V"].T @ b) ** 2 / prep["ev"]))
    F_abs = float(np.sum((prep["V"].T @ b) ** 2 / np.abs(prep["ev"])))
    Qm = defl["Q"]
    if corrected:
        if not defl["T_ok"]:
            certified = False
            failed_assumption = f"ill_conditioned_T(cond={defl['T_cond']:.1e})"
            F_null, bperp, bsq, eps_dec_used = np.nan, np.zeros_like(b), np.nan, np.inf
        else:
            yv = Qm.T @ b
            zv = la.solve(defl["T"], yv, assume_a="sym")
            F_null = float(yv @ zv)
            bperp = b - defl["AQ"] @ zv
            bsq = float(bperp @ bperp)
            dR, gp = defl["delta_R"], defl["gap"]
            certified = bool(dR < gp)
            eps_dec_used = bsq * dR / (gp * (gp - dR)) if certified else np.inf
            failed_assumption = "" if certified else f"delta_R({dR:.2e})>=gap({gp:.2e})"
    else:
        proj = Qm.T @ b
        bperp = b - Qm @ proj
        bsq = float(bperp @ bperp)
        F_null = float(np.sum(proj ** 2 / defl["lam"]))
        eps_dec_used = defl["eps_dec_bound"]
        certified = bool(np.isfinite(eps_dec_used))
        failed_assumption = "" if certified else "non_finite_resolvent_bound"

    F_Ap = F_null + float(np.sum((defl["VAp"].T @ bperp) ** 2 / defl["lamAp"])) if np.isfinite(F_null) else np.nan
    cH = hm["VH"].T @ bperp
    F_H = F_null + float(np.sum(cH ** 2 / hm["lamH"])) if np.isfinite(F_null) else np.nan
    if poly == "exact":
        F_poly, eps_poly = F_H, 0.0
    else:
        cc = poly_fixed_degree(hm["kappaH"], d)
        pv = eval_odd_cheb(cc, hm["lamH"] / hm["alphaH"]) / hm["alphaH"]
        F_poly = F_null + float(np.sum(cH ** 2 * pv))
        eps_poly = float(np.max(np.abs(pv - 1.0 / hm["lamH"]))) * bsq

    xs = cgl_nodes(*lam_range, m) if node == "cgl" else uniform_nodes(*lam_range, m)
    w = extrap_weights(xs)
    Fc = F_poly - F_null
    det = F_null + float(w @ (Fc * np.exp(-g * xs)))
    eps_zne = abs(Fc) * (g ** m) * float(np.prod(xs)) / math.factorial(m)

    Rr = 1 if sigma == 0 else R
    xi = rng.normal(0.0, sigma, (Rr, m)) if sigma > 0 else np.zeros((1, m))
    noise = xi @ w
    det_err = det - F_true
    err = np.abs(det_err + noise)

    eps_dec = eps_dec_used
    eps_H = bsq * hm["inv_AH"] * defl["inv_Ap"] * hm["epsH"] if np.isfinite(bsq) else np.inf
    w1 = float(np.sum(np.abs(w)))
    w2 = float(np.linalg.norm(w))
    eps_shot = 3.0 * sigma * w2
    bound = eps_dec + eps_H + eps_poly + eps_zne + eps_shot

    return dict(
        F_true=F_true, F_abs=F_abs, bsq=bsq, kappaH=hm["kappaH"],
        d=0 if poly == "exact" else int(d),
        e_dec=abs(F_true - F_Ap), e_H=abs(F_Ap - F_H),
        e_poly=abs(F_H - F_poly), e_zne=abs(F_poly - det),
        rms_noise=float(np.sqrt(np.mean(noise ** 2))),
        eps_dec=eps_dec, eps_H=eps_H, eps_poly=eps_poly, eps_zne=eps_zne, eps_shot=eps_shot,
        w_l1=w1, w_l2=w2, err_med=float(np.median(err)), err_p95=float(np.quantile(err, 0.95)),
        coverage=float(np.mean(err <= bound)) if certified else 0.0,
        bound=bound, det_err=float(det_err), noise_draws=noise, err_draws=err,
        eps_L=defl["eps_L"], eps_Hnorm=hm["epsH"], neumann=defl["inv_Ap"] * hm["epsH"],
        F_comp=Fc, reconstruction="schur_corrected" if corrected else "orthogonal_projection",
        subspace_path=defl["subspace_path"], certified=certified, failed_assumption=failed_assumption,
    )


def _unit(rng, N):
    v = rng.standard_normal(N)
    return v / la.norm(v)


def zne_weight_table():
    rows = []
    for m in range(2, 11):
        wc, wu = extrap_weights(cgl_nodes(1, 3, m)), extrap_weights(uniform_nodes(1, 3, m))
        rows.append(dict(
            m=m, l1_cgl=float(np.sum(np.abs(wc))), l1_uniform=float(np.sum(np.abs(wu))),
            l2_cgl=float(np.linalg.norm(wc)), l2_uniform=float(np.linalg.norm(wu)),
            interpolation_lebesgue_bound=2.0 / np.pi * np.log(max(m - 1, 1)) + 1.0,
        ))
    df = pd.DataFrame(rows)
    save_csv(df, "E5_zne_weights.csv")
    return df


def run_E5_isolated():
    print("\n  -- E5a: Isolated Theorem-2 terms (strict NUMERICAL_BOUND_PASS / ROUNDOFF_LIMITED / UNCERTIFIED) --")
    cases = pick(
        [("Helmholtz_like", 128, 8), ("Financial_hierarchical", 128, 8),
         ("BIE_log_kernel", 128, 16), ("Financial_hierarchical", 256, 16)],
        [("Helmholtz_like", 64, 6), ("Financial_hierarchical", 64, 6)],
    )
    nb = pick(3, 2)
    floor = CONFIG["roundoff_floor"]
    rows = []
    for fam, N, k in cases:
        prep = t2_prep(fam, N)
        rng = np.random.default_rng(CONFIG["seed"] + N + k)
        bs = [_unit(rng, N) for _ in range(nb)]

        def add(term, pname, pval, measured, bound, ib, certified=True, failed_assumption="", subspace_path="", **extra):
            is_cert = bool(certified and np.isfinite(bound) and np.isfinite(measured))
            if not is_cert:
                status, holds, tight = "ASSUMPTION_FAILED", False, np.nan
            elif measured < floor or bound < floor:
                status, holds, tight = "ROUNDOFF_LIMITED", False, np.nan
            elif measured <= bound * (1.0 + 1e-9):
                status, holds, tight = "NUMERICAL_BOUND_PASS", True, measured / bound
            else:
                status, holds, tight = "NUMERICAL_BOUND_FAIL", False, measured / bound
            rows.append(dict(
                term=term, family=fam, N=N, k=k, param=pname, value=pval, b_id=ib,
                subspace_path=subspace_path, measured=measured, bound=bound,
                tightness=tight, certified=is_cert, status=status,
                failed_assumption=failed_assumption, holds=holds, **extra,
            ))

        for delta in pick((0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5), (0.0, 1e-8)):
            defl = t2_defl(prep, k, delta, dseed=1)
            assert defl["eps_E"] <= 2.0 * defl["eps_L"] * (1.0 + 1e-6) + 1e-12
            hm = t2_htrunc(defl, None)
            for ib, b in enumerate(bs):
                for corr, name in ((False, "decoupling (projection split)"), (True, "decoupling (Schur extension)")):
                    r = t2_eval(prep, defl, hm, b, "exact", None, 0.0, 2, 0.0, "cgl", 1, rng, corrected=corr)
                    add(name, "delta", delta, r["e_dec"], r["eps_dec"], ib,
                        certified=r["certified"], failed_assumption=r["failed_assumption"],
                        subspace_path=r["subspace_path"], eps_L=r["eps_L"])

        defl_loose = t2_defl(prep, k, loose=True)
        hm_l = t2_htrunc(defl_loose, None)
        for ib, b in enumerate(bs):
            for corr, name in ((False, "decoupling (projection split)"), (True, "decoupling (Schur extension)")):
                r = t2_eval(prep, defl_loose, hm_l, b, "exact", None, 0.0, 2, 0.0, "cgl", 1, rng, corrected=corr)
                add(name, "loose Lanczos", -1.0, r["e_dec"], r["eps_dec"], ib,
                    certified=r["certified"], failed_assumption=r["failed_assumption"],
                    subspace_path=r["subspace_path"], eps_L=r["eps_L"])

        defl = t2_defl(prep, k, 0.0)
        for r_h in pick((1, 2, 3, 4, 6, 8), (1, 3, 6)):
            hm = t2_htrunc(defl, r_h)
            for ib, b in enumerate(bs):
                r = t2_eval(prep, defl, hm, b, "exact", None, 0.0, 2, 0.0, "cgl", 1, rng, corrected=False)
                add("H-truncation", "rank", r_h, r["e_H"], r["eps_H"], ib,
                    subspace_path=r["subspace_path"], eps_Hnorm=r["eps_Hnorm"], neumann=r["neumann"])

        hm0 = t2_htrunc(defl, None)
        for f in pick((1, 2, 4, 6, 8, 10, 14, 20), (2, 6, 14)):
            d = int(2 * (int(f * hm0["kappaH"]) // 2) + 1)
            if d > CONFIG["t2_poly_cap"]:
                continue
            for ib, b in enumerate(bs):
                r = t2_eval(prep, defl, hm0, b, "poly", d, 0.0, 2, 0.0, "cgl", 1, rng, corrected=False)
                add("QSVT polynomial", "d/kappa'", f, r["e_poly"], r["eps_poly"], ib,
                    subspace_path=r["subspace_path"], d=d, kappa_p=hm0["kappaH"],
                    actual_d_over_kappa=d / hm0["kappaH"])

        b0 = bs[0]
        for sigma in (1e-4, 1e-3, 1e-2):
            for m in pick((2, 3, 4, 5, 6, 8), (2, 4, 8)):
                for node in ("cgl", "uniform"):
                    r = t2_eval(prep, defl, hm0, b0, "exact", None, 0.0, m, sigma, node, 4000, rng, corrected=False)
                    add("Gaussian readout RMS", f"sigma={sigma:g},m={m},{node}", m, r["rms_noise"], r["eps_shot"], 0,
                        subspace_path=r["subspace_path"], pred_rms=sigma * r["w_l2"],
                        w_l1=r["w_l1"], w_l2=r["w_l2"], node=node, sigma=sigma)

        for g in (0.05, 0.15):
            for m in (2, 3, 4, 5):
                r = t2_eval(prep, defl, hm0, b0, "exact", None, g, m, 0.0, "cgl", 1, rng, corrected=False)
                add("ZNE bias", f"g={g},m={m}", m, r["e_zne"], r["eps_zne"], 0,
                    subspace_path=r["subspace_path"], g=g,
                    unmitigated=abs(r["F_comp"]) * (1.0 - math.exp(-g)))

    df = pd.DataFrame(rows)
    for term, gg in df.groupby("term"):
        n_pass = int((gg.status == "NUMERICAL_BOUND_PASS").sum())
        n_fail = int((gg.status == "NUMERICAL_BOUND_FAIL").sum())
        n_rnd = int((gg.status == "ROUNDOFF_LIMITED").sum())
        n_unc = int((gg.status == "ASSUMPTION_FAILED").sum())
        gp = gg[gg.status == "NUMERICAL_BOUND_PASS"]
        t_med = gp.tightness.median() if len(gp) else np.nan
        print(f"    {term:30s}: PASS={n_pass:3d} FAIL={n_fail:2d} ROUNDOFF={n_rnd:2d} UNCERT={n_unc:2d} | med_tight={t_med:.3f}")
    save_csv(df, "E5_isolated_terms.csv")
    return df


def run_E5_combined():
    print("\n  -- E5b: Combined Theorem-2 sweep (orthogonal projection split + full saved noise draws) --")
    Ns = pick((128, 256), (128,))
    ks = pick((8, 16, 32), (8, 16))
    rhs = pick((6, 10), (6,))
    ms, sigs, g, poly_tol, n_draws = (3, 4), (1e-6, 1e-4, 1e-2), 0.1, 1e-2, 200
    rows, det_errs, noise_mat, err_mat, bounds_arr = [], [], [], [], []
    t0 = time.perf_counter()

    for fam in PAPER_FAMILIES:
        for N in Ns:
            prep = t2_prep(fam, N)
            rng = np.random.default_rng(CONFIG["seed"] + 31 * N + len(fam))
            b = _unit(rng, N)
            for k in ks:
                defl = t2_defl(prep, k, 0.0)
                alpha_ratio = defl["alpha_p"] / prep["alpha_orig"]
                for r_h in rhs:
                    hm = t2_htrunc(defl, r_h)
                    d, perr, ok = min_degree(hm["kappaH"], hm["lamH"] / hm["alphaH"], poly_tol, CONFIG["t2_poly_cap"])
                    for m in ms:
                        for sg in sigs:
                            r = t2_eval(prep, defl, hm, b, "poly", d, g, m, sg, "cgl", n_draws, rng, corrected=False)
                            terms = {
                                "decoupling": r["eps_dec"], "H-truncation": r["eps_H"],
                                "polynomial": r["eps_poly"], "ZNE bias": r["eps_zne"], "shot": r["eps_shot"],
                            }
                            run_idx = len(rows)
                            rows.append(dict(
                                run_idx=run_idx, family=fam, N=N, k=k, r_h=r_h, m=m, sigma=sg, g=g, d=d,
                                reconstruction=r["reconstruction"], subspace_path=r["subspace_path"],
                                certified=r["certified"], alpha_orig=prep["alpha_orig"],
                                alpha_spectral=defl["alpha_p"], alpha_ratio=alpha_ratio,
                                poly_converged=ok, poly_rel_err=perr, kappa_p=hm["kappaH"],
                                eps_Hnorm=r["eps_Hnorm"], neumann=r["neumann"], w_l1=r["w_l1"], w_l2=r["w_l2"],
                                err_med=r["err_med"], err_p95=r["err_p95"], coverage=r["coverage"],
                                bound=r["bound"], tightness=r["err_med"] / r["bound"],
                                dominant_term=max(terms, key=terms.get),
                                eps_dec=r["eps_dec"], eps_H=r["eps_H"], eps_poly=r["eps_poly"],
                                eps_zne=r["eps_zne"], eps_shot=r["eps_shot"],
                                F_true=r["F_true"], F_abs=r["F_abs"],
                            ))
                            det_errs.append(r["det_err"])
                            noise_mat.append(r["noise_draws"])
                            err_mat.append(r["err_draws"])
                            bounds_arr.append(r["bound"])
        print(f"    ... {fam} done ({time.perf_counter()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    save_csv(df, "E5_combined_216.csv")
    np.savez_compressed(
        out_path("E5_combined_draws.npz"),
        run_idx=np.arange(len(rows), dtype=np.int64),
        det_errs=np.asarray(det_errs, dtype=np.float64),
        noise_draws=np.asarray(noise_mat, dtype=np.float64),
        err_draws=np.asarray(err_mat, dtype=np.float64),
        bounds=np.asarray(bounds_arr, dtype=np.float64),
    )
    print(f"    runs={len(df)} | poly_conv={100*df.poly_converged.mean():.0f}% | "
          f"min cov={df.coverage.min():.3f} | med tightness={df.tightness.median():.3f}")
    return df


def run_E5():
    print("\n" + "=" * 90 + "\nE5: THEOREM 2 VALIDATION (STYLIZED EXPONENTIAL ZNE + FULL SAVED DRAWS)\n" + "=" * 90)
    wt = zne_weight_table()
    iso = run_E5_isolated()
    comb = run_E5_combined()
    return wt, iso, comb


# ------------------------------------------------------------------------------
# E6: Explicit Symmetric QSP, ideal spectral-norm circuit & prospective scalar budgets
# ------------------------------------------------------------------------------
def full_phase_response(phases, x):
    """Evaluate both LCU branches using every stored phase (not the symmetry shortcut)."""
    x = np.asarray(x, dtype=float)
    z = np.sqrt(np.maximum(0.0, 1.0 - x*x))
    branches = []
    for sign in (1.0, -1.0):
        u = np.full(x.shape, np.exp(sign*1j*phases[-1]), dtype=complex)
        v = np.zeros_like(u)
        for ph in phases[-2::-1]:
            un = (x*u + 1j*z*v)*np.exp(sign*1j*ph)
            v = (1j*z*u + x*v)*np.exp(-sign*1j*ph)
            u = un
        branches.append(u)
    return (branches[0]-branches[1])/(2j)


def qsp_regime(exp_id, fam, A, k, end, label, b, target=0.05, beta=0.50,
               max_degree=20001, run_kind="state_prep", target_scalar_tol=np.nan):
    N = A.shape[0]
    x_ex = la.solve(A, b)
    F_ex = float(b @ x_ex)
    evA_, VA_ = la.eigh(A)
    F_abs = float(np.sum((VA_.T @ b) ** 2 / np.abs(evA_)))

    D = deflate(A, k, end=end, evA=evA_, context=f"E6_{exp_id}")
    kap_o, kap_e, a_d, a_o = D["kappa"], D["kappa_spectral"], D["alpha_spectral"], D["alpha"]
    h = N // 2
    r0 = int(np.sum(la.svdvals(A[:h, h:]) > CONFIG["rank_tol"]))
    r1 = int(np.sum(la.svdvals(D["Ap"][:h, h:]) > CONFIG["rank_tol"]))

    c_odd, d, gamma, perr, ez_cert, feas = build_odd_inversion_poly_qsp(
        kap_e, target_rel_err=target, beta=beta, max_degree=max_degree
    )
    sys_q = int(np.ceil(np.log2(N)))
    sig_q = sys_q + 2
    had_q = sig_q + 1
    enc_label = "ideal_spectral_norm_only" if end == "largest" else "ideal_spectral_norm"

    rec = dict(
        exp_id=exp_id, family=fam, regime=label, run_kind=run_kind, end=end, N=N,
        reconstruction="orthogonal_projection",
        operator_model="PAP_projection" if k > 0 else "original_A",
        encoding_model=enc_label,
        subspace_method=D["subspace_method"],
        system_qubits=sys_q, signal_unitary_qubits=sig_q, hadamard_test_qubits=had_q,
        n_neg_eigs=D["n_neg"], k_defl=k, offdiag_rank_orig=r0, offdiag_rank_defl=r1,
        rank_excess_minus_k=r1 - r0 - k,
        kappa_orig=kap_o, kappa_spectral=kap_e,
        kappa_lcu_invariant=D["alpha_LCU_invariant"] * D["inv_Ap"],
        kappa_lcu_pap=D["alpha_LCU_PAP"] * D["inv_Ap"],
        kappa_reduction_ideal=kap_o / kap_e,
        alpha_orig=a_o, alpha_spectral=a_d, alpha_encoding=a_d,
        alpha_ratio=a_d / a_o,
        alpha_LCU_inv_ratio=D["alpha_LCU_invariant"] / a_o,
        alpha_LCU_PAP_ratio=D["alpha_LCU_PAP"] / a_o,
        active_gap_min=D["active_gap_min"], nullspace_max_eig=D["nullspace_max_eig"],
        target_rel_err=target, target_scalar_tol=target_scalar_tol,
        poly_degree_d=d, ideal_oracle_queries_per_shot=d,
        oracle_query_convention="d shared signal applications in coherent phase-controlled LCU",
    )
    if not feas:
        rec.update(
            status="ESTIMATED_OVER_CAP" if d > int(1.15 * max_degree) else "POLYNOMIAL_SEARCH_FAILED",
            estimated_degree=d, unitarity_checked=False, unitarity_err=np.nan,
        )
        return rec, None

    Qk, lam = D["Q"], D["lam"]
    proj = Qk.T @ b
    x_null = Qk @ (proj / lam) if k > 0 else np.zeros(N)
    b_perp = b - Qk @ proj if k > 0 else b.copy()
    F_null = float(b @ x_null)
    bn = float(la.norm(b_perp))
    if bn <= 100.0 * np.finfo(float).eps * la.norm(b):
        rec.update(status="CLASSICAL_ONLY", F_true=F_ex, F_estimate=F_null, F_abs_error=abs(F_null - F_ex),
                   unitarity_checked=False, unitarity_err=np.nan)
        return rec, None

    bh = b_perp / bn
    H = D["Ap"] / a_d
    phi, off_err, t_syn, info = synthesize_qsp_phases(c_odd)
    t0 = time.perf_counter()
    b00, psi, p_succ, u_err, n_err, u_chk = execute_lcu_qsvt_circuit(H, bh, phi, check_unitarity=True)
    t_circ = time.perf_counter() - t0

    evH, VH = la.eigh(H)
    spec_target = VH @ (eval_odd_cheb(c_odd, evH) * (VH.T @ bh))
    block_err = float(la.norm(b00 - spec_target))

    x_q = np.real(b00) * (bn / (gamma * a_d))
    x_h = x_null + x_q
    nzm = np.ones(len(evH), dtype=bool)
    if k > 0:
        nzm[np.argsort(np.abs(evH))[:k]] = False
    x_comp_exact = VH[:, nzm] @ ((VH[:, nzm].T @ b_perp) / (evH[nzm] * a_d))
    W_perp = float(np.sum((VH[:, nzm].T @ b_perp) ** 2 / np.abs(evH[nzm] * a_d)))
    W_gap = float((bn ** 2) / D["active_gap_min"])
    # Bounds below use the full finite matrix spectrum. They do not claim a
    # continuous-interval approximation proof or rigorous floating-point enclosure.
    spectral_x = np.clip(evH, -1.0, 1.0)
    poly_values = eval_odd_cheb(c_odd, spectral_x)
    rel_on_spectrum = float(np.max(np.abs(spectral_x[nzm]*poly_values[nzm]/gamma-1.0)))
    relative_budget = max(float(target), rel_on_spectrum)
    poly_bias_bound_oracle = float(relative_budget * W_perp)
    poly_bias_bound_gap = float(relative_budget * W_gap)
    full_values = full_phase_response(phi, spectral_x)
    phase_operator_error = float(np.max(np.abs(full_values-poly_values)))
    spectral_block = VH @ (full_values*(VH.T @ bh))
    statevector_eval_discrepancy = float(la.norm(b00-spectral_block))
    scalar_scale = bn**2/(gamma*a_d)
    A0 = (Qk*lam[None, :]) @ Qk.T + D["Ap"]
    eigen_A0 = la.eigvalsh(A0)
    inv_A = 1.0/float(np.min(np.abs(evA_)))
    inv_A0 = 1.0/float(np.min(np.abs(eigen_A0)))
    decoupling_bound = float(la.norm(b)**2 * inv_A * inv_A0 * la.norm(A-A0, 2))
    qsp_bias_bound = scalar_scale*phase_operator_error
    evaluation_discrepancy_budget = scalar_scale*statevector_eval_discrepancy
    # Explicit engineering allowance, NOT a certified roundoff theorem.
    numerical_allowance = 1e-10*max(1.0, la.norm(b)**2*inv_A, scalar_scale)
    deterministic_budget = (decoupling_bound + poly_bias_bound_oracle + qsp_bias_bound
                            + evaluation_discrepancy_budget + numerical_allowance)
    deterministic_budget_gap = deterministic_budget-poly_bias_bound_oracle+poly_bias_bound_gap

    fid = float((x_ex @ x_h / (la.norm(x_ex) * la.norm(x_h))) ** 2)
    fq = float((x_comp_exact @ x_q / (la.norm(x_comp_exact) * la.norm(x_q) + 1e-300)) ** 2)
    F_est = float(b @ x_h)

    u_ok = (not u_chk) or (np.isfinite(u_err) and u_err <= 1e-8)
    valid = (
        u_ok
        and D["null_ok"]
        and (D["active_gap_min"] > 0.0)
        and (max(block_err, off_err, n_err) <= 1e-8)
        and (perr <= target)
        and (rel_on_spectrum <= target + 1e-8)
        and (phase_operator_error <= 1e-8)
        and (ez_cert <= 1.0)
        and np.isfinite(block_err)
    )
    artifact = f"E6_{exp_id}.npz"
    np.savez_compressed(
        out_path(artifact), coefficients=c_odd, phases=phi, b=b,
        Q=Qk, lam=lam, alpha=a_d, gamma=gamma, ez_cert=ez_cert, block_00=b00,
    )

    rec.update(
        status="SYNTHESIZED" if valid else "VALIDATION_FAILED",
        phase_file=artifact, F_true=F_ex, F_estimate=F_est, F_abs_error=abs(F_est - F_ex),
        F_abs_scale=F_abs, W_perp_oracle=W_perp, W_gap_upper=W_gap,
        poly_bias_bound_oracle=poly_bias_bound_oracle,
        poly_bias_bound_gap=poly_bias_bound_gap,
        relative_budget=relative_budget, actual_spectral_relative_error=rel_on_spectrum,
        phase_operator_error=phase_operator_error,
        statevector_eval_discrepancy=statevector_eval_discrepancy,
        decoupling_bound=decoupling_bound, qsp_bias_bound=qsp_bias_bound,
        evaluation_discrepancy_budget=evaluation_discrepancy_budget,
        numerical_allowance=numerical_allowance,
        deterministic_budget=deterministic_budget,
        deterministic_budget_gap=deterministic_budget_gap,
        budget_scope="oracle_calibrated_float64_model_not_interval_certified",
        F_noiseless_err_over_Fabs=abs(F_est - F_ex) / F_abs,
        F_noiseless_rel_err=abs(F_est - F_ex) / abs(F_ex) if abs(F_ex) > 1e-14 * la.norm(x_ex) else np.nan,
        gamma=gamma, ez_sup_cert=ez_cert, scalar_scale=(bn ** 2) / (gamma * a_d),
        qsp_phase_max_err=off_err, lbfgs_nit=info.get("nit"), lbfgs_hit_maxiter=info.get("hit_maxiter"),
        circ_vs_spec_err=block_err, unitarity_checked=u_chk, unitarity_err=u_err,
        norm_err=n_err, P_succ=p_succ, hybrid_fidelity=fid, quantum_only_fidelity=fq,
        poly_rel_err_active=perr, synth_sec=t_syn, circ_sec=t_circ,
    )
    return rec, (b00, psi, bh, bn, gamma, a_d, F_null, F_ex, float(la.norm(x_ex)))


def _scalar_budget_target_rel(A, k, end, b, eps_tol):
    """Proposition 9 oracle calibration: delta_rel <= eps_tol / (2 * W_perp)."""
    evA = la.eigvalsh(A)
    D = deflate(A, k, end=end, evA=evA, record_fallback=False)
    b_perp = b - D["Q"] @ (D["Q"].T @ b) if k > 0 else b.copy()
    evp, Vp = la.eigh(D["Ap"])
    keep = np.argsort(np.abs(evp))[k:]
    W_perp = float(np.sum((Vp[:, keep].T @ b_perp) ** 2 / np.abs(evp[keep])))
    return min(0.05, eps_tol / (2.0 * max(W_perp, 1e-12))), W_perp


def build_e6_plan(mode):
    """Deterministic experiment plan shared between runner and verifier."""
    if mode == "quick":
        state_plan = [
            ("BIE_log_kernel",         [64]),
            ("Financial_hierarchical", [64]),
            ("BIE_log_kernel_SPD",     [64]),
            ("Helmholtz_like",         [64]),
        ]
        scalar_plan = [
            ("BIE_log_kernel_SPD", 64, "Largest-mag. 5% (ideal norm.)", 3, "largest", 0.01),
        ]
    else:
        state_plan = [
            ("BIE_log_kernel",         [64, 128, 256]),
            ("Financial_hierarchical", [64, 128, 256]),
            ("BIE_log_kernel_SPD",     [64, 128, 256]),
            ("Helmholtz_like",         [64, 128, 256, 512]),
        ]
        scalar_plan = [
            ("BIE_log_kernel",         64,  "Fixed k=8",                      8, "smallest", 0.01),
            ("BIE_log_kernel_SPD",     64,  "Largest-mag. 5% (ideal norm.)",  3, "largest",  0.01),
            ("Financial_hierarchical", 64,  "Largest-mag. 5% (ideal norm.)",  3, "largest",  0.01),
            ("Financial_hierarchical", 128, "Largest-mag. 5% (ideal norm.)",  6, "largest",  0.01),
        ]
    return state_plan, scalar_plan


def run_E6():
    max_d = min(CONFIG["phase_cap"], 3501) if CONFIG["mode"] == "quick" else CONFIG["phase_cap"]
    print("\n" + "=" * 90 + f"\nE6: EXPLICIT SYMMETRIC QSP + IDEAL-UNITARY CIRCUIT + FINITE SHOTS (max d={max_d})\n" + "=" * 90)
    state_plan, scalar_plan = build_e6_plan(CONFIG["mode"])
    recs, shots = [], []
    synth_art = {}

    def checkpoint():
        save_csv(pd.DataFrame(recs), "E6_qsp_circuit.csv", verbose=False)
        if shots:
            save_csv(pd.concat(shots, ignore_index=True), "E6_shot_noise.csv", verbose=False)

    for fam, sizes in state_plan:
        print(f"  --- {fam} ---")
        for N in sizes:
            A = make_matrix(fam, N)
            b = np.random.default_rng(CONFIG["seed"] + N).standard_normal(N)
            b /= la.norm(b)
            if fam == "BIE_log_kernel_SPD":
                regimes = [
                    ("k=0 (Undeflated)", 0, "none"),
                    ("Largest-mag. 5% (ideal norm.)", max(3, int(round(0.05 * N))), "largest"),
                    ("Largest-mag. 10% (ideal norm.)", max(6, int(round(0.10 * N))), "largest"),
                ]
            else:
                regimes = [
                    ("k=0 (Undeflated)", 0, "none"),
                    ("Fixed k=8", 8, "smallest"),
                    ("5% Deflation", max(3, int(round(0.05 * N))), "smallest"),
                    ("10% Deflation", max(6, int(round(0.10 * N))), "smallest"),
                ]
                if fam == "Financial_hierarchical":
                    regimes.append(("Largest-mag. 5% (ideal norm.)", max(3, int(round(0.05 * N))), "largest"))

            for lbl, k, end in regimes:
                exp_id = slugify(f"sp_{fam}_N{N}_k{k}_{lbl}")
                rec, art = qsp_regime(exp_id, fam, A, k, end, lbl, b, target=0.05, beta=0.50,
                                      max_degree=max_d, run_kind="state_prep")
                recs.append(rec)
                if rec["status"] == "SYNTHESIZED":
                    synth_art[exp_id] = art
                    print(f"   N={N:3d} {lbl:31s} d={rec['poly_degree_d']:5d} | EZ={rec['ez_sup_cert']:.3f} | "
                          f"QSP={rec['qsp_phase_max_err']:.1e} | F={rec['hybrid_fidelity']:.5f} (q={rec['quantum_only_fidelity']:.5f})")
                else:
                    print(f"   N={N:3d} {lbl:31s} k'={rec['kappa_spectral']:7.1f} | {rec['status']}")

                if art is not None and rec["status"] == "SYNTHESIZED" and N in (64, 128) and fam in ("BIE_log_kernel", "Financial_hierarchical", "BIE_log_kernel_SPD"):
                    ds = finite_shot_sampling(
                        exp_id, *art, poly_degree_d=rec["poly_degree_d"],
                        n_reps=pick(30, 10), seed=500 + N + k,
                    )
                    ds["family"], ds["regime"], ds["run_kind"], ds["end"], ds["N"], ds["k_defl"] = (
                        fam, lbl, "state_prep", end, N, k
                    )
                    shots.append(ds)
                checkpoint()

    print("  --- Scalar-budgeted stopping-rule cases (oracle W_perp allocation eps_tol/2 = 0.005) ---")
    for fam, N, lbl, k, end, eps_tol in scalar_plan:
        A = make_matrix(fam, N)
        b = np.random.default_rng(CONFIG["seed"] + N).standard_normal(N)
        b /= la.norm(b)
        t_rel, w_perp = _scalar_budget_target_rel(A, k, end, b, eps_tol)
        full_lbl = f"{lbl} [scalar-budget {eps_tol:g}]"
        exp_id = slugify(f"sb_{fam}_N{N}_k{k}_{lbl}_tol{eps_tol:g}")
        rec, art = qsp_regime(
            exp_id, fam, A, k, end, full_lbl, b, target=t_rel, beta=0.50,
            max_degree=max_d, run_kind="scalar_budget", target_scalar_tol=eps_tol,
        )
        recs.append(rec)
        if rec["status"] == "SYNTHESIZED":
            synth_art[exp_id] = art
            print(f"   {fam:22s} N={N:3d} d={rec['poly_degree_d']:5d} | bias_bound={rec['poly_bias_bound_oracle']:.4f} | "
                  f"obs_|dF|={rec['F_abs_error']:.2e}")
            ds = finite_shot_sampling(
                exp_id, *art, poly_degree_d=rec["poly_degree_d"],
                n_reps=pick(30, 10), seed=900 + N + k,
            )
            ds["family"], ds["regime"], ds["run_kind"], ds["end"], ds["N"], ds["k_defl"] = (
                fam, full_lbl, "scalar_budget", end, N, k
            )
            shots.append(ds)
        else:
            print(f"   {fam:22s} N={N:3d} {rec['status']}")
        checkpoint()

    dfc = pd.DataFrame(recs)
    dfs = pd.concat(shots, ignore_index=True) if shots else pd.DataFrame()
    save_csv(dfc, "E6_qsp_circuit.csv")
    if len(dfs):
        save_csv(dfs, "E6_shot_noise.csv")

    # Prospective fixed-accuracy cost table + direct binomial Hadamard demonstration at N_prosp
    n_reps_prosp = pick(200, 50)
    max_exact_int53 = 10 ** 15
    cost_rows, prosp_trial_rows = [], []
    print(f"  --- Direct binomial Hadamard demonstration at computed prospective shot budgets ({n_reps_prosp} reps) ---")
    for r_idx, record in enumerate(recs):
        eid = record["exp_id"]
        sh_sub = dfs[dfs["exp_id"] == eid] if len(dfs) else pd.DataFrame()
        max_samp = int(sh_sub["n_shots"].max()) if len(sh_sub) else np.nan
        p95_max = float(sh_sub.loc[sh_sub["n_shots"] == max_samp, "F_abs_error_p95"].iloc[0]) if len(sh_sub) else np.nan
        for t_idx, tol in enumerate((0.01, 0.001)):
            st = record["status"]
            bias_bnd = record.get("deterministic_budget", np.nan)
            bias_gap = record.get("deterministic_budget_gap", np.nan)
            obs_bias = record.get("F_abs_error", np.nan)
            scale = record.get("scalar_scale", np.nan)
            prosp_sh, prosp_calls, prosp_sh_gap = np.nan, np.nan, np.nan
            bias_bnd_met = False

            prosp_val_status = "NOT_COMPUTED"
            prosp_val_reps = 0
            p_mean, p_std, p_p95, p_max, p_cov = np.nan, np.nan, np.nan, np.nan, np.nan
            p_cov_ge_95 = False

            if st == "SYNTHESIZED":
                headroom = tol - bias_bnd
                if headroom > 0.0:
                    bias_bnd_met = True
                    prosp_sh = max(1, math.ceil(2.0 * (scale ** 2) * math.log(40.0) / (headroom ** 2)))
                    prosp_calls = float(prosp_sh) * float(record["ideal_oracle_queries_per_shot"])
                    prosp_status = "PROSPECTIVE_BUDGET_COMPUTED"
                    if int(prosp_sh) <= max_exact_int53 and eid in synth_art:
                        b00_r, _psi_r, bh_r, _bn_r, _g_r, _ad_r, F_null_r, F_ex_r, _xn_r = synth_art[eid]
                        inner_r = float(np.real(np.vdot(bh_r, b00_r)))
                        p0_r = float(np.clip(0.5 * (1.0 + inner_r), 0.0, 1.0))
                        rng_p = np.random.default_rng(70000 + 131 * r_idx + 17 * t_idx)
                        hits_arr = rng_p.binomial(int(prosp_sh), p0_r, size=n_reps_prosp)
                        F_arr = F_null_r + scale * (2.0 * (hits_arr / float(prosp_sh)) - 1.0)
                        err_arr = np.abs(F_arr - F_ex_r)
                        within_arr = err_arr <= tol
                        prosp_val_status = "SAMPLED_AT_PROSPECTIVE_BUDGET"
                        prosp_val_reps = int(n_reps_prosp)
                        p_mean = float(np.mean(err_arr))
                        p_std = float(np.std(err_arr))
                        p_p95 = float(np.quantile(err_arr, 0.95))
                        p_max = float(np.max(err_arr))
                        p_cov = float(np.mean(within_arr))
                        p_cov_ge_95 = bool(p_cov >= 0.95)
                        for rep_i in range(n_reps_prosp):
                            prosp_trial_rows.append(dict(
                                exp_id=eid, absolute_tolerance=tol, prospective_shots=int(prosp_sh),
                                replicate=rep_i, hadamard_hits=int(hits_arr[rep_i]),
                                F_estimate=float(F_arr[rep_i]), F_true=float(F_ex_r),
                                F_null=float(F_null_r), scalar_scale=float(scale),
                                abs_error=float(err_arr[rep_i]), within_tolerance=bool(within_arr[rep_i]),
                            ))
                        if record["run_kind"] == "scalar_budget" and tol == 0.01:
                            print(
                                f"   [PROSP DEMO] {record['family']:22s} N={record['N']:3d} tol={tol:g} | "
                                f"N_prosp={prosp_sh:.2e} (calls={prosp_calls:.2e}) | "
                                f"p95={p_p95:.4f} max={p_max:.4f} | emp_cov={100*p_cov:.1f}% ({prosp_val_reps} reps)"
                            )
                    else:
                        prosp_val_status = "OVER_EXACT_INT53_LIMIT"
                else:
                    prosp_status = "DETERMINISTIC_BUDGET_EXCEEDS_TARGET"
                headroom_gap = tol - bias_gap
                if np.isfinite(headroom_gap) and headroom_gap > 0.0:
                    prosp_sh_gap = max(1, math.ceil(2.0 * (scale ** 2) * math.log(40.0) / (headroom_gap ** 2)))
            else:
                prosp_status = st
            e2e_met = bool(np.isfinite(p95_max) and (p95_max <= tol))
            cost_rows.append(dict(
                exp_id=eid, family=record["family"], N=record["N"], regime=record["regime"],
                run_kind=record["run_kind"], end=record["end"], k=record["k_defl"],
                encoding_model=record["encoding_model"],
                bias_bound_basis="oracle_calibrated_float64_total_model",
                poly_degree_d=record["poly_degree_d"],
                poly_bias_bound_oracle=record.get("poly_bias_bound_oracle", np.nan),
                poly_bias_bound_gap=record.get("poly_bias_bound_gap", np.nan),
                deterministic_budget=bias_bnd, deterministic_budget_gap=bias_gap,
                ideal_oracle_queries_per_shot=record["ideal_oracle_queries_per_shot"],
                budget_scope="conditional_on_float64_model_allowance_not_rigorous_enclosure",
                observed_poly_bias=obs_bias,
                scalar_scale=scale,
                absolute_tolerance=tol, analytical_confidence_conditional_on_budget=0.95,
                deterministic_budget_below_target=bias_bnd_met,
                prospective_status=prosp_status,
                prospective_shots=prosp_sh,
                prospective_signal_calls=prosp_calls,
                prospective_shots_gap_bound=prosp_sh_gap,
                max_sampled_shots=max_samp,
                sampled_p95_abs_err=p95_max,
                empirical_p95_within_target=e2e_met,
                prosp_val_status=prosp_val_status,
                prosp_val_reps=prosp_val_reps,
                prosp_emp_abs_err_mean=p_mean,
                prosp_emp_abs_err_std=p_std,
                prosp_emp_abs_err_p95=p_p95,
                prosp_emp_abs_err_max=p_max,
                prosp_emp_coverage_at_tol=p_cov,
                prosp_emp_coverage_ge_95=p_cov_ge_95,
            ))
    df_cost = pd.DataFrame(cost_rows)
    save_csv(df_cost, "E6_fixed_accuracy_cost.csv")
    save_csv(pd.DataFrame(prosp_trial_rows), "E6_prospective_trials.csv")
    return dfc, dfs


# ------------------------------------------------------------------------------
# E7 & E8: Spectral-end comparison (ideal norm.) & quadratic perturbation penalty
# ------------------------------------------------------------------------------
def rbf_kernel(N, ell=0.1, nug=1e-6):
    x = np.linspace(0.0, 1.0, N)
    return np.exp(-(x[:, None] - x[None, :]) ** 2 / (2.0 * ell ** 2)) + nug * np.eye(N)


def sbm_laplacian(N, c=4, p_in=0.5, p_out=0.01, seed=0, delta=1e-6):
    r = np.random.default_rng(seed)
    lab = np.repeat(np.arange(c), N // c)
    P = np.where(lab[:, None] == lab[None, :], p_in, p_out)
    W = np.triu((r.random((N, N)) < P).astype(float), 1)
    W = W + W.T
    return np.diag(W.sum(1)) - W + delta * np.eye(N)


def run_E7():
    print("\n" + "=" * 90 + "\nE7: IDEAL SPECTRAL-NORM CONDITION-NUMBER GAIN BY SPECTRAL END\n" + "=" * 90)
    rows = []
    for N in pick((256, 1024), (256,)):
        k5 = max(4, int(0.05 * N))
        items = [
            ("BIE log kernel (indefinite)", lambda n: make_matrix("BIE_log_kernel", n), k5, k5),
            ("BIE log kernel (diag-corr., SPD)", lambda n: make_matrix("BIE_log_kernel_SPD", n), k5, k5),
            ("Helmholtz-like", lambda n: make_matrix("Helmholtz_like", n), k5, k5),
            ("Financial factor correlation", lambda n: make_matrix("Financial_hierarchical", n), k5, k5),
            ("RBF kernel + 1e-6 nugget", rbf_kernel, k5, 20),
            ("4-cluster graph Laplacian", sbm_laplacian, 4, 4),
        ]
        for name, gen, kl, kh in items:
            a = np.sort(np.abs(la.eigvalsh(gen(N))))
            k0 = float(a[-1] / a[0])
            lo, hi = float(a[-1] / a[kl]), float(a[-1 - kh] / a[0])
            rows.append(dict(
                matrix=name, N=N, encoding_model="ideal_spectral_norm_only",
                kappa=k0, k_small=kl, kappa_drop_smallest=lo, gain_smallest=k0 / lo,
                k_large=kh, kappa_drop_largest_ideal=hi, gain_largest_ideal=k0 / hi,
            ))
            print(f"  N={N:4d} {name:34s} k={k0:8.2e} | small(k={kl:2d}): x{k0/lo:9.1f} | large(k={kh:2d}, ideal): x{k0/hi:9.1f}")
    df = pd.DataFrame(rows)
    save_csv(df, "E7_deflation_gain.csv")
    return df


def run_E8():
    print("\n" + "=" * 90 + "\nE8: QUADRATIC PERTURBATION PENALTY (ALIGNED GENERIC PERTURBATION)\n" + "=" * 90)
    N = pick(256, 128)
    rng = np.random.default_rng(CONFIG["seed"])
    rows, rand_rows = [], []
    for fam in ("BIE_log_kernel", "Financial_hierarchical"):
        A = make_matrix(fam, N)
        ev, V = la.eigh(A)
        i0 = int(np.argmin(np.abs(ev)))
        inv, v = 1.0 / abs(ev[i0]), V[:, i0]
        k = max(4, int(0.05 * N))
        D = deflate(A, k, end="smallest", evA=ev, context=f"E8_{fam}")
        P = np.eye(N) - D["Q"] @ D["Q"].T
        evp, Vp = la.eigh(D["Ap"])
        keep = np.argsort(np.abs(evp))[k:]
        lc, Vc = evp[keep], Vp[:, keep]
        j0 = int(np.argmin(np.abs(lc)))
        invp, u = 1.0 / abs(lc[j0]), Vc[:, j0]
        Ainv = la.inv(A)
        Apinv = Vc @ np.diag(1.0 / lc) @ Vc.T
        for nu in (0.01, 0.05, 0.1, 0.3):
            eps = nu / inv
            E = -np.sign(ev[i0]) * eps * np.outer(v, v)
            Ep = -np.sign(lc[j0]) * eps * np.outer(u, u)
            m_A = float(la.norm(la.inv(A + E) - Ainv, 2))
            Bp = Vc.T @ (Vc @ np.diag(lc) @ Vc.T + Ep) @ Vc
            m_Ap = float(la.norm(Vc @ la.inv(Bp) @ Vc.T - Apinv, 2))
            b_A = (inv ** 2) * eps / (1.0 - inv * eps)
            b_Ap = (invp ** 2) * eps / (1.0 - invp * eps) if invp * eps < 1.0 else np.nan
            typ_A, typ_Ap = [], []
            for r_id in range(10):
                G = rng.standard_normal((N, N))
                G = 0.5 * (G + G.T)
                G *= eps / la.norm(G, 2)
                eA = float(la.norm(la.inv(A + G) - Ainv, 2))
                Gp = P @ G @ P
                eAp = float(la.norm(Vc @ la.inv(Vc.T @ (Vc @ np.diag(lc) @ Vc.T + Gp) @ Vc) @ Vc.T - Apinv, 2))
                typ_A.append(eA)
                typ_Ap.append(eAp)
                rand_rows.append(dict(family=fam, N=N, k=k, nu_A=nu, eps=eps, draw=r_id, err_A=eA, err_Ap=eAp))
            rows.append(dict(
                family=fam, N=N, k=k, nu_A=nu, eps=eps, inv_A=inv, inv_Ap=invp,
                measured_A=m_A, bound_A=b_A, ratio_A=m_A / b_A,
                measured_Ap=m_Ap, bound_Ap=b_Ap, ratio_Ap=m_Ap / b_Ap if np.isfinite(b_Ap) else np.nan,
                reduction_worst_case=m_A / m_Ap,
                predicted_full_ratio=((inv / invp) ** 2) * (1.0 - invp * eps) / (1.0 - inv * eps),
                predicted_small_eps_ratio=(inv / invp) ** 2,
                typical_random_A=float(np.median(typ_A)), typical_random_Ap=float(np.median(typ_Ap)),
            ))
            print(f"  {fam:22s} nu={nu:4.2f} | A:{m_A/b_A:.3f} A':{m_Ap/b_Ap:.3f} | "
                  f"worst-case red={m_A/m_Ap:8.1f}x | random-E: {np.median(typ_A):.1e}->{np.median(typ_Ap):.1e}")
    df = pd.DataFrame(rows)
    save_csv(df, "E8_perturbation.csv")
    save_csv(pd.DataFrame(rand_rows), "E8_random_draws.csv")
    return df


# ------------------------------------------------------------------------------
# Publication figures (all audit defects resolved)
# ------------------------------------------------------------------------------
def _heat(ax, color_data, text_data, cmap, norm, xt, yt, fmt, show_y):
    im = ax.imshow(color_data, cmap=cmap, norm=norm, aspect="auto", origin="lower")
    for i in range(color_data.shape[0]):
        for j in range(color_data.shape[1]):
            vc, vt = color_data[i, j], text_data[i, j]
            rgba = cmap(norm(vc))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, fmt(vt), ha="center", va="center", fontsize=8.2,
                    color="black" if lum > 0.55 else "white")
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt)
    ax.set_yticks(range(len(yt)))
    ax.set_yticklabels(yt if show_y else [])
    ax.grid(False)
    return im


def fig1_rank(e1, svd):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), constrained_layout=True)
    ax = axes[0]
    s0, s1 = svd["BIE_log_kernel"]
    n = min(34, len(s0))
    idx = np.arange(1, n + 1)
    ax.semilogy(idx, np.maximum(s0[:n], 1e-16), "-o", color=PAL["blue"], markevery=2, ms=4.2, label="Original block")
    ax.semilogy(idx, np.maximum(s1[:n], 1e-16), "--s", color=PAL["red"], markevery=2, ms=4.0, label="Deflated ($k=8$)")
    ax.axhline(CONFIG["rank_tol"], color=PAL["gray"], ls=":", label=r"Truncation tol. ($\tau=10^{-6}$)")
    ax.set_xlim(1, n)
    ax.set_ylim(1e-15, 5e2)
    ax.set_xlabel("Off-diagonal singular value index")
    ax.set_ylabel("Singular value magnitude")
    ax.set_title("(a) Top-level off-diagonal spectrum", loc="left", pad=6)
    ax.grid(True, which="both")
    ax.legend(loc="upper right")

    ax = axes[1]
    g = e1[(e1.family == "BIE_log_kernel") & (e1.k_tag == "k=8 (smallest)")].sort_values("level")
    x = np.arange(len(g))
    ax.bar(x - 0.19, g.max_rank_orig, 0.38, color=PAL["blue"], edgecolor="black", lw=0.5, label=r"Original max rank $r$")
    ax.bar(x + 0.19, g.max_rank_defl, 0.38, color=PAL["red"], edgecolor="black", lw=0.5, label=r"Deflated max rank $r'$")
    ax.plot(x, g.bound_r_plus_k, "k_", markersize=20, markeredgewidth=2.2, label=r"Theorem 1 bound ($r+k$)")
    ax.set_xticks(x)
    ax.set_xticklabels(g.level.astype(int))
    ax.set_ylim(0, g.bound_r_plus_k.max() * 1.35)
    ax.set_xlabel("HODLR tree level")
    ax.set_ylabel("Max numerical rank over blocks")
    ax.set_title("(b) Rank budget at every level", loc="left", pad=6)
    ax.legend(loc="upper right")
    ax.grid(True, axis="y")
    save_fig(fig, "Fig1_RankBudget")


def fig2_zne(wt, iso):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.semilogy(wt.m, wt.l1_uniform, "--s", color=PAL["red"], label="Uniform nodes")
    ax.semilogy(wt.m, wt.l1_cgl, "-o", color=PAL["blue"], label="Chebyshev-Gauss-Lobatto nodes")
    ax.semilogy(wt.m, wt.interpolation_lebesgue_bound, ":", color=PAL["gray"], lw=1.4,
                label=r"Interior Lebesgue bound (invalid at $\lambda=0$)")
    ax.set_xlabel(r"Number of noise-scale nodes $m$")
    ax.set_ylabel(r"Extrapolation weight norm $\sum_i |w_i|$")
    ax.set_title(r"(a) Exterior extrapolation to $\lambda=0$ from $[1,3]$", loc="left", pad=6)
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=7.4)

    ax = axes[1]
    sn = iso[iso.term == "Gaussian readout RMS"].copy()
    sn["ratio"] = sn.measured / sn.pred_rms
    for node, col, mk, lbl in (("cgl", PAL["blue"], "o", "CGL nodes"), ("uniform", PAL["red"], "s", "Uniform nodes")):
        s = sn[sn.node == node]
        ax.plot(s.value, s.ratio, mk, color=col, alpha=0.65, label=lbl)
    ax.axhline(1.0, color="k", ls="--", lw=1.1, label=r"Theory: $\mathrm{RMS} = \sigma\|w\|_2$")
    ax.set_ylim(0.95, 1.05)
    ax.set_xlabel(r"Number of noise-scale nodes $m$")
    ax.set_ylabel(r"Measured RMS / $(\sigma\|w\|_2)$")
    ax.set_title("(b) Gaussian readout amplification (4000 draws)", loc="left", pad=6)
    ax.grid(True)
    ax.legend(loc="upper right")
    save_fig(fig, "Fig2_ZNE_Weights")


def fig3_terms(iso):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True)
    ax = axes[0]
    floor = CONFIG["roundoff_floor"]
    sty = {
        "decoupling (projection split)": ("o", PAL["sky"]),
        "decoupling (Schur extension)":  ("P", PAL["blue"]),
        "H-truncation":                  ("s", PAL["red"]),
        "QSVT polynomial":               ("^", PAL["green"]),
        "ZNE bias":                      ("D", PAL["orange"]),
        "Gaussian readout RMS":          ("v", PAL["purple"]),
    }
    cert_all = iso[iso.status == "NUMERICAL_BOUND_PASS"]
    hi = max(cert_all.bound.max(), cert_all.measured.max()) * 2.0 if len(cert_all) else 1e3
    lo = 1e-14

    ax.axhspan(lo, floor, color="#eeeeee", zorder=0)
    ax.axvspan(lo, floor, color="#f4f4f4", zorder=0)
    ax.axhline(floor, color=PAL["gray"], ls=":", lw=1.0, label=r"Roundoff floor ($10^{-12}$)")
    for term, (mk, col) in sty.items():
        s = iso[(iso.term == term) & (iso.status == "NUMERICAL_BOUND_PASS")]
        if len(s):
            ax.loglog(s.bound, s.measured, mk, color=col, alpha=0.75, ms=4.6, ls="none", label=term)
    rnd = iso[(iso.status == "ROUNDOFF_LIMITED") & (iso.measured > 0) & (iso.bound > 0)]
    if len(rnd):
        ax.loglog(np.maximum(rnd.bound, lo), np.maximum(rnd.measured, lo),
                  "x", color=PAL["gray"], alpha=0.65, ms=4.5, ls="none", label="Roundoff-limited (excluded)")
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.1, label="Measured = bound")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Theoretical bound for isolated term")
    ax.set_ylabel("Measured error of isolated term")
    ax.set_title("(a) Numerical bound checks vs. roundoff floor", loc="left", pad=6)
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.9, ncol=1)

    ax = axes[1]
    p = iso[(iso.term == "QSVT polynomial") & (iso.status == "NUMERICAL_BOUND_PASS")]
    for (fam, N, k), g in p.groupby(["family", "N", "k"]):
        gm = g.groupby("actual_d_over_kappa")[["measured", "bound"]].median().sort_index()
        ax.semilogy(gm.index, gm.measured, "-o", ms=4.0, label=f"{fam.split('_')[0]} ($N={N}$)")
        ax.semilogy(gm.index, gm.bound, ":", color="gray", lw=0.9)
    ax.set_xlabel(r"Actual normalized odd degree $d / \kappa'$")
    ax.set_ylabel("Polynomial error of functional")
    ax.set_title("(b) Geometric convergence (dotted: bound)", loc="left", pad=6)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=7.4)
    save_fig(fig, "Fig3_Theorem2_IsolatedTerms")


def fig4_combined(comb):
    sigs = sorted(comb.sigma.unique())
    ks = sorted(comb.k.unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.4), constrained_layout=True)
    allerr = np.log10(np.maximum(comb.err_med.values, 1e-16))
    n1 = Normalize(vmin=np.floor(allerr.min() * 2.0) / 2.0, vmax=np.ceil(allerr.max() * 2.0) / 2.0)
    n2 = LogNorm(vmin=1e-3, vmax=1.0)
    im1 = im2 = None
    for c, fam in enumerate(PAPER_FAMILIES):
        sub = comb[comb.family == fam]
        pe = sub.pivot_table(index="sigma", columns="k", values="err_med", aggfunc="median").reindex(index=sigs, columns=ks)
        pt = sub.pivot_table(index="sigma", columns="k", values="tightness", aggfunc="median").reindex(index=sigs, columns=ks)
        ylab = [rf"$10^{{{int(round(np.log10(s)))}}}$" for s in sigs]
        log_pe = np.log10(np.maximum(pe.values, 1e-16))
        im1 = _heat(axes[0, c], log_pe, log_pe, plt.get_cmap("viridis"), n1,
                    [str(int(k)) for k in ks], ylab, lambda v: f"{v:.2f}", c == 0)
        im2 = _heat(axes[1, c], np.clip(pt.values, 1e-3, 1.0), pt.values, plt.get_cmap("YlGnBu"), n2,
                    [str(int(k)) for k in ks], ylab, lambda v: f"{v:.3f}", c == 0)
        axes[0, c].set_title(f"({chr(97 + c)}) {FAM_TITLES[fam].split(' (')[0]}", loc="left", pad=6)
        axes[1, c].set_title(f"({chr(100 + c)}) Tightness ratio", loc="left", pad=6)
        axes[1, c].set_xlabel(r"Deflation rank $k$")
        if c == 0:
            axes[0, c].set_ylabel(r"Readout noise $\sigma$")
            axes[1, c].set_ylabel(r"Readout noise $\sigma$")
    fig.colorbar(im1, ax=axes[0, :].tolist(), fraction=0.025, pad=0.02).set_label(r"$\log_{10}(\mathrm{agg.\ med.\ } |\hat{\mathcal{F}}-\mathcal{F}|)$")
    fig.colorbar(im2, ax=axes[1, :].tolist(), fraction=0.025, pad=0.02).set_label("Agg. median error / bound (log)")
    save_fig(fig, "Fig4_Theorem2_Combined216")


def fig5_scaling(e2, fits):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), constrained_layout=True)
    pa = e2[e2.family == "BIE_log_kernel"].sort_values("N")
    ps = e2[e2.family == "BIE_log_kernel_SPD"].sort_values("N")

    ax = axes[0]
    ax.loglog(pa.N, pa.kappa, "--o", color=PAL["red"], label=r"Indefinite BIE $\kappa(A)$")
    ax.loglog(pa.N, pa.kappa_k8, "-.s", color=PAL["green"], label=r"Indef. BIE $\kappa'$ (fixed $k=8$)")
    ax.loglog(pa.N, pa.kappa_k5pct, "-*", color=PAL["blue"], ms=7.5, label=r"Indef. BIE $\kappa'$ ($k=0.05N$)")
    ax.loglog(ps.N, ps.kappa, ":^", color=PAL["gray"], label=r"Diag.-corr. SPD $\kappa(A)$")
    ax.loglog(ps.N, ps.kappa_top5_ideal, ":v", color=PAL["purple"], label=r"SPD largest-$0.05N$ (ideal norm.)")
    ax.set_xlabel(r"Matrix dimension $N$")
    ax.set_ylabel("Spectral condition number")
    ax.set_title("(a) Conditioning vs. size", loc="left", pad=6)
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.8)

    ax = axes[1]
    ax.loglog(pa.N, pa.d_cal_std, "--o", color=PAL["red"], label=r"Standard ($k=0$)")
    ax.loglog(pa.N, pa.d_cal_k8, "-.s", color=PAL["green"], label=r"Deflated (fixed $k=8$)")
    ax.loglog(pa.N, pa.d_cal_k5pct, "-*", color=PAL["blue"], ms=7.5, label=r"Deflated ($k=0.05N$)")
    ax.set_xlabel(r"Matrix dimension $N$")
    ax.set_ylabel(r"Calibrated estimate $d \approx c(\epsilon)\kappa$ ($\epsilon=10^{-3}$)")
    ax.set_title("(b) Calibrated degree estimate (not synthesized)", loc="left", pad=6, fontsize=9.6)
    ax.grid(True, which="both")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.loglog(pa.N, pa.t_lu, "-o", color=PAL["gray"], label="Dense LU factorization (once)")
    ax.loglog(pa.N, pa.t_100rhs_lu_reuse, "-s", color=PAL["black"], label="100 RHS (LU reused, est.)")
    ax.loglog(pa.N, pa.t_100rhs_naive, ":s", color=PAL["red"], label="100 RHS (naive refactor, est.)")
    m_k8 = np.isfinite(pa.t_lanczos_k8)
    m_k5 = np.isfinite(pa.t_lanczos_k5pct)
    if m_k8.any():
        ax.loglog(pa.N[m_k8], pa.t_lanczos_k8[m_k8], "-^", color=PAL["green"], label=r"Shift-invert Lanczos ($k=8$)")
    if m_k5.any():
        ax.loglog(pa.N[m_k5], pa.t_lanczos_k5pct[m_k5], "-v", color=PAL["blue"], label=r"Shift-invert Lanczos ($k=0.05N$)")
    ax.loglog(pa.N, pa.t_lanczos_top5, "-D", color=PAL["purple"], label=r"Matvec Lanczos (largest $0.05N$)")
    ax.set_xlabel(r"Matrix dimension $N$")
    ax.set_ylabel("Wall-clock runtime (s)")
    ax.set_title("(c) Classical preprocessing cost (indef. BIE)", loc="left", pad=6, fontsize=9.6)
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.8)

    Nt = sorted(pa.N.unique())
    for a in axes:
        a.set_xscale("log", base=2)
        a.set_xticks(Nt)
        a.set_xticklabels([str(int(n)) for n in Nt])
        a.tick_params(axis="x", which="minor", bottom=False)
    save_fig(fig, "Fig5_Scaling_Timing")


def fig6_convergence(e3):
    fams = ["BIE_log_kernel", LIMIT_FAMILY, "Helmholtz_like", "Financial_hierarchical"]
    meths = [
        ("Standard_QSVT",                r"Standard QSVT ($k=0$)",            "o", PAL["red"],    "--"),
        ("Spectral_Correction_10pct",    "Spectral corr. (10%)",              "^", PAL["purple"], ":"),
        ("Deflated_Fixed_k8",            r"Deflated (fixed $k=8$)",           "D", PAL["green"],  "-."),
        ("Deflated_5pct",                "Smallest-mag. 5%",                  "s", PAL["orange"], "--"),
        ("Deflated_10pct",               "Smallest-mag. 10%",                 "*", PAL["blue"],   "-"),
        ("Deflated_Largest_5pct_ideal",  "Largest-mag. 5% (ideal norm.)",     "P", PAL["black"],  "-"),
    ]
    fig, axes = plt.subplots(5, 4, figsize=(13.2, 11.8), constrained_layout=True)
    Ns = sorted(e3.N.unique())
    for c, fam in enumerate(fams):
        sub = e3[e3.family == fam]
        for key, lbl, mk, col, ls in meths:
            g_sub = sub[sub.method == key]
            if g_sub.empty:
                continue
            g = g_sub.groupby("N")
            ms = 7.5 if mk == "*" else 5.0
            axes[0, c].plot(Ns, [100.0 * g.conv_rate.mean().get(n, np.nan) for n in Ns],
                            marker=mk, color=col, ls=ls, ms=ms, label=lbl)
            axes[1, c].plot(Ns, [100.0 * g.comp_conv_rate.mean().get(n, np.nan) for n in Ns],
                            marker=mk, color=col, ls=ls, ms=ms, label=lbl)
            dm_c = g.d_median_comp_if_conv.median()
            axes[2, c].plot(Ns, [dm_c.get(n, np.nan) for n in Ns],
                            marker=mk, color=col, ls=ls, ms=ms, label=lbl)
            axes[3, c].plot(Ns, [g.fid_comp_at_hybrid_stop_mean.mean().get(n, np.nan) for n in Ns],
                            marker=mk, color=col, ls=ls, ms=ms, label=lbl)
            if key.startswith("Deflated"):
                axes[4, c].plot(Ns, [g.fid_classical_only_mean.mean().get(n, np.nan) for n in Ns],
                                marker=mk, color=col, ls=ls, ms=ms, label=lbl)
        short_t = {"BIE_log_kernel": "BIE log kernel (indef.)",
                   "BIE_log_kernel_SPD": "BIE log kernel (SPD)",
                   "Helmholtz_like": "Helmholtz-like (control)",
                   "Financial_hierarchical": "Financial hierarchical cov."}[fam]
        axes[0, c].set_title(f"({chr(97 + c)}) {short_t}", loc="left", pad=6, fontsize=9.5)
        axes[0, c].set_ylim(-6, 110)
        axes[1, c].set_ylim(-6, 110)
        has_pos_deg = any(
            np.isfinite(line.get_ydata()).any() and np.nanmax(line.get_ydata()) > 0
            for line in axes[2, c].get_lines()
        )
        if has_pos_deg:
            axes[2, c].set_yscale("log")
        else:
            axes[2, c].set_ylim(1, CONFIG["deg_cap"])
            axes[2, c].text(
                0.5, 0.5, "No method reached\n$F_\\perp\\geq 0.99$ ($d\\leq$ cap)",
                transform=axes[2, c].transAxes, ha="center", va="center",
                fontsize=7.5, color=PAL["gray"],
            )
        axes[3, c].set_ylim(-0.04, 1.06)
        axes[4, c].set_ylim(-0.04, 1.06)
        axes[4, c].set_xlabel(r"Matrix dimension $N$")
        for r in range(5):
            axes[r, c].set_xlim(min(Ns) * 0.85, max(Ns) * 1.15)
            axes[r, c].set_xscale("log", base=2)
            axes[r, c].set_xticks(Ns)
            axes[r, c].set_xticklabels([str(int(n)) for n in Ns])
            axes[r, c].tick_params(axis="x", which="minor", bottom=False)
            axes[r, c].grid(True, which="both")
    axes[0, 0].set_ylabel(f"Hybrid total conv. (%)\n($F_{{\\mathrm{{tot}}}}\\geq {CONFIG['target_fidelity']}$, $d\\leq {CONFIG['deg_cap']}$)")
    axes[1, 0].set_ylabel(f"Complement conv. (%)\n($F_\\perp\\geq {CONFIG['target_fidelity']}$, $d\\leq {CONFIG['deg_cap']}$)")
    axes[2, 0].set_ylabel("Median degree $d$\n(complement-conv. trials)")
    axes[3, 0].set_ylabel("Complement fid. $F_\\perp$\nat hybrid-stop degree")
    axes[4, 0].set_ylabel("Classical-part fid.\nalone $F(x, x_c)$")
    h, l = axes[0, 3].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.038), fontsize=8.0)
    save_fig(fig, "Fig6_Convergence")


def fig7_spai(e4):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), constrained_layout=True)
    Nm = 128 if 128 in e4.N.values else int(e4.N.max())
    cols = {"BIE_log_kernel": PAL["red"], "Helmholtz_like": PAL["green"], "Financial_hierarchical": PAL["blue"]}
    for fam, col in cols.items():
        for variant, ls in (("local_inverse", ":"), ("ls_spai", "-")):
            g = e4[(e4.family == fam) & (e4.N == Nm) & (e4.variant == variant)].sort_values("support_budget_frac")
            lbl = f"{fam.split('_')[0]} ({'local inv.' if variant == 'local_inverse' else 'LS-SPAI'})"
            axes[0].semilogy(100.0 * g.support_budget_frac, g.ratio, ls=ls, color=col, marker="o", ms=3.5, label=lbl)
            axes[1].semilogy(100.0 * g.support_budget_frac, g.kappa_Q_ratio, ls=ls, color=col, marker="o", ms=3.5)
            axes[2].semilogy(100.0 * g.support_budget_frac, g.subnorm_penalty, ls=ls, color=col, marker="o", ms=3.5)
    axes[0].axhline(1.0, color="k", ls="--", lw=1.1)
    axes[1].axhline(1.0, color="k", ls="--", lw=1.1)
    axes[0].set_ylabel(r"Classical $\kappa(\mathrm{precond.}) / \kappa(A)$")
    axes[0].set_title(f"(a) Classical conditioning (best orient., $N={Nm}$)", loc="left", pad=6, fontsize=9.4)
    axes[1].set_ylabel(r"Product-encoding ratio $\kappa_Q / \kappa(A)$")
    axes[1].set_title(r"(b) Quantum $U_M U_A$ no-go bound ($\geq 1$)", loc="left", pad=6, fontsize=9.4)
    axes[2].set_ylabel(r"Subnormalization $\alpha_M \alpha_A / \alpha_{\mathrm{prod}}$")
    axes[2].set_title("(c) Multiplicative block-encoding overhead", loc="left", pad=6, fontsize=9.4)
    for a in axes:
        a.set_xlabel(r"SPAI column support budget $s = b/N$ (%)")
        a.grid(True, which="both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.11), fontsize=7.6)
    save_fig(fig, "Fig7_SPAI")


def fig8_qsp(dfc, dfs):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), constrained_layout=True)
    max_d = min(CONFIG["phase_cap"], 3501) if CONFIG["mode"] == "quick" else CONFIG["phase_cap"]
    dfc_sp = dfc[dfc.run_kind == "state_prep"]

    # (a) Selected / synthesized odd QSP degree
    ax = axes[0, 0]
    reg = ["k=0 (Undeflated)", "Fixed k=8", "5% Deflation", "10% Deflation"]
    lab = ["$k=0$", "Fixed\n$k=8$", "5%\n($0.05N$)", "10%\n($0.10N$)"]
    specs = [("BIE_log_kernel", 64, PAL["red"], r"BIE $N=64$")]
    if ((dfc_sp.family == "BIE_log_kernel") & (dfc_sp.N == 128)).any():
        specs.append(("BIE_log_kernel", 128, PAL["orange"], r"BIE $N=128$"))
    fin_N = 128 if ((dfc_sp.family == "Financial_hierarchical") & (dfc_sp.N == 128)).any() else 64
    specs.append(("Financial_hierarchical", fin_N, PAL["blue"], rf"Financial $N={fin_N}$"))
    w = 0.25
    for i, (fam, Nv, col, _) in enumerate(specs):
        vals, hatch = [], []
        for r in reg:
            sub = dfc_sp[(dfc_sp.family == fam) & (dfc_sp.N == Nv) & (dfc_sp.regime == r)]
            vals.append(float(sub.iloc[0].poly_degree_d) if len(sub) else np.nan)
            hatch.append(sub.iloc[0].status != "SYNTHESIZED" if len(sub) else True)
        bars = ax.bar(np.arange(4) + (i - (len(specs) - 1) / 2.0) * w, vals, w,
                      color=col, edgecolor="black", lw=0.55, alpha=0.90)
        for b_, h_ in zip(bars, hatch):
            if h_:
                b_.set_hatch("///")
                b_.set_alpha(0.32)
    ax.axhline(max_d, color="k", ls="--", lw=1.1)
    handles = [Patch(facecolor=col, edgecolor="black", lw=0.55, alpha=0.90, label=lbl) for _, _, col, lbl in specs]
    handles.append(Patch(facecolor="#d9d9d9", edgecolor="black", lw=0.55, hatch="///", label="Est. over cap (not synthesized)"))
    handles.append(Line2D([0], [0], color="k", ls="--", lw=1.1, label=rf"Synthesis cap ($d={max_d}$)"))
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(lab)
    ax.set_ylabel("Odd QSP polynomial degree $d$ (tol. 5%)")
    ax.set_title("(a) Synthesized QSP polynomial degree", loc="left", pad=6)
    ax.grid(True, which="both", axis="y")
    ax.legend(handles=handles, fontsize=6.8, loc="upper right")

    styles = {
        "k=0 (Undeflated)":              ("s", PAL["red"],    "--", r"$k=0$ (undeflated)"),
        "Fixed k=8":                     ("D", PAL["green"],  "-",  r"Fixed $k=8$"),
        "5% Deflation":                  ("^", PAL["orange"], "-.", "Smallest-mag. 5%"),
        "10% Deflation":                 ("o", PAL["blue"],   "-",  "Smallest-mag. 10%"),
        "Largest-mag. 5% (ideal norm.)": ("P", PAL["black"],  "-",  "Largest-mag. 5% (ideal)"),
    }
    dfs_sp = dfs[dfs.run_kind == "state_prep"] if len(dfs) else dfs
    for ax, fam, title in (
        (axes[0, 1], "Financial_hierarchical", "(b) State-prep readout (Financial, $N=64$)"),
        (axes[1, 0], "BIE_log_kernel",         "(c) State-prep readout (BIE, $N=64$)"),
    ):
        sub_f = dfs_sp[(dfs_sp.family == fam) & (dfs_sp.N == 64)] if len(dfs_sp) else dfs_sp
        if len(sub_f):
            for r, (mk, col, ls, lbl) in styles.items():
                g = sub_f[sub_f.regime == r].sort_values("n_shots")
                if len(g):
                    sem = g.F_err_over_xnorm_std / np.sqrt(g.n_reps)
                    ax.errorbar(g.n_shots, g.F_err_over_xnorm_mean, yerr=sem,
                                marker=mk, color=col, ls=ls, capsize=2.5, label=lbl)
            n_ref = np.array([1e3, 1e6])
            ax.plot(n_ref, 0.35 / np.sqrt(n_ref / 1e3), "k:", lw=1.1, label=r"$\propto N_{\mathrm{shots}}^{-1/2}$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend(fontsize=7.0, loc="lower left")
        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel(r"Hadamard-test shots $N_{\mathrm{shots}}$ ")
        ax.set_ylabel(r"Normalized error $|\hat{\mathcal{F}} - \mathcal{F}| / \|x\|_2$")
        ax.grid(True, which="both")

    # (d) Scalar-budgeted absolute error vs shots + prospective-budget empirical demo + 0.01 target
    ax = axes[1, 1]
    dfs_sb = dfs[dfs.run_kind == "scalar_budget"] if len(dfs) else pd.DataFrame()
    cost_path = Path(out_path("E6_fixed_accuracy_cost.csv"))
    df_cost = pd.read_csv(cost_path, float_precision="round_trip") if cost_path.exists() else pd.DataFrame()
    sb_cols = [PAL["red"], PAL["blue"], PAL["green"], PAL["purple"]]
    sb_mks = ["o", "s", "D", "^"]
    if len(dfs_sb):
        has_prosp_pt = False
        for idx, (eid, g) in enumerate(dfs_sb.groupby("exp_id", sort=False)):
            g = g.sort_values("n_shots")
            col, mk = sb_cols[idx % len(sb_cols)], sb_mks[idx % len(sb_mks)]
            fam_tag = "BIE-SPD" if g.family.iloc[0] == "BIE_log_kernel_SPD" else g.family.iloc[0].split("_")[0]
            short_lbl = f"{fam_tag} $N={int(g.N.iloc[0])}$, $k={int(g.k_defl.iloc[0])}$"
            if g.end.iloc[0] == "largest":
                short_lbl += " (lrg, ideal)"
            sem = g.F_abs_error_std / np.sqrt(g.n_reps)
            ax.errorbar(g.n_shots, g.F_abs_error_mean, yerr=sem, marker=mk, color=col, capsize=2.5, label=short_lbl)
            ax.axhline(float(g.bias_abs.iloc[0]), color=col, ls=":", lw=0.9, alpha=0.7)
            if len(df_cost):
                cr = df_cost[(df_cost.exp_id == eid) & np.isclose(df_cost.absolute_tolerance, 0.01)]
                if len(cr) and cr.iloc[0].prosp_val_status == "SAMPLED_AT_PROSPECTIVE_BUDGET":
                    nx = float(cr.iloc[0].prospective_shots)
                    ny = float(cr.iloc[0].prosp_emp_abs_err_mean)
                    nsem = float(cr.iloc[0].prosp_emp_abs_err_std) / math.sqrt(float(cr.iloc[0].prosp_val_reps))
                    ax.plot([float(g.n_shots.iloc[-1]), nx], [float(g.F_abs_error_mean.iloc[-1]), ny],
                            color=col, ls="--", lw=1.0, alpha=0.65)
                    ax.errorbar([nx], [ny], yerr=[nsem], marker="*", ms=9.5, mfc=col, mec="black", mew=0.6,
                                color=col, capsize=2.5, ls="none")
                    has_prosp_pt = True
        ax.axhline(0.01, color="k", ls="--", lw=1.2, label=r"Target tolerance ($\epsilon=0.01$)")
        if has_prosp_pt:
            ax.plot([], [], marker="*", ms=9.0, mfc="white", mec="black", ls="none",
                    label=r"Sampled at $N_{\mathrm{prosp}}$ (emp. cov. $\geq 95\%$)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize=6.4, loc="lower left")
    ax.set_title(r"(d) Scalar-budget runs: $10^3$–$10^6$ & $N_{\mathrm{prosp}}$ demo ($\star$)", loc="left", pad=6, fontsize=9.1)
    ax.set_xlabel(r"Hadamard-test shots $N_{\mathrm{shots}}$ ")
    ax.set_ylabel(r"Absolute scalar error $|\hat{\mathcal{F}} - \mathcal{F}|$")
    ax.grid(True, which="both")
    save_fig(fig, "Fig8_QSP_Shots")


def fig9_gain_perturb(e7, e8):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), constrained_layout=True)
    ax = axes[0]
    Nv = int(e7.N.min())
    g = e7[e7.N == Nv].reset_index(drop=True)
    y = np.arange(len(g))
    ax.barh(y - 0.2, g.gain_smallest, 0.4, color=PAL["blue"], edgecolor="black", lw=0.4,
            label=r"Smallest-$|\lambda|$ deflation")
    ax.barh(y + 0.2, g.gain_largest_ideal, 0.4, color=PAL["orange"], edgecolor="black", lw=0.4,
            label=r"Largest-$|\lambda|$ (ideal norm. only)")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ylabels = [f"{r.matrix}\n($k_s={int(r.k_small)},\\; k_l={int(r.k_large)}$)" for r in g.itertuples()]
    ax.set_yticklabels(ylabels, fontsize=7.3)
    ax.set_xlabel(r"Ideal spectral condition-number gain $\kappa(A) / \kappa_{\mathrm{spec}}(A')$")
    ax.set_title(f"(a) Spectral-end gain (ideal norm. only, $N={Nv}$)", loc="left", pad=6, fontsize=9.5)
    ax.grid(True, axis="x", which="both")
    ax.legend(fontsize=7.2, loc="lower right")

    ax = axes[1]
    for fam, col in (("BIE_log_kernel", PAL["red"]), ("Financial_hierarchical", PAL["blue"])):
        g8 = e8[e8.family == fam].sort_values("nu_A")
        lbl_f = fam.split("_")[0]
        ax.loglog(g8.eps, g8.measured_A, "-o", color=col, label=rf"{lbl_f}: $A$ (aligned generic $E$)")
        ax.loglog(g8.eps, g8.bound_A, "x", color="k", ms=7.5, mew=1.4, ls="none",
                  label=r"Exact Neumann bound ($A$)" if fam == "BIE_log_kernel" else None)
        ax.loglog(g8.eps, g8.measured_Ap, "--s", color=col, alpha=0.85, label=rf"{lbl_f}: $(A')^+$ (complement)")
    ax.set_xlabel(r"Generic perturbation norm $\epsilon = \|E\|_2$")
    ax.set_ylabel(r"Inverse / complement pseudoinverse error")
    ax.set_title("(b) Aligned generic perturbation penalty", loc="left", pad=6, fontsize=9.5)
    ax.grid(True, which="both")
    ax.legend(fontsize=7.0, loc="lower right")
    save_fig(fig, "Fig9_Gain_and_Perturbation")


# ------------------------------------------------------------------------------
# Auto-generated KEY_NUMBERS summary
# ------------------------------------------------------------------------------
def write_key_numbers(R):
    L = []
    sec = lambda t: L.append("\n" + t + "\n" + "-" * len(t))

    if "E1" in R:
        e1 = R["E1"][0]
        sec("E1  Theorem 1 (HODLR, all levels & both spectral ends)")
        L.append(f"  Every block at every level satisfies r' <= r + k: {bool(e1.all_blocks_within_bound.all())}; "
                 f"max excess rank = {int(e1.max_excess.max())}.")

    if "E2" in R:
        e2, _, c_cal = R["E2"]
        sec("E2  Scaling, LCU vs Ideal Normalization & Classical Timings")
        L.append(f"  Calibrated degree constant (eps=1e-3): d ~ {c_cal:.2f} * kappa.")
        for r in e2[e2.family == "BIE_log_kernel"].sort_values("N").itertuples():
            L.append(
                f"  BIE N={r.N:4d}: kappa={r.kappa:.2e} | k=8: k'={r.kappa_k8:.2e} (k_LCU={r.kappa_lcu_pap_k8:.2e}, {r.reduction_k8:.1f}x) | "
                f"5%: k'={r.kappa_k5pct:.2e} (k_LCU={r.kappa_lcu_pap_k5pct:.2e}, {r.reduction_k5pct:.1f}x) | "
                f"top5%(ideal): k'={r.kappa_top5_ideal:.2e} vs k_LCU={r.kappa_lcu_pap_top5:.2e} | "
                f"t_LU={r.t_lu:.3f}s t_100RHS(LU)={r.t_100rhs_lu_reuse:.3f}s t_Lan8={r.t_lanczos_k8:.3f}s t_Lan5={r.t_lanczos_k5pct:.3f}s"
            )
        for r in e2[e2.family == "BIE_log_kernel_SPD"].sort_values("N").itertuples():
            L.append(
                f"  SPD N={r.N:4d}: kappa={r.kappa:.1f} | small5% k'={r.kappa_k5pct:.1f} (k_LCU={r.kappa_lcu_pap_k5pct:.1f}) | "
                f"top5%(ideal)={r.kappa_top5_ideal:.1f} ({r.reduction_top5_ideal:.1f}x) vs k_LCU={r.kappa_lcu_pap_top5:.1f} | "
                f"k8_fallback={r.dense_fallback_k8}"
            )

    if "E3" in R:
        e3 = R["E3"]
        sec(f"E3  {pick(CONFIG['n_trials'], 8)}-Trial Odd-QSVT Convergence (Dual Criterion: Hybrid Total & Complement Quantum-Only)")
        L.append("  Definitions: hyb_conv% = fraction with total hybrid F(x_true, x_c+x_q) >= 0.99 within d <= cap;")
        L.append("               comp_conv% = fraction with quantum-only complement F(x_perp, x_q) >= 0.99 within d <= cap;")
        L.append("               comp_fid@hyb = mean complement F_perp at hybrid-stopping degree (reveals classical masking when low);")
        L.append("               comp_fid@end = mean complement F_perp at complement-stopping degree or cap d.")
        for fam in ["BIE_log_kernel", LIMIT_FAMILY, "Helmholtz_like", "Financial_hierarchical"]:
            for N in sorted(e3.N.unique()):
                g = e3[(e3.family == fam) & (e3.N == N)].groupby("method")
                cr_h = g.conv_rate.mean()
                cr_c = g.comp_conv_rate.mean()
                dm_h = g.d_median_quantum_needed.median()
                dm_c = g.d_median_comp_if_conv.median()
                fq_h = g.fid_comp_at_hybrid_stop_mean.mean()
                fq_e = g.fid_comp_final_mean.mean()
                L.append(
                    f"  {fam:22s} N={N:3d} hyb/comp%: " +
                    ", ".join(f"{m.replace('Deflated_','D_')}={100*cr_h[m]:.0f}/{100*cr_c[m]:.0f}" for m in cr_h.index)
                )
                L.append(
                    f"    -> 5% comp_fid@hyb={fq_h.get('Deflated_5pct', np.nan):.3f}, comp_fid@end={fq_e.get('Deflated_5pct', np.nan):.3f} "
                    f"| med_d(comp): " +
                    (", ".join(f"{m.replace('Deflated_','D_')}={dm_c[m]:.0f}" for m in dm_c.index if np.isfinite(dm_c[m])) or "none<=cap") +
                    " | med_d(hyb,q-need): " +
                    (", ".join(f"{m.replace('Deflated_','D_')}={dm_h[m]:.0f}" for m in dm_h.index if np.isfinite(dm_h[m])) or "none<=cap")
                )
        for tag in ("Deflated_5pct", "Deflated_10pct"):
            bd = e3[(e3.family == "BIE_log_kernel") & (e3.method == tag)]
            L.append(f"  BIE classical-only fid ({tag}): " +
                     ", ".join(f"N={r.N}:{r.fid_classical_only_mean:.3f} ({100*r.frac_classical_sufficient:.0f}% >=0.99)" for r in bd.itertuples()))

    if "E4" in R:
        e4 = R["E4"]
        sec("E4  SPAI Support Sweep & Product Block-Encoding No-Go")
        L.append(f"  Algebraic no-go: min kappa_Q/kappa(A) = {e4.kappa_Q_ratio.min():.6f} (>= 1.0)")
        for (fam, N, v), g in e4.groupby(["family", "N", "variant"]):
            g5 = g[g.support_budget_frac <= 0.5]
            L.append(f"  {fam:22s} N={N:3d} {v:13s} s*={g.sustained_crossing_support.iloc[0]} | "
                     f"subnorm(s<=50%): [{g5.subnorm_penalty.min():.1f}, {g5.subnorm_penalty.max():.1f}]x")

    if "E5" in R:
        _, iso, comb = R["E5"]
        sec(f"E5  Numerical Error-Bound Checks ({len(comb)}-Run Projection Split)")
        for term, g in iso.groupby("term"):
            gp = g[g.status == "NUMERICAL_BOUND_PASS"]
            L.append(
                f"  {term:30s}: PASS={len(gp):3d} FAIL={int((g.status=='NUMERICAL_BOUND_FAIL').sum())} "
                f"ROUNDOFF={int((g.status=='ROUNDOFF_LIMITED').sum()):2d} "
                f"UNCERT={int((g.status=='ASSUMPTION_FAILED').sum()):2d} | "
                f"med_tight={gp.tightness.median() if len(gp) else np.nan:.3f}"
            )
        dom_counts = {str(k_): int(v_) for k_, v_ in comb.dominant_term.value_counts().items()}
        L.append(f"  Combined sweep: runs={len(comb)} | poly_conv={100*comb.poly_converged.mean():.0f}% | "
                 f"min_cov={comb.coverage.min():.3f} | med_tight={comb.tightness.median():.3f} | dominant={dom_counts}")

    if "E6" in R:
        dfc, dfs = R["E6"]
        syn = dfc[dfc.status == "SYNTHESIZED"]
        sb = syn[syn.run_kind == "scalar_budget"]
        sec("E6  Explicit Symmetric QSP + Ideal-Unitary Circuit + Finite Shots")
        L.append(
            f"  Synthesized={len(syn)}/{len(dfc)} | max_d={int(syn.poly_degree_d.max())} | "
            f"max_EZ={syn.ez_sup_cert.max():.4f} | max_QSP_err={syn.qsp_phase_max_err.max():.2e} | "
            f"max_circ_err={syn.circ_vs_spec_err.max():.2e} | max_unitarity={syn.unitarity_err.max():.2e} | "
            f"LBFGS_maxiter_hits={int(syn.lbfgs_hit_maxiter.sum())}"
        )
        L.append(
            f"  Max rank excess (r'-r-k)={int(dfc.rank_excess_minus_k.max())} | "
            f"min_hybrid_F={syn.hybrid_fidelity.min():.5f} | min_comp_F={syn.quantum_only_fidelity.min():.5f}"
        )
        if len(sb):
            costs = pd.read_csv(out_path("E6_fixed_accuracy_cost.csv"), float_precision="round_trip")
            c01 = costs[(costs.run_kind == "scalar_budget") & (costs.absolute_tolerance == 0.01)]
            for r in c01.itertuples():
                L.append(
                    f"  Scalar-budget (tol=0.01) {r.family:22s} N={r.N:3d} d={r.poly_degree_d:5d}: "
                    f"total_model_budget={r.deterministic_budget:.4f}, obs_bias={r.observed_poly_bias:.2e}, "
                    f"p95@1e6={r.sampled_p95_abs_err:.4f} (met@1e6={r.empirical_p95_within_target}) | "
                    f"N_prosp={r.prospective_shots:.2e} (calls={r.prospective_signal_calls:.2e}): "
                    f"p95@N_prosp={r.prosp_emp_abs_err_p95:.4f}, max={r.prosp_emp_abs_err_max:.4f}, "
                    f"emp_cov={100*r.prosp_emp_coverage_at_tol:.1f}% ({int(r.prosp_val_reps)} reps, ge_95={r.prosp_emp_coverage_ge_95})"
                )

    if "E7" in R:
        e7 = R["E7"]
        sec("E7  Ideal Spectral-Norm Gain by Spectral End")
        for r in e7.itertuples():
            L.append(f"  N={r.N:4d} {r.matrix:34s} k={r.kappa:.2e}: small(k={r.k_small}) x{r.gain_smallest:.2f} | "
                     f"large(k={r.k_large}, ideal norm.) x{r.gain_largest_ideal:.2f}")

    if "E8" in R:
        e8 = R["E8"]
        sec("E8  Quadratic Perturbation Penalty (Aligned Generic E)")
        L.append(f"  Aligned measured/bound median: A={e8.ratio_A.median():.3f}, A'={e8.ratio_Ap.median():.3f}")
        for fam, g in e8.groupby("family"):
            L.append(f"  {fam}: worst-case red {g.reduction_worst_case.min():.1f}x-{g.reduction_worst_case.max():.1f}x "
                     f"| random-E {g.typical_random_A.median():.2e}->{g.typical_random_Ap.median():.2e}")

    sec("ARPACK-to-Dense Fallback Disclosure")
    L.append(f"  Total recorded fallback events: {len(_FALLBACK_EVENTS)}")
    for ev in _FALLBACK_EVENTS:
        L.append(f"    - {ev['context']} (N={ev['N']}, k={ev['k']})")

    txt = f"KEY NUMBERS (mode={CONFIG['mode']}; engine={'numba' if (USE_NUMBA and _NUMBA_AVAILABLE) else 'numpy'})\n" + "\n".join(L) + "\n"
    Path(out_path("KEY_NUMBERS.txt")).write_text(txt)
    print("\n" + txt)
    print(f"  [SAVED] {out_path('KEY_NUMBERS.txt')}")


def main():
    global USE_NUMBA
    _FALLBACK_EVENTS.clear()
    set_pub_style()
    np.random.seed(CONFIG["seed"])
    if CONFIG["engine"] == "numpy":
        USE_NUMBA = False
    elif CONFIG["engine"] == "numba":
        if not _NUMBA_AVAILABLE:
            raise RuntimeError("--engine numba requested but numba is not installed.")
        USE_NUMBA = True
    else:
        USE_NUMBA = _NUMBA_AVAILABLE

    actual_engine = "numba" if USE_NUMBA else "numpy"
    t_start = time.perf_counter()
    print(f"qsvt_study | mode={CONFIG['mode']} | engine={actual_engine} | phase_cap={CONFIG['phase_cap']} | out={CONFIG['out_dir']}")
    Path(out_path("run_started.json")).write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), config=CONFIG), indent=2))
    run_startup_self_tests()

    failures, R = {}, {}
    for name, fn in (("E1", run_E1), ("E2", run_E2), ("E3", run_E3), ("E4", run_E4),
                     ("E5", run_E5), ("E6", run_E6), ("E7", run_E7), ("E8", run_E8)):
        if RUN.get(name, False):
            t0 = time.perf_counter()
            try:
                R[name] = fn()
            except Exception as ex:
                failures[name] = repr(ex)
                print(f"  [ERROR in {name}] {ex}")
                traceback.print_exc()
            print(f"  ({name} finished in {time.perf_counter() - t0:.1f}s)")

    print("\n" + "=" * 90 + "\nRENDERING ALL 9 PUBLICATION FIGURES\n" + "=" * 90)
    fig_jobs = [
        ("Fig1", "E1", lambda: fig1_rank(R["E1"][0], R["E1"][1])),
        ("Fig2", "E5", lambda: fig2_zne(R["E5"][0], R["E5"][1])),
        ("Fig3", "E5", lambda: fig3_terms(R["E5"][1])),
        ("Fig4", "E5", lambda: fig4_combined(R["E5"][2])),
        ("Fig5", "E2", lambda: fig5_scaling(R["E2"][0], R["E2"][1])),
        ("Fig6", "E3", lambda: fig6_convergence(R["E3"])),
        ("Fig7", "E4", lambda: fig7_spai(R["E4"])),
        ("Fig8", "E6", lambda: fig8_qsp(R["E6"][0], R["E6"][1])),
        ("Fig9", "E7", lambda: fig9_gain_perturb(R["E7"], R["E8"]) if "E8" in R else None),
    ]
    for fig_name, dep, fn in fig_jobs:
        if dep in R:
            try:
                fn()
            except Exception as ex:
                failures[fig_name] = repr(ex)
                print(f"  [FIGURE ERROR in {fig_name}] {ex}")
                traceback.print_exc()

    try:
        write_key_numbers(R)
    except Exception as ex:
        failures["summary"] = repr(ex)
        traceback.print_exc()
    if "E6" in R:
        eligible = R["E6"][0].status
        if not (eligible == "SYNTHESIZED").any() or (eligible == "VALIDATION_FAILED").any() or R["E6"][1].empty:
            failures["E6_validation"] = "Inspect E6_qsp_circuit.csv and E6_shot_noise.csv"

    manifest = dict(
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        config=CONFIG,
        requested=[k for k, v in RUN.items() if v],
        completed=list(R),
        failures=failures,
        actual_engine=actual_engine,
        numba_enabled=USE_NUMBA,
        arpack_fallbacks=_FALLBACK_EVENTS,
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            matplotlib=mpl.__version__,
            numba=_NUMBA_VERSION,
            OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
            MKL_NUM_THREADS=os.environ.get("MKL_NUM_THREADS"),
            OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
            NUMBA_NUM_THREADS=os.environ.get("NUMBA_NUM_THREADS"),
        ),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    Path(out_path("manifest.json")).write_text(json.dumps(manifest, indent=2))
    if failures:
        raise RuntimeError(f"Run incomplete: {failures}")
    print(f"\nDONE in {time.perf_counter() - t_start:.1f}s. Outputs written to '{CONFIG['out_dir']}/'.")
    return R


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--out", default="qst_results")
    parser.add_argument("--experiments", nargs="+", choices=list(RUN), default=list(RUN))
    parser.add_argument("--phase-cap", type=int, default=20001)
    parser.add_argument("--engine", choices=["auto", "numba", "numpy"], default="auto")
    args = parser.parse_args()
    if args.phase_cap < 5 or args.phase_cap % 2 == 0:
        parser.error("--phase-cap must be odd and at least 5")
    CONFIG.update(mode=args.mode, out_dir=args.out, phase_cap=args.phase_cap, engine=args.engine)
    if args.mode == "quick":
        CONFIG["deg_cap"] = 1025
    RUN.update({k: k in args.experiments for k in RUN})
    main()
