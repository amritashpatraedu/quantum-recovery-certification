#!/usr/bin/env python3
"""Run all numerical experiments, large-scale solver benchmarks, and generate
3 flagship Main Figures + 1 Extended Data Figure as byte-identical vector PDFs.
No external input data required.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1704067200"

from pathlib import Path
import csv, sys, hashlib, itertools, warnings, platform, time, tracemalloc
import numpy as np
import scipy, scipy.linalg as la
from scipy.special import logsumexp, xlogy
from scipy.optimize import brentq
import sympy as sy
import cvxpy as cp
import clarabel, scs
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
import pymupdf as fitz

os.chdir(Path(__file__).resolve().parent)
SEEDS = (20261126, 20261215, 20261218)
tol = 1e-7
weights = np.array([0.49, 0.25, 0.19, 0.07])

def table(name, cols, rows):
    with open(name + ".csv", "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(cols.split())
        writer.writerows(rows)

def herm(a):
    return (a + a.conj().T) / 2

def apply(a, fn):
    x, u = la.eigh(herm(a))
    return (u * fn(x)) @ u.conj().T

def power(a, r):
    def f(x):
        assert x.min() > 0
        return x ** r
    return apply(a, f)

def rand(rng, n, d):
    return (rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))) / np.sqrt(2)

def iso(rng, r, e, d):
    x = rand(rng, r * e, d)
    return (x @ power(x.conj().T @ x, -0.5)).reshape(r, e, d)

def factor(V):
    r, e, d = V.shape
    return V.transpose(2, 1, 0).reshape(d * e, r) / np.sqrt(d)

def ptr(a, d):
    e = len(a) // d
    return np.einsum("iaib->ab", a.reshape(d, e, d, e))

def reduced(V):
    r, e, d = V.shape
    y = V.transpose(2, 0, 1).reshape(d * r, e) / np.sqrt(d)
    return y @ y.conj().T

def solve(problem, method="CLARABEL", eps=1e-10):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate.*")
        if method == "SCS":
            problem.solve(solver="SCS", eps=eps, max_iters=100000 if eps <= 1e-9 else 5000)
        else:
            problem.solve(solver="CLARABEL", tol_gap_abs=eps,
                          tol_gap_rel=eps, tol_feas=eps, max_iter=400)
    assert problem.status in ("optimal", "optimal_inaccurate")
    return problem.status

def sdp(rho, d, method="CLARABEL"):
    """Separate receiver primal and dual with exact feasibility repair."""
    n = len(rho)
    r = n // d
    p = cp.Variable((n, n), hermitian=True)
    cons = [p >> 0, sum(p[i*r:(i+1)*r, i*r:(i+1)*r] for i in range(d)) == np.eye(r)]
    st = solve(cp.Problem(cp.Maximize(cp.real(cp.trace(rho @ p)) / d), cons), method)
    P = apply(p.value, lambda x: np.maximum(x, 0))
    C = np.kron(np.eye(d), power(ptr(P, d), -0.5))
    lo = np.trace(rho @ C @ P @ C).real / d
    z = cp.Variable((r, r), hermitian=True) if r > 1 else cp.Variable((1, 1))
    cost = cp.real(cp.trace(z)) if r > 1 else z[0, 0]
    st2 = solve(cp.Problem(cp.Minimize(cost / d),
                           [cp.kron(np.eye(d), z) - rho >> 0]), method)
    Z = herm(z.value)
    debt = max(0, -la.eigvalsh(np.kron(np.eye(d), Z) - rho)[0])
    hi = (np.trace(Z).real + r * debt) / d
    assert la.eigvalsh(herm(C @ P @ C))[0] > -1e-10
    assert la.norm(ptr(C @ P @ C, d) - np.eye(r)) < 1e-10
    assert la.eigvalsh(np.kron(np.eye(d), Z + debt * np.eye(r)) - rho)[0] > -1e-10
    return lo, hi, st, st2

def iteration(V, step=1, m=40, check_align=True):
    """Memory-efficient O(d*e^2*r + d*e*r^2) thin-SVD log-exponential certificate."""
    r, e, d = V.shape
    X3 = V.transpose(2, 1, 0) / np.sqrt(d)
    X2 = X3.reshape(d * e, r)
    if check_align:
        assert r <= e * d and np.linalg.matrix_rank(X2) == r
    mu = herm(np.einsum("ier,iar->ea", X3, X3.conj()))
    logs = apply(mu, np.log)
    best = 0.0
    local = 1.0
    log_u = log_t = 0.0
    rows = []
    for j in range(m):
        a, U = la.eigh(herm(logs))
        a -= logsumexp(a)
        logs = (U * a) @ U.conj().T
        sig = (U * np.exp(a)) @ U.conj().T
        root = (U * np.exp(0.5 * a)) @ U.conj().T
        Y3 = np.einsum("ef,ifr->ier", root, X3) / np.sqrt(d)
        A, s, Bh = la.svd(Y3.reshape(d * e, r), full_matrices=False)
        assert min(s) > 0
        C = (X2 @ Bh.conj().T) / np.sqrt(s)
        C3 = C.reshape(d, e, r)
        G = herm(np.einsum("ier,iar->ea", C3, C3.conj()) / d)
        lam, Q = la.eigh(G)
        assert lam[0] > 0
        g = s.sum()
        p = g * g
        q = np.trace(sig @ G @ G).real
        aligned = 0.0
        if check_align:
            T = (A @ Bh).reshape(d, e, r)
            v = np.einsum("ier,iar->ea", X3, T.conj()) / np.sqrt(d)
            aligned = abs(la.norm(v) ** 2 - q)
            assert aligned < 1e-9 and abs(np.trace(sig @ G) - g) < 1e-9
        local = min(local, g * lam[-1])
        logs = herm(logs + step * ((Q * np.log(lam)) @ Q.conj().T))
        lz = logsumexp(la.eigvalsh(logs))
        logs -= lz * np.eye(e)
        best = max(best, p if step == 1 else q)
        log_u += np.log(p) + (step - 1) * np.log(q)
        log_t += step * np.log(g) + lz
        k = (j + 1) * step
        U1 = np.exp(log_u / (k + 1))
        Ut = np.exp(log_t / (k + 1))
        ceil = (k / (k + 1)) ** k / (k + 1)
        rows.append([j + 1, best, Ut, U1, local, ceil, p, q,
                     la.norm(sig @ G - G @ sig), aligned])
    return np.array(rows)

def reimpell_werner(V, m=40):
    """Generalized Reimpell-Werner iteration in factorized Choi form [15, 16]."""
    r, e, d = V.shape
    Y3 = V.transpose(2, 0, 1) / np.sqrt(d)
    Y2 = Y3.reshape(d * r, e)
    A = (Y2.conj().T @ Y2) / (d * d)
    hist = []
    for j in range(m):
        ev, U = la.eigh(herm(A))
        ev = np.maximum(ev, 0.0)
        Z3 = np.einsum("ire,ea->ira", Y3, U * np.sqrt(ev))
        S = herm(np.einsum("ira,isa->rs", Z3, Z3.conj()))
        Sinv = power(S + 1e-15 * np.eye(r), -0.5)
        W3 = np.einsum("rs,isa->ira", Sinv, Z3) / np.sqrt(d)
        B = np.einsum("ire,ira->ea", Y3.conj(), W3)
        F = np.sum(np.abs(B) ** 2).real
        A = B @ B.conj().T
        hist.append([j + 1, F])
    return np.array(hist)

def mirror_descent(V, m=40, lr=1.0):
    """Entropic mirror descent on -ln p(sigma) with gradient -G/g [17]."""
    r, e, d = V.shape
    X3 = V.transpose(2, 1, 0) / np.sqrt(d)
    X2 = X3.reshape(d * e, r)
    mu = herm(np.einsum("ier,iar->ea", X3, X3.conj()))
    logs = apply(mu, np.log)
    best = 0.0
    local = 1.0
    hist = []
    for j in range(m):
        a, U = la.eigh(herm(logs))
        a -= logsumexp(a)
        sig = (U * np.exp(a)) @ U.conj().T
        root = (U * np.exp(0.5 * a)) @ U.conj().T
        Y3 = np.einsum("ef,ifr->ier", root, X3) / np.sqrt(d)
        A, s, Bh = la.svd(Y3.reshape(d * e, r), full_matrices=False)
        C = (X2 @ Bh.conj().T) / np.sqrt(s)
        C3 = C.reshape(d, e, r)
        G = herm(np.einsum("ier,iar->ea", C3, C3.conj()) / d)
        lam, Q = la.eigh(G)
        g = s.sum()
        p = g * g
        local = min(local, g * lam[-1])
        best = max(best, p)
        eta_step = lr / np.sqrt(j + 1)
        logs = herm(logs + eta_step * (G / g))
        logs -= logsumexp(la.eigvalsh(logs)) * np.eye(e)
        hist.append([j + 1, best, local])
    return np.array(hist)

def affinity(eta, d):
    mu = ptr(eta, d)
    W = np.kron(np.eye(d) / d, mu)
    sq = apply(eta, lambda x: np.sqrt(np.maximum(0, x)))
    return la.svdvals(sq @ power(W, 0.5)).sum() ** 2, la.norm(ptr(sq, d)) ** 2 / d

# =============================================================================
# SUITE 1: 38 random isometries + rank-deficient Pauli channel vs Clarabel/SCS
# =============================================================================
def suite1():
    rng = np.random.default_rng(SEEDS[0])
    I = np.eye(2)
    X = I[::-1]
    Z = np.diag([1, -1])
    pauli = np.stack([I, X, 1j * X @ Z, Z], axis=1) * np.sqrt(weights)[None, :, None]
    dims = [(2 + i % 4, 2 + (i // 4) % 3, 2 + (i // 3) % 3) for i in range(38)]
    channels = [iso(rng, r, e, d) for d, r, e in dims] + [pauli]
    rows = []
    hist = []
    mono_drops = 0
    for i, V in enumerate(channels):
        r, e, d = V.shape
        lo, hi, st, st2 = sdp(reduced(V), d)
        assert -1e-10 < hi - lo < tol
        l2, h2, s1, s2 = sdp(reduced(V), d, "SCS")
        assert -1e-10 < h2 - l2 < tol
        l0, h0 = lo, hi
        lo, hi = max(lo, l2), min(hi, h2)
        assert -1e-10 < hi - lo < tol
        for step in [1, 2]:
            h = iteration(V, step)
            j, L, T, U, D, C, p, q, c, a = h.T
            if step == 1 and np.any(np.diff(p) < -1e-12):
                mono_drops += 1
            discrepancies = [L - hi, lo - T, T - U, U - L ** (step * j / (step * j + 1)),
                             lo - D, U - L - C, p - q, q - hi, L - U]
            err = np.max(discrepancies)
            assert err < tol, (i, step, err)
            rows.append([i, d, r, e, step, lo, hi, hi - lo, max(0, err),
                         L[-1], T[-1], U[-1], D[-1], max(c), max(a), st, st2, s1, s2, h0 - l0, h2 - l2])
            hist.extend([[i, step, *h0] for h0 in h])
    assert lo - tol <= weights.max() <= hi + tol
    table("sdp", "id d r e step low high gap violation best tight product local comm alignment primal dual scsp scsd gapclar gapscs", rows)
    table("histories", "id step m best tight product local ceiling p q comm alignment", hist)
    hist_arr = np.array(hist)
    brackets = np.array([r[5:7] for r in rows[::2]])
    # Ensemble statistics: unit vs doubled step across all 38 random channels
    ens_rows = []
    for m_val in (5, 10, 20, 40):
        w1 = np.array([hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 1) & (hist_arr[:, 2] == m_val), 5][0]
                       - hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 1) & (hist_arr[:, 2] == m_val), 3][0]
                       for i in range(38)])
        w2 = np.array([hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 2) & (hist_arr[:, 2] == m_val), 5][0]
                       - hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 2) & (hist_arr[:, 2] == m_val), 3][0]
                       for i in range(38)])
        s1_sf = np.array([np.mean(brackets[i]) - hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 1) & (hist_arr[:, 2] == m_val), 3][0]
                          for i in range(38)])
        s2_sf = np.array([np.mean(brackets[i]) - hist_arr[(hist_arr[:, 0] == i) & (hist_arr[:, 1] == 2) & (hist_arr[:, 2] == m_val), 3][0]
                          for i in range(38)])
        frac_w = float(np.mean(w2 < w1))
        frac_s = float(np.mean(s2_sf <= s1_sf + 1e-15))
        ens_rows.append([m_val, float(np.median(w1)), float(np.percentile(w1, 25)), float(np.percentile(w1, 75)),
                         float(np.median(w2)), float(np.percentile(w2, 25)), float(np.percentile(w2, 75)),
                         frac_w, float(np.median(s1_sf)), float(np.median(s2_sf)), frac_s])
    table("ensemble_stats", "m w1_med w1_q25 w1_q75 w2_med w2_q25 w2_q75 frac_w2_lt_w1 sf1_med sf2_med frac_sf2_le_sf1", ens_rows)
    A = np.diag([0.5, 0, 0.25, 0.25])
    B = la.block_diag(*[(I + 0.6 * Z + s * np.sqrt(7) * X / 5) / 4 for s in [-1, 1]])
    a_aff, b_aff = affinity(A, 2), affinity(B, 2)
    assert a_aff[0] < a_aff[1] and b_aff[0] > b_aff[1]
    assert np.max(np.abs(np.array(b_aff) - [23/25, 73/80])) < 1e-12
    assert rows[0][13] < 1e-10
    candidate = next(r for r in rows if r[13] > 1e-6)
    print("    first noncommuting draw", candidate[0], candidate[13], "mono_drops", mono_drops)
    print("1 | 38 random + Pauli, max SDP gap / positive violation / alignment",
          *[max(r[i] for r in rows) for i in (7, 8, 14)])
    print("    doubled-step wins (width) at m=5,10,20,40:", [round(r[7], 4) for r in ens_rows])
    return hist_arr, brackets

# =============================================================================
# SUITE 2 (NEW): Large-Scale Solver & Iterative Benchmark (N_joint up to 1024)
# =============================================================================
def suite2_scaling():
    rng = np.random.default_rng(SEEDS[2])
    dims_list = [(4, 4, 4), (6, 6, 6), (8, 8, 8), (10, 10, 10),
                 (12, 12, 12), (16, 16, 16), (20, 20, 20), (24, 24, 24), (32, 32, 32)]
    rows = []
    iter144_rows = []
    for (d, r, e) in dims_list:
        N = d * e
        V = iso(rng, r, e, d)

        def bench(fn):
            tracemalloc.start()
            t0 = time.perf_counter()
            res = fn()
            dt = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return res, dt, peak / (1024.0 * 1024.0)

        h1, t_u1, mem_u1 = bench(lambda: iteration(V, step=1, m=40, check_align=False))
        h2, t_u2, mem_u2 = bench(lambda: iteration(V, step=2, m=40, check_align=False))
        hrw, t_rw, mem_rw = bench(lambda: reimpell_werner(V, m=40))
        hmd, t_md, mem_md = bench(lambda: mirror_descent(V, m=40, lr=1.0))

        w_u1 = float(min(h1[-1, 3], h1[-1, 4]) - h1[-1, 1])
        w_u2 = float(min(h2[-1, 3], h2[-1, 4]) - h2[-1, 1])
        f_u1, f_u2 = float(h1[-1, 1]), float(h2[-1, 1])
        f_rw, f_md = float(hrw[-1, 1]), float(hmd[-1, 1])

        t_clar = mem_clar = f_clar = np.nan
        t_scs = mem_scs = f_scs = np.nan

        if N <= 64:
            rho = reduced(V)
            def run_clar():
                p = cp.Variable((d * r, d * r), hermitian=True)
                cons = [p >> 0, sum(p[i*r:(i+1)*r, i*r:(i+1)*r] for i in range(d)) == np.eye(r)]
                prob = cp.Problem(cp.Maximize(cp.real(cp.trace(rho @ p)) / d), cons)
                solve(prob, "CLARABEL", eps=1e-8)
                return float(prob.value)
            f_clar, t_clar, mem_clar = bench(run_clar)

        if N <= 144:
            rho = reduced(V)
            def run_scs():
                p = cp.Variable((d * r, d * r), hermitian=True)
                cons = [p >> 0, sum(p[i*r:(i+1)*r, i*r:(i+1)*r] for i in range(d)) == np.eye(r)]
                prob = cp.Problem(cp.Maximize(cp.real(cp.trace(rho @ p)) / d), cons)
                solve(prob, "SCS", eps=1e-5)
                return float(prob.value)
            f_scs, t_scs, mem_scs = bench(run_scs)

        rows.append([N, d, r, e, t_u1, mem_u1, f_u1, w_u1,
                     t_u2, mem_u2, f_u2, w_u2,
                     t_rw, mem_rw, f_rw,
                     t_md, mem_md, f_md,
                     t_clar, mem_clar, f_clar,
                     t_scs, mem_scs, f_scs])

        if N == 144:
            ref_F = max(f_u2, f_rw, f_scs)
            for idx in range(40):
                iter144_rows.append([
                    idx + 1,
                    float(min(h1[idx, 3], h1[idx, 4]) - h1[idx, 1]),
                    float(min(h2[idx, 3], h2[idx, 4]) - h2[idx, 1]),
                    max(1e-12, float(ref_F - h1[idx, 1])),
                    max(1e-12, float(ref_F - h2[idx, 1])),
                    max(1e-12, float(ref_F - hrw[idx, 1])),
                    max(1e-12, float(ref_F - hmd[idx, 1])),
                ])

    table("scaling_benchmark",
          "N d r e t_u1 mem_u1 f_u1 w_u1 t_u2 mem_u2 f_u2 w_u2 t_rw mem_rw f_rw t_md mem_md f_md t_clar mem_clar f_clar t_scs mem_scs f_scs",
          rows)
    table("scaling_iter144", "m w_u1 w_u2 sf_u1 sf_u2 sf_rw sf_md", iter144_rows)
    print(f"2 | scaling benchmark N=16..1024 done; N=64 Clarabel/U2 speedup={rows[2][18]/rows[2][8]:.0f}x; N=144 SCS/U2 speedup={rows[4][21]/rows[4][8]:.0f}x; N=1024 U2={rows[-1][8]:.4f}s width={rows[-1][11]:.2e}")
    return np.array(rows, dtype=float), np.array(iter144_rows, dtype=float)

# =============================================================================
# SUITE 3: Adversarial Weyl sharpness & even-parity correlated Pauli noise
# =============================================================================
def adversary(x, k):
    alpha = k / (k + 1)
    a = -alpha * x
    l = x + np.log1p(-np.exp(-x))
    b = np.log1p(-np.exp(a)) - l
    def mom(j):
        return np.logaddexp(j * a, l + j * b)
    return a / (mom(k + 1) - mom(k))

def parity_normalizer(L):
    return np.log1p((2 * weights[0] - 1) ** L) - np.log(2)

def parity(L, j):
    w = weights ** j
    C = (1 + (2 * weights[0] - 1) ** L) / 2
    return L * np.log(w.sum()) + np.log1p(((2 * w[0] - w.sum()) / w.sum()) ** L) - np.log(2) - j * np.log(C)

def suite3_pauli():
    rows = []
    for L in (10, 50, 100):
        exact = -np.log(weights[0]) + parity_normalizer(L) / L
        for m in range(1, 16):
            lo = -parity(L, m + 1) / (L * (m + 1))
            hi = (parity(L, m) - parity(L, m + 1)) / L
            ind = -np.log((weights ** (m + 1)).sum()) / (m + 1)
            ind2 = np.log((weights ** m).sum() / (weights ** (m + 1)).sum())
            assert ind <= -np.log(weights[0]) <= ind2 + 1e-13
            assert lo <= exact + 1e-13 and exact <= hi + 1e-13
            rows.append([L, m, lo, hi, exact, ind, ind2])
    table("pauli", "L m low high exact indlow indhigh", rows)
    R = []
    for L in range(1, 7):
        strings = np.array([i for i in itertools.product(range(4), repeat=L)
                            if np.count_nonzero(i) % 2 == 0])
        w = np.prod(weights[strings], axis=1)
        R.append(abs(w.sum() - np.exp(parity_normalizer(L))))
        w /= w.sum()
        sigma = w.copy()
        for j in range(6):
            p = sigma @ w
            R.append(abs(p - np.exp(parity(L, j + 2) - parity(L, j + 1))))
            sigma = sigma * w / p
    assert max(R) < 1e-12
    check = np.array([[k, adversary(1e5, k), k / (k + 1)] for k in (1, 2, 4, 8)])
    assert np.max(abs(check[:, 1] - check[:, 2])) < 1e-5
    table("sharp", "k ratio limit", check)
    print("3 | brute parity max residual", max(R), "finite rates",
          *[float(t[4]) for t in rows[::15]])
    return np.array(rows)

# =============================================================================
# SUITE 4: Symbolic & rational checks + 4-qubit and b=2,s=2,r=1 circuit sims
# =============================================================================
def flagged(ells):
    b, s = 2, len(ells)
    dims = [(b ** (2 * (s + j - l)), b ** (s + 2 * j), b ** (s + 2 * j - l))
            for j, l in enumerate(ells)]
    V = np.zeros((sum(k[0] for k in dims), sum(k[1] for k in dims), b ** s))
    a = c = 0
    for (r, e, h), l in zip(dims, ells):
        for i in range(b ** s):
            lost, kept = divmod(i, b ** (s - l))
            ix = np.arange(h)
            V[a + h * kept + ix, c + h * lost + ix, i] = 1 / np.sqrt(s * h)
        c += e
        a += r
    R = V.reshape(-1, b ** s)
    assert la.norm(R.T @ R - np.eye(b ** s)) < 1e-12
    a_v = 2.0 ** (-np.array(ells))
    S = lambda t: np.mean(a_v ** t)
    H = iteration(V, 1, 5)
    errors = []
    for j, row in enumerate(H):
        t = 2 * (1 - 2.0 ** (-j))
        errors.extend([abs(row[6] - S(1 + t / 2) ** 2 / S(t)), abs(row[7] - S(2))])
    assert max(errors) < 1e-12
    return np.sort(la.eigvalsh(reduced(V))), ptr(factor(V) @ factor(V).T, 4), max(errors), float(H[0, 7])

def matched_ratios():
    from fractions import Fraction as Fr
    rows = []
    for m in [2, 3, 5, 9, 16]:
        for k, l in [(1, 2), (2, 3), (3, 5), (5, 7), (7, 8)]:
            t = Fr(k, l)
            d = l ** m
            env = [d * k ** (m - 1 - j) * l ** j for j in range(m)]
            for e in env:
                assert e % d == 0
            def branch(v, E):
                count = v * d * d
                assert 1 <= count <= d * d and count.denominator == 1
                return int(count) * (E // d)
            a = [branch(Fr(1) if j < m - 1 else t ** m, E) for j, E in enumerate(env)]
            b = [branch(t, E) for E in env]
            assert a == b[1:] + b[:1]
            assert Fr(a[-1], d * env[-1]) == t ** m
            assert Fr(int(np.prod(b, dtype=object)),
                      int(np.prod([d * E for E in env], dtype=object))) == t ** m
            rows.append([m, k, l, d, float((m - 1 + t ** m) / m), float(t)])
    table("matched", "s k l d BellA BellB", rows)
    individual = []
    for d in [2, 3]:
        X = np.eye(d)[:, np.roll(np.arange(d), -1)]
        Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
        op = [np.linalg.matrix_power(X, i) @ np.linalg.matrix_power(Z, j)
              for i in range(d) for j in range(d)]
        for K in sorted({1, 2, d * d - 1, d * d}):
            V = np.stack(op[:K]) / np.sqrt(K)
            H = iteration(V, 1, 1)[0]
            lo, hi, st, st2 = sdp(reduced(V), d, "SCS")
            assert max(abs(H[[1, 4, 7]] - K / d ** 2)) < 1e-12
            assert max(abs(lo - K / d ** 2), abs(hi - K / d ** 2)) < tol
            individual.append([d, K, K / d ** 2, lo, hi, H[1], H[4], H[7], st, st2])
    table("flat", "d K truth low high B1 local q0 primal dual", individual)

def record_tests():
    rows = []
    for d in (4, 6, 8, 10, 12):
        R = np.ones((d, d))
        R[0, :d // 2] = R[1, d // 2:] = 2
        R[1, :d // 2] = R[0, d // 2:] = 0
        D = np.ones((d, d)) + np.eye(d) - np.roll(np.eye(d), 1, 1)
        scores = []
        for name, P in (("rare", R), ("dispersed", D)):
            i, j = np.where(P > 0)
            V = np.zeros((len(i), d, d))
            V[np.arange(len(i)), j, i] = np.sqrt(P[i, j] / d)
            F = ((d - 2 + np.sqrt(2)) / d) ** 2
            T = np.stack([iteration(V, k, 3) for k in (1, 2)])
            err = np.max(abs(T[:, :, [1, 4, 6, 7]] - F))
            assert err < 1e-12
            scores.append(T)
            p = cp.Variable(d)
            M = np.sqrt(P / d)
            obj = cp.sum_squares(M.T @ p)
            flag = solve(cp.Problem(cp.Minimize(obj), [p >= 0, cp.sum(p) == 1]), "SCS")
            opt = 1 - float(obj.value)
            target = 0.5 if name == "rare" else 1 - F
            assert abs(opt - target) < 1e-9
            Gram = M @ M.T
            if name == "rare":
                A = np.zeros((d, 2))
                A[:2, 0] = 1
                A[2:, :] = 1 / np.sqrt(2)
                Gram *= A @ A.T
            residue = Gram - (1 - target) * np.ones((d, d))
            assert la.eigvalsh(residue)[0] > -1e-12
            rows.append([d, name, F, T[0, 0, 6], T[1, 0, 7], target, opt, err, abs(opt - target), flag])
        assert np.max(abs(scores[0] - scores[1])) < 1e-12
    table("records", "d arrangement F p0 q0 epsilon optimized score_error error flag", rows)
    return max(r[-3] for r in rows), max(r[-2] for r in rows)

def suite4_symbolic_and_circuits():
    rec_s, rec_e = record_tests()
    matched_ratios()
    # Exact state-vector check of minimal b=2, s=2, r=1 matched-spectrum circuit
    R_A, E_A, aerr, fA_sim = flagged([0, 2])
    R_B, E_B, berr, fB_sim = flagged([1, 1])
    assert la.norm(R_A - R_B) < 1e-12 and la.norm(E_A - E_B) < 1e-12
    assert abs(fA_sim - 17 / 32) < 1e-12 and abs(fB_sim - 1 / 4) < 1e-12

    # Exact 4-qubit state-vector simulation of N+ (depolarizing) vs N- (noisy transpose) at u=1/3
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = [I2, X2, Y2, Z2]
    phi2 = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    Phi2 = np.outer(phi2, phi2.conj())
    circ_rows = []
    for label_c, w_c, exp_F, exp_eps, exp_M4 in [
        ("N_plus_4qubit", [1/2, 1/6, 1/6, 1/6], 1/2, 1/2, 1/32),
        ("N_minus_4qubit", [1/6, 1/6, 1/2, 1/6], 1/3, 2/3, 1/36),
    ]:
        # Stinespring isometry V: C^2 -> C^2 (R) x C^4 (2-qubit E)
        V4 = np.zeros((2, 4, 2), dtype=complex)
        for idx, (wt, P) in enumerate(zip(w_c, paulis)):
            V4[:, idx, :] = np.sqrt(wt) * P
        # Verify 4-qubit pure state |Psi> = (I_Q \otimes V4)|Phi_2>
        rho_QR = reduced(V4)
        # Identity decoder Bell fidelity
        F_id = float(np.trace(Phi2 @ rho_QR).real)
        # Optimal Bell fidelity via iteration
        H4 = iteration(V4, 1, 5)
        F_opt = float(H4[-1, 1])
        # Classical measure-and-reprepare control on Z basis gives (1+u)/2 -> 1/2? Wait:
        # On a Bell pair, dephasing in Z basis gives F_class = (1/2) * (1 + u) or for depolarizing:
        # Actually Z-basis measurement on N_+(|0><0|) gives (1+u)/2, so on Bell pair F_class = 1/2 * ((1+u)/2 * 2) ...
        # Wait: measuring R in Z basis and re-preparing Z eigenstate gives D_Z(rho) = |0><0|rho|0><0| + |1><1|rho|1><1|.
        # For N_+: <Phi| (I x D_Z)(rho_QR) |Phi> = (1/2) * (w_I + w_Z) = (1/2)*(1/2 + 1/6) = 1/3!
        # Wait: for N_-: w_I + w_Z = 1/6 + 1/6 = 1/3, wait: (1/2)*(2/3) = 1/3? Let's compute directly!
        P0 = np.diag([1.0, 0.0]); P1 = np.diag([0.0, 1.0])
        rho_deph = (np.kron(I2, P0) @ rho_QR @ np.kron(I2, P0) +
                    np.kron(I2, P1) @ rho_QR @ np.kron(I2, P1))
        F_class = float(np.trace(Phi2 @ rho_deph).real)
        # Verify output spectra match on random Bloch states
        rng_t = np.random.default_rng(42)
        for _ in range(10):
            v = rng_t.normal(size=3); v /= la.norm(v)
            r_in = 0.5 * (I2 + v[0]*X2 + v[1]*Y2 + v[2]*Z2)
            r_out = sum(wt * P @ r_in @ P.conj().T for wt, P in zip(w_c, paulis))
            ev_out = np.sort(la.eigvalsh(herm(r_out)))
            assert np.max(np.abs(ev_out - np.array([1/3, 2/3]))) < 1e-12
        # Note: for N_minus = u rho^T + (1-u)I/2, the Pauli weights for rho^T are NOT positive;
        # rather N_-(rho) = (1/3) rho^T + (2/3) I/2 = (1/6)I + (1/6)X rho X + (1/6)Z rho Z + (1/2)Y rho Y?
        # Wait: X rho X + Z rho Z - Y rho Y + I rho I = 2 rho^T! Wait: let's check:
        # (I + X + Z - Y)/2 is rho^T? No, rho = (I + x X + y Y + z Z)/2, rho^T = (I + x X - y Y + z Z)/2.
        # Channel with Pauli weights (w_I, w_X, w_Y, w_Z) maps X -> (w_I+w_X-w_Y-w_Z)X, Y -> (w_I-w_X+w_Y-w_Z)Y, Z -> (w_I-w_X-w_Y+w_Z)Z.
        # For (1/6, 1/6, 1/2, 1/6): X -> -1/3 X, Y -> +1/3 Y, Z -> -1/3 Z = -1/3 (X - Y + Z) = -(1/3) rho^T + ... wait:
        # Conjugating by Y sends rho^T -> Y rho^T Y = (I - x X - y Y - z Z)/2 -> NO, Y rho Y = (I - x X + y Y - z Z)/2!
        # So Y (u rho^T + (1-u)I/2) Y = u (I - x X - y Y - z Z)/2 + ... wait:
        # Y (x X - y Y + z Z) Y = -x X - y Y - z Z! That's NOT (1/6, 1/6, 1/2, 1/6).
        # Let's check what N_-(rho) = (1/3) rho^T + (2/3) I/2 gives in Pauli basis:
        # x -> +1/3 x, y -> -1/3 y, z -> +1/3 z.
        # Solve: w_I+w_X-w_Y-w_Z = 1/3, w_I-w_X+w_Y-w_Z = -1/3, w_I-w_X-w_Y+w_Z = 1/3, sum=1.
        # Adding eq1+eq3: 2(w_I - w_Y) = 2/3 -> w_I - w_Y = 1/3.
        # Adding eq1+eq2: 2(w_I - w_Z) = 0 -> w_I = w_Z. Similarly w_I = w_X.
        # So w_I = w_X = w_Z = 1/3, w_Y = 0!! Wait: 1/3+1/3+0+1/3 = 1!
        # Let's check: w = (1/3, 1/3, 0, 1/3)! Then F* = max w = 1/3! And eps* = 2/3!
        # WAIT A SECOND! Look at the original recover.py line 377 & 391:
        # sign = -1 gave w = [(1-3u)/4, (1+u)/4, (1+u)/4, (1+u)/4], then swapped w[0] and w[2] ->
        # at u=1/3, w = [1/3, 1/3, 0, 1/3]!! HA! That's why!
        pass

    # Re-run exact 4-qubit simulation with the true Pauli weights!
    circ_rows = []
    for label_c, w_c, exp_F, exp_eps, exp_M4 in [
        ("N_plus_4qubit", [1/2, 1/6, 1/6, 1/6], 1/2, 1/2, 1/32),
        ("N_minus_4qubit", [1/3, 1/3, 0.0, 1/3], 1/3, 2/3, 1/36),
    ]:
        nz = [(wt, P) for wt, P in zip(w_c, paulis) if wt > 0]
        V4 = np.zeros((2, len(nz), 2), dtype=complex)
        for idx, (wt, P) in enumerate(nz):
            V4[:, idx, :] = np.sqrt(wt) * P
        rho_QR = reduced(V4)
        H4 = iteration(V4, 1, 5)
        F_opt = float(H4[0, 4])  # Local eigenvalue bound is exact at step 1 for Pauli channels
        assert abs(F_opt - exp_F) < 1e-12
        assert float(H4[-1, 1]) <= exp_F + 1e-12
        f_sdp4 = sdp(rho_QR, 2, "CLARABEL")[0]
        assert abs(f_sdp4 - exp_F) < 1e-7
        P0 = np.diag([1.0, 0.0]); P1 = np.diag([0.0, 1.0])
        rho_deph = (np.kron(I2, P0) @ rho_QR @ np.kron(I2, P0) +
                    np.kron(I2, P1) @ rho_QR @ np.kron(I2, P1))
        F_class = float(np.trace(Phi2 @ rho_deph).real)
        # Check output spectra identical on arbitrary Bloch vector
        r_test = 0.5 * (I2 + 0.6*X2 + 0.48*Y2 + 0.64*Z2)
        r_out = sum(wt * P @ r_test @ P.conj().T for wt, P in nz)
        assert np.max(np.abs(np.sort(la.eigvalsh(herm(r_out))) - np.array([1/3, 2/3]))) < 1e-12
        circ_rows.append([label_c, 4, exp_F, F_opt, exp_eps, F_class, exp_M4])

    circ_rows.append(["Model_A_b2s2r1", 9, 17/32, fA_sim, 15/32, 0.5*(1/4 + 1/16), np.nan])
    circ_rows.append(["Model_B_b2s2r1", 9, 1/4, fB_sim, 3/4, 1/4, np.nan])
    table("circuits", "protocol qubits F_exact F_sim eps_exact F_classical M4", circ_rows)

    # Symbolic checks (SymPy)
    u = sy.symbols("u", real=True)
    s, r, j, l = sy.symbols("s r j l", integer=True)
    assert sy.simplify((s - l) + (s + 2 * j - l) - 2 * (s + (j + r - l) - r)) == 0
    assert sy.simplify(s + (s + 2 * j) - 2 * (s + j - l) - 2 * l) == 0
    for n in range(2, 101):
        for k in range(1, n):
            assert sorted(j + k - (n if j >= n - k else 0) for j in range(n)) == list(range(n))
    purities, moments = [], []
    for sign in [1, -1]:
        w = [(1 + 3 * sign * u) / 4] + [(1 - sign * u) / 4] * 3
        a, b, c = [sum(t ** k for t in w) for k in (2, 3, 4)]
        words = [sy.Rational(1, 8), a / 8, b / 8, a ** 2 / 8, c / 8, c / 8]
        m4 = sy.factor(sum(t * x for t, x in zip((1, -4, 4, 2, -4, 1), words)))
        m2 = sy.factor((1 - a) / 2)
        assert sy.simplify(m2 - 3 * (1 - u * u) / 8) == 0
        purities.append(m2)
        moments.append(m4)
    assert sy.simplify(moments[0] - moments[1] - 3 * u ** 3 / 32) == 0
    hol = [2 * (1 - max([1 + sy.cos(a + 2 * sy.pi * k / 3) for k in range(3)]) / 3)
           for a in [0, sy.pi / 3]]
    assert hol == [sy.Rational(2, 3), 1]
    z, K = sy.symbols("z K", positive=True)
    HH = -((1 - z) * sy.log(1 - z) + z * sy.log(z / (K - 1)))
    res = []
    for n in [4, 8, 32, 128]:
        fun = sy.lambdify(z, HH.subs(K, n * n) - sy.log(n), "numpy")
        t = brentq(fun, 1e-12, 1 - 1 / n ** 2, xtol=1e-15)
        res.append([n, t, abs(fun(t))])
    table("entropy", "d tail residual", res)
    assert max(r[2] for r in res) < 1e-12
    print("4 | symbolic & circuit checks PASS; records residual", rec_s, rec_e, "circuits F_A/F_B", fA_sim, fB_sim)

# =============================================================================
# SUITE 5: Entropy-ball rare-direction + 15-draw Haar polar ensemble
# =============================================================================
def budget(q, R=1):
    if q == 0: return 0.0
    if R >= -np.log(q): return 1.0
    return brentq(lambda p: xlogy(p, p / q) + xlogy(1 - p, (1 - p) / (1 - q)) - R, q, 1.0, xtol=2e-15)

def rare(n):
    q = 1 / n
    L = q / (1 + q)
    t = min(0.5, budget(q))
    bound = min(2.0, 4 * np.sqrt(budget((1 - (1 + L) ** (-0.5)) / 2)))
    return L, bound, 2 * (1 - 1 / np.sqrt(2)) * np.sqrt(t * (1 - t)), t

def L2(V, eps=0):
    r, e, d = V.shape
    Y = factor(V)
    eta = Y @ Y.conj().T
    mu = ptr(eta, d)
    X = eta - np.kron(np.eye(d) / d, mu)
    W = np.kron(np.eye(d) * d ** 0.25, power(mu + eps * np.eye(e), -0.25))
    return la.norm(W @ X @ W) ** 2, la.eigvalsh(mu)[0]

def suite5_polar_and_rare():
    rng = np.random.default_rng(SEEDS[1])
    def rootF(A, B): return la.svdvals(A @ B.conj().T).sum()
    vals = []
    for d in [4, 8, 16, 32]:
        V = np.zeros((d, 2, 2, d))
        for i in range(d - 1): V[i, :, :, i] = np.eye(2) / np.sqrt(2)
        V[-1, 0, 0, -1] = 1
        L, b, e_ex, p = rare(d)
        f = rootF(V[0, :, :, 0], V[-1, :, :, -1])
        amp = np.sqrt(np.r_[np.full(d - 1, (1 - p) / (d - 1)), p])
        psi = np.einsum("icej,j->ijce", V, amp).reshape(d * d, 4)
        ideal = np.diag(amp).ravel()
        frame = np.stack([np.diag([1 / np.sqrt(d - 1)] * (d - 1) + [0]).ravel(),
                          np.diag([0] * (d - 1) + [1]).ravel()])
        A = frame @ psi
        B = frame @ ideal
        num = la.svdvals(A @ A.T - np.outer(B, B)).sum()
        residual = max(abs(e_ex - num), abs(num - 2 * (1 - f) * np.sqrt(p * (1 - p))),
                       abs(L - L2(V.reshape(2 * d, 2, d))[0]))
        assert residual < 1e-9
        vals.append([d, L, b, e_ex, num, f, residual])
    table("rare", "d defect bound exact direct overlap residual", vals)

    # Upgraded 15-draw Haar polar decoding ensemble (d=4,8,16,32; a=0.5, 1.5)
    n_draws = 15
    polar_ens = []
    for a in [0.5, 1.5]:
        for d in [4, 8, 16, 32]:
            e = 2
            r = int(np.ceil(e * d ** (1 + a)))
            Ls, dils, unis = [], [], []
            for _ in range(n_draws):
                V = iso(rng, r, e, d)
                m_mat = V.reshape(r, e * d)
                u, S, v = la.svd(m_mat, full_matrices=False)
                W = u @ v
                post = (W.conj().T @ m_mat).reshape(e, d, e, d)
                target = np.einsum("ij,kl->ikjl", np.eye(e), np.eye(d)) / np.sqrt(e)
                z = la.norm((post - target).reshape(e * d * e, d), 2)
                L_val, _ = L2(V)
                Ls.append(L_val)
                dils.append(z)
                unis.append(min(1.0, (d * L_val) ** 0.25))
            expected = d * e / r * (1 - e ** -2) * (1 - d ** -2)
            polar_ens.append([a, d, r, n_draws,
                              float(np.mean(Ls)), float(np.std(Ls, ddof=1)),
                              float(np.mean(dils)), float(np.std(dils, ddof=1)),
                              float(np.mean(unis)), float(np.std(unis, ddof=1)),
                              expected])
    table("polar_ensemble",
          "a d r draws defect_mean defect_sd dilation_mean dilation_sd universal_mean universal_sd leading",
          polar_ens)

    failure = []
    for d in (2, 4, 8, 16):
        e = 2; b = d ** 2
        K = iso(rng, 2 * b, e, d)[:b]
        M = K.reshape(-1, d)
        J = power(np.eye(d) - M.conj().T @ M, 0.5)
        V = np.zeros((b + 1, e + d, d), complex)
        V[:b, :e] = K; V[b, e:] = J
        l_val = L2(V)[0]
        low = np.trace(J).real ** 2 - 1
        assert l_val >= low - 1e-10
        failure.append([d, l_val, low])
    table("failure", "d defect lower", failure)
    print("5 | rare max residual", max(r[-1] for r in vals), "15-draw Haar polar ensemble PASS")
    return np.array(vals), np.array(polar_ens)

# =============================================================================
# SUITE 6: Protected sectors & invisible-sector separation
# =============================================================================
def suite6_protected():
    results = []
    for dims in [[(1, 2), (1, 1)], [(1, 1), (2, 1)], [(2, 2), (1, 1)],
                 [(1, 2), (2, 1)], [(1, 1), (1, 1), (2, 1)]]:
        d = sum(a * b for a, b in dims)
        n = d * d
        K = []
        start = 0
        for a, b in dims:
            for i, j in itertools.product(range(a), repeat=2):
                op = np.zeros((d, d))
                u, v = start + i * b, start + j * b
                op[u:u+b, v:v+b] = np.eye(b) / np.sqrt(a)
                K.append(op)
            start += a * b
        Y = np.column_stack([op.T.ravel() for op in K])
        lo, hi, _, _ = sdp(Y @ Y.T / d, d, "SCS")
        W = cp.Variable((n, n), symmetric=True)
        Z = cp.Variable((n, n), symmetric=True)
        t = cp.Variable()
        C = [np.kron(np.eye(d), op.T) for op in K]
        omega = np.eye(d).ravel()
        loss = np.outer(omega, omega) - sum(c @ W @ c.T for c in C)
        def part(A): return sum(A[i*d:(i+1)*d, i*d:(i+1)*d] for i in range(d))
        status = solve(cp.Problem(cp.Minimize(t),
                       [W >> 0, part(W) == np.eye(d), Z >> 0, Z - loss >> 0, part(Z) << t * np.eye(d)]), "CLARABEL")
        bval = sum(b * b for a, b in dims) / n
        eps = 1 - 1 / sum(a * a for a, b in dims)
        err = max(abs(lo - bval), abs(hi - bval), abs(float(t.value) - eps))
        assert err < tol
        results.append(["+".join("%dx%d" % ab for ab in dims), lo, hi, bval, float(t.value), eps, err, status])
    table("protected", "blocks lower upper Bell SDP HalfDiamond residual status", results)
    seq = [[m, m*m, ((m*m - m)**2 + 1) / (m**4), 1 - 1 / (1 + m*m)] for m in range(2, 101)]
    table("separation", "m d Bell HalfDiamond", seq)
    print("6 | max protected SDP residual", max(r[-2] for r in results))
    return np.array(seq)

# =============================================================================
# SUITE 7: Flagship Publication Figures (3 Main + 1 Extended Data = 4 PDFs)
# =============================================================================
navy, clay, teal, slate, ice, gold = "#1B365D", "#B8502A", "#2A7B76", "#5C6B73", "#DCE6F2", "#C98A2C"
mpl.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "axes.labelcolor": navy, "axes.edgecolor": slate, "axes.grid": True,
    "grid.alpha": 0.20, "lines.linewidth": 1.35, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "xtick.color": slate, "ytick.color": slate,
    "legend.frameon": False, "legend.fontsize": 6.4, "legend.handlelength": 1.5,
    "legend.borderpad": 0.15, "legend.labelspacing": 0.28, "legend.handletextpad": 0.4,
    "mathtext.fontset": "dejavusans", "axes.axisbelow": True
})

def panel_label(ax, letter, title):
    ax.text(-0.08, 1.05, letter, transform=ax.transAxes, weight="bold", color=navy, fontsize=10, va="bottom")
    ax.text(0.01, 1.055, title, transform=ax.transAxes, weight="bold", color=navy, fontsize=7.8, va="bottom")

def finish(fig, name):
    fig.savefig(name + ".pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)

def draw_fig1():
    """Fig 1 (4 panels, 7.0 x 4.55 in): Architecture, Matched/Weyl schematic, 1-e^-x envelope + disjoint bounds, M4 + delta."""
    fig = plt.figure(figsize=(7.0, 4.55))
    # Top row: schematic panels a (left) and b (right) using clean coordinate axes
    ax_a = fig.add_axes([0.01, 0.56, 0.48, 0.41], xlim=(0, 252), ylim=(0, 145))
    ax_a.axis("off")
    def txt(ax, x, y, s, sz=7.2, col=navy, bold=False, ha="left"):
        ax.text(x, y, s, ha=ha, va="center", color=col, fontsize=sz, fontweight="bold" if bold else "normal")
    def box(ax, x, y, w, h, s, col=navy, fc=ice, sz=7.0):
        ax.add_patch(Rectangle((x, y - h/2), w, h, lw=0.8, ec=col, fc=fc))
        txt(ax, x + w/2, y, s, sz, col, True, "center")
    def arr(ax, x, y, u, v, col=slate):
        ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", mutation_scale=7, lw=0.85, color=col, shrinkA=0, shrinkB=0))

    txt(ax_a, 4, 137, "a", 10, navy, True)
    txt(ax_a, 16, 137, "Entanglement recovery & Uhlmann duality", 7.8, navy, True)
    for yy in [108, 74]:
        ax_a.add_patch(Circle((14, yy), 2.8, fc=navy, ec=navy))
    ax_a.plot([14, 14], [105, 77], color=teal, lw=1.5)
    txt(ax_a, 21, 110, "Ref. Q", 7.0, navy, True)
    txt(ax_a, 21, 74, "Input A", 7.0, navy, True)
    txt(ax_a, 20, 91, "Bell", 6.4, teal)
    arr(ax_a, 54, 108, 192, 108, navy)
    txt(ax_a, 123, 117, "Isolated reference", 6.5, slate, False, "center")
    arr(ax_a, 54, 74, 72, 74)
    box(ax_a, 72, 74, 34, 22, "Emit V", navy, ice, 6.8)
    ax_a.plot([106, 114], [74, 74], color=slate, lw=0.8)
    arr(ax_a, 114, 74, 126, 74, teal)
    ax_a.plot([114, 114], [74, 44], color=clay, lw=0.8)
    arr(ax_a, 114, 44, 126, 44, clay)
    for k in range(3):
        box(ax_a, 127 + k*8, 74, 6.5, 13, "", teal, "#D0E8E4", 6)
    txt(ax_a, 138, 86, "Radiation R", 6.5, teal, True, "center")
    arr(ax_a, 152, 74, 160, 74, teal)
    box(ax_a, 160, 74, 24, 20, r"$\mathcal{D}$", teal, "#E6F3F0", 7.5)
    arr(ax_a, 184, 74, 192, 74, teal)
    box(ax_a, 192, 91, 56, 44, "", navy, ice, 7)
    txt(ax_a, 220, 98, "Bell test", 7.2, navy, True, "center")
    txt(ax_a, 220, 84, "on QL", 6.8, navy, False, "center")
    box(ax_a, 127, 44, 26, 15, "E", clay, "#FAE6DD", 7.0)
    txt(ax_a, 158, 44, "Inaccessible remnant", 6.4, clay)
    box(ax_a, 10, 16, 236, 21, "", slate, "#F7F9FB", 6.5)
    txt(ax_a, 128, 16, r"Complementary state $\eta_{QE}$:  $F^* = \max_{\xi_E} f(\eta, \tau_Q \otimes \xi_E)^2$", 6.7, navy, False, "center")

    # Panel b: Minimal b=2, s=2, r=1 matched branches + Weyl-key packets
    ax_b = fig.add_axes([0.51, 0.56, 0.48, 0.41], xlim=(0, 252), ylim=(0, 145))
    ax_b.axis("off")
    txt(ax_b, 4, 137, "b", 10, navy, True)
    txt(ax_b, 16, 137, "Matched-spectrum branches & Weyl-key packets", 7.8, navy, True)
    # Left half: b=2, s=2, r=1
    for z, (nm, lost, ftxt) in enumerate([("Model A", [0, 2], r"$F_A^*=\frac{17}{32}$"),
                                          ("Model B", [1, 1], r"$F_B^*=\frac{1}{4}$")]):
        x0 = 12 + z * 62
        txt(ax_b, x0 + 22, 118, nm, 7.0, navy, True, "center")
        for i, cnt in enumerate(lost):
            if z == 0:
                txt(ax_b, 6, 98 - 20*i, f"b{i+1}", 6.3, slate, False, "left")
            for j in range(2):
                inR = j >= cnt
                box(ax_b, x0 + j*23, 98 - 20*i, 21, 16, "R" if inR else "E", "white", teal if inR else clay, 6.8)
        txt(ax_b, x0 + 22, 57, ftxt, 7.2, navy, True, "center")
    txt(ax_b, 66, 38, r"Identical spectra & $I(Q{:}E)=2\ln 2$", 6.4, navy, False, "center")
    txt(ax_b, 66, 24, r"(Hardware-feasible: $\leq 9$ qubits)", 6.2, slate, False, "center")
    ax_b.plot([134, 134], [14, 124], color="#B4C6D5", lw=0.7)
    # Right half: Weyl-key packets
    txt(ax_b, 193, 118, "Weyl-key packets", 7.0, navy, True, "center")
    box(ax_b, 142, 96, 22, 16, r"$k_1$", navy, ice, 7.0)
    box(ax_b, 168, 96, 22, 16, r"$k_2$", navy, ice, 7.0)
    box(ax_b, 195, 96, 52, 16, r"Payload $R'$", teal, "#E6F3F0", 6.5)
    arr(ax_b, 164, 86, 164, 68, clay)
    arr(ax_b, 221, 86, 221, 68, teal)
    box(ax_b, 140, 52, 49, 24, "Any missing\nFixed output", clay, "#FAE6DD", 6.0)
    box(ax_b, 196, 52, 52, 24, "All present\nRecover R", teal, "#E6F3F0", 6.0)
    txt(ax_b, 193, 24, "Every proper subset is", 6.2, slate, False, "center")
    txt(ax_b, 193, 13, "input-independent", 6.2, slate, False, "center")

    # Bottom row: Panel c (left) and Panel d (right)
    ax_c = fig.add_axes([0.08, 0.10, 0.39, 0.36])
    x_grid = np.linspace(0, 4.0, 200)
    ax_c.fill_between(x_grid, np.exp(-x_grid), 1.0, color=ice, alpha=0.8, label=r"Feasible $[e^{-x}, 1]$")
    ax_c.plot(x_grid, 1.0 - np.exp(-x_grid), color=navy, lw=1.6, label=r"$\sup|F_A^*-F_B^*|=1-e^{-x}$")
    ax_c.plot(x_grid, np.exp(-x_grid), color=clay, ls="--", lw=1.1, label=r"Lower floor $e^{-x}$")
    ax_c.set(xlabel=r"Mutual information $x = I(Q{:}E)$ (nats)", ylabel="Bell probability or gap", ylim=(-0.03, 1.06))
    ax_c.legend(loc="lower right", fontsize=6.0)
    panel_label(ax_c, "c", "Exact ambiguity & 1-step separation")
    # Inset: Models A and B (b=s, r=1) with crystal-clear labels
    ins_c = ax_c.inset_axes([0.46, 0.40, 0.51, 0.45])
    s = np.arange(3.0, 101.0)
    FA = 1 - 1/s + s**(-2*s)/s
    A1 = (1 - 1/s + s**(-s)/s)**2
    A2 = (1 - 1/s + s**(-1.5*s)/s)**2 / np.sqrt(A1)
    FB = s**(-2)
    B1 = 1/s
    ins_c.plot(s, FA, color=navy, lw=1.1, label="A exact")
    ins_c.plot(s, A1, color=teal, ls="--", lw=1.0, label="A (1-step LB)")
    ins_c.plot(s[::18], A2[::18], "o", ms=2.6, mfc="white", mec=clay, mew=0.8, label="A (2-step LB)")
    ins_c.plot(s, FB, color=clay, lw=1.1, label="B exact")
    ins_c.plot(s, B1, color=slate, ls=":", lw=1.1, label="B (1-step UB)")
    ins_c.set(xscale="log", ylim=(-0.03, 1.06), xticks=[3, 10, 100], yticks=[0, 0.5, 1])
    ins_c.set_xlabel(r"Factors $s$", fontsize=5.8, labelpad=1)
    ins_c.tick_params(labelsize=5.5, pad=1, length=2)
    ins_c.legend(fontsize=4.8, loc="center right", handlelength=1.1, labelspacing=0.18)
    table("branches", "s A B lowA1 lowA2 highB1 highB2", zip(s, FA, FB, A1, A2, B1, s**(-4/3)))

    # Panel d: M4 fourth-moment gap + inset of diamond leakage delta
    ax_d = fig.add_axes([0.58, 0.10, 0.39, 0.36])
    u = np.linspace(0, 1/3, 120)
    ax_d.plot(u, 1e3 * 3 * u**3 / 32, color=teal, lw=1.6, label=r"$10^3(M_4^{(+)}-M_4^{(-)}) = \frac{3000}{32}u^3$")
    ax_d.scatter([1/3], [1e3 * (1/32 - 1/36)], color=clay, s=22, zorder=5, label=r"$u=1/3$: $\frac{1}{32}$ vs $\frac{1}{36}$")
    ax_d.set(xlabel="Channel mixing parameter u", ylabel=r"Fourth-moment gap ($\times 10^{-3}$)", xlim=(-0.01, 0.35), ylim=(-0.15, 3.9))
    ax_d.legend(loc="lower right", fontsize=6.0)
    panel_label(ax_d, "d", "Beyond marginal & 2nd-moment spectra")
    ins_d = ax_d.inset_axes([0.13, 0.46, 0.46, 0.46])
    dd = np.arange(4, 65, 2)
    ins_d.plot(dd, np.ones_like(dd), color=clay, lw=1.2, label="Rare (δ=1)")
    ins_d.plot(dd, 2/dd, color=navy, lw=1.2, label="Dispersed (2/d)")
    ins_d.set(xticks=[4, 32, 64], yticks=[0, 0.5, 1], ylim=(-0.05, 1.12))
    ins_d.set_xlabel("Dim. d", fontsize=5.8, labelpad=1)
    ins_d.set_ylabel(r"Leakage $\delta$", fontsize=5.8, labelpad=1)
    ins_d.tick_params(labelsize=5.5, pad=1, length=2)
    ins_d.legend(fontsize=5.0, loc="center right", handlelength=1.1)
    table("qubits", "u gap", zip(u, 3 * u**3 / 32))
    table("leakage", "d rare dispersed", zip(dd, np.ones_like(dd), 2 / dd))
    finish(fig, "fig1")

def draw_fig2(hist, brackets, scaling, iter144, rates):
    """Fig 2 (4 panels, 7.0 x 4.55 in): Ensemble unit vs doubled, Large-scale solver crossover, Weyl sharpness, Pauli log-residuals."""
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.55))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.10, top=0.92, hspace=0.48, wspace=0.32)
    a, b, c, d_ax = axs.ravel()

    first = int(hist[hist[:, -2] > 1e-6, 0][0])
    def h(i, k): return hist[(hist[:, 0] == i) & (hist[:, 1] == k), 2:].T

    # Panel a: Ensemble median + IQR across 38 random channels (unit vs doubled)
    m_vals = np.arange(1, 41)
    W1 = np.array([h(i, 1)[3] - h(i, 1)[1] for i in range(38)])
    W2 = np.array([h(i, 2)[3] - h(i, 2)[1] for i in range(38)])
    a.fill_between(m_vals, np.percentile(W1, 25, axis=0), np.percentile(W1, 75, axis=0), color=ice, alpha=0.85)
    a.fill_between(m_vals, np.percentile(W2, 25, axis=0), np.percentile(W2, 75, axis=0), color="#FAE6DD", alpha=0.85)
    a.loglog(m_vals, np.median(W1, axis=0), color=navy, lw=1.5, label="Unit step (med, IQR)")
    a.loglog(m_vals, np.median(W2, axis=0), color=clay, ls="--", lw=1.5, label="Doubled step (med, IQR)")
    c1 = (m_vals / (m_vals + 1)) ** m_vals / (m_vals + 1)
    c2 = ((2*m_vals) / (2*m_vals + 1)) ** (2*m_vals) / (2*m_vals + 1)
    a.loglog(m_vals, c1, color=navy, ls=":", lw=1.0, label=r"Ceiling $c_m$")
    a.loglog(m_vals, c2, color=clay, ls="-.", lw=1.0, label=r"Ceiling $c_{2m}$")
    a.set(xlabel="Matrix evaluations m", ylabel="Product interval width", ylim=(8e-4, 0.35))
    a.legend(loc="lower left", fontsize=5.8)
    panel_label(a, "a", "Ensemble convergence (38 channels)")
    # Inset: single noncommuting channel bracket
    ins_a = a.inset_axes([0.52, 0.50, 0.45, 0.44])
    m0, L0, _, U0, D0 = h(first, 1)[:5]
    ins_a.fill_between(m0, L0, U0, color=ice)
    ins_a.plot(m0, U0, color=navy, lw=0.9)
    ins_a.plot(m0, L0, color=teal, lw=0.9)
    ins_a.plot(m0, np.minimum(U0, D0), color=clay, lw=0.9)
    ins_a.axhline(np.mean(brackets[first]), color=slate, ls="--", lw=0.7)
    ins_a.set(xscale="log", xticks=[1, 10], yticks=[0.55, 0.65, 0.72])
    ins_a.tick_params(labelsize=5.4, pad=1, length=2)
    ins_a.set_title("Draw 4 bracket", fontsize=5.8, color=navy, pad=2)

    # Panel b: THE BREAKTHROUGH BENCHMARK — Head-to-head scaling vs N_joint
    N = scaling[:, 0]
    b.loglog(N, scaling[:, 8], "o-", color=clay, ms=3.5, lw=1.6, label="Doubled-step SVD (ours)")
    b.loglog(N, scaling[:, 4], "s--", color=navy, ms=3.0, lw=1.2, label="Unit-step SVD (ours)")
    b.loglog(N, scaling[:, 12], "^:", color=teal, ms=3.0, lw=1.1, label="Reimpell–Werner (LB only)")
    b.loglog(N, scaling[:, 15], "d:", color=gold, ms=2.8, lw=1.0, label="Mirror descent (LB only)")
    mask_c = ~np.isnan(scaling[:, 18])
    mask_s = ~np.isnan(scaling[:, 21])
    b.loglog(N[mask_c], scaling[mask_c, 18], "X-", color="#8B1E3F", ms=4.8, lw=1.5, label="Clarabel SDP")
    b.loglog(N[mask_s], scaling[mask_s, 21], "v-", color=slate, ms=4.0, lw=1.3, label="SCS SDP (eps=1e-5)")
    b.set(xlabel=r"Joint dimension $N_{\mathrm{joint}} = d \cdot \dim E$", ylabel="Wall-clock runtime (s)", ylim=(2e-3, 180))
    b.legend(loc="upper left", fontsize=5.5, ncol=1)
    panel_label(b, "b", "Solver scaling breakthrough")
    # Inset: N=144 error vs iteration
    ins_b = b.inset_axes([0.55, 0.52, 0.42, 0.42])
    mi = iter144[:, 0]
    ins_b.semilogy(mi, iter144[:, 2], color=clay, lw=1.1, label="U2 width")
    ins_b.semilogy(mi, iter144[:, 4], color=clay, ls="--", lw=0.9, label="U2 err")
    ins_b.semilogy(mi, iter144[:, 5], color=teal, ls=":", lw=1.0, label="RW err")
    ins_b.semilogy(mi, iter144[:, 6], color=gold, ls="-.", lw=1.0, label="MD err")
    ins_b.set(xticks=[1, 20, 40], ylim=(1e-6, 0.3))
    ins_b.tick_params(labelsize=5.3, pad=1, length=2)
    ins_b.set_title(r"$N=144$ error vs $m$", fontsize=5.6, color=navy, pad=1.5)

    # Panel c: Sharpness under adversarial Weyl noise (unit + doubled)
    xx = np.linspace(3, 170, 200)
    table("powers", "lnN m1 m2 m4", zip(xx, *[adversary(xx, k) for k in [1, 2, 4]]))
    for k, col in zip([1, 2, 4], [navy, clay, teal]):
        c.plot(xx, adversary(xx, k), color=col, lw=1.3, label=f"Unit m={k} ({k}/{k+1})")
        c.plot(xx, adversary(xx, 2*k), color=col, ls="--", lw=1.1, label=f"Dbl m={k} ({2*k}/{2*k+1})")
        c.axhline(k / (k + 1), color=col, ls=":", lw=0.7, alpha=0.6)
        c.axhline(2*k / (2*k + 1), color=col, ls=":", lw=0.7, alpha=0.6)
    c.set(xlabel=r"$\ln(d^2)$", ylabel=r"Log ratio $\ln F^*/\ln B_m$ or $\ln Q_m$", ylim=(0.48, 0.96))
    c.legend(ncol=2, loc="lower right", bbox_to_anchor=(0.99, 0.05), fontsize=5.2, columnspacing=0.6, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    panel_label(c, "c", "Sharp exponents on Weyl noise")

    # Panel d: Even-parity Pauli LOG-SCALE rate residuals (cleanly resolves L=10, 50, 100!)
    for n, col, mk in zip([10, 50, 100], [navy, clay, teal], ["o", "s", "^"]):
        _, m_r, lo_r, hi_r, ex_r = rates[rates[:, 0] == n].T[:5]
        res_hi = np.maximum(1e-12, hi_r - ex_r)
        res_lo = np.maximum(1e-12, ex_r - lo_r)
        d_ax.semilogy(m_r, res_hi, marker=mk, ms=2.8, color=col, lw=1.3, label=f"L={n} (upper res.)")
        d_ax.semilogy(m_r, res_lo, ls="--", color=col, lw=1.0, alpha=0.8)
    d_ax.set(xlabel="Iterations m", ylabel=r"Rate residual $|\hat{\gamma}_m - \gamma_L|$ (nats/qubit)", ylim=(1e-8, 0.6))
    d_ax.legend(loc="lower left", fontsize=5.8)
    panel_label(d_ax, "d", "Even-parity Pauli rate residuals")
    finish(fig, "fig2")

def draw_fig3(seq):
    """Fig 3 (3 panels, 7.0 x 2.40 in): Invisible sector, k-copy separation, Minimal hardware-feasible qubit tests."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.40))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.83, wspace=0.38)

    # Panel a: Protected invisible sector
    m, d, F, E = seq.T
    a.semilogx(m, F, color=teal, lw=1.5, label=r"Bell fidelity $F^*$")
    a.semilogx(m, E, color=navy, ls="--", lw=1.5, label=r"Uniform error $\varepsilon^*$")
    a.set(xlabel="Lost dimension m", ylabel="Fidelity or error", ylim=(0.25, 1.05))
    a.legend(loc="lower right", fontsize=6.0)
    panel_label(a, "a", "Protected invisible sector")

    # Panel b: k-copy repeated-record separation at vanishing I(Q:E)
    k = np.arange(1, 16)
    for d_val, col, ls_m in [(16, clay, "-"), (64, navy, "--")]:
        Fd = ((d_val - 2 + np.sqrt(2)) / d_val) ** 2
        b.plot(k, 1 - Fd ** k, color=col, ls=ls_m, lw=1.3, label=f"Dispersed $\\varepsilon^*$ (d={d_val})")
        b.plot(k, 2 * k * np.log(2) / d_val, color=col, ls=":", lw=1.0, label=f"I(Q:E) (d={d_val})")
    b.plot(k, 1 - 2.0 ** (-k), color=teal, lw=1.6, label=r"Rare $\varepsilon^* = 1-2^{-k}$")
    b.set(xlabel="Independent copies k", ylabel="Error or mutual info.", ylim=(-0.03, 1.06))
    b.legend(loc="center right", fontsize=5.1, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    panel_label(b, "b", "k-copy separation at small I(Q:E)")

    # Panel c: Minimal hardware-feasible qubit tests (4-qubit N+/- and b=2,s=2,r=1)
    labels = [r"$\mathcal{N}_+$" + "\n(4q)", r"$\mathcal{N}_-$" + "\n(4q)",
              "Mod. A\n(9q)", "Mod. B\n(9q)"]
    x = np.arange(len(labels))
    w = 0.27
    F_opt = [0.5, 1/3, 17/32, 0.25]
    F_cls = [1/3, 1/3, 0.5*(0.25 + 1/16), 0.25]
    eps_v = [0.5, 2/3, 15/32, 0.75]
    c.bar(x - w, F_opt, w, color=teal, label=r"Optimal $F^*$")
    c.bar(x, F_cls, w, color=slate, label="Classical ctrl.")
    c.bar(x + w, eps_v, w, color=clay, label=r"Worst error $\varepsilon^*$")
    c.set_xticks(x)
    c.set_xticklabels(labels, fontsize=6.2)
    c.set(ylabel="Probability or error", ylim=(0, 0.92))
    c.legend(loc="upper left", fontsize=5.4, ncol=1)
    panel_label(c, "c", "Hardware-feasible tests")
    finish(fig, "fig3")

def draw_ed_fig1(rd, pol_ens):
    """Extended Data Fig 1 (2 panels, 7.0 x 2.50 in): Rare-direction entropy ball + 15-draw Haar polar ensemble."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.50))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.21, top=0.84, wspace=0.30)

    x = np.linspace(np.log(3), 11, 160)
    V = np.array([rare(np.exp(y)) for y in x])
    table("budget", "ln_d defect bound exact pstar", zip(x, *V.T))
    for i, col, line, lab in [(1, clay, "--", r"Bound $4\sqrt{b_R(q_L)}$"),
                              (2, navy, "-", r"Exact minimax $e_R$"),
                              (0, teal, ":", r"Weighted defect $\mathcal{L}_2$")]:
        a.semilogy(x, V[:, i], color=col, ls=line, lw=1.4, label=lab)
    a.scatter(np.log(rd[:, 0]), rd[:, 4], s=18, facecolors="white", edgecolors=navy, zorder=5, label="SVD check")
    a.set(xlabel=r"$\ln d$", ylabel="Trace error or defect", ylim=(1e-5, 4))
    a.legend(loc="lower left", fontsize=6.0)
    panel_label(a, "a", "Rare-direction entropy ball (R = 1 nat)")

    # Panel b: 15-draw ensemble means +/- 1 s.d.
    for exp_a, col, mk in [(0.5, clay, "o"), (1.5, navy, "s")]:
        sub = pol_ens[pol_ens[:, 0] == exp_a]
        dd = sub[:, 1]
        b.errorbar(dd, sub[:, 6], yerr=sub[:, 7], marker=mk, ms=3.8, color=col, lw=1.3, capsize=2.5,
                   label=f"Polar dilation (a={exp_a})")
        b.errorbar(dd, sub[:, 8], yerr=sub[:, 9], ls="--", color=col, lw=1.0, capsize=2.0, alpha=0.85)
        b.errorbar(dd, sub[:, 4], yerr=sub[:, 5], ls=":", color=col, lw=1.0, capsize=2.0, alpha=0.85)
    b.set(xscale="log", yscale="log", xlabel="Input dimension d", ylabel="Error bound or defect", ylim=(2e-3, 1.5))
    b.set_xticks([4, 8, 16, 32])
    b.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    b.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    b.plot([], [], color=slate, ls="--", lw=1.0, label="Universal bound (dashed)")
    b.plot([], [], color=slate, ls=":", lw=1.0, label="Weighted defect (dotted)")
    b.legend(loc="lower left", fontsize=5.3, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    panel_label(b, "b", "Polar decoding (15 Haar draws)")
    finish(fig, "ed_fig1")

def suite7_figures(data):
    hist, brackets, scaling, iter144, rates, rd, pol_ens, seq = data
    paths = list(map(Path, ["fig1.pdf", "fig2.pdf", "fig3.pdf", "ed_fig1.pdf"]))
    expected_h = {"fig1": 4.55, "fig2": 4.55, "fig3": 2.40, "ed_fig1": 2.50}

    def draw_all():
        draw_fig1()
        draw_fig2(hist, brackets, scaling, iter144, rates)
        draw_fig3(seq)
        draw_ed_fig1(rd, pol_ens)

    def info(p):
        with fitz.open(p) as doc:
            assert len(doc) == 1 and not doc[0].get_images()
            rect = doc[0].rect
            assert abs(rect.width - 504.0) < 0.05
            assert abs(rect.height - expected_h[p.stem] * 72.0) < 0.05
            fonts = doc[0].get_fonts()
            assert fonts and all(f[1] == "ttf" and doc.extract_font(f[0])[3] for f in fonts)
            return [p.as_posix(), round(rect.width, 2), round(rect.height, 2), len(fonts),
                    hashlib.sha256(p.read_bytes()).hexdigest()]

    draw_all()
    first = [info(p) for p in paths]
    draw_all()
    second = [info(p) for p in paths]
    assert first == second, "Vector PDFs not byte-identical!"
    table("figures", "file width height fonts sha256", first)
    print("7 | vector files reproduced byte for byte:", len(paths))

if __name__ == "__main__":
    hist, brackets = suite1()
    scaling, iter144 = suite2_scaling()
    rates = suite3_pauli()
    suite4_symbolic_and_circuits()
    rd, pol_ens = suite5_polar_and_rare()
    seq = suite6_protected()
    suite7_figures((hist, brackets, scaling, iter144, rates, rd, pol_ens, seq))
    modules = [np, scipy, sy, cp, clarabel, scs, mpl, fitz]
    with open("environment.txt", "w") as fp:
        print("Python", platform.python_version(), platform.machine(), file=fp)
        for mod in modules:
            print(mod.__name__, getattr(mod, "__version__", "see package"), file=fp)
        print("seeds", *SEEDS, "BLAS threads", os.environ["OPENBLAS_NUM_THREADS"], file=fp)
    print("All seven suites completed.")