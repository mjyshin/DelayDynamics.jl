"""Fixture for test_signal_count.jl: Gavish-Donoho counts from the `optht` package (0.2.0).

Run: python signal_count_optht.py > signal_count_optht.txt
Each `omega` line: beta, then omega(beta) with the Marchenko-Pastur median solved to full
precision by scipy (quad + brentq), as an independent check of the tables. Each `sv` line: m n omega cutoff count k_optht sv...; k_optht is optht's own result, or -1
where it raises (no singular value passes). Each `mat` line: dims points count, then the
matrix (dims x points, column-major); the count is optht's, for the matrix centred over
points with numpy.
"""
import importlib
import numpy as np
from scipy import integrate, optimize
from optht import optht
om = importlib.import_module("optht.optht")

rng = np.random.default_rng(20261223)


def omega(beta):
    return om._optimal_SVHT_coef_sigma_known(beta) / np.sqrt(om._median_marcenko_pastur(beta))


def row(sv, m, n):
    beta = min(m, n) / max(m, n)
    w = omega(beta)
    cut = w * np.median(sv)
    try:
        k = int(optht(beta, sv))
    except ValueError:
        k = -1
    return [m, n, w, cut, int(np.sum(sv > cut)), k, *sv]


def omega_precise(beta):
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    f = lambda t: np.sqrt(max((hi - t) * (t - lo), 0.0)) / (2 * np.pi * beta * t)
    cdf = lambda x: integrate.quad(f, lo, x, epsabs=1e-12, epsrel=1e-12, limit=200)[0] - 0.5
    mu = optimize.brentq(cdf, lo, hi, xtol=1e-15, rtol=1e-15)
    return om._optimal_SVHT_coef_sigma_known(beta) / np.sqrt(mu)


for beta in (0.001, 0.01, 0.05, 1 / 7, 0.25, 0.5, 0.75, 0.9, 1.0):
    print("omega", repr(beta), repr(float(omega_precise(beta))))

for m, n in ((4, 200), (8, 200), (16, 1000), (32, 1000), (8, 5000), (32, 169), (50, 50)):
    for r in (0, 1, 2, 4):
        for snr in (0.5, 2.0, 8.0):
            U = np.linalg.qr(rng.standard_normal((m, m)))[0][:, :r]
            V = np.linalg.qr(rng.standard_normal((n, n)))[0][:, :r] if r else np.zeros((n, 0))
            X = U @ np.diag(snr * np.sqrt(n) * np.ones(r)) @ V.T
            Y = X + rng.standard_normal((m, n))
            sv = np.linalg.svd(Y, compute_uv=False)
            print("sv", " ".join(repr(float(v)) for v in row(sv, m, n)))

for dims, pts, r in ((6, 40, 2), (12, 60, 3), (5, 80, 0)):
    B = rng.standard_normal((dims, r)) @ rng.standard_normal((r, pts)) * 3 + rng.standard_normal((dims, pts))
    C = B - B.mean(axis=1, keepdims=True)
    sv = np.linalg.svd(C, compute_uv=False)
    cnt = row(sv, dims, pts)[4]
    print("mat", dims, pts, cnt, " ".join(repr(float(v)) for v in B.flatten(order="F")))
