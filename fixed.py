"""Far equilibrium for a fixed cloud, with random signs only.

For N fixed sites in the unit ball and fixed magnitudes, all the
2^(N-1) sign classes are enumerated, and t P(2|p| > t|q|) is computed
exactly, q being the total charge and p the dipole moment. It is
compared with the constant (4 / sqrt(2 pi)) E|C^(1/2) g| of the paper,
C being the weighted covariance matrix of the sites, and with the
Gaussian value t P(t|Z| < 2|bZ + C^(1/2) g|), both by sampling.
The agreement is expected for 1 << t << 1 / Delta, Delta = sum w_i^3.
"""
import numpy as np

rng = np.random.default_rng(5)
ts = (2, 4, 8, 16, 32, 64)
for n in (16, 20, 24):
    a = rng.normal(size=(n, 3)); a *= (rng.uniform(size=(n, 1)) ** (1 / 3)) / np.linalg.norm(a, axis=1, keepdims=True)
    m = rng.uniform(0.5, 2.0, size=n)
    w = m / np.sqrt(np.sum(m * m))
    b = (w * w) @ a
    C = (a - b).T @ ((w * w)[:, None] * (a - b))
    delta = np.sum(w ** 3)
    hits = np.zeros(len(ts))
    total = 2 ** (n - 1)
    chunk = 2 ** 18
    bits = np.arange(n - 1)
    for start in range(0, total, chunk):
        k = np.arange(start, min(start + chunk, total))
        e = np.ones((len(k), n))
        e[:, 1:] = 1 - 2 * ((k[:, None] >> bits) & 1)
        q = e @ w
        p = np.linalg.norm((e * w) @ a, axis=1)
        for i, t in enumerate(ts):
            hits[i] += np.sum(2 * p > t * np.abs(q))
    g = rng.normal(size=(2_000_000, 3)) @ np.linalg.cholesky(C).T
    z = rng.normal(size=2_000_000)
    kappa = 4 / np.sqrt(2 * np.pi) * np.linalg.norm(g, axis=1).mean()
    gauss = [t * np.mean(t * np.abs(z) < 2 * np.linalg.norm(z[:, None] * b + g, axis=1)) for t in ts]
    print(f"N = {n}, {total} sign classes, smallest eigenvalue of C {np.linalg.eigvalsh(C)[0]:.3f}, Delta = {delta:.3f}, constant {kappa:.3f}")
    print("   t            " + " ".join(f"{t:7d}" for t in ts))
    print("   exact, signs " + " ".join(f"{t * h / total:7.3f}" for t, h in zip(ts, hits)))
    print("   Gaussian     " + " ".join(f"{v:7.3f}" for v in gauss), flush=True)
