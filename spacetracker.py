"""Numerical continuation of complex gravitational equilibria in C^d.

A zero is stored as X = (x_1, ..., x_d, r_1, ..., r_N) with
    r_i^2 = (x - a_i).(x - a_i),      sum_i m_i (x - a_i) / r_i^3 = 0,
the dot being bilinear. Both X and its image under r -> -r are kept,
so a configuration with all zeros finite and simple carries 2 D
solutions, D = D_{N,d} being the degree of the paper.

This is independent of the scripts of the paper. The zeros of one
generic complex configuration are found by monodromy from one explicit
seed, and then followed to the configuration one is interested in.
"""
from math import comb
import numpy as np


def degree(n, d):
    return (1 - n) * 2 ** (n - 1) + sum(
        2 ** (n - k) * 3 ** k * comb(n - 1, k) for k in range(1, min(d, n - 1) + 1))


def split(X, d):
    return X[:, None, :d], X[:, d:]


def residual(X, a, m):
    d = a.shape[-1]
    x, r = split(X, d)
    v = x - a
    R = np.empty_like(X)
    R[:, d:] = r * r - np.sum(v * v, axis=2)
    R[:, :d] = np.sum((m / r ** 3)[:, :, None] * v, axis=1)
    return R


def jacobian(X, a, m):
    K, d = X.shape[0], a.shape[-1]
    n = X.shape[1] - d
    x, r = split(X, d)
    v = x - a
    J = np.zeros((K, d + n, d + n), dtype=complex)
    s = np.sum(m / r ** 3, axis=1)
    i = np.arange(d)
    J[:, i, i] = s[:, None]
    J[:, :d, d:] = np.swapaxes(-3 * (m / r ** 4)[:, :, None] * v, 1, 2)
    J[:, d:, :d] = -2 * v
    j = np.arange(n)
    J[:, d + j, d + j] = 2 * r
    return J


def dsites(X, a, m, da):
    d = a.shape[-1]
    x, r = split(X, d)
    D = np.empty_like(X)
    D[:, d:] = 2 * np.sum((x - a) * da, axis=2)
    D[:, :d] = -np.sum((m / r ** 3)[:, :, None] * da, axis=1)
    return D


def dmass(X, a, dm):
    d = a.shape[-1]
    x, r = split(X, d)
    D = np.zeros_like(X)
    D[:, :d] = np.sum((dm / r ** 3)[:, :, None] * (x - a), axis=1)
    return D


def newton(X, a, m, steps=4):
    for _ in range(steps):
        R = residual(X, a, m)
        X = X - np.linalg.solve(jacobian(X, a, m), R[:, :, None])[:, :, 0]
    return X, np.abs(residual(X, a, m)).max(axis=1)


def seed(m, d, rng):
    """Independent complex sites with one known zero, from prescribed forces."""
    n = len(m)
    p = rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))
    p = p - p.mean(axis=0)
    x = rng.normal(size=d) + 1j * rng.normal(size=d)
    r = (m ** 2 / np.sum(p * p, axis=1)) ** 0.25 * 1j ** rng.integers(0, 4, size=n)
    a = x - (r ** 3 / m)[:, None] * p
    return a, np.concatenate([x, r])[None, :]


def track(X, path, d, tol=1e-10, hmin=1e-13, big=1e7, h0=1e-2):
    """Follow X along path(tau) = (a, da, m, dm), tau in [0, 1].

    Status 0 is success, 1 an escape to infinity or a vanishing
    distance, 2 a failed step at a finite position.
    """
    K = X.shape[0]
    X = X.astype(complex).copy()
    tau, h, status = np.zeros(K), np.full(K, h0), np.full(K, -1)

    def slope(Y, t):
        a, da, mm, dm = path(t)
        rhs = dsites(Y, a, mm, da) + dmass(Y, a, dm)
        return -np.linalg.solve(jacobian(Y, a, mm), rhs[:, :, None])[:, :, 0]

    while True:
        act = np.where(status < 0)[0]
        if len(act) == 0:
            break
        Y, t = X[act], tau[act]
        hh = np.minimum(h[act], 1 - t)
        with np.errstate(all="ignore"):
            try:
                k1 = slope(Y, t)
                k2 = slope(Y + 0.5 * hh[:, None] * k1, t + 0.5 * hh)
                k3 = slope(Y + 0.5 * hh[:, None] * k2, t + 0.5 * hh)
                k4 = slope(Y + hh[:, None] * k3, t + hh)
                Z = Y + hh[:, None] * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                a, _, mm, _ = path(t + hh)
                Zc, err = newton(Z, a, mm, steps=3)
                move = np.abs(Zc - Z).max(axis=1) / (1 + np.abs(Z).max(axis=1))
            except np.linalg.LinAlgError:
                Zc, err, move = Y, np.full(len(act), np.inf), np.full(len(act), np.inf)
        good = np.isfinite(err) & (err < tol * (1 + np.abs(Zc).max(axis=1))) & (move < 1e-5)
        g = act[good]
        X[g], tau[g] = Zc[good], t[good] + hh[good]
        h[g] = np.minimum(h[g] * 1.6, 0.05)
        h[act[~good]] *= 0.4
        status[g[tau[g] >= 1 - 1e-15]] = 0
        cur = np.where(status < 0)[0]
        if len(cur):
            esc = (np.abs(X[cur, :d]).max(axis=1) > big) | (np.abs(X[cur, d:]).min(axis=1) < 1 / big)
            status[cur[esc]] = 1
            cur = cur[~esc]
            stuck = cur[h[cur] < hmin]
            # a path which stalls far away is on its way to infinity
            far = np.abs(X[stuck, :d]).max(axis=1) > 1e3
            status[stuck[far]], status[stuck[~far]] = 1, 2
    return X, status


def line(a0, a1, m0, m1, twist=0.0):
    """Straight path in the sites, geometric path in the masses."""
    m0, m1 = np.asarray(m0, complex), np.asarray(m1, complex)
    def path(t):
        t = np.atleast_1d(t)
        a = a0[None] + t[:, None, None] * (a1 - a0)[None]
        da = np.broadcast_to((a1 - a0)[None], a.shape)
        tt = t[:, None]
        mm = m0 * (m1 / m0) ** tt * np.exp(1j * twist * tt * (1 - tt))
        return a, da, mm, mm * (np.log(m1 / m0) + 1j * twist * (1 - 2 * tt))
    return path


def distinct(X, digits=6):
    scale = 1 + np.abs(X).max(axis=1, keepdims=True)
    key = np.round(X / scale, digits)
    key = np.concatenate([key.real, key.imag], axis=1) + 0.0
    _, first = np.unique(key, axis=0, return_index=True)
    return X[np.sort(first)]


def fiber(m, d, rng, quiet=True, patience=25, restarts=8, want=None):
    """All zeros of one generic complex configuration, by monodromy."""
    n = len(m)
    want = 2 * degree(n, d) if want is None else want
    flip = np.r_[np.ones(d), -np.ones(n)]
    for attempt in range(restarts):
        a, X = seed(m, d, rng)
        X, _ = newton(X, a[None], m)
        X = distinct(np.concatenate([X, X * flip]))
        idle = 0
        while idle < patience and len(X) < want:
            def far():
                size = np.abs(a - a.mean(axis=0)).max() * rng.choice([0.2, 0.5, 1.0, 2.0, 5.0])
                return a + size * (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape))
            c1, c2 = far(), far()
            Y = X
            for p in (line(a, c1, m, m), line(c1, c2, m, m), line(c2, a, m, m)):
                Y, st = track(Y, p, d)
                Y = Y[st == 0]
            Y, err = newton(Y, a[None], m)
            Y = Y[err < 1e-9]
            new = distinct(np.concatenate([X, Y, Y * flip]))
            idle = idle + 1 if len(new) == len(X) else 0
            X = new
            if not quiet:
                print("   sweep, solutions so far", len(X), "of", want, flush=True)
        if len(X) >= want:
            return a, X
    return a, X


def half(X, d):
    """One representative of each pair X, -r."""
    first = X[:, d]
    lead = np.where((first.real > 0) | ((first.real == 0) & (first.imag > 0)), 1, -1)
    Y = X.copy()
    Y[:, d:] *= lead[:, None]
    return distinct(Y)


def zeros(m, a, start, rng, tries=8):
    """Zeros of a target configuration, from a generic start (m0, a0, X).

    Returns the finite zeros up to r -> -r, the number of escaped
    zeros and the number of failed paths.
    """
    m0, a0, X = start
    a1 = np.asarray(a, complex)
    d, n = a1.shape[1], len(m)
    for attempt in range(tries):
        twist = rng.uniform(-1, 1, size=(1, n))
        if attempt == 0:
            legs = [line(a0, a1, m0, m, twist)]
        else:
            mid = a0 + rng.normal(size=a0.shape) + 1j * rng.normal(size=a0.shape)
            legs = [line(a0, mid, m0, m0), line(mid, a1, m0, m, twist)]
        Y, st = X, np.zeros(len(X), dtype=int)
        for k, p in enumerate(legs):
            Z, s = track(Y[st == 0], p, d)
            if k < len(legs) - 1 and (s != 0).any():
                st = np.full(len(X), 2)
                break
            Y, st = Z, s
        if not (st == 2).any():
            break
    return half(Y[st == 0], d), int((st == 1).sum()) // 2, int((st == 2).sum())


def generic_start(n, d, rng, quiet=True):
    m0 = rng.uniform(0.6, 1.7, size=n)
    a, X = fiber(m0, d, rng, quiet)
    return m0, a, X


def physical(Z, d, tol=1e-7):
    """Zeros with real position and all distances of one sign."""
    x, r = Z[:, :d], Z[:, d:]
    real = np.abs(x.imag).max(axis=1) < tol
    sign = (np.abs(r.imag).max(axis=1) < tol) & (np.abs(np.sign(r.real).sum(axis=1)) == r.shape[1])
    return Z[real & sign]
