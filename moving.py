"""Zeros of the electric field of charges in uniform motion, complex count.

A charge q moving with constant velocity beta (c = 1) has, at a given
time, the field q (1 - beta^2) R / (R.M R)^(3/2), with R the vector
from its present position and M = 1 - beta^2 (1 - P), P the projection
on the direction of the velocity. So the zeros solve
    r_i^2 = (x - a_i).M_i (x - a_i),   sum_i m_i (x - a_i) / r_i^3 = 0.
Here m_i stands for the coefficient q_i (1 - beta_i^2) of the paper.
This script counts the complex solutions for generic complex sites, by
monodromy, with the same method as spacetracker.py. The monodromy is
stopped when 12 successive sweeps bring nothing new, so the numbers
are lower bounds. They are compared with the degree of the paper,
    2^(N-2) (N-1) (9 (N-2)^2 + 4)
for all velocities different, and with D_{N,3} for charges at rest or
with a common velocity.

    python3 moving.py        N = 3, 4, a few minutes
    python3 moving.py 5      N = 5, all velocities different, half an hour
"""
import sys
import numpy as np


def residual(X, a, m, M):
    d = a.shape[-1]
    x, r = X[:, None, :d], X[:, d:]
    v = x - a
    R = np.empty_like(X)
    R[:, d:] = r * r - np.einsum("kia,iab,kib->ki", v, M, v)
    R[:, :d] = np.sum((m / r ** 3)[:, :, None] * v, axis=1)
    return R


def jacobian(X, a, m, M):
    K, d = X.shape[0], a.shape[-1]
    n = X.shape[1] - d
    x, r = X[:, None, :d], X[:, d:]
    v = x - a
    J = np.zeros((K, d + n, d + n), dtype=complex)
    i = np.arange(d)
    J[:, i, i] = np.sum(m / r ** 3, axis=1)[:, None]
    J[:, :d, d:] = np.swapaxes(-3 * (m / r ** 4)[:, :, None] * v, 1, 2)
    J[:, d:, :d] = -2 * np.einsum("iab,kib->kia", M, v)
    j = np.arange(n)
    J[:, d + j, d + j] = 2 * r
    return J


def dsites(X, a, m, M, da):
    d = a.shape[-1]
    x, r = X[:, None, :d], X[:, d:]
    D = np.empty_like(X)
    D[:, d:] = 2 * np.einsum("kia,iab,kib->ki", x - a, M, da)
    D[:, :d] = -np.sum((m / r ** 3)[:, :, None] * da, axis=1)
    return D


def newton(X, a, m, M, steps=4):
    for _ in range(steps):
        X = X - np.linalg.solve(jacobian(X, a, m, M), residual(X, a, m, M)[:, :, None])[:, :, 0]
    return X, np.abs(residual(X, a, m, M)).max(axis=1)


def track(X, a0, a1, m, M, tol=1e-10, hmin=1e-13, big=1e7):
    d = a0.shape[-1]
    K = X.shape[0]
    X = X.astype(complex).copy()
    tau, h, status = np.zeros(K), np.full(K, 1e-2), np.full(K, -1)
    da = np.broadcast_to((a1 - a0)[None], (1,) + a0.shape)

    def at(t):
        return a0[None] + t[:, None, None] * (a1 - a0)[None]

    def slope(Y, t):
        a = at(t)
        return -np.linalg.solve(jacobian(Y, a, m, M), dsites(Y, a, m, M, da)[:, :, None])[:, :, 0]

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
                Zc, err = newton(Z, at(t + hh), m, M, steps=3)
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
            status[cur[h[cur] < hmin]] = 2
    return X, status


def distinct(X, digits=6):
    scale = 1 + np.abs(X).max(axis=1, keepdims=True)
    key = np.round(X / scale, digits)
    key = np.concatenate([key.real, key.imag], axis=1) + 0.0
    _, first = np.unique(key, axis=0, return_index=True)
    return X[np.sort(first)]


def fiber(m, M, rng, patience=12, want=None, quiet=True):
    """Sites a with one known zero, and all the zeros found by monodromy."""
    n, d = len(m), M.shape[-1]
    flip = np.r_[np.ones(d), -np.ones(n)]
    p = rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))
    p = p - p.mean(axis=0)
    x = rng.normal(size=d) + 1j * rng.normal(size=d)
    r = (m ** 2 / np.einsum("ia,iab,ib->i", p, M, p)) ** 0.25 * 1j ** rng.integers(0, 4, size=n)
    a = x - (r ** 3 / m)[:, None] * p
    X, _ = newton(np.concatenate([x, r])[None, :], a[None], m, M)
    X = distinct(np.concatenate([X, X * flip]))
    idle = 0
    while idle < patience and (want is None or len(X) < 2 * want):
        size = np.abs(a - a.mean(axis=0)).max()
        c1, c2 = (a + size * rng.choice([0.2, 0.5, 1.0, 2.0, 5.0]) * (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)) for _ in range(2))
        Y = X
        for b0, b1 in ((a, c1), (c1, c2), (c2, a)):
            Y, st = track(Y, b0, b1, m, M)
            Y = Y[st == 0]
        Y, err = newton(Y, a[None], m, M)
        Y = Y[err < 1e-9]
        new = distinct(np.concatenate([X, Y, Y * flip]))
        idle = idle + 1 if len(new) == len(X) else 0
        X = new
        if not quiet:
            print("   sweep, zeros so far", len(X) // 2, flush=True)
    return a, X


def count(m, M, rng, patience=12):
    return len(fiber(m, M, rng, patience)[1]) // 2


def degree(n):
    return 2 ** (n - 2) * (n - 1) * (9 * (n - 2) ** 2 + 4)


def static(n):
    return 2 ** (n - 4) * (n - 1) * (9 * n * n - 27 * n + 34) if n > 3 else (4, 34)[n - 2]


def metric(beta):
    beta = np.asarray(beta, float)
    b2 = beta @ beta
    if b2 == 0:
        return np.eye(len(beta))
    P = np.outer(beta, beta) / b2
    return np.eye(len(beta)) - b2 * (np.eye(len(beta)) - P)


def velocities(n, rng):
    vel = rng.normal(size=(n, 3))
    return 0.7 * vel / np.linalg.norm(vel, axis=1, keepdims=True) * rng.uniform(0.3, 1, size=(n, 1))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
        rng = np.random.default_rng(7)
        m = rng.uniform(0.6, 1.7, size=n)
        diff = np.array([metric(v) for v in velocities(n, rng)])
        print(f"N = {n}: all velocities different {count(m, diff, rng)}, degree {degree(n)}", flush=True)
        sys.exit()
    rng = np.random.default_rng(4)
    for n in (3, 4):
        m = rng.uniform(0.6, 1.7, size=n)
        rest = np.array([np.eye(3)] * n)
        same = np.array([metric([0.6, 0.0, 0.0])] * n)
        diff = np.array([metric(v) for v in velocities(n, rng)])
        res = [count(m, M, rng) for M in (rest, same, diff)]
        print(f"N = {n}: at rest {res[0]}, common velocity {res[1]}, all velocities different {res[2]}; "
              f"degrees {static(n)} and {degree(n)}", flush=True)
