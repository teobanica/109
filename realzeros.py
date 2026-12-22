"""Real equilibria of point charges in R^3 by damped Newton from many starts.

Not a proof of completeness. The index formula is used as a test:
the indices of the zeros found must sum to sgn(q) - mu + nu.
"""
import numpy as np


def field(x, a, q):
    v = x[:, None, :] - a[None]
    r = np.linalg.norm(v, axis=2)
    w = q[None] / r ** 3
    E = np.sum(w[:, :, None] * v, axis=1)
    return E, v, r, w


def jac(v, r, w):
    J = np.einsum("ki,ab->kab", w, np.eye(3)).copy()
    J -= 3 * np.einsum("ki,kia,kib->kab", w / r ** 2, v, v)
    return J


def newton(x, a, q, iters=80):
    x = x.copy()
    E, v, r, w = field(x, a, q)
    f = np.linalg.norm(E, axis=1)
    alive = np.ones(len(x), bool)
    for _ in range(iters):
        J = jac(v, r, w)
        with np.errstate(all="ignore"):
            try:
                s = -np.linalg.solve(J, E[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                s = -np.einsum("kab,kb->ka", np.linalg.pinv(J), E)
        s = np.nan_to_num(s)
        alpha = np.ones(len(x))
        best_x, best_f = x.copy(), f.copy()
        for _ in range(12):
            y = x + alpha[:, None] * s
            Ey, _, _, _ = field(y, a, q)
            fy = np.linalg.norm(Ey, axis=1)
            better = np.isfinite(fy) & (fy < best_f)
            best_x[better], best_f[better] = y[better], fy[better]
            alpha = np.where(better, alpha, alpha / 2)
            if better.all():
                break
        x, f = best_x, best_f
        E, v, r, w = field(x, a, q)
    return x, f


def starts(a, q, rng, extra=3000):
    n = len(a)
    i, j = np.triu_indices(n, 1)
    if n > 10:
        # only pairs of near neighbors
        dd = np.linalg.norm(a[i] - a[j], axis=1)
        rank = np.zeros((n, n))
        full = np.linalg.norm(a[:, None] - a[None], axis=2)
        order = np.argsort(np.argsort(full, axis=1), axis=1)
        keep = (order[i, j] <= 8) | (order[j, i] <= 8)
        i, j = i[keep], j[keep]
    pts = []
    for s in (-0.5, -0.15, 0.15, 0.35, 0.5, 0.65, 0.85, 1.15, 1.5):
        pts.append(a[i] + s * (a[j] - a[i]))
    size = np.abs(a).max()
    pts.append(rng.normal(size=(extra, 3)) * size)
    pts.append(rng.normal(size=(extra // 3, 3)) * 4 * size)
    # near each charge, at a fraction of the distance to its nearest neighbor
    d = np.linalg.norm(a[:, None] - a[None], axis=2) + 1e9 * np.eye(n)
    nn = d.min(axis=1)
    for frac in (0.1, 0.3, 0.6):
        u = rng.normal(size=(n, 14, 3))
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        pts.append((a[:, None] + frac * nn[:, None, None] * u).reshape(-1, 3))
    tot, p = q.sum(), (q[:, None] * a).sum(axis=0)
    if tot != 0 and np.linalg.norm(p) > 0:
        pts.append((-np.sign(tot) * 2 * p / abs(tot))[None])
    return np.concatenate(pts)


def equilibria(a, q, rng, extra=3000):
    x, f = newton(starts(a, q, rng, extra), a, q)
    E, v, r, w = field(x, a, q)
    scale = np.abs(w).sum(axis=1) * r.min(axis=1)
    ok = np.isfinite(f) & (f < 1e-9 * scale) & (r.min(axis=1) > 1e-9)
    x = x[ok]
    if len(x) == 0:
        return x, np.zeros(0, int)
    # remove repetitions
    order = np.lexsort(x.T)
    x = x[order]
    keep = [0]
    for k in range(1, len(x)):
        if np.min(np.linalg.norm(x[keep] - x[k], axis=1)) > 1e-6 * (1 + np.linalg.norm(x[k])):
            keep.append(k)
    x = x[keep]
    E, v, r, w = field(x, a, q)
    ind = np.sign(np.linalg.det(jac(v, r, w))).astype(int)
    return x, ind


def expected_index(q):
    return int(np.sign(q.sum())) - int(np.sum(q > 0)) + int(np.sum(q < 0))
