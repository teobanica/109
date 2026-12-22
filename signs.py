"""Real equilibria of point charges in space, for all sign patterns at once.

For sites a_i in R^3 and magnitudes m_i > 0, the equilibria of the
charges e_i m_i, e_i = +-1, are the complex zeros of the gravitational
problem with masses m_i whose position is real, read on the sheet
r_i = e_i |x - a_i|. The script computes all the complex zeros with
spacetracker.py and sorts the real ones by sign class. Each sign class
is then searched again with realzeros.py, by Newton's method in real
space, and the 2 lists of equilibria are compared.
"""
from itertools import product
import numpy as np
import spacetracker as st
import realzeros as rz


def classes(n):
    """Sign patterns up to global reversal, the first sign being +."""
    return [(1,) + e for e in product((1, -1), repeat=n - 1)]


def census(m, a, start, rng, tol=1e-7):
    n, d = a.shape
    Z, esc, bad = st.zeros(np.asarray(m, float), a, start, rng)
    x, r = Z[:, :d], Z[:, d:]
    real = np.abs(x.imag).max(axis=1) < tol
    counts = {e: 0 for e in classes(n)}
    index = {e: 0 for e in classes(n)}
    where = {e: [] for e in classes(n)}
    for xx, rr in zip(x[real].real, r[real].real):
        e = tuple(int(s) for s in np.sign(rr) * np.sign(rr[0]))
        counts[e] += 1
        where[e].append(xx)
        # index of the zero of the field of the charges e_i m_i
        v = xx[None] - a
        dist = np.linalg.norm(v, axis=1)
        q = np.array(e) * m
        J = sum(q[i] * (np.eye(d) / dist[i] ** 3 - 3 * np.outer(v[i], v[i]) / dist[i] ** 5) for i in range(n))
        index[e] += int(np.sign(np.linalg.det(J)))
    return len(Z), esc, bad, int(real.sum()), counts, index, where


def dominant(rng):
    """One charge of magnitude 1 and N - 1 charges of magnitude about eps."""
    d, eps = 3, 1e-6
    for n in (4, 5):
        start = st.generic_start(n, d, rng)
        a = rng.normal(size=(n, d))
        c = rng.uniform(0.5, 2.0, size=n - 1)
        m = np.r_[eps * c, 1.0]
        fin, esc, bad, real, counts, index, where = census(m, a, start, rng)
        worst = 0.0
        for e, pts in where.items():
            for i in range(n - 1):
                gap = a[i] - a[n - 1]
                guess = a[i] - e[n - 1] * e[i] * np.sqrt(eps * c[i]) * gap
                worst = max(worst, min(np.linalg.norm(p - guess) for p in pts))
        print(f"N = {n}, magnitudes about {eps} and 1: {real} zeros with real position, "
              f"numbers per sign class {sorted(set(counts.values()))}, "
              f"largest distance to the predicted points {worst:.1e}, eps = {eps}", flush=True)
        assert set(counts.values()) == {n - 1} and worst < 100 * eps


def compare(m, a, where, starts):
    """Equilibria of each sign class by real Newton search, against the census."""
    same, gap = 0, 0.0
    for e, pts in where.items():
        xx, _ = rz.equilibria(a, np.array(e) * m, starts)
        if len(xx) != len(pts):
            continue
        dist = np.linalg.norm(xx[:, None, :] - np.asarray(pts)[None], axis=2)
        if len(set(dist.argmin(axis=1))) != len(pts):
            continue
        rel = dist.min(axis=1) / (1 + np.linalg.norm(xx, axis=1))
        if rel.max() < 1e-7:
            same, gap = same + 1, max(gap, rel.max())
    return same, gap


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    starts = np.random.default_rng(12)
    dominant(rng)
    total = minimal = allmin = agree = points = 0
    worst = 0.0
    for n, trials in [(3, 4), (4, 6), (5, 3)]:
        d = 3
        start = st.generic_start(n, d, rng)
        D = st.degree(n, d)
        print(f"N = {n}, D = {D}, bound on the mean over the {2 ** (n - 1)} sign classes {D / 2 ** (n - 1):.2f}")
        for t in range(trials):
            m = rng.uniform(0.5, 2.0, size=n)
            a = rng.normal(size=(n, d))
            fin, esc, bad, real, counts, index, where = census(m, a, start, rng)
            line = " ".join(f"{''.join('+' if s > 0 else '-' for s in e)}:{c}" for e, c in counts.items())
            ok = all(index[e] == (1 if sum(np.array(e) * m) > 0 else -1) - sum(e) for e in counts)
            same, gap = compare(m, a, where, starts)
            total += len(counts)
            minimal += sum(c == n - 1 for c in counts.values())
            allmin += all(c == n - 1 for c in counts.values())
            agree, points, worst = agree + same, points + real, max(worst, gap)
            print(f"   {fin} finite zeros, {esc} escaped, {bad} failed, {real} with real position, "
                  f"mean {real / 2 ** (n - 1):.2f}; index sums agree: {ok}; real search agrees on {same} classes of {len(counts)}")
            print("      " + line, flush=True)
    print(f"{total} sign classes, {minimal} minimal, {allmin} configurations of 13 minimal for all classes, {points} equilibria")
    print(f"the real search finds the same equilibria in {agree} classes, largest relative distance {worst:.1e}")
