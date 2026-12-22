"""The far equilibrium of charges with random signs.

Sites uniform in the unit ball of R^3, magnitudes uniform in [1/2, 2],
fair signs. First the tail of R = 2|p|/|q|, with q the total charge
and p the dipole moment. Then, for configurations with R large, the
equilibria found by realzeros.py are compared with the predicted point
x = -sgn(q) R p/|p|.
"""
import numpy as np
from math import pi, sqrt
import realzeros as rz

rng = np.random.default_rng(8)


def sample(k, n):
    g = rng.normal(size=(k, n, 3))
    a = g / np.linalg.norm(g, axis=2, keepdims=True) * rng.uniform(size=(k, n, 1)) ** (1 / 3)
    q = rng.uniform(0.5, 2.0, size=(k, n)) * rng.choice([-1.0, 1.0], size=(k, n))
    return a, q


print(f"predicted limit of t P(R > t): 8 / (pi sqrt 5) = {8 / (pi * sqrt(5)):.4f}")
for n in (10, 100):
    R = []
    for _ in range(40 if n == 10 else 100):
        a, q = sample(50000 if n == 10 else 20000, n)
        R.append(2 * np.linalg.norm(np.einsum("ki,kia->ka", q, a), axis=1) / np.abs(q.sum(axis=1)))
    R = np.concatenate(R)
    print(f"N = {n}, {len(R)} samples: " + ", ".join(
        f"t = {t}: {t * np.mean(R > t):.3f} +- {t * np.sqrt(np.mean(R > t) / len(R)):.3f}" for t in (5, 10, 20, 40, 80)), flush=True)

for n in (6, 20):
    found, worst, rel = 0, 0.0, 0.0
    counts = []
    while found < 40:
        a, q = sample(1, n)
        a, q = a[0], q[0]
        tot, p = q.sum(), (q[:, None] * a).sum(axis=0)
        R = 2 * np.linalg.norm(p) / abs(tot)
        if R < 8:
            continue
        found += 1
        x, ind = rz.equilibria(a, q, rng, extra=1500)
        out = np.linalg.norm(x, axis=1) > 4
        counts.append(int(out.sum()))
        if out.sum() == 1:
            star = -np.sign(tot) * R * p / np.linalg.norm(p)
            worst = max(worst, float(np.linalg.norm(x[out][0] - star)))
            rel = max(rel, float(np.linalg.norm(x[out][0] - star)) / R)
            assert ind[out][0] == int(np.sign(tot))
    print(f"N = {n}: 40 configurations with R > 8, numbers of equilibria at distance more than 4: {sorted(set(counts))}, "
          f"largest distance to the predicted point {worst:.2f}, largest relative distance {rel:.3f}, index sgn(q) in all cases", flush=True)
