"""Explicit examples used in the paper, checked numerically.

1. One charge 1 at 0 and charges t at e1, e2: the equilibrium near e1 is
   not on the line through 0 and e1, its second coordinate is
   t^(3/2) / (2 sqrt 2) to leading order.
2. Charges -1 at +-e1 and 2 + eta at 0: total charge eta, dipole moment 0,
   and 2 equilibria at +-r e1 with r about sqrt(6 / eta).
3. A charge 1 moving with speed v on a line and a charge -1 at rest on it:
   the exact field has a zero at distance k l / (1 - k) behind the moving
   charge, k = sqrt(1 - v^2/c^2), about 2 l c^2 / v^2.
4. Charges 1 and -r^2 moving apart on a line with speeds v: the exact zero
   beyond the small charge moves with speed v (1 + r) / (1 - r).
5. A charge 1 at rest at 0 and charges eps at +-A(s) e1 at the time s,
   A(s) = 3 - s + 2 sin s: the retarded field on the third axis changes
   sign infinitely many times, once the radiation term dominates, which
   happens at retarded times beyond c^5 / (2 sqrt 3 eps (c^2 - 1)^(3/2)).
   The field is computed from the
   Lienard-Wiechert formula, with the retarded times found numerically.
"""
import numpy as np
from scipy.optimize import brentq, fsolve


def coulomb(x, sites, charges):
    v = x[None] - sites
    return np.sum((charges / np.linalg.norm(v, axis=1) ** 3)[:, None] * v, axis=0)


def uniform(x, a, q, beta):
    """Exact field at x of a charge q at a with constant velocity beta (c = 1)."""
    R = x - a
    return q * (1 - beta @ beta) * R / ((1 - beta @ beta) * (R @ R) + (beta @ R) ** 2) ** 1.5


def retarded(x, t, path, c, q):
    """Lienard-Wiechert field at (x, t) of a charge q on the given path."""
    def pos(s): return path(s)[0]
    u = 0.0
    for _ in range(400):                       # contraction, speeds below c
        u = np.linalg.norm(x - pos(t - u)) / c
    a, v, acc = path(t - u)
    Rv = x - a
    d = np.linalg.norm(Rv)
    n, b, bd = Rv / d, v / c, acc / c
    k = 1 - n @ b
    return q * ((n - b) * (1 - b @ b) / (k ** 3 * d ** 2) + np.cross(n, np.cross(n - b, bd)) / (c * k ** 3 * d))


def one():
    print("1. second coordinate of the equilibrium near e1, divided by t^(3/2); limit %.6f" % (1 / np.sqrt(8)))
    sites = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    for t in (1e-2, 1e-3, 1e-4, 1e-5):
        f = lambda z: coulomb(np.array([z[0], z[1], 0.0]), sites, np.array([1, t, t]))[:2] / t
        z = fsolve(f, [1 - np.sqrt(t), 0.0], xtol=1e-13)
        print("   t = %.0e: %.6f, first coordinate 1 - %.6f sqrt t" % (t, z[1] / t ** 1.5, (1 - z[0]) / np.sqrt(t)))


def two():
    print("2. charges -1, 2 + eta, -1 on a line: equilibria at +-r, r sqrt(eta / 6) tends to 1")
    for eta in (1e-1, 1e-2, 1e-3, 1e-4):
        g = lambda r: (2 + eta) / r ** 2 - 1 / (r - 1) ** 2 - 1 / (r + 1) ** 2
        r = brentq(g, 1.0001, 1e6)
        print("   eta = %.0e: r = %.4f, ratio %.5f" % (eta, r, r * np.sqrt(eta / 6)))


def three():
    print("3. charge 1 at 0 with velocity v e1 and charge -1 at rest at e1 (c = 1)")
    e1 = np.array([1.0, 0, 0])
    for v in (0.4, 0.2, 0.1, 0.05):
        k = np.sqrt(1 - v * v)
        x = -k / (1 - k) * e1
        E = uniform(x, 0 * e1, 1.0, v * e1) + coulomb(x, e1[None], np.array([-1.0]))
        scale = np.linalg.norm(coulomb(x, e1[None], np.array([-1.0])))
        print("   v = %.2f: zero at %.3f e1, relative residual %.1e, distance times v^2 / 2: %.4f" % (v, x[0], np.linalg.norm(E) / scale, -x[0] * v * v / 2))


def four():
    print("4. charges 1 and -r^2 moving apart with speeds v: zero beyond the small charge")
    e1 = np.array([1.0, 0, 0])
    r, v, b = 0.99, 0.01, 1.0
    for t in (0.0, 1.0, 2.0):
        a1, a2 = -v * t, b + v * t
        x = (a2 - r * a1) / (1 - r)
        E = uniform(x * e1, a1 * e1, 1.0, -v * e1) + uniform(x * e1, a2 * e1, -r * r, v * e1)
        scale = np.linalg.norm(uniform(x * e1, a1 * e1, 1.0, -v * e1))
        print("   t = %.0f: zero at %.3f, relative residual %.1e" % (t, x, np.linalg.norm(E) / scale))
    print("   speed of the zero %.4f, in units of c, for r = %.2f and v = %.2f" % (v * (1 + r) / (1 - r), r, v))


def five():
    c, eps = 4.0, 0.05
    print("5. third component of the retarded field on the third axis, c = %.0f, eps = %.2f" % (c, eps))
    A = lambda s: 3 - s + 2 * np.sin(s)
    def mover(sign):
        def path(s):
            e1 = np.array([sign, 0.0, 0.0])
            return A(s) * e1, (-1 + 2 * np.cos(s)) * e1, -2 * np.sin(s) * e1
        return path
    rest = lambda s: (np.zeros(3), np.zeros(3), np.zeros(3))
    def E3(R):
        x = np.array([0.0, 0.0, R])
        E = retarded(x, 0.0, rest, c, 1.0) + retarded(x, 0.0, mover(1), c, eps) + retarded(x, 0.0, mover(-1), c, eps)
        assert abs(E[0]) + abs(E[1]) < 1e-12
        return E[2]
    worst, signs = 0.0, []
    first = int(c ** 5 / (2 * np.sqrt(3) * eps * (c * c - 1) ** 1.5) / (2 * np.pi)) + 3
    for n in range(first, first + 6):
        for sg in (1, -1):
            s = -2 * np.pi * n + sg * np.pi / 3
            R = np.sqrt(c * c * s * s - A(s) ** 2)
            formula = 1 / R ** 2 + 2 * eps * R / (c * abs(s)) ** 3 * (1 + 2 * np.sin(s) * A(s) / c ** 2)
            val = E3(R)
            worst = max(worst, abs(val - formula) / abs(formula))
            signs.append(int(np.sign(val)))
    print("   signs at the 12 points with retarded times -2 pi n +- pi/3, n = %d,...,%d:" % (first, first + 5), " ".join("+" if s > 0 else "-" for s in signs))
    print("   largest relative difference with the formula of the paper: %.1e" % worst)
    lo, hi = 2 * np.pi * first * np.sqrt(c * c - 1), 2 * np.pi * (first + 6) * np.sqrt(c * c - 1)
    Rs = np.linspace(lo, hi, 3001)
    vals = np.array([E3(R) for R in Rs])
    print("   sign changes of the field for %.0f < R < %.0f, 6 periods: %d" % (lo, hi, int(np.sum(vals[1:] * vals[:-1] < 0))))


if __name__ == "__main__":
    one(); two(); three(); four(); five()
