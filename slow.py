"""Equilibria of slowly moving charges, tested on exact fields.

Charges in uniform motion have the exact fields (c = 1)
    E = q (1 - b^2) R / (R.R - |b x R|^2)^(3/2),     B = b x E,
with R the vector from the present position and b the velocity. For
velocities b_i = beta u_i the script compares, as beta decreases,
  - the zero of the exact electric field with the Coulomb equilibrium,
  - its velocity with the weighted mean sum_i W_i b_i,
  - the magnetic field at the zero with sum_i b_i x E_i,
  - its displacement with the second order formula.
All the errors should be of order beta^2 relative to the leading terms.
"""
import numpy as np

rng = np.random.default_rng(12)


def exact(x, a, q, b):
    R = x[None] - a
    den = (np.sum(R * R, axis=1) - np.sum(np.cross(b, R) ** 2, axis=1)) ** 1.5
    Ei = (q * (1 - np.sum(b * b, axis=1)) / den)[:, None] * R
    return Ei.sum(axis=0), np.cross(b, Ei).sum(axis=0)


def coulomb_parts(x, a, q):
    R = x[None] - a
    r = np.linalg.norm(R, axis=1)
    Ei = (q / r ** 3)[:, None] * R
    Ji = (q / r ** 3)[:, None, None] * (np.eye(3)[None] - 3 * R[:, :, None] * R[:, None, :] / (r ** 2)[:, None, None])
    return Ei, Ji, R, r


def solve(fun, x, steps=60):
    for _ in range(steps):
        f = fun(x)
        J = np.empty((3, 3))
        h = 1e-6
        for k in range(3):
            e = np.zeros(3); e[k] = h
            J[:, k] = (fun(x + e) - fun(x - e)) / (2 * h)
        x = x - np.linalg.solve(J, f)
    return x


n = 4
a = rng.normal(size=(n, 3))
q = np.array([1.0, -0.7, 1.3, 0.8])
u = rng.normal(size=(n, 3))
# a Coulomb equilibrium, from the midpoint of the first 2 charges
x0 = solve(lambda x: coulomb_parts(x, a, q)[0].sum(axis=0), (a[0] + a[2]) / 2)
Ei, Ji, R, r = coulomb_parts(x0, a, q)
J = Ji.sum(axis=0)
print("Coulomb equilibrium at", np.round(x0, 4), "residual %.1e" % np.linalg.norm(Ei.sum(axis=0)),
      "determinant of the Jacobian %.3f" % np.linalg.det(J))
W = np.linalg.solve(J, Ji)                     # the matrices W_i
print("sum of the matrices W_i is the identity:", np.allclose(W.sum(axis=0), np.eye(3)))
print(" beta   shift/beta^2   shift vs formula   velocity error/beta^3   magnetic error/beta^3")
for beta in (0.2, 0.1, 0.05, 0.025):
    b = beta * u
    x1 = solve(lambda x: exact(x, a, q, b)[0], x0)
    # second order formula for the displacement
    sin2 = np.sum(np.cross(u, R) ** 2, axis=1) / (np.sum(u * u, axis=1) * r ** 2)
    corr = (np.sum(b * b, axis=1) * (1.5 * sin2 - 1))[:, None] * Ei
    pred = -np.linalg.solve(J, corr.sum(axis=0))
    # velocity of the exact zero, by moving the charges for a short time
    dt = 1e-4
    xp = solve(lambda x: exact(x, a + dt * b, q, b)[0], x1)
    xm = solve(lambda x: exact(x, a - dt * b, q, b)[0], x1)
    vel = (xp - xm) / (2 * dt)
    mean = np.einsum("iab,ib->a", W, b)
    Bex = exact(x1, a, q, b)[1]
    Bap = np.cross(b, Ei).sum(axis=0)
    print(f" {beta:5.3f}   {np.linalg.norm(x1 - x0) / beta ** 2:10.5f}   {np.linalg.norm(x1 - x0 - pred) / np.linalg.norm(pred):12.2e}"
          f"   {np.linalg.norm(vel - mean) / beta ** 3:18.4f}   {np.linalg.norm(Bex - Bap) / beta ** 3:18.4f}")
