"""Where the additional zeros go when the velocities tend to 0.

3 charges at generic real sites have the velocities lambda u_i (c = 1).
For lambda = 0.6 the 52 complex zeros of their exact field are found by
monodromy at complex sites and brought to the real sites. Then lambda
is decreased. 34 zeros stay at bounded distance and tend to the zeros
of the charges at rest, and the 18 others go to infinity, with
lambda^2 |x| converging, in directions X with X.X tending to 0.
"""
import numpy as np
import moving as mv

rng = np.random.default_rng(21)
n, d = 3, 3
q = np.array([1.0, 1.4, 0.8])                 # no signed sum vanishes
A = rng.normal(size=(n, 3))
U = rng.normal(size=(n, 3))
U *= (np.array([1.0, 0.8, 0.6]) / np.linalg.norm(U, axis=1))[:, None]


def forms(lam):
    return np.array([mv.metric(lam * u) for u in U])


def mu(lam):
    return q * (1 - lam ** 2 * np.sum(U * U, axis=1))


lam = 0.6
for attempt in range(6):
    a, X = mv.fiber(mu(lam), forms(lam), rng, patience=15, want=mv.degree(n))
    if len(X) == 2 * mv.degree(n):
        break
c = a + 0.5 * (A - a) + 0.3j * rng.normal(size=a.shape)
Y, st1 = mv.track(X, a, c, mu(lam), forms(lam))
Y, st2 = mv.track(Y[st1 == 0], c, A.astype(complex), mu(lam), forms(lam))
Y, err = mv.newton(Y[st2 == 0], A[None].astype(complex), mu(lam), forms(lam))
Y = mv.distinct(Y[err < 1e-9])
print(f"lambda = {lam}: {len(X) // 2} zeros at complex sites, {len(Y) // 2} at the real sites")


def report(Y, lam):
    R = np.sort(np.linalg.norm(Y[:, :3], axis=1))[::2]
    print(f"lambda = {lam:.4f}: {len(R)} zeros, the 34 nearest within distance {R[33]:.2f}, "
          f"the 18 others with lambda^2 |x| from {lam ** 2 * R[34]:.3f} to {lam ** 2 * R[-1]:.3f}", flush=True)


report(Y, lam)
for target in (0.4, 0.2, 0.1, 0.05, 0.025):
    while lam > target * (1 + 1e-12):
        new = max(target, lam * 0.985)
        Z, err = mv.newton(Y, A[None].astype(complex), mu(new), forms(new), steps=8)
        assert (err < 1e-10 * (1 + np.abs(Z).max(axis=1))).all() and len(mv.distinct(Z)) == len(Y)
        Y, lam = Z, new
    report(Y, lam)
R = np.linalg.norm(Y[:, :3], axis=1)
order = np.argsort(R)
far = Y[order[-36:], :3]
Xh = far / np.linalg.norm(far, axis=1, keepdims=True)
print(f"far zeros: largest |X.X| at unit norm {np.abs(np.sum(Xh * Xh, axis=1)).max():.1e}, "
      f"smallest norm of the imaginary part of X {np.linalg.norm(Xh.imag, axis=1).min():.3f}")
# the near zeros against the zeros of the charges at rest
near = Y[order[:68]]
S, err = mv.newton(near, A[None].astype(complex), q, forms(0.0), steps=8)
print(f"near zeros: {len(mv.distinct(S)) // 2} distinct zeros of the charges at rest reached by Newton's method, "
      f"largest displacement {np.abs(S - near).max():.1e}")
