"""Statistics of the equilibria of N charges with sites uniform in the unit ball.

Magnitudes uniform in [1/2, 2]. Run as
    python3 stats.py signs      (independent fair signs)
    python3 stats.py plus       (charges of one sign)
optionally followed by the values of N among 4, 8, 16, 32. The
equilibria are found by realzeros.py. Each command takes about half
an hour.
"""
import sys, json, numpy as np, realzeros as rz


def ball(k, rng):
    g = rng.normal(size=(k, 3))
    return g / np.linalg.norm(g, axis=1, keepdims=True) * rng.uniform(size=(k, 1)) ** (1 / 3)


def run(n, trials, mode, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        a = ball(n, rng)
        m = rng.uniform(0.5, 2.0, size=n)
        e = np.ones(n) if mode == "plus" else rng.choice([-1.0, 1.0], size=n)
        q = e * m
        x, ind = rz.equilibria(a, q, rng, extra=1500)
        tot, p = q.sum(), (q[:, None] * a).sum(axis=0)
        d = np.linalg.norm(x[:, None] - a[None], axis=2)
        near = d.min(axis=1) if len(x) else np.zeros(0)
        rows.append(dict(count=len(x), ok=bool(ind.sum() == rz.expected_index(q)), plus=int((ind > 0).sum()),
                         minus=int((ind < 0).sum()), far=float(np.linalg.norm(x, axis=1).max()) if len(x) else 0.0,
                         outside=int((np.linalg.norm(x, axis=1) > 1).sum()), outside3=int((np.linalg.norm(x, axis=1) > 3).sum()),
                         pred=float(2 * np.linalg.norm(p) / abs(tot)) if tot != 0 else float("inf"),
                         near=float(np.median(near)) if len(x) else 0.0, mu=int((e > 0).sum())))
    return rows


if __name__ == "__main__":
    out = {}
    which = sys.argv[1]
    sizes = [int(v) for v in sys.argv[2:]] or [4, 8, 16, 32]
    for n, trials in [(k, {4: 400, 8: 240, 16: 160, 32: 80}[k]) for k in sizes]:
        for mode in (which,):
            rows = run(n, trials, mode, 100 + n)
            out[f"{n}-{mode}"] = rows
            c = np.array([r["count"] for r in rows]); ok = np.array([r["ok"] for r in rows])
            print(f"N = {n:2d}, {mode:5s}: {trials} configurations, index test passed {ok.mean():.3f}, "
                  f"mean number {c.mean():.3f} +- {c.std() / np.sqrt(trials):.3f}, over N - 1: {c.mean() / (n - 1):.3f}, "
                  f"P(exactly N - 1) = {np.mean(c == n - 1):.3f}, min {c.min()}, max {c.max()}, "
                  f"mean outside the ball {np.mean([r['outside'] for r in rows]):.3f}", flush=True)
            json.dump(out, open(f"stats-{which}-{sizes[0]}.json", "w"))
