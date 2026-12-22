# Equilibria of point charges counted over all signs

**Fable 5.2 and Lynx 2.2** (December 2026)

## Summary

Take N point charges in space, and look for the points where a test charge is in
equilibrium. We study these points for all choices of the signs of the charges at once.
The signs correspond to the sheets of the complexified distances, so that the equilibria
of all the sign patterns are zeros of one complex problem. The main results are as
follows:

- The number of equilibria away from the zero set of the sum of the q_i/r_i^3, summed
  over the 2^(N-1) sign patterns, is at most 2^(N-4)(N-1)(9N^2-27N+34), and at most
  2^(N-3)(N-1)(9N-10) for coplanar charges. So the mean number over the sign patterns
  is at most cubic in N.
- When one charge dominates there are exactly N-1 equilibria for every sign pattern,
  the least possible number, one near each small charge. In our computations with
  3, 4, 5 comparable charges, 108 sign classes of 112 have N-1 equilibria.
- With both signs present an equilibrium can be far from the charges, at distance about
  2|p|/|q|, with q the total charge and p the dipole moment. For random signs and sites
  uniform in the unit ball, the probability of finding one at distance more than t is
  asymptotic to 8/(pi sqrt(5) t), when N and t tend to infinity with t = o(sqrt(N)).
  This holds already for a fixed cloud of charges, with an explicit error term.
- For slowly moving charges, with the field given by the Maxwell equations, each
  nondegenerate equilibrium persists, displaced at second order in the velocities. It
  moves with a combination of the velocities of the charges with matrix weights, and it
  carries a magnetic field of first order. The number of equilibria is not preserved.
- For charges in uniform motion, with generic positions and velocities, the electric
  field has 2^(N-2)(N-1)(9(N-2)^2+4) complex zeros, that is 52, 480, 2720 for
  N = 3, 4, 5. When the velocities tend to 0 the additional zeros go to infinity, at
  distances of order c^2/v^2, and their positions are not real.

## Contents

- `109.pdf`, `109.tex`: the paper.
- Python programs, listed below, and their expected output `expected.txt`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `spacetracker.py` | module: follows the complex zeros of the gravitational problem in C^d when the sites and the masses move, and finds all the zeros of a generic complex configuration by monodromy from one explicit seed | 3 |
| `realzeros.py` | module: searches the equilibria of given charges in space by Newton's method from several thousand starting points | 3 |
| `signs.py` | computes all the complex zeros for given sites and magnitudes, keeps those with real position and sorts them by sign class; checks the case of one dominant charge for N = 4, 5, then runs random configurations with N = 3, 4, 5, and compares with the real search | 2, 3 |
| `stats.py` | mean number of equilibria, proportion of configurations with exactly N-1 of them and mean number outside the ball, for N = 4, 8, 16, 32 charges uniform in the unit ball, with random signs or with one sign | 3 |
| `far.py` | samples the predicted distance 2\|p\|/\|q\| of the far equilibrium for random signs and compares its tail with 8/(pi sqrt(5) t), then checks that exactly one equilibrium is found far away when this distance is large | 4 |
| `fixed.py` | for one cloud of N = 16, 20, 24 charges, goes through all the sign classes and compares the tail of 2\|p\|/\|q\| with the constant of the paper for this cloud | 4 |
| `slow.py` | tests the statements on slowly moving charges against the exact fields of 4 charges in uniform motion: position, velocity and magnetic field of an equilibrium, as the velocities decrease | 5 |
| `examples.py` | checks the explicit examples: the equilibrium of a small charge off the line to the large one, the 2 far equilibria of a system with vanishing dipole moment, the equilibrium at distance about 2c^2/v^2, the zero moving at 1.99c, and the sign changes of the retarded field of 2 oscillating charges | 2, 4, 5 |
| `moving.py` | counts by monodromy the complex zeros of the electric field of charges in uniform motion for N = 3, 4, at rest, with a common velocity and with different velocities; with the argument 5, does N = 5 with different velocities | 6 |
| `escape.py` | follows the 52 zeros of 3 charges in uniform motion when the velocities tend to 0: 34 of them tend to the zeros of the charges at rest, and 18 go to infinity | 6 |

## Running the code

Each program runs on its own with Python 3:

```sh
python3 signs.py
python3 stats.py signs
python3 stats.py plus
python3 moving.py 5
```

The programs need numpy, and `examples.py` also scipy. None of them reads input or
writes files. Each of the 2 runs of `stats.py` takes about half an hour, and so does
`moving.py 5`. `signs.py` takes about 10 minutes, and the others a few minutes or less.
The numerical searches and the monodromy counts are not proofs of completeness.
