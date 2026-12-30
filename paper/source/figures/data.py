"""Numbers for Figure 2. One process, a few seconds.
a, b: worst-case excess error of the better of the two rules of Appendix A.4 (fixed boundary, clipped mean) in the family P(Y=1|x) = 1/2 + x/4 + theta + mu 1{|x|>delta},
       with the same range |theta|, |mu| <= T for all three delta (T = 0.02/8, allowed by delta/8 for each of them)
c   : Pr(1/lambda > x) for lambda = mean of K squared offsets, each offset uniform on (0, 0.35), with the leading term of the theory"""
import math
from pathlib import Path
import numpy as np
D = Path(__file__).parent; g = np.random.default_rng(20261230); REPS = 4000; T = 0.02 / 8
def risk(n, delta):
    worst = 0.0
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        th = f * T; N = g.binomial(n, delta, REPS); noise = np.zeros(REPS)
        small = (N > 0) & (N <= 400)
        for k in np.flatnonzero(small):
            p = 0.5 + g.uniform(-delta, delta, N[k]) / 4 + th; noise[k] = np.sum((g.random(N[k]) < p) - p)
        big = N > 400; v = 0.25 - (delta**2 / 48 + th**2); noise[big] = g.normal(0, 1, big.sum()) * np.sqrt(N[big] * v)
        est = np.clip((th * N + noise) / (N + 1), -T, T); worst = max(worst, float(np.mean(2 * (est - th) ** 2)))
    return worst
rows = []
for delta in (0.5, 0.1, 0.02):
    L = []
    for e in np.arange(3, 9 + 1e-9, 0.2):
        n = int(round(10**e)); r = min(risk(n, delta), 2 * T**2); up = min(2 * T**2, 1 / (2 * n * delta))
        assert r <= up * 1.06, (n, delta, r, up); L.append((n, n * delta, r, 1 / (2 * n * delta)))
    (D / f"risk_{str(delta).replace('.', '')}.dat").write_text("n count risk line\n" + "\n".join(" ".join(f"{x:.6g}" for x in l) for l in L) + "\n"); rows.append((delta, L[0], L[-1]))
    far = [l[2] * l[1] for l in L if l[1] * T**2 > 4]; print(f"delta {delta}: plateau {L[0][2]:.3g} (theory {2*T**2:.3g}); error x n x delta where it falls: {min(far):.3f} to {max(far):.3f}")
for K in (1, 2, 3):
    lam = np.mean(g.uniform(0, 0.35, (300000, K)) ** 2, axis=1); inv = np.sort(1 / lam)[::-1]
    C = (1 / 0.35) ** K * math.pi ** (K / 2) / math.gamma(K / 2 + 1) / 2**K * K ** (K / 2)
    xs = np.logspace(1, 7, 49); S = np.array([(inv > x).mean() for x in xs]); keep = S * 300000 >= 20
    (D / f"tail_{K}.dat").write_text("x share theory\n" + "\n".join(f"{x:.6g} {s:.6g} {C * x ** (-K / 2):.6g}" for x, s, k in zip(xs, S, keep) if k) + "\n")
    m = 15000; sl = np.polyfit(np.log(inv[:m]), np.log(np.arange(1, m + 1) / 300000), 1)[0]; print(f"K {K}: exponent {-sl:.3f} (theory {K / 2}); share at the last point {S[keep][-1]:.2g}")
d2 = g.uniform(0, 0.35, 300000) ** 2; xs = np.logspace(0, 7, 57)
for name, lam in (("before", d2), ("after", 0.95 * d2 + 0.05 * 0.25)):   # remedy: 5 % of the examples from a source with 0.25
    S = np.array([(1 / lam > x).mean() for x in xs]); k = S * 300000 >= 20
    (D / f"remedy_{name}.dat").write_text("x share\n" + "\n".join(f"{x:.6g} {s:.6g}" for x, s in zip(xs[k], S[k])) + "\n"); print(name, "largest inverse information", f"{(1 / lam).max():.4g}")
