"""How often does the 95% interval contain the true mean when episodes of one drive are correlated?

    python examples/bootstrap_coverage.py

Simulates the leaderboard's layout (64 episodes in 15 drives of 3 to 9 episodes) with a known mean of 0 and a
within-drive correlation `icc`, 2,000 times each, and counts how often bootstrap_ci covers 0 when it resamples
episodes and when it resamples drives. Needs only numpy; takes about a minute.
"""
import numpy as np

from wm_bench import bootstrap_ci

SIZES = [3] * 9 + [4] + [6] * 4 + [9]
g = np.repeat(np.arange(len(SIZES)), SIZES)
print("| within-drive correlation | coverage, resampling episodes | coverage, resampling drives | width ratio |\n|---|---|---|---|")
for icc in (0.0, 0.3, 0.6, 0.9):
    rng = np.random.default_rng(0)
    hit, width = np.zeros(2), np.zeros(2)
    for _ in range(2000):
        x = np.sqrt(icc) * rng.normal(size=len(SIZES))[g] + np.sqrt(1 - icc) * rng.normal(size=len(g))
        for j, c in enumerate((bootstrap_ci(x), bootstrap_ci(x, groups=g))):
            hit[j] += c["lo"] <= 0 <= c["hi"]
            width[j] += c["hi"] - c["lo"]
    print(f"| {icc} | {hit[0] / 2000:.3f} | {hit[1] / 2000:.3f} | {width[1] / width[0]:.2f} |")
