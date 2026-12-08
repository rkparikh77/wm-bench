"""Two data checks behind README statements. Needs only numpy and the comma2k19 folder.

    python examples/baseline_checks.py --data ../ml-data/comma2k19/train

1. BlurLast's blur width was chosen on TRAINING drives: PSNR of a blurred last frame for several widths, on 64
   episodes from training drives (every 3rd training segment) and, for comparison only, on the held-out episodes.
2. How separate the held-out drives are: cars shared with training, and held-out drives that share a car and a
   calendar day with a training drive.
"""
import argparse
import glob
import os

import numpy as np

import wm_bench.episodes as E
from wm_bench import BlurLast, CopyLast, load_comma2k19, psnr, rollout

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
root = ap.parse_args().data
heldout = E.heldout_segments


def training_segments(root, holdout_every=8):
    held = set(heldout(root, holdout_every))
    return [d for d in sorted(glob.glob(os.path.join(root, "*"))) if d not in held and os.path.exists(os.path.join(d, "log.npz"))][::3]


for name, segments in (("training drives", training_segments), ("held-out drives (not used to choose)", heldout)):
    E.heldout_segments = segments                                        # load_comma2k19 draws its episodes from these
    eps = load_comma2k19(root, 64, 25)
    print(f"\n{name}: {len(eps)} episodes from {len({e.group for e in eps})} drives\n| sigma px | PSNR @1 | @5 | @25 |\n|---|---|---|---|")
    for sigma in (0, 1, 1.5, 2, 3, 4, 6):
        m = BlurLast(sigma) if sigma else CopyLast()
        p = np.mean([psnr(rollout(m, e.context, e.actions), e.future) for e in eps], 0)
        print(f"| {sigma} | {p[0]:.2f} | {p[4]:.2f} | {p[24]:.2f} |")
E.heldout_segments = heldout

drives = sorted({E.drive_id(d) for d in glob.glob(os.path.join(root, "*"))})
held = {E.drive_id(d) for d in heldout(root)}
car_day = lambda d: (d.split("_")[2], d.split("_")[3][:10])              # Chunk_N_<car id>_<date>--<time>
train_days = {car_day(d) for d in drives if d not in held}
print(f"\n{len(drives)} drives, {len(held)} held out. Cars in held-out drives: {len({car_day(d)[0] for d in held})}, "
      f"of which also in training: {len({car_day(d)[0] for d in held} & {c for c, _ in train_days})}. "
      f"Held-out drives sharing a car and a day with a training drive: {sum(car_day(d) in train_days for d in held)} of {len(held)}.")
