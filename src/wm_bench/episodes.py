"""Episodes: real context frames, real future frames and the real actions between them."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np

SYNTHETIC_PX_PER_RAD = 100          # in the synthetic world, 0.01 rad of yaw moves the scene exactly 1 pixel


@dataclass
class Episode:
    context: np.ndarray             # uint8 [T, H, W, 3], oldest first, one model step apart
    future: np.ndarray              # uint8 [K, H, W, 3], the K real frames that follow
    actions: np.ndarray             # float [K, 3]: (forward m, right m, yaw rad; positive yaw = right turn).
    group: str = ""                 # actions[k] is the motion from the frame before future[k] to future[k]. group = drive id


def synthetic_episodes(n=16, horizon=10, context=4, height=32, width=96, seed=0):
    """A random texture that slides sideways with the yaw: a right turn of 0.01 rad moves the scene 1 px left.
    The scene wraps around, so SyntheticOracle predicts it exactly. Needs no data; used by the tests."""
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(n):
        scene = np.repeat(rng.integers(0, 256, (height, width // 4, 3), dtype=np.uint8), 4, axis=1)
        yaw = rng.integers(-2, 3, context - 1 + horizon) * 0.01
        px = np.concatenate([[0], np.cumsum(np.round(yaw * SYNTHETIC_PX_PER_RAD).astype(int))])
        frames = np.stack([np.roll(scene, -p, axis=1) for p in px])
        act = np.stack([np.ones(horizon), np.zeros(horizon), yaw[context - 1:]], 1)
        eps.append(Episode(frames[:context], frames[context:], act, f"synthetic_{i}"))
    return eps


def ego_motion(pos, ori, i, j):
    """Motion of the car from log index i to j, in the car's frame at i: (forward m, right m, yaw rad).
    pos: [N, 3] position in a world frame (comma2k19: ECEF). ori: [N, 4] quaternions [w, x, y, z] rotating
    device vectors (x forward, y right, z down) into that frame."""
    q = ori / np.linalg.norm(ori, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    d = np.einsum("nji,nj->ni", R[i], pos[j] - pos[i])                 # R_i^T (p_j - p_i)
    rel = np.einsum("nji,njk->nik", R[i], R[j])                        # R_i^T R_j
    return np.stack([d[:, 0], d[:, 1], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])], -1)


def drive_id(seg_dir):
    return os.path.basename(os.path.normpath(seg_dir)).rsplit("_", 1)[0]     # segment folder name minus the segment number


def heldout_segments(root, holdout_every=8):
    """Segment folders of every `holdout_every`-th drive (sorted by drive id). Segments of one drive are
    consecutive minutes, so the split is by drive. This is the split mini-autopilot trains with; a model
    trained with another split has seen some of these drives."""
    segs = [d for d in sorted(glob.glob(os.path.join(root, "*")))
            if os.path.exists(os.path.join(d, "frames.npy")) and os.path.exists(os.path.join(d, "log.npz"))]
    if not segs:
        raise FileNotFoundError(f"no <segment>/frames.npy + log.npz folders under {root}")
    val = set(sorted({drive_id(d) for d in segs})[::holdout_every])
    return [d for d in segs if drive_id(d) in val]


def load_comma2k19(root, n_episodes=64, horizon=25, context=4, step=2, holdout_every=8, seed=0):
    """Episodes from held-out drives of a folder of <segment>/frames.npy (uint8 [N, H, W, 3]) and log.npz
    (`pos`, `ori` per original video frame, `stride` = original frames per saved frame). `step` is the model
    step in saved frames (2 = 0.2 s at 10 fps). Starts are spread evenly over the held-out segments."""
    segs = heldout_segments(root, holdout_every)
    rng = np.random.default_rng(seed)
    per_seg = -(-n_episodes // len(segs))
    eps = []
    for s in rng.permutation(len(segs)):
        fr = np.load(os.path.join(segs[s], "frames.npy"), mmap_mode="r")
        log = np.load(os.path.join(segs[s], "log.npz"))
        stride, pos, ori = int(log["stride"]), log["pos"], log["ori"]
        n = min(len(fr), (len(pos) - 1) // stride + 1)                     # frames that have a pose
        first, last = (context - 1) * step, n - 1 - horizon * step        # start = index of the last context frame
        if last < first:
            continue
        for t in rng.choice(np.arange(first, last + 1), min(per_seg, last - first + 1), replace=False):
            k = t + step * np.arange(horizon)
            act = ego_motion(pos, ori, k * stride, (k + step) * stride)
            if np.isnan(act).any():
                continue
            eps.append(Episode(np.array(fr[t - (context - 1) * step:t + 1:step]), np.array(fr[t + step:t + horizon * step + 1:step]),
                               act, drive_id(segs[s])))
    if len(eps) < n_episodes:
        raise ValueError(f"only {len(eps)} episodes of {horizon} steps fit in {len(segs)} held-out segments")
    return eps[:n_episodes]
