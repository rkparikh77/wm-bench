"""Built-in models. Any object with predict_next(context_frames, action) -> frame can be benchmarked."""
from __future__ import annotations

import numpy as np

from .episodes import SYNTHETIC_PX_PER_RAD


class CopyLast:
    """Predicts that nothing changes."""

    def predict_next(self, context_frames, action):
        return context_frames[-1]


class BlurLast:
    """Predicts that nothing changes, and blurs the last frame (Gaussian, sigma in pixels). PSNR rewards blur, so
    this is the baseline to beat before a gain over CopyLast means anything. The default sigma of 2 px was picked
    on comma2k19 training drives at 160x120 (best PSNR at 1 s, close to best at 5 s), not on the held-out drives."""

    def __init__(self, sigma=2.0):
        r = int(3 * sigma + 0.5)
        self.r, self.k = r, np.exp(-0.5 * (np.arange(-r, r + 1) / max(sigma, 1e-9)) ** 2)
        self.k /= self.k.sum()

    def predict_next(self, context_frames, action):
        x = context_frames[-1].astype(np.float64)
        for ax in (0, 1):                                                # separable; edges repeat the border pixel
            pad = np.pad(x, [(self.r, self.r) if a == ax else (0, 0) for a in range(3)], mode="edge")
            x = sum(w * np.take(pad, np.arange(i, i + x.shape[ax]), axis=ax) for i, w in enumerate(self.k))
        return np.clip(np.round(x), 0, 255).astype(np.uint8)

    def predict_chunk(self, context_frames, actions):                    # blur once and hold it, not once per step
        return np.repeat(self.predict_next(context_frames, None)[None], len(actions), 0)


class LinearExtrapolation:
    """Continues the last per-pixel change: 2 * last - previous, clipped."""

    def predict_next(self, context_frames, action):
        last, prev = context_frames[-1].astype(np.int16), context_frames[-2].astype(np.int16)
        return np.clip(2 * last - prev, 0, 255).astype(np.uint8)


class SyntheticOracle:
    """The exact dynamics of synthetic_episodes, so its correct scores are known. With ignore_action=True it
    predicts a still scene whatever the action: a model that does not use its action input."""

    def __init__(self, ignore_action=False):
        self.ignore_action = ignore_action

    def predict_next(self, context_frames, action):
        px = 0 if self.ignore_action else int(round(action[2] * SYNTHETIC_PX_PER_RAD))
        return np.roll(context_frames[-1], -px, axis=1)
