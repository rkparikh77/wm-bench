"""Built-in models. Any object with predict_next(context_frames, action) -> frame can be benchmarked."""
from __future__ import annotations

import numpy as np

from .episodes import SYNTHETIC_PX_PER_RAD


class CopyLast:
    """Predicts that nothing changes."""

    def predict_next(self, context_frames, action):
        return context_frames[-1]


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
