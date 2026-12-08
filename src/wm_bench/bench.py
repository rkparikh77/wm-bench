"""The benchmark: roll a model out on episodes and report a metric profile with bootstrap confidence intervals.

Every metric is an array over the horizon (step 1 ... K), never one number, and there is no composite score.
"""
from __future__ import annotations

import numpy as np

from .models import BlurLast, CopyLast, LinearExtrapolation

PSNR_CAP = 100.0                    # dB given to identical frames, so paired differences stay finite


def psnr(a, b):
    """PSNR in dB between uint8 images, per frame: [..., H, W, 3] -> [...]. Identical frames get PSNR_CAP."""
    mse = (((np.asarray(a, np.float64) - np.asarray(b, np.float64)) / 255) ** 2).mean((-1, -2, -3))
    return 10 * np.log10(1 / np.maximum(mse, 10 ** (-PSNR_CAP / 10)))


def apparent_turn(frame, ref, max_shift=None):
    """How many pixels the scene in `frame` sits to the LEFT of the scene in `ref`: positive = `frame` looks
    like a right turn from `ref`. Least-squares match of column-mean brightness profiles over integer shifts
    (a dot product would instead reward sliding toward the bright side of any gradient). Ties go to the
    smallest shift, so identical frames give 0. Saturates at max_shift (default: a quarter of the width)."""
    m = max_shift or frame.shape[1] // 4
    pa, pb = ref.mean((0, 2)), frame.mean((0, 2))
    pa, pb = pa - pa.mean(), pb - pb.mean()
    shifts = sorted(range(-m, m + 1), key=abs)
    return shifts[int(np.argmin([((pa[m:-m] - np.roll(pb, s)[m:-m]) ** 2).mean() for s in shifts]))]


def bootstrap_ci(x, n_boot=1000, seed=0, level=0.95, groups=None):
    """Mean over episodes (axis 0) with a percentile-bootstrap confidence interval, per remaining column.
    groups: one id per episode (the drive). Episodes of one drive are correlated, so whole drives are resampled
    and each resample is pooled (sum over its episodes / number of its episodes). With no ids, or fewer than two
    distinct ones, episodes are resampled. With few drives the interval is still somewhat narrow: about 91%
    coverage for a nominal 95% at 15 drives (see the README)."""
    x = np.asarray(x, np.float64)
    g = np.arange(len(x)) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    if g.max() < 1:
        g = np.arange(len(x))
    sums = np.zeros((g.max() + 1, *x.shape[1:]))
    np.add.at(sums, g, x)
    idx = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    means = sums[idx].sum(1) / np.bincount(g)[idx].sum(1).reshape(-1, *[1] * (x.ndim - 1))
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return {"mean": x.mean(0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def rollout(model, context, actions):
    """K predicted frames for K actions: model.predict_chunk if it exists, else predict_next on its own output."""
    actions = np.asarray(actions, np.float64)
    if hasattr(model, "predict_chunk"):
        out = np.asarray(model.predict_chunk(context, actions))
    else:
        ctx, out = context, []
        for a in actions:
            out.append(np.asarray(model.predict_next(ctx, a)))
            ctx = np.concatenate([ctx[1:], out[-1][None]])
        out = np.stack(out)
    want = (len(actions), *context.shape[1:])
    if out.shape != want or out.dtype != np.uint8:
        raise ValueError(f"model returned {out.dtype} {out.shape}; expected uint8 {want}")
    return out


def turn_calibration(episodes, steps=10):
    """Apparent turn of real future[k] against the last context frame, regressed on the logged cumulative yaw
    (slope in pixels per radian, and correlation). Reported for transparency only: on real video the whole
    scene changes between frames, so this is too noisy to validate the yaw sign or to calibrate the sweep."""
    steps = min(steps, len(episodes[0].future))
    yaw = np.concatenate([np.cumsum(e.actions[:steps, 2]) for e in episodes])
    turn = np.array([apparent_turn(e.future[k], e.context[-1]) for e in episodes for k in range(steps)], float)
    return {"steps": steps, "turn_px_per_rad": float((yaw * turn).sum() / max((yaw ** 2).sum(), 1e-12)),
            "correlation": float(np.corrcoef(yaw, turn)[0, 1]) if yaw.std() and turn.std() else 0.0}


def run(model, episodes, sweep_yaws=(-0.02, -0.01, 0.0, 0.01, 0.02), sweep_steps=10, n_boot=1000, seed=0):
    """Benchmark `model` on `episodes`; returns a JSON-serialisable dict. Each entry holds per-horizon lists
    `mean`, `lo`, `hi` (95% bootstrap interval; drives are resampled when episodes carry a `group`, see
    `bootstrap_unit`). `seed` fixes the bootstrap and the choice of shuffled actions, not the model's sampling.

    fidelity.psnr            PSNR of the rollout with the real actions against the real future frames.
    skill.<baseline>         PSNR of the model minus PSNR of the baseline, paired per episode.
    action_gap.shuffled      PSNR with the real actions minus PSNR with another episode's whole action sequence
                             (from another drive when drive ids allow it; see per_episode.shuffled_partner).
    action_gap.zeroed        PSNR with the real actions minus PSNR with all-zero actions ("standing still").
    per_episode              group, shuffled_partner and the PSNR arrays [episode][step] behind the numbers above.
    sweep                    same context, constant yaw per step swept over sweep_yaws (forward speed as logged,
                             sideways motion from constant curvature). apparent_turn of each rollout against the
                             yaw = 0 rollout: turn_px[yaw], turn_px_per_rad (least-squares slope per radian of
                             cumulative commanded yaw; in units of the apparent_turn estimator, which is exact
                             for a pure sideways shift but not calibrated on real images, so it is kept here
                             and left out of the Markdown table), ordering_accuracy (share of yaw pairs whose apparent turns
                             are strictly in the commanded order), strictly_monotonic (share of episodes with
                             every pair in order) and sensitivity (mean absolute pixel difference, 0-255,
                             between the two extreme yaws; 0 = the action is ignored).
    """
    n, K = len(episodes), len(episodes[0].future)
    yaws = np.array(sorted(sweep_yaws), float)
    if n < 2 or any(len(e.future) != K for e in episodes):
        raise ValueError("need at least 2 episodes, all with the same horizon")
    if 0.0 not in yaws or len(yaws) < 3:
        raise ValueError("sweep_yaws must contain 0 and at least two other values")
    S = min(sweep_steps, K)
    groups = [e.group for e in episodes]
    rng = np.random.default_rng(seed)
    gid = np.unique(groups, return_inverse=True)[1]
    by_drive = 2 <= gid.max() + 1 and 2 * np.bincount(gid).max() <= n   # can every episode get a partner from another drive?
    if not by_drive:
        gid = np.arange(n)
    order = np.lexsort((rng.random(n), rng.permutation(gid.max() + 1)[gid]))    # random order, each drive's episodes adjacent
    partner = np.empty(n, int)
    partner[order] = np.roll(order, np.bincount(gid).max())             # shift by the largest drive: never your own drive
    base = {"copy_last": CopyLast(), "blur_last": BlurLast(), "linear_extrapolation": LinearExtrapolation()}
    P = {k: np.zeros((n, K)) for k in ("model", "shuffled", "zeroed", *base)}
    turn, sens = np.zeros((n, len(yaws), S)), np.zeros((n, S))
    for i, e in enumerate(episodes):
        P["model"][i] = psnr(rollout(model, e.context, e.actions), e.future)
        P["shuffled"][i] = psnr(rollout(model, e.context, episodes[partner[i]].actions), e.future)
        P["zeroed"][i] = psnr(rollout(model, e.context, np.zeros_like(e.actions)), e.future)
        for name, b in base.items():
            P[name][i] = psnr(rollout(b, e.context, e.actions), e.future)
        fwd = e.actions[0, 0]
        frames = [rollout(model, e.context, np.tile([fwd, y * fwd / 2, y], (S, 1))) for y in yaws]
        ref = frames[int(np.argmin(np.abs(yaws)))]
        turn[i] = [[apparent_turn(f[k], ref[k]) for k in range(S)] for f in frames]
        sens[i] = np.abs(frames[-1].astype(np.int16) - frames[0]).mean((1, 2, 3))
    ci = lambda x: bootstrap_ci(x, n_boot, seed, groups=groups)
    dy = yaws - yaws.mean()
    slope = np.einsum("y,nyk->nk", dy, turn - turn.mean(1, keepdims=True)) / (dy ** 2).sum() / np.arange(1, S + 1)
    a, b = np.triu_indices(len(yaws), 1)
    ordered = turn[:, b] > turn[:, a]                                   # [n, pairs, S]; a tie counts as out of order
    return {
        "n_episodes": n, "n_groups": len({e.group for e in episodes}), "horizon": K, "seed": seed, "n_boot": n_boot,
        "ci_level": 0.95, "bootstrap_unit": "drive" if len(set(groups)) > 1 else "episode",
        "fidelity": {"psnr": ci(P["model"])},
        "baselines": {b_: {"psnr": ci(P[b_])} for b_ in base},
        "skill": {b_: ci(P["model"] - P[b_]) for b_ in base},
        "action_gap": {g: ci(P["model"] - P[g]) for g in ("shuffled", "zeroed")},
        "sweep": {"yaws": yaws.tolist(), "steps": S,
                  "turn_px": {f"{y:g}": ci(turn[:, j]) for j, y in enumerate(yaws)},
                  "turn_px_per_rad": ci(slope), "ordering_accuracy": ci(ordered.mean(1)),
                  "strictly_monotonic": ci(ordered.all(1)), "sensitivity": ci(sens)},
        "per_episode": {"group": groups, "shuffled_partner": partner.tolist(), "shuffled_from_another_drive": bool(by_drive),
                        "psnr": {k: v.tolist() for k, v in P.items()}},
    }


def to_markdown(results, horizons=None):
    """Two Markdown tables (fidelity, action use) with one row per model. results: {model name: run() dict}."""
    first = next(iter(results.values()))
    K, S = first["horizon"], first["sweep"]["steps"]
    hs = [h for h in (horizons or sorted({1, min(5, K), K}))]
    cell = lambda c, h, f=".2f": f"{c['mean'][h - 1]:{f}} [{c['lo'][h - 1]:{f}}, {c['hi'][h - 1]:{f}}]"
    L = [f"Mean [95% bootstrap interval, resampling {first['bootstrap_unit']}s] over {first['n_episodes']} episodes "
         f"from {first['n_groups']} drives. Horizon in model steps.", "",
         "| model | " + " | ".join(f"PSNR dB @{h}" for h in hs) + " | " + " | ".join(f"vs copy-last dB @{h}" for h in hs)
         + " | " + " | ".join(f"vs blur-last dB @{h}" for h in hs) + " |",
         "|---|" + "---|" * (3 * len(hs))]
    for name, r in results.items():
        L.append(f"| {name} | " + " | ".join(cell(r["fidelity"]["psnr"], h) for h in hs) + " | "
                 + " | ".join(cell(r["skill"][b], h, "+.2f") for b in ("copy_last", "blur_last") for h in hs) + " |")
    L += ["", f"| model | action gap, shuffled dB @{K} | action gap, zeroed dB @{K} | sweep sensitivity @{S} | "
              f"ordering accuracy @{S} | strictly monotonic @{S} |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        g, s = r["action_gap"], r["sweep"]
        L.append(f"| {name} | {cell(g['shuffled'], K, '+.2f')} | {cell(g['zeroed'], K, '+.2f')} | {cell(s['sensitivity'], S)} | "
                 f"{cell(s['ordering_accuracy'], S)} | {cell(s['strictly_monotonic'], S)} |")
    return "\n".join(L) + "\n"
