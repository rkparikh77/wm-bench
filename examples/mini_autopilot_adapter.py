"""First leaderboard entry: the mini-autopilot flow-matching world model on held-out comma2k19 drives.

    python examples/mini_autopilot_adapter.py --repo ../mini-autopilot --data ../ml-data/comma2k19/train

Needs torch and diffusers, the mini-autopilot repo (https://github.com/rkparikh77/mini-autopilot) with its
checkpoint ckpt/worldmodel.pt, and the data folder it prepares. The model works on TAESD latents (4 frames of
context, 0.2 s per step); this adapter encodes the context frames, rolls the model out in latent space and
decodes back to pixels, so the benchmark only ever sees uint8 frames. Writes results/mini_autopilot.{json,md}.

Besides the standard tables it separates the model's error from the autoencoder's (CopyLast sent through the
same autoencoder, the autoencoder's own round trip, and mini-autopilot's decoded-target protocol on the same
episodes) and repeats the run for several sampling seeds.
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))                    # run from a checkout without installing

from wm_bench import BlurLast, CopyLast, LinearExtrapolation, bootstrap_ci, load_comma2k19, psnr, run, to_markdown, turn_calibration
from wm_bench.episodes import drive_id, ego_motion, heldout_segments


class MiniAutopilotWorldModel:
    def __init__(self, repo, seed=0):
        sys.path.insert(0, repo)
        import worldmodel as wm                                         # mini-autopilot/worldmodel.py
        from diffusers import AutoencoderTiny
        self.wm, self.seed, self.dev = wm, seed, wm.dev
        self.model, self.a_mean, self.a_std = wm.load_model(os.path.join(repo, "ckpt", "worldmodel.pt"))
        self.ae = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(self.dev).eval()

    @torch.no_grad()
    def encode(self, frames):                                           # uint8 [N, H, W, 3] -> latents [N, 4, 15, 20]
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        return self.ae.encode(x).latents

    @torch.no_grad()
    def decode(self, z):                                                # latents -> uint8 [N, H, W, 3]
        x = self.ae.decode(z.float()).sample.clamp(-1, 1)
        return ((x + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()

    def round_trip(self, frames):
        return self.decode(self.encode(frames))

    def predict_chunk(self, context_frames, actions):
        assert len(context_frames) == self.wm.CTX, f"this model needs {self.wm.CTX} context frames"
        # Sampling noise depends on the context and the sampling seed only: every rollout from one context (real,
        # shuffled, zeroed and swept actions) shares its noise, so paired differences come from the action alone,
        # and different episodes get different noise.
        s = (zlib.crc32(np.ascontiguousarray(context_frames).tobytes()) + 1_000_003 * self.seed) % 2 ** 31
        torch.manual_seed(s)                                            # the model's context noise uses the global generator
        a = (torch.tensor(np.asarray(actions), dtype=torch.float32, device=self.dev) - self.a_mean) / self.a_std
        return self.decode(self.wm.dream(self.model, self.encode(context_frames)[None], a[None], seed=s)[0])

    def predict_next(self, context_frames, action):
        return self.predict_chunk(context_frames, np.asarray(action)[None])[0]


class CopyLastThroughAutoencoder:
    """CopyLast with the model's handicap: the last frame after one autoencoder round trip, held for every step."""

    def __init__(self, wm_model):
        self.m = wm_model

    def predict_chunk(self, context_frames, actions):
        return np.repeat(self.m.round_trip(context_frames[-1:]), len(actions), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "..", "mini-autopilot"))
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "ml-data", "comma2k19", "train"))
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds; the tables use the first")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    model = MiniAutopilotWorldModel(repo, a.seeds[0])
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    # the benchmark's held-out drives must be the ones mini-autopilot's split() holds out of this folder
    segs = [d for d in sorted(glob.glob(os.path.join(a.data, "*"))) if os.path.exists(os.path.join(d, "latents.npy"))]
    train, theirs = model.wm.split(segs)
    assert [os.path.basename(d) for d in heldout_segments(a.data)] == [os.path.basename(d) for d in theirs]
    eps = load_comma2k19(a.data, a.episodes, a.horizon, context=model.wm.CTX, step=model.wm.STEP)
    groups = [e.group for e in eps]
    assert not set(groups) & {drive_id(d) for d in train}, "an episode comes from a training drive"
    # and its actions must be the actions the model was trained on (mini-autopilot's actions.npy)
    for d in theirs[:3]:
        ref, log = np.load(os.path.join(d, "actions.npy")), np.load(os.path.join(d, "log.npz"))
        i = np.arange(len(ref))[~np.isnan(ref).any(1)] * int(log["stride"])
        mine = ego_motion(log["pos"], log["ori"], i, i + model.wm.STEP * int(log["stride"]))
        assert np.allclose(mine, ref[i // int(log["stride"])], atol=1e-4), "actions do not match mini-autopilot's"
    e0 = eps[0]
    assert np.array_equal(model.predict_chunk(e0.context, e0.actions[:3]), model.predict_chunk(e0.context, e0.actions[:3])), \
        "sampling is not repeatable on this device, so paired action comparisons would not share their noise"

    by_seed, minutes = {}, 0.0
    for s in a.seeds:
        model.seed, t0 = s, time.time()
        by_seed[s] = run(model, eps)
        minutes = minutes or (time.time() - t0) / 60
    model.seed = a.seeds[0]
    name = "mini-autopilot world model"
    results = {name: by_seed[a.seeds[0]], "CopyLast": run(CopyLast(), eps),
               "CopyLast through TAESD": run(CopyLastThroughAutoencoder(model), eps),
               "BlurLast (2 px)": run(BlurLast(), eps), "LinearExtrapolation": run(LinearExtrapolation(), eps)}
    say(to_markdown(results))

    # ---- model error versus autoencoder error, same episodes, first sampling seed ----
    pe = lambda r: np.array(r["per_episode"]["psnr"]["model"])
    P, C, CA = pe(results[name]), pe(results["CopyLast"]), pe(results["CopyLast through TAESD"])
    ceiling, lat_model, lat_copy = [], [], []
    for i, e in enumerate(eps):
        target = model.round_trip(e.future)                              # what mini-autopilot's own evaluation scores against
        roll = model.predict_chunk(e.context, e.actions)
        assert np.allclose(psnr(roll, e.future), P[i]), "rollout differs from the benchmarked one"
        ceiling.append(psnr(target, e.future))
        lat_model.append(psnr(roll, target))
        lat_copy.append(psnr(np.repeat(model.round_trip(e.context[-1:]), len(target), 0), target))
    ceiling, lat_model, lat_copy = map(np.array, (ceiling, lat_model, lat_copy))
    ci = lambda x: bootstrap_ci(x, groups=groups)
    K = a.horizon
    hs = sorted({1, min(5, K), K})
    cells = lambda c, f=".2f": " | ".join(f"{c['mean'][h - 1]:{f}} [{c['lo'][h - 1]:{f}}, {c['hi'][h - 1]:{f}}]" for h in hs)
    split_rows = {
        "TAESD round trip of the real future, against real pixels (what a perfect latent predictor would score)": (ci(ceiling), ".2f"),
        "model, against real pixels": (ci(P), ".2f"),
        "CopyLast, against real pixels": (ci(C), ".2f"),
        "CopyLast through TAESD, against real pixels": (ci(CA), ".2f"),
        "model minus CopyLast (wm-bench headline)": (ci(P - C), "+.2f"),
        "model minus CopyLast through TAESD, against real pixels": (ci(P - CA), "+.2f"),
        "mini-autopilot protocol: model, against the TAESD-decoded future": (ci(lat_model), ".2f"),
        "mini-autopilot protocol: decoded CopyLast, against the TAESD-decoded future": (ci(lat_copy), ".2f"),
        "mini-autopilot protocol: model minus decoded CopyLast": (ci(lat_model - lat_copy), "+.2f"),
    }
    say("Model error versus autoencoder error (PSNR dB, same episodes, sampling seed %d)\n" % a.seeds[0])
    say("| quantity | " + " | ".join(f"@{h}" for h in hs) + " |\n|---|" + "---|" * len(hs))
    for k, (c, f) in split_rows.items():
        say(f"| {k} | {cells(c, f)} |")

    # ---- sampling seeds ----
    S = by_seed[a.seeds[0]]["sweep"]["steps"]
    cols = {"PSNR @1": lambda r: r["fidelity"]["psnr"]["mean"][0], f"PSNR @{K}": lambda r: r["fidelity"]["psnr"]["mean"][-1],
            "vs copy-last @1": lambda r: r["skill"]["copy_last"]["mean"][0],
            f"vs copy-last @{hs[1]}": lambda r: r["skill"]["copy_last"]["mean"][hs[1] - 1],
            f"vs copy-last @{K}": lambda r: r["skill"]["copy_last"]["mean"][-1],
            f"vs blur-last @{hs[1]}": lambda r: r["skill"]["blur_last"]["mean"][hs[1] - 1],
            f"vs blur-last @{K}": lambda r: r["skill"]["blur_last"]["mean"][-1],
            f"gap shuffled @{K}": lambda r: r["action_gap"]["shuffled"]["mean"][-1],
            f"gap zeroed @{K}": lambda r: r["action_gap"]["zeroed"]["mean"][-1],
            f"ordering @{S}": lambda r: r["sweep"]["ordering_accuracy"]["mean"][-1],
            f"monotonic @{S}": lambda r: r["sweep"]["strictly_monotonic"]["mean"][-1]}
    say("\nSampling seeds (means over episodes; one full run per seed)\n")
    say("| sampling seed | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for s, r in by_seed.items():
        say(f"| {s} | " + " | ".join(f"{f(r):+.2f}" if "vs" in k or "gap" in k else f"{f(r):.2f}" for k, f in cols.items()) + " |")
    say("| largest minus smallest | " + " | ".join(f"{np.ptp([f(r) for r in by_seed.values()]):.2f}" for f in cols.values()) + " |")
    pooled = {}
    if len(by_seed) > 1:                                                # average each episode over the seeds, then resample drives
        Pm = np.mean([pe(r) for r in by_seed.values()], 0)
        B = np.array(results[name]["per_episode"]["psnr"]["blur_last"])
        pooled = {"skill_copy_last": ci(Pm - C), "skill_blur_last": ci(Pm - B), "skill_copy_last_through_taesd": ci(Pm - CA)}
        say(f"\nAveraged over the {len(by_seed)} sampling seeds per episode, then resampling drives:\n")
        say("| quantity | " + " | ".join(f"@{h}" for h in hs) + " |\n|---|" + "---|" * len(hs))
        for k, label in (("skill_copy_last", "model minus CopyLast"), ("skill_blur_last", "model minus BlurLast (2 px)"),
                         ("skill_copy_last_through_taesd", "model minus CopyLast through TAESD")):
            say(f"| {label} | {cells(pooled[k], '+.2f')} |")

    # ---- how much wider the drive-level intervals are than episode-level ones ----
    r0, pp = results[name], results[name]["per_episode"]["psnr"]
    M = np.array(pp["model"])
    width = lambda x, g: np.subtract(*[np.array(bootstrap_ci(x, groups=g)[k]) for k in ("hi", "lo")])
    wide = {k: (width(x, groups) / width(x, None))[[h - 1 for h in hs]].tolist()
            for k, x in (("PSNR", M), ("model minus CopyLast", M - np.array(pp["copy_last"])),
                         ("model minus BlurLast", M - np.array(pp["blur_last"])),
                         ("action gap, shuffled", M - np.array(pp["shuffled"])), ("action gap, zeroed", M - np.array(pp["zeroed"])))}
    say("\nWidth of the drive-level interval divided by the episode-level one\n")
    say("| quantity | " + " | ".join(f"@{h}" for h in hs) + " |\n|---|" + "---|" * len(hs))
    for k, v in wide.items():
        say(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v) + " |")

    yaw = np.abs(np.concatenate([e.actions[:, 2] for e in eps]))
    sw = r0["sweep"]
    say(f"\nModel run: {minutes:.1f} min per sampling seed on {model.dev}. {len(eps)} episodes, {len(set(groups))} held-out drives; "
        f"shuffled actions come from another drive: {r0['per_episode']['shuffled_from_another_drive']}.")
    say("apparent turn (estimator px, uncalibrated) at sweep step %d, by commanded yaw per step: " % sw["steps"]
        + ", ".join(f"{y}: {c['mean'][-1]:+.1f} [{c['lo'][-1]:+.1f}, {c['hi'][-1]:+.1f}]" for y, c in sw["turn_px"].items()))
    say(f"logged |yaw| per step: median {np.median(yaw):.4f} rad, 95th percentile {np.quantile(yaw, 0.95):.4f} rad")
    say(f"estimator check on real frames (apparent turn against logged yaw): {turn_calibration(eps)}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "mini_autopilot.json"), "w") as f:
        json.dump({"data": "comma2k19, held-out drives (every 8th drive), 160x120, 0.2 s per step",
                   "heldout_drives": sorted(set(groups)), "model_minutes_per_seed": minutes, "device": str(model.dev),
                   "data_check": turn_calibration(eps),
                   "logged_abs_yaw_per_step": {"median": float(np.median(yaw)), "p95": float(np.quantile(yaw, 0.95))},
                   "autoencoder_split": {k: c for k, (c, _) in split_rows.items()},
                   "drive_over_episode_interval_width": {"horizons": hs, **wide},
                   "sampling_seeds": {str(s): r for s, r in by_seed.items() if s != a.seeds[0]},
                   "pooled_over_sampling_seeds": pooled, "sampling_seed_of_results": a.seeds[0], "results": results}, f)
    with open(os.path.join(a.out, "mini_autopilot.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
