"""First leaderboard entry: the mini-autopilot flow-matching world model on held-out comma2k19 drives.

    python examples/mini_autopilot_adapter.py --repo ../mini-autopilot --data ../ml-data/comma2k19/train

Needs torch and diffusers, the mini-autopilot repo (https://github.com/rkparikh77/mini-autopilot) with its
checkpoint ckpt/worldmodel.pt, and the data folder it prepares. The model works on TAESD latents (4 frames of
context, 0.2 s per step); this adapter encodes the context frames, rolls the model out in latent space and
decodes back to pixels, so the benchmark only ever sees uint8 frames. Writes results/mini_autopilot.{json,md}.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))                    # run from a checkout without installing

from wm_bench import CopyLast, LinearExtrapolation, bootstrap_ci, load_comma2k19, psnr, run, to_markdown, turn_calibration
from wm_bench.episodes import ego_motion, heldout_segments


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

    def predict_chunk(self, context_frames, actions):
        assert len(context_frames) == self.wm.CTX, f"this model needs {self.wm.CTX} context frames"
        torch.manual_seed(self.seed)                                    # same sampling noise for every rollout of an episode
        a = (torch.tensor(np.asarray(actions), dtype=torch.float32, device=self.dev) - self.a_mean) / self.a_std
        return self.decode(self.wm.dream(self.model, self.encode(context_frames)[None], a[None], seed=self.seed)[0])

    def predict_next(self, context_frames, action):
        return self.predict_chunk(context_frames, np.asarray(action)[None])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "..", "mini-autopilot"))
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "ml-data", "comma2k19", "train"))
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    model = MiniAutopilotWorldModel(repo)

    # the benchmark's held-out drives must be the drives this model never trained on
    segs = [d for d in sorted(glob.glob(os.path.join(a.data, "*"))) if os.path.exists(os.path.join(d, "latents.npy"))]
    theirs = model.wm.split(segs)[1]
    assert [os.path.basename(d) for d in heldout_segments(a.data)] == [os.path.basename(d) for d in theirs]
    eps = load_comma2k19(a.data, a.episodes, a.horizon, context=model.wm.CTX, step=model.wm.STEP)
    # and its actions must be the actions the model was trained on (mini-autopilot's actions.npy)
    for d in theirs[:3]:
        ref, log = np.load(os.path.join(d, "actions.npy")), np.load(os.path.join(d, "log.npz"))
        i = np.arange(len(ref))[~np.isnan(ref).any(1)] * int(log["stride"])
        mine = ego_motion(log["pos"], log["ori"], i, i + model.wm.STEP * int(log["stride"]))
        assert np.allclose(mine, ref[i // int(log["stride"])], atol=1e-4), "actions do not match mini-autopilot's"

    t0 = time.time()
    results = {"mini-autopilot world model": run(model, eps)}
    minutes = (time.time() - t0) / 60
    results["CopyLast"] = run(CopyLast(), eps)
    results["LinearExtrapolation"] = run(LinearExtrapolation(), eps)
    # ceiling of any model that outputs through this autoencoder: the real future, encoded and decoded
    codec = bootstrap_ci([psnr(model.decode(model.encode(e.future)), e.future) for e in eps])
    md = to_markdown(results)
    yaw = np.abs(np.concatenate([e.actions[:, 2] for e in eps]))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "mini_autopilot.json"), "w") as f:
        json.dump({"data": "comma2k19, held-out drives (every 8th drive), 160x120, 0.2 s per step",
                   "model_minutes": minutes, "device": str(model.dev), "data_check": turn_calibration(eps),
                   "logged_abs_yaw_per_step": {"median": float(np.median(yaw)), "p95": float(np.quantile(yaw, 0.95))},
                   "taesd_round_trip_psnr": codec, "results": results}, f, indent=1)
    with open(os.path.join(a.out, "mini_autopilot.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"TAESD round trip of the real future: {codec['mean'][0]:.2f} dB at step 1. Model run: {minutes:.1f} min on {model.dev}.")
    sw = results["mini-autopilot world model"]["sweep"]
    print("apparent turn (px) at sweep step %d, by commanded yaw per step: " % sw["steps"]
          + ", ".join(f"{y}: {c['mean'][-1]:+.1f} [{c['lo'][-1]:+.1f}, {c['hi'][-1]:+.1f}]" for y, c in sw["turn_px"].items()))
    print(f"logged |yaw| per step: median {np.median(yaw):.4f} rad, 95th percentile {np.quantile(yaw, 0.95):.4f} rad")
    print("data check on real frames:", turn_calibration(eps))


if __name__ == "__main__":
    main()
