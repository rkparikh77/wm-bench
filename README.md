# wm-bench: A Laptop Benchmark for Action-Conditioned World Models on Real Driving Logs

**A small, numpy-only Python library and CLI that scores any pixel-space world model on real driving video: how fast its rollouts drift, whether it beats trivial baselines, and whether it actually uses the action you give it.** Every metric is a curve over the prediction horizon with a bootstrap confidence interval, and there is no single composite score.

[![ci](https://github.com/rkparikh77/wm-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/rkparikh77/wm-bench/actions/workflows/ci.yml)

Your model only has to implement one method:

```python
class MyModel:
    def predict_next(self, context_frames, action):
        """context_frames: uint8 [T, H, W, 3], oldest first. action: float [3] = (forward m, right m, yaw rad)
        over one model step; positive yaw is a right turn. Returns the next frame, uint8 [H, W, 3]."""
```

## First leaderboard: comma2k19, held-out drives

64 episodes from the 15 held-out drives of a 200-segment comma2k19 subset (160x120 frames, 0.2 s per step, 4 context frames, 25 steps = 5 s). The model is the flow-matching world model from [mini-autopilot](https://github.com/rkparikh77/mini-autopilot), wrapped by [`examples/mini_autopilot_adapter.py`](https://github.com/rkparikh77/wm-bench/blob/main/examples/mini_autopilot_adapter.py). The run took 4.4 minutes on an Apple M-series laptop GPU (MPS). Output copied from [`results/mini_autopilot.md`](https://github.com/rkparikh77/wm-bench/blob/main/results/mini_autopilot.md); mean [95% bootstrap interval].

**Fidelity and drift** (PSNR against the real future frames, at 0.2 s, 1 s and 5 s)

| model | PSNR dB @1 | PSNR dB @5 | PSNR dB @25 | vs copy-last dB @1 | vs copy-last dB @5 | vs copy-last dB @25 |
|---|---|---|---|---|---|---|
| mini-autopilot world model | 28.57 [27.96, 29.14] | 26.15 [25.28, 26.93] | 22.73 [21.54, 23.89] | -0.02 [-0.50, +0.44] | +1.59 [+1.07, +2.19] | +0.97 [+0.35, +1.63] |
| CopyLast | 28.59 [27.68, 29.48] | 24.56 [23.48, 25.63] | 21.75 [20.50, 22.96] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| LinearExtrapolation | 25.59 [24.87, 26.35] | 18.11 [17.45, 18.78] | 11.10 [10.67, 11.50] | -3.00 [-3.22, -2.77] | -6.44 [-7.02, -5.86] | -10.65 [-11.76, -9.56] |

**Action use** (action-blind gap at 5 s; counterfactual yaw sweep at 2 s)

| model | action gap, shuffled dB @25 | action gap, zeroed dB @25 | sweep sensitivity @10 | turn px/rad @10 | ordering accuracy @10 | strictly monotonic @10 |
|---|---|---|---|---|---|---|
| mini-autopilot world model | +0.82 [+0.41, +1.29] | +2.21 [+1.55, +2.85] | 10.93 [9.50, 12.80] | 50.4 [39.5, 60.2] | 0.90 [0.85, 0.94] | 0.67 [0.56, 0.78] |
| CopyLast | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| LinearExtrapolation | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

What this profile says about the model:

- **One step ahead it does not beat copying the last frame** (-0.02 dB, interval -0.50 to +0.44). The model generates through the TAESD autoencoder, and encoding then decoding the real future frame already caps PSNR at 30.94 dB, while CopyLast has no such cap. mini-autopilot's own evaluation scores against TAESD-decoded frames and so reports a one-step win; against real pixels the win is not there.
- **From 1 s on it is ahead**: +1.59 dB at 1 s and +0.97 dB at 5 s, both intervals above zero.
- **It uses the action, modestly.** Swapping in another episode's actions costs 0.82 dB at 5 s, zeroing them costs 2.21 dB. In the sweep, 90% of yaw pairs come out in the commanded order and 67% of episodes are strictly monotonic over all five yaw values. Mean apparent turn after 2 s for yaw of -0.02, -0.01, 0, +0.01, +0.02 rad per step: -10.1, -4.1, 0, +6.2, +9.9 px.
- Both baselines score exactly zero on every action metric, as they must.

The full per-step curves are in [`results/mini_autopilot.json`](https://github.com/rkparikh77/wm-bench/blob/main/results/mini_autopilot.json), and the run log in [`results/mini_autopilot.log`](https://github.com/rkparikh77/wm-bench/blob/main/results/mini_autopilot.log).

## Install

```bash
pip install wm-bench          # or: pip install git+https://github.com/rkparikh77/wm-bench
```

The core needs only numpy. Your model brings its own dependencies.

## Use

From the command line, with a model factory in any importable module:

```bash
wm-bench run --model my_module:make_model --data path/to/comma2k19/train --episodes 64 --horizon 25
wm-bench run --model wm_bench:SyntheticOracle --data synthetic        # no data needed
```

This writes `results/wm_bench.json` (all per-step curves) and `results/wm_bench.md` (the two tables above, with a CopyLast row beside your model).

From Python:

```python
from wm_bench import load_comma2k19, run, to_markdown, CopyLast

episodes = load_comma2k19("path/to/comma2k19/train", n_episodes=64, horizon=25)
results = {"my model": run(MyModel(), episodes), "CopyLast": run(CopyLast(), episodes)}
print(to_markdown(results))
results["my model"]["fidelity"]["psnr"]["mean"]      # 25 numbers, one per step; also "lo" and "hi"
```

Optional: if your model generates several frames at once, or is faster rolling out in its own latent space, also define `predict_chunk(context_frames, actions[K, 3]) -> uint8 [K, H, W, 3]`. The benchmark uses it when present and otherwise calls `predict_next` repeatedly on the model's own output.

An `Episode` is a plain container (`context`, `future`, `actions`, `group`), so you can build episodes from any dataset yourself.

### Data layout

`load_comma2k19(root)` reads `root/<segment>/frames.npy` (uint8 `[N, H, W, 3]`) and `root/<segment>/log.npz` (`pos` and `ori`: position and `[w, x, y, z]` orientation per original video frame, as in comma2k19's pose files; `stride`: original frames per saved frame). Actions are computed from the poses. [`fetch_comma2k19.py`](https://github.com/rkparikh77/mini-autopilot/blob/main/fetch_comma2k19.py) in mini-autopilot produces this layout. Only held-out drives are used: every 8th drive in sorted order, all of its segments. That is the split mini-autopilot trains with. **A model trained with a different split has seen some of these drives**, so pass episodes from your own held-out drives in that case.

## How it works

For each episode the model is rolled out from the real context frames:

1. **Fidelity and drift**: PSNR of each generated frame against the real one, per step.
2. **Skill against trivial baselines**: model PSNR minus the PSNR of `CopyLast` (nothing changes) and `LinearExtrapolation` (continue the last per-pixel change), paired per episode.
3. **Action-blind gap**: PSNR with the real actions minus PSNR with (a) another episode's actions and (b) all-zero actions. A model that ignores its action input scores exactly 0. Zero actions mean "standing still", which a driving model has never seen, so read (b) as an upper bound on how much the action matters.
4. **Counterfactual yaw sweep**: same context, constant yaw per step of -0.02, -0.01, 0, +0.01, +0.02 rad (speed as logged), 10 steps. Each rollout is compared with the yaw = 0 rollout: the *apparent turn* is the sideways shift, in pixels, that best aligns the column-brightness profiles of the two frames (least squares over integer shifts; positive = the scene moved left, as in a right turn). Reported: sensitivity (mean absolute pixel difference between the two extreme yaws, on the 0 to 255 scale), the slope in pixels per radian of commanded yaw, ordering accuracy (share of yaw pairs whose apparent turns are strictly in the commanded order; a tie counts as wrong) and the share of episodes that are strictly monotonic. This needs no ground truth.

Each number is a mean over episodes with a 95% percentile-bootstrap interval (1,000 resamples of the episodes, fixed seed). Identical frames get a PSNR of 100 dB so that differences stay finite.

The metrics are tested on a synthetic world where the right answer is known ([`tests/test_wm_bench.py`](https://github.com/rkparikh77/wm-bench/blob/main/tests/test_wm_bench.py)): a texture that slides 1 px per 0.01 rad of yaw. The exact model scores 100 dB, a slope of exactly 100 px/rad and ordering accuracy 1; the same model with its action input disconnected scores a gap of exactly 0 and ordering accuracy 0; a model that turns the wrong way scores a slope of -100.

## Limitations

- **Open-loop only.** These numbers say how well a model predicts and follows actions on logged drives. They do not say whether a policy tested inside the model would behave the same on the road.
- **PSNR rewards blur** and says nothing about realism. It is used here because it needs no extra model; treat it as a drift curve, not a quality score.
- **Highway data has little action variety.** In these 64 episodes the median logged yaw is 0.0019 rad per step and the 95th percentile 0.0098, so the sweep's +/-0.02 is a deliberate step outside the logged range, and the shuffled-action gap is small partly because one highway episode's actions resemble another's.
- **The apparent-turn estimator is a paired measure.** It works between two rollouts from the same context, where only the yaw differs. Between real frames it is weak: on this data its correlation with the logged yaw is positive but only 0.10, because the whole scene changes between frames. So the slope in px/rad is comparable between models, but it is not a calibrated yaw measurement. The shift search stops at a quarter of the image width.
- **Confidence intervals resample episodes**, and episodes from the same drive are correlated (64 episodes, 15 drives here), so the intervals are somewhat too narrow.
- **One sampling seed.** A stochastic model is scored on one sample per rollout; its seed-to-seed spread is not measured.
- **Latent-only models** (no frame output) need a decoder to be scored here.

## Not yet

- Closed-loop policy evaluation (driving a planner inside the model).
- Contact and physics-consistency metrics, and robot manipulation data.
- Commanded-versus-realised motion with a pose estimator, which would turn the sweep slope into a calibrated measurement.
- SSIM, LPIPS, FVD. Drive-level (clustered) bootstrap. Multiple sampling seeds.
- A hosted leaderboard. For now the table above is the leaderboard; adapters for other models are welcome.

## About the name

Unrelated projects with similar names exist: "WMBench" is used in the GigaWorld-1 work, there is a "WM Bench" space by FINAL-Bench on Hugging Face, and there are RoboWM-Bench and LongWM-Bench for robot and long-horizon world models. This package is not connected to any of them. It was built for the gap they leave: real logged driving actions, a step-wise model interface, and a run that fits on a laptop.

## Reproduce the leaderboard

```bash
git clone https://github.com/rkparikh77/mini-autopilot      # fetch the data, then: python worldmodel.py encode && python worldmodel.py train
python examples/mini_autopilot_adapter.py --repo ../mini-autopilot --data ../ml-data/comma2k19/train
```

Needs torch and diffusers, and the trained checkpoint `ckpt/worldmodel.pt` (it is not stored in the mini-autopilot repository). The TAESD autoencoder ([madebyollin/taesd](https://huggingface.co/madebyollin/taesd), MIT) is downloaded to the Hugging Face cache at run time. The script first checks that the benchmark's held-out segments and actions are identical to the ones the model was trained against.

## License

MIT
