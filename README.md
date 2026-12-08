# wm-bench: A Laptop Benchmark for Action-Conditioned World Models on Real Driving Logs

**A small, numpy-only Python library and CLI that scores any pixel-space world model on real driving video: how fast its rollouts drift, whether it beats trivial baselines, and whether it actually uses the action you give it.** Every metric is a curve over the prediction horizon with a bootstrap confidence interval that resamples whole drives, and there is no single composite score.

[![ci](https://github.com/rkparikh77/wm-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/rkparikh77/wm-bench/actions/workflows/ci.yml)

Your model only has to implement one method:

```python
class MyModel:
    def predict_next(self, context_frames, action):
        """context_frames: uint8 [T, H, W, 3], oldest first. action: float [3] = (forward m, right m, yaw rad)
        over one model step; positive yaw is a right turn. Returns the next frame, uint8 [H, W, 3]."""
```

## First leaderboard: comma2k19, held-out drives

64 episodes from the 15 held-out drives of a comma2k19 subset (160x120 frames, 0.2 s per step, 4 context frames, 25 steps = 5 s). The model is the flow-matching world model from [mini-autopilot](https://github.com/rkparikh77/mini-autopilot), a latent model that draws its frames through the TAESD autoencoder, wrapped by [`examples/mini_autopilot_adapter.py`](https://github.com/rkparikh77/wm-bench/blob/main/examples/mini_autopilot_adapter.py). One sampling seed takes 4.7 minutes on an Apple M-series laptop GPU (MPS). Everything below is copied from [`results/mini_autopilot.md`](https://github.com/rkparikh77/wm-bench/blob/main/results/mini_autopilot.md): mean [95% bootstrap interval, resampling drives], sampling seed 0.

**Fidelity and drift** (PSNR against the real future frames, at 0.2 s, 1 s and 5 s)

| model | PSNR dB @1 | PSNR dB @5 | PSNR dB @25 | vs copy-last dB @1 | vs copy-last dB @5 | vs copy-last dB @25 | vs blur-last dB @1 | vs blur-last dB @5 | vs blur-last dB @25 |
|---|---|---|---|---|---|---|---|---|---|
| mini-autopilot world model | 28.79 [27.87, 29.59] | 26.21 [24.98, 27.47] | 22.77 [21.13, 24.53] | +0.20 [-0.50, +0.81] | +1.66 [+0.80, +2.41] | +1.01 [+0.16, +2.09] | -0.11 [-0.78, +0.41] | +0.86 [-0.08, +1.66] | +0.28 [-0.65, +1.38] |
| CopyLast | 28.59 [27.33, 29.85] | 24.56 [22.86, 26.43] | 21.75 [20.06, 23.66] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.31 [-0.54, -0.06] | -0.80 [-0.95, -0.67] | -0.74 [-0.92, -0.59] |
| CopyLast through TAESD | 27.43 [26.43, 28.37] | 24.18 [22.60, 25.87] | 21.57 [19.99, 23.38] | -1.16 [-1.55, -0.85] | -0.38 [-0.65, -0.18] | -0.18 [-0.40, -0.02] | -1.48 [-1.88, -1.20] | -1.17 [-1.56, -0.90] | -0.92 [-1.26, -0.66] |
| BlurLast (2 px) | 28.90 [27.74, 30.15] | 25.36 [23.55, 27.34] | 22.49 [20.70, 24.56] | +0.31 [+0.06, +0.54] | +0.80 [+0.67, +0.95] | +0.74 [+0.59, +0.92] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| LinearExtrapolation | 25.59 [24.56, 26.61] | 18.11 [17.30, 19.01] | 11.10 [10.45, 11.65] | -3.00 [-3.28, -2.72] | -6.44 [-7.54, -5.42] | -10.65 [-12.66, -8.99] | -3.31 [-3.64, -3.03] | -7.24 [-8.46, -6.15] | -11.39 [-13.59, -9.60] |

**Action use** (action-blind gap at 5 s; counterfactual yaw sweep at 2 s)

| model | action gap, shuffled dB @25 | action gap, zeroed dB @25 | sweep sensitivity @10 | ordering accuracy @10 | strictly monotonic @10 |
|---|---|---|---|---|---|
| mini-autopilot world model | +0.91 [+0.51, +1.41] | +2.39 [+1.60, +3.41] | 10.87 [8.12, 13.66] | 0.91 [0.87, 0.95] | 0.72 [0.61, 0.81] |
| CopyLast | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| CopyLast through TAESD | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| BlurLast (2 px) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| LinearExtrapolation | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

What this profile says about the model:

- **One step ahead it ties with copying the last frame** (+0.20 dB, interval -0.50 to +0.81).
- **From 1 s on it beats CopyLast** (+1.66 dB at 1 s, +1.01 dB at 5 s, where the lower bound of +0.16 only just clears zero), **but not clearly a blurred last frame**: against BlurLast it is +0.86 dB at 1 s and +0.28 dB at 5 s, and both intervals include zero. Much of the gain over CopyLast is what any blur would give.
- **It uses the action.** Swapping in another drive's actions costs 0.91 dB at 5 s, zeroing them costs 2.39 dB, and both intervals exclude zero. In the sweep, 91% of yaw pairs come out in the commanded order and 72% of episodes are strictly monotonic over all five yaw values. An action-blind model scores 0 on both, and a model that turns a random way about 0.45 and 0.06 (see "Chance levels" below).
- Every baseline scores exactly zero on every action metric, as it must.

The full per-step curves and per-episode values are in [`results/mini_autopilot.json`](https://github.com/rkparikh77/wm-bench/blob/main/results/mini_autopilot.json).

### The one-step result: two evaluations, two different claims

mini-autopilot's README reports that the model beats copy-last one step ahead, 31.2 against 29.4 dB. wm-bench finds a tie. Both numbers are correct: rerunning `python worldmodel.py eval` in mini-autopilot gives its numbers again, and the table below gives ours. They answer different questions.

- **mini-autopilot's evaluation** (`wm_eval.py`) never compares with a real image. The target is the real next frame after a round trip through the TAESD autoencoder, and its copy-last baseline is the last frame after the same round trip. Model, baseline and target all carry the autoencoder's error, so it cancels. This measures the dynamics model alone, in the autoencoder's own picture space. It supports the claim: *the model predicts the next latent better than repeating the current one.*
- **wm-bench** compares with the real pixels. The model's frames carry the autoencoder's error, and a real-pixel CopyLast does not. This measures the whole system as a frame predictor. It supports the claim: *as a predictor of the real next frame at 0.2 s, the model plus its autoencoder is no better than repeating the last real frame.*

The same 64 episodes scored both ways, plus the two controls that separate the effects:

| quantity | @1 | @5 | @25 |
|---|---|---|---|
| TAESD round trip of the real future, against real pixels (what a perfect latent predictor would score) | 30.94 [30.28, 31.49] | 30.97 [30.37, 31.50] | 31.07 [30.29, 31.65] |
| model, against real pixels | 28.79 [27.87, 29.59] | 26.21 [24.98, 27.47] | 22.77 [21.13, 24.53] |
| CopyLast, against real pixels | 28.59 [27.33, 29.85] | 24.56 [22.86, 26.43] | 21.75 [20.06, 23.66] |
| CopyLast through TAESD, against real pixels | 27.43 [26.43, 28.37] | 24.18 [22.60, 25.87] | 21.57 [19.99, 23.38] |
| model minus CopyLast (wm-bench headline) | +0.20 [-0.50, +0.81] | +1.66 [+0.80, +2.41] | +1.01 [+0.16, +2.09] |
| model minus CopyLast through TAESD, against real pixels | +1.36 [+0.96, +1.74] | +2.03 [+1.29, +2.72] | +1.19 [+0.41, +2.30] |
| mini-autopilot protocol: model, against the TAESD-decoded future | 30.71 [29.58, 31.95] | 27.25 [25.75, 28.85] | 23.29 [21.38, 25.35] |
| mini-autopilot protocol: decoded CopyLast, against the TAESD-decoded future | 28.97 [27.69, 30.37] | 24.97 [23.12, 27.04] | 22.11 [20.34, 24.22] |
| mini-autopilot protocol: model minus decoded CopyLast | +1.75 [+1.25, +2.18] | +2.29 [+1.49, +3.02] | +1.18 [+0.39, +2.31] |

Read it like this. The autoencoder alone, given the true future, reaches only 30.9 dB, about 2.3 dB above CopyLast at one step, so that margin is what a perfect latent predictor would have over CopyLast here. Sending CopyLast through the same autoencoder costs it 1.16 dB at one step. Against that handicapped baseline the model is ahead by 1.36 dB, and in mini-autopilot's protocol by 1.75 dB, on these same episodes. Against real-pixel CopyLast the lead is gone. So the dynamics model does better than copying; the autoencoder gives that gain back at one step. At 1 s and 5 s the picture changes more than the autoencoder costs, and the model is ahead of CopyLast under every protocol. (mini-autopilot's own 31.2 and 29.4 dB are on its own 64 start frames; on ours its protocol gives 30.7 and 29.0 dB.)

### Sampling seeds

The model is stochastic. The tables above use sampling seed 0; the whole run was repeated for seeds 1 and 2. Within a seed, every rollout from one context shares its noise, so the action comparisons are paired; different episodes get different noise.

| sampling seed | PSNR @1 | PSNR @25 | vs copy-last @1 | vs copy-last @5 | vs copy-last @25 | vs blur-last @5 | vs blur-last @25 | gap shuffled @25 | gap zeroed @25 | ordering @10 | monotonic @10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 28.79 | 22.77 | +0.20 | +1.66 | +1.01 | +0.86 | +0.28 | +0.91 | +2.39 | 0.91 | 0.72 |
| 1 | 28.76 | 22.79 | +0.17 | +1.68 | +1.03 | +0.88 | +0.30 | +0.87 | +2.17 | 0.91 | 0.72 |
| 2 | 28.81 | 22.77 | +0.21 | +1.68 | +1.01 | +0.88 | +0.28 | +0.97 | +2.23 | 0.88 | 0.64 |
| largest minus smallest | 0.05 | 0.02 | 0.05 | 0.02 | 0.02 | 0.02 | 0.02 | 0.10 | 0.22 | 0.04 | 0.08 |

The seed-to-seed spread is far smaller than the drive-to-drive intervals. Averaging each episode over the three seeds first and then resampling drives gives the same conclusions:

| quantity | @1 | @5 | @25 |
|---|---|---|---|
| model minus CopyLast | +0.19 [-0.51, +0.79] | +1.67 [+0.78, +2.45] | +1.02 [+0.27, +2.03] |
| model minus BlurLast (2 px) | -0.12 [-0.78, +0.39] | +0.87 [-0.09, +1.68] | +0.28 [-0.56, +1.35] |
| model minus CopyLast through TAESD | +1.36 [+0.96, +1.72] | +2.04 [+1.30, +2.73] | +1.20 [+0.51, +2.21] |

### How much the drive-level bootstrap matters

The 64 episodes come from 15 drives (3 to 9 episodes each), and episodes of one drive are alike. Resampling episodes, as the first version of this table did, gave intervals that were too narrow. Ratio of the drive-level interval width to the episode-level one, same data:

| quantity | @1 | @5 | @25 |
|---|---|---|---|
| PSNR | 1.44 | 1.45 | 1.56 |
| model minus CopyLast | 1.39 | 1.45 | 1.30 |
| model minus BlurLast | 1.39 | 1.46 | 1.29 |
| action gap, shuffled | 1.10 | 1.20 | 1.16 |
| action gap, zeroed | 1.70 | 1.82 | 1.18 |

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

This writes `results/wm_bench.json` (all per-step curves and the per-episode PSNR behind them) and `results/wm_bench.md` (the two tables above, with a CopyLast row beside your model). The synthetic run needs no data, no weights and no GPU.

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

`load_comma2k19(root)` reads `root/<segment>/frames.npy` (uint8 `[N, H, W, 3]`) and `root/<segment>/log.npz` (`pos` and `ori`: position and `[w, x, y, z]` orientation per original video frame, as in comma2k19's pose files; `stride`: original frames per saved frame). Actions are computed from the poses. [`fetch_comma2k19.py`](https://github.com/rkparikh77/mini-autopilot/blob/main/fetch_comma2k19.py) in mini-autopilot produces this layout. Only held-out drives are used: every 8th drive in sorted order, all of its segments. That is the split mini-autopilot trains with. **A model trained with a different split has seen some of these drives**, so pass episodes from your own held-out drives in that case. Episode starts are drawn with a fixed seed (`seed=0`) inside the loader, before any model is run. The split depends on which segments are in the folder: `fetch_comma2k19.py` picks its 200 segments with fixed seeds, and the held-out drive ids of a run are saved in the results JSON.

## How it works

For each episode the model is rolled out from the real context frames:

1. **Fidelity and drift**: PSNR of each generated frame against the real one (real pixels, never a decoded copy), per step.
2. **Skill against trivial baselines**: model PSNR minus the PSNR of `CopyLast` (nothing changes), `BlurLast` (the last frame under a 2 px Gaussian blur) and `LinearExtrapolation` (continue the last per-pixel change), paired per episode. PSNR rewards blur, so `BlurLast` is the baseline that tells you whether a gain over `CopyLast` is more than blur. Its 2 px width was picked on training drives, not on the held-out ones ([`examples/baseline_checks.py`](https://github.com/rkparikh77/wm-bench/blob/main/examples/baseline_checks.py) prints the table; wider blurs score a little higher still at 5 s).
3. **Action-blind gap**: PSNR with the real actions minus PSNR with (a) the whole action sequence of another episode, taken from a different drive, and (b) all-zero actions. The swap is across episodes; the order of actions inside a rollout is never shuffled. Zero actions mean "standing still", which a driving model has never seen, so read (b) as an upper bound on how much the action matters.
4. **Counterfactual yaw sweep**: same context, constant yaw per step of -0.02, -0.01, 0, +0.01, +0.02 rad (speed as logged), 10 steps. Each rollout is compared with the yaw = 0 rollout: the *apparent turn* is the sideways shift, in pixels, that best aligns the column-brightness profiles of the two frames (least squares over integer shifts; positive = the scene moved left, as in a right turn). Reported: sensitivity (mean absolute pixel difference between the two extreme yaws, on the 0 to 255 scale), ordering accuracy (share of the 10 yaw pairs whose apparent turns are strictly in the commanded order; a tie counts as wrong) and the share of episodes that are strictly monotonic over all five yaws. This needs no ground truth.

**Chance levels for the sweep.** A model that ignores the action scores ordering accuracy 0 and monotonic 0, because every pair is a tie. A model that reacts to the action but turns left or right at random scores about 0.45 and 0.06 (the `RandomWay` model in the tests), and its sensitivity is above zero, so sensitivity alone does not show control. Ordering accuracy is a sign test: it says the picture moves the commanded way when only the yaw changes. It does not say the amount is right.

**Paired noise.** The action metrics compare rollouts that differ only in the action. For a stochastic model this holds only if those rollouts share their sampling noise; otherwise an action-blind model would show a nonzero sensitivity. Seed your sampler from the context, as the adapter does, so that all rollouts from one context use the same noise and different episodes use different noise.

**Intervals.** Each number is a mean over episodes with a 95% percentile-bootstrap interval (1,000 resamples, fixed seed). Episodes from one drive are correlated, so when episodes carry a drive id (`Episode.group`) whole drives are resampled; without ids, episodes are. In a simulation of this leaderboard's layout (64 episodes in 15 drives, 2,000 trials, [`examples/bootstrap_coverage.py`](https://github.com/rkparikh77/wm-bench/blob/main/examples/bootstrap_coverage.py)) with a within-drive correlation of 0.6, the episode-level interval contained the true mean 69% of the time and the drive-level interval 91%. So with 15 drives the drive-level interval is still a little narrow; treat a bound that only just clears zero as borderline. Identical frames get a PSNR of 100 dB so that differences stay finite.

The metrics are tested on a synthetic world where the right answer is known ([`tests/test_wm_bench.py`](https://github.com/rkparikh77/wm-bench/blob/main/tests/test_wm_bench.py)): a texture that slides 1 px per 0.01 rad of yaw. The exact model scores 100 dB and ordering accuracy 1; the same model with its action input disconnected scores a gap of exactly 0 and ordering accuracy 0; a model that turns the wrong way scores ordering accuracy 0 and an apparent-turn slope of -100 px/rad against the true +100.

## Limitations

- **Open-loop only.** These numbers say how well a model predicts and follows actions on logged drives. They do not say whether a policy tested inside the model would behave the same on the road.
- **PSNR rewards blur** and says nothing about realism. It is used here because it needs no extra model; treat it as a drift curve, not a quality score, and read the `BlurLast` column before the `CopyLast` one.
- **Held-out drives, not held-out roads or cars.** comma2k19 is one 20 km stretch of California highway 280 driven by two cars. The 15 held-out drives are never trained on, but the same two cars are in the training drives, and 10 of the 15 held-out drives share a car and a calendar day with a training drive (counted by `examples/baseline_checks.py`). The numbers say nothing about other roads, cameras or weather.
- **Highway data has little action variety.** In these 64 episodes the median logged yaw is 0.0019 rad per step and the 95th percentile 0.0098, so the sweep's +/-0.02 is a deliberate step outside the logged range, and the shuffled-action gap is small partly because one highway drive's actions resemble another's.
- **The apparent-turn estimator gives a direction, not an angle.** It is exact for a pure sideways shift (tested). It is not calibrated on real driving: between real frames 2 s apart its correlation with the logged yaw is only 0.10 and its slope 34 px/rad, where the camera geometry (910 px focal length at 1164 px width, from comma2k19's [`utils/camera.py`](https://github.com/commaai/comma2k19/blob/master/utils/camera.py), so about 125 px/rad at 160 px) says a pure rotation should give about 125. For that reason the table reports only ordering accuracy and monotonicity. The slope in px/rad is kept in the JSON as `turn_px_per_rad`, in estimator units; do not read it as a fraction of the commanded turn. A model that slid the whole image sideways without redrawing the road would also score well on ordering. The shift search stops at a quarter of the image width.
- **Fifteen drives.** The drive-level interval covers about 91% rather than 95% in simulation (see above), and episodes inside one segment can overlap in time.
- **Sampling noise** is measured over three seeds for the leaderboard entry (table above); the interval in the main tables is for one seed and does not include it.
- **One checkpoint, one training run.** Nothing here measures how much the result changes if the model is retrained.
- **Latent-only models** (no frame output) need a decoder to be scored here, and then carry the decoder's error. Report the decoder's round trip beside the model, as the adapter does.

## Not yet

- Closed-loop policy evaluation (driving a planner inside the model).
- Contact and physics-consistency metrics, and robot manipulation data.
- Commanded-versus-realised motion with a pose estimator, which would turn the sweep into a calibrated measurement.
- SSIM, LPIPS, FVD. A small-sample correction for the drive-level interval.
- A hosted leaderboard. For now the table above is the leaderboard; adapters for other models are welcome.

## About the name

Unrelated projects with similar names exist. "WMBench" is the benchmark in GigaWorld-1 ([arXiv:2607.02642](https://arxiv.org/abs/2607.02642)), built from robot teleoperation data for manipulation. [RoboWM-Bench](https://arxiv.org/abs/2604.19092) checks whether generated manipulation videos can be executed in simulation. [LongWM-Bench](https://arxiv.org/abs/2611.36088) tests interactive world models over 60 to 180 s rollouts. There is also a Hugging Face space named [FINAL-Bench/worldmodel-bench](https://huggingface.co/spaces/FINAL-Bench/worldmodel-bench); its page did not say what it evaluates when we checked. This package is not connected to any of them. Their abstracts do not mention driving logs. This package covers a narrower case: real logged driving actions, a step-wise model interface, and a run that fits on a laptop.

## Reproduce the leaderboard

The trained checkpoint is not in any repository, so there are three levels:

1. **Check the benchmark itself, no data or weights** (about a minute):

   ```bash
   pip install -e ".[test]" && pytest -q
   wm-bench run --model wm_bench:SyntheticOracle --data synthetic
   python examples/bootstrap_coverage.py
   ```

2. **Score your own model** on comma2k19: prepare the data with mini-autopilot's `fetch_comma2k19.py` (about 6.5 GB, 200 one-minute segments chosen with fixed seeds), then `wm-bench run --model my_module:make_model --data ../ml-data/comma2k19/train`. The `CopyLast` row of the table above does not depend on any weights and should come out identical.

3. **Rebuild the mini-autopilot entry.** Train the model yourself, about 2 hours on an Apple M-series laptop:

   ```bash
   git clone https://github.com/rkparikh77/mini-autopilot && cd mini-autopilot
   pip install -r requirements.txt
   python fetch_comma2k19.py                                        # writes ../ml-data/comma2k19/train
   python worldmodel.py encode && python worldmodel.py train --epochs 40    # writes ckpt/worldmodel.pt
   cd ../wm-bench
   python examples/mini_autopilot_adapter.py --repo ../mini-autopilot --data ../ml-data/comma2k19/train
   ```

   A retrained checkpoint will not be bit-identical to ours, so the model rows will differ somewhat; we have not measured by how much. With the same checkpoint on the same machine, reruns give identical numbers. The adapter needs torch and diffusers, takes about 5 minutes per sampling seed on MPS, and writes `results/mini_autopilot.{json,md}`. The TAESD autoencoder ([madebyollin/taesd](https://huggingface.co/madebyollin/taesd), MIT) is downloaded to the Hugging Face cache at run time. Before scoring, the script checks that the benchmark's held-out segments are the ones mini-autopilot's `split()` holds out of the same folder, that no episode comes from a training drive, that its actions equal mini-autopilot's `actions.npy`, and that sampling is repeatable.

Data: [comma2k19](https://github.com/commaai/comma2k19) (comma.ai, MIT licence), read from the official `commaai/comma2k19` dataset on the Hugging Face Hub. Nothing from it is stored in this repository.

## License

MIT
