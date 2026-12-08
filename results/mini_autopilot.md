Mean [95% bootstrap interval, resampling drives] over 64 episodes from 15 drives. Horizon in model steps.

| model | PSNR dB @1 | PSNR dB @5 | PSNR dB @25 | vs copy-last dB @1 | vs copy-last dB @5 | vs copy-last dB @25 | vs blur-last dB @1 | vs blur-last dB @5 | vs blur-last dB @25 |
|---|---|---|---|---|---|---|---|---|---|
| mini-autopilot world model | 28.79 [27.87, 29.59] | 26.21 [24.98, 27.47] | 22.77 [21.13, 24.53] | +0.20 [-0.50, +0.81] | +1.66 [+0.80, +2.41] | +1.01 [+0.16, +2.09] | -0.11 [-0.78, +0.41] | +0.86 [-0.08, +1.66] | +0.28 [-0.65, +1.38] |
| CopyLast | 28.59 [27.33, 29.85] | 24.56 [22.86, 26.43] | 21.75 [20.06, 23.66] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.31 [-0.54, -0.06] | -0.80 [-0.95, -0.67] | -0.74 [-0.92, -0.59] |
| CopyLast through TAESD | 27.43 [26.43, 28.37] | 24.18 [22.60, 25.87] | 21.57 [19.99, 23.38] | -1.16 [-1.55, -0.85] | -0.38 [-0.65, -0.18] | -0.18 [-0.40, -0.02] | -1.48 [-1.88, -1.20] | -1.17 [-1.56, -0.90] | -0.92 [-1.26, -0.66] |
| BlurLast (2 px) | 28.90 [27.74, 30.15] | 25.36 [23.55, 27.34] | 22.49 [20.70, 24.56] | +0.31 [+0.06, +0.54] | +0.80 [+0.67, +0.95] | +0.74 [+0.59, +0.92] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| LinearExtrapolation | 25.59 [24.56, 26.61] | 18.11 [17.30, 19.01] | 11.10 [10.45, 11.65] | -3.00 [-3.28, -2.72] | -6.44 [-7.54, -5.42] | -10.65 [-12.66, -8.99] | -3.31 [-3.64, -3.03] | -7.24 [-8.46, -6.15] | -11.39 [-13.59, -9.60] |

| model | action gap, shuffled dB @25 | action gap, zeroed dB @25 | sweep sensitivity @10 | ordering accuracy @10 | strictly monotonic @10 |
|---|---|---|---|---|---|
| mini-autopilot world model | +0.91 [+0.51, +1.41] | +2.39 [+1.60, +3.41] | 10.87 [8.12, 13.66] | 0.91 [0.87, 0.95] | 0.72 [0.61, 0.81] |
| CopyLast | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| CopyLast through TAESD | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| BlurLast (2 px) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| LinearExtrapolation | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

Model error versus autoencoder error (PSNR dB, same episodes, sampling seed 0)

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

Sampling seeds (means over episodes; one full run per seed)

| sampling seed | PSNR @1 | PSNR @25 | vs copy-last @1 | vs copy-last @5 | vs copy-last @25 | vs blur-last @5 | vs blur-last @25 | gap shuffled @25 | gap zeroed @25 | ordering @10 | monotonic @10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 28.79 | 22.77 | +0.20 | +1.66 | +1.01 | +0.86 | +0.28 | +0.91 | +2.39 | 0.91 | 0.72 |
| 1 | 28.76 | 22.79 | +0.17 | +1.68 | +1.03 | +0.88 | +0.30 | +0.87 | +2.17 | 0.91 | 0.72 |
| 2 | 28.81 | 22.77 | +0.21 | +1.68 | +1.01 | +0.88 | +0.28 | +0.97 | +2.23 | 0.88 | 0.64 |
| largest minus smallest | 0.05 | 0.02 | 0.05 | 0.02 | 0.02 | 0.02 | 0.02 | 0.10 | 0.22 | 0.04 | 0.08 |

Averaged over the 3 sampling seeds per episode, then resampling drives:

| quantity | @1 | @5 | @25 |
|---|---|---|---|
| model minus CopyLast | +0.19 [-0.51, +0.79] | +1.67 [+0.78, +2.45] | +1.02 [+0.27, +2.03] |
| model minus BlurLast (2 px) | -0.12 [-0.78, +0.39] | +0.87 [-0.09, +1.68] | +0.28 [-0.56, +1.35] |
| model minus CopyLast through TAESD | +1.36 [+0.96, +1.72] | +2.04 [+1.30, +2.73] | +1.20 [+0.51, +2.21] |

Width of the drive-level interval divided by the episode-level one

| quantity | @1 | @5 | @25 |
|---|---|---|---|
| PSNR | 1.44 | 1.45 | 1.56 |
| model minus CopyLast | 1.39 | 1.45 | 1.30 |
| model minus BlurLast | 1.39 | 1.46 | 1.29 |
| action gap, shuffled | 1.10 | 1.20 | 1.16 |
| action gap, zeroed | 1.70 | 1.82 | 1.18 |

Model run: 4.7 min per sampling seed on mps. 64 episodes, 15 held-out drives; shuffled actions come from another drive: True.
apparent turn (estimator px, uncalibrated) at sweep step 10, by commanded yaw per step: -0.02: -12.1 [-15.0, -9.5], -0.01: -5.3 [-6.2, -4.4], 0: +0.0 [+0.0, +0.0], 0.01: +5.0 [+3.5, +6.2], 0.02: +8.5 [+5.3, +11.2]
logged |yaw| per step: median 0.0019 rad, 95th percentile 0.0098 rad
estimator check on real frames (apparent turn against logged yaw): {'steps': 10, 'turn_px_per_rad': 33.848258786703035, 'correlation': 0.09656543798807239}
