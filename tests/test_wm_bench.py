import json

import numpy as np
import pytest

from wm_bench import (CopyLast, Episode, LinearExtrapolation, SyntheticOracle, apparent_turn, bootstrap_ci, ego_motion,
                      load_comma2k19, psnr, rollout, run, synthetic_episodes, to_markdown, turn_calibration)
from wm_bench.bench import PSNR_CAP
from wm_bench.cli import main
from wm_bench.episodes import heldout_segments

EPS = synthetic_episodes(n=12, horizon=10, seed=0)


def test_psnr_by_hand():
    a = np.full((2, 4, 4, 3), 100, np.uint8)
    b = a.copy(); b[1] += 10                                             # mse = (10/255)^2 -> 20 log10(25.5)
    assert psnr(a, b) == pytest.approx([PSNR_CAP, 20 * np.log10(25.5)])


def test_copy_last_matches_hand_computed_psnr():
    ep = lambda v: Episode(np.full((4, 8, 8, 3), 100, np.uint8), np.full((3, 8, 8, 3), v, np.uint8), np.zeros((3, 3)))
    r = run(CopyLast(), [ep(110), ep(120)], sweep_steps=3, n_boot=50)
    want = (20 * np.log10(25.5) + 20 * np.log10(255 / 20)) / 2           # mean of the two episodes
    assert r["fidelity"]["psnr"]["mean"] == pytest.approx([want] * 3)
    assert r["skill"]["copy_last"]["mean"] == pytest.approx([0] * 3)


def test_apparent_turn_sign_and_size():
    f = EPS[0].context[-1]
    assert apparent_turn(np.roll(f, -5, axis=1), f) == 5                 # scene moved 5 px left = right turn
    assert apparent_turn(np.roll(f, 7, axis=1), f) == -7
    assert apparent_turn(f, f) == 0
    assert apparent_turn(np.zeros_like(f), np.zeros_like(f)) == 0       # all shifts tie on a blank image


def test_perfect_model_gets_the_known_scores():
    r = run(SyntheticOracle(), EPS, n_boot=200)
    assert r["fidelity"]["psnr"]["mean"] == pytest.approx([PSNR_CAP] * 10)
    copy = np.mean([psnr(np.repeat(e.context[-1:], 10, 0), e.future) for e in EPS], 0)
    assert r["baselines"]["copy_last"]["psnr"]["mean"] == pytest.approx(copy)
    assert r["skill"]["copy_last"]["mean"] == pytest.approx(PSNR_CAP - copy)
    assert r["action_gap"]["zeroed"]["mean"] == pytest.approx(PSNR_CAP - copy)   # oracle with zero actions = copy last
    assert min(r["action_gap"]["shuffled"]["mean"]) > 20
    s = r["sweep"]
    assert s["turn_px_per_rad"]["mean"] == pytest.approx([100] * 10)     # SYNTHETIC_PX_PER_RAD
    assert s["turn_px"]["0.02"]["mean"] == pytest.approx(2 * np.arange(1, 11))   # 2 px per step, to the right
    assert s["turn_px"]["-0.01"]["mean"] == pytest.approx(-np.arange(1, 11))
    assert s["ordering_accuracy"]["mean"] == [1] * 10 and s["strictly_monotonic"]["mean"] == [1] * 10
    assert min(s["sensitivity"]["mean"]) > 10


def test_action_ignoring_model_has_zero_gap_and_fails_the_sweep():
    r = run(SyntheticOracle(ignore_action=True), EPS, n_boot=200)
    for g in ("shuffled", "zeroed"):
        assert r["action_gap"][g]["mean"] == [0] * 10 and r["action_gap"][g]["lo"] == [0] * 10 == r["action_gap"][g]["hi"]
    s = r["sweep"]
    assert s["sensitivity"]["mean"] == [0] * 10 and s["turn_px_per_rad"]["mean"] == [0] * 10
    assert s["ordering_accuracy"]["mean"] == [0] * 10 and s["strictly_monotonic"]["mean"] == [0] * 10


def test_backwards_model_fails_direction():
    class Mirror(SyntheticOracle):
        def predict_next(self, context_frames, action):
            return super().predict_next(context_frames, -np.asarray(action))
    s = run(Mirror(), EPS, n_boot=50)["sweep"]
    assert s["turn_px_per_rad"]["mean"] == pytest.approx([-100] * 10) and s["ordering_accuracy"]["mean"] == [0] * 10


def test_bootstrap_ci():
    x = np.random.default_rng(1).normal(5, 2, (200, 3))
    c = bootstrap_ci(x, n_boot=2000)
    assert c["mean"] == pytest.approx(x.mean(0))
    assert all(lo < m < hi for lo, m, hi in zip(c["lo"], c["mean"], c["hi"]))
    half = 1.96 * x.std(0, ddof=1) / np.sqrt(200)                        # normal-theory interval for the mean
    assert np.array(c["hi"]) - c["mean"] == pytest.approx(half, rel=0.15)
    const = bootstrap_ci(np.full((10, 2), 3.0))
    assert const["lo"] == const["mean"] == const["hi"] == [3.0, 3.0]
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)
    for key in ("fidelity",):
        p = run(CopyLast(), EPS, n_boot=200)[key]["psnr"]
        assert all(lo <= m <= hi for lo, m, hi in zip(p["lo"], p["mean"], p["hi"]))


def test_predict_next_fallback_equals_predict_chunk():
    class Chunked(SyntheticOracle):
        def predict_chunk(self, context_frames, actions):
            px = np.cumsum(np.round(actions[:, 2] * 100).astype(int))
            return np.stack([np.roll(context_frames[-1], -p, axis=1) for p in px])
    e = EPS[0]
    assert np.array_equal(rollout(Chunked(), e.context, e.actions), rollout(SyntheticOracle(), e.context, e.actions))
    assert np.array_equal(rollout(SyntheticOracle(), e.context, e.actions), e.future)


def test_rollout_rejects_wrong_output():
    class Floaty:
        def predict_next(self, context_frames, action):
            return context_frames[-1] / 255
    with pytest.raises(ValueError, match="expected uint8"):
        rollout(Floaty(), EPS[0].context, EPS[0].actions)


def test_linear_extrapolation():
    ctx = np.stack([np.full((2, 2, 3), v, np.uint8) for v in (0, 0, 100, 180)])
    out = rollout(LinearExtrapolation(), ctx, np.zeros((2, 3)))
    assert out[0].max() == out[0].min() == 255 and out[1].min() == 255   # 260 and 330, clipped


def test_ego_motion_known_right_turn():
    pos = np.array([[0, 0, 0], [1, 0.1, 0]], float)                      # 1 m forward, 0.1 m right
    ori = np.array([[1, 0, 0, 0], [np.cos(0.05), 0, 0, np.sin(0.05)]])   # then 0.1 rad about z (down): a right turn
    assert ego_motion(pos, ori, np.array([0]), np.array([1]))[0] == pytest.approx([1, 0.1, 0.1])
    assert ego_motion(pos, ori, np.array([1]), np.array([0]))[0, 2] == pytest.approx(-0.1)
    back = ego_motion(pos, ori, np.array([1]), np.array([0]))[0]         # seen from the turned car, the start is behind
    assert back[0] == pytest.approx(-(np.cos(0.1) + 0.1 * np.sin(0.1)))


def test_turn_calibration_on_synthetic():
    c = turn_calibration(EPS, steps=10)
    assert c["turn_px_per_rad"] == pytest.approx(100) and c["correlation"] == pytest.approx(1)


def make_comma_folder(root, n_drives=16, segs_per_drive=2, n=40):
    """Fake comma2k19 layout: a car driving along +x at 1 m per saved frame, turning right 0.01 rad per saved frame."""
    for d in range(n_drives):
        for s in range(segs_per_drive):
            seg = root / f"Chunk_1_dongle_2018-01-{d + 1:02d}--00-00-00_{s}"
            seg.mkdir()
            frames = np.zeros((n, 6, 8, 3), np.uint8)
            frames[:] = (np.arange(n) + 100 * d)[:, None, None, None] % 256      # frame value = frame index (+ drive)
            t = np.arange(2 * n - 4) / 2                                  # stride 2; the last 2 saved frames have no pose
            yaw = 0.01 * t
            np.save(seg / "frames.npy", frames)
            np.savez(seg / "log.npz", stride=2, pos=np.stack([t, 0 * t, 0 * t], 1),
                     ori=np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], 1))


def test_comma_loader_holds_out_whole_drives(tmp_path):
    make_comma_folder(tmp_path)
    held = heldout_segments(str(tmp_path))
    assert sorted({s.rsplit("_", 1)[0][-20:] for s in held}) == ["2018-01-01--00-00-00", "2018-01-09--00-00-00"]
    assert len(held) == 4                                                # both segments of drives 1 and 9 (every 8th)
    eps = load_comma2k19(str(tmp_path), n_episodes=8, horizon=5, context=4, step=2)
    assert len(eps) == 8 and {e.group for e in eps} == {"Chunk_1_dongle_2018-01-01--00-00-00", "Chunk_1_dongle_2018-01-09--00-00-00"}
    for e in eps:
        assert e.context.shape == (4, 6, 8, 3) and e.future.shape == (5, 6, 8, 3) and e.actions.shape == (5, 3)
        idx = np.concatenate([e.context[:, 0, 0, 0], e.future[:, 0, 0, 0]]).astype(int)
        assert (np.diff(idx) % 256 == 2).all()                           # consecutive frames are `step` = 2 saved frames apart
        assert e.actions[:, 2] == pytest.approx(0.02)                    # 2 saved frames of 0.01 rad
        t0 = (idx[3] - (800 if "01-09" in e.group else 0)) % 256     # saved-frame index of the last context frame
        assert t0 + 5 * 2 <= 37                                          # the future never runs past the last pose
        fwd, right = e.actions[0, :2]
        assert fwd == pytest.approx(2 * np.cos(0.01 * t0)) and right == pytest.approx(-2 * np.sin(0.01 * t0))
    with pytest.raises(ValueError, match="only"):
        load_comma2k19(str(tmp_path), n_episodes=8, horizon=30)
    with pytest.raises(FileNotFoundError):
        load_comma2k19(str(tmp_path / "missing"))


def test_run_validates_input():
    with pytest.raises(ValueError, match="at least 2"):
        run(CopyLast(), EPS[:1])
    with pytest.raises(ValueError, match="contain 0"):
        run(CopyLast(), EPS, sweep_yaws=(-0.01, 0.01, 0.02))


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    main(["run", "--model", "wm_bench:SyntheticOracle", "--data", "synthetic", "--episodes", "6", "--horizon", "8", "--out", str(tmp_path)])
    out = json.loads((tmp_path / "wm_bench.json").read_text())
    assert out["results"]["wm_bench:SyntheticOracle"]["fidelity"]["psnr"]["mean"] == pytest.approx([PSNR_CAP] * 8)
    assert out["data_check"]["turn_px_per_rad"] == pytest.approx(100)
    md = (tmp_path / "wm_bench.md").read_text()
    assert md == to_markdown(out["results"]) and "| CopyLast |" in md and "100.00 [100.00, 100.00]" in md
    assert md in capsys.readouterr().out
