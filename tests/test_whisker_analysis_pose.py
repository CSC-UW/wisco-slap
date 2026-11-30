from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from wisco_slap.whisker_analysis import pose

ARC = np.array([0.0, 60.0, 120.0, 200.0])  # px from the follicle, per bodypart


def _pose(x: np.ndarray, y: np.ndarray, lik: np.ndarray | None = None) -> pose.Pose:
    """A Pose from (n_frames, 4) coordinates, y already positive-up."""
    return pose.Pose(
        parts=pose.WHISKER_PARTS,
        x=x,
        y=y,
        lik=np.full(x.shape, 0.9) if lik is None else lik,
        pcutoff=0.6,
        path="",
        scorer="",
    )


def _straight(angles_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Straight whiskers from (100, 50), one per frame, at the given angles."""
    a = np.radians(angles_deg)[:, None]
    return 100.0 + ARC * np.cos(a), 50.0 + ARC * np.sin(a)


def _arc(radius: float, n_frames: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """A whisker leaving the origin along +x and bending counter-clockwise."""
    x = radius * np.sin(ARC / radius)
    y = radius * (1.0 - np.cos(ARC / radius))
    return np.tile(x, (n_frames, 1)), np.tile(y, (n_frames, 1))


# ---------------------------------------------------------------- fit_whisker


def test_fit_whisker_recovers_the_angle_of_a_straight_whisker() -> None:
    angles = 30.0 + np.arange(20)
    fit = pose.fit_whisker(_pose(*_straight(angles)))

    assert fit.arc_s == pytest.approx(ARC, abs=1e-9)
    assert fit.arc_px == pytest.approx(200.0, abs=1e-9)
    assert fit.angle == pytest.approx(angles, abs=1e-8)
    assert fit.curvature == pytest.approx(np.zeros(20), abs=1e-9)
    assert fit.table["rmse_px"].to_numpy() == pytest.approx(np.zeros(20), abs=1e-6)
    assert fit.table["n_pts"].to_list() == [4] * 20


def test_fit_whisker_ignores_points_below_pcutoff() -> None:
    angles = np.full(20, 30.0)
    x, y = _straight(angles)
    lik = np.full(x.shape, 0.9)
    for frame, lost in ((5, [3]), (6, [2, 3]), (7, [1, 2, 3])):
        lik[frame, lost] = 0.1
        x[frame, lost] = y[frame, lost] = 9999.0  # must not reach the fit
    fit = pose.fit_whisker(_pose(x, y, lik))

    assert fit.table["n_pts"].to_list()[5:8] == [3, 2, 1]
    assert fit.angle[5] == pytest.approx(30.0, abs=1e-8)  # quadratic, 3 points
    assert fit.angle[6] == pytest.approx(30.0, abs=1e-8)  # straight-line fallback
    assert np.isnan(fit.angle[7])  # one point is not a whisker
    assert np.isnan(fit.table["rmse_px"][7])
    assert fit.curve(7)[0].size == 0


def test_fit_whisker_curvature_sign_and_size() -> None:
    radius = 500.0
    x, y = _arc(radius)
    ccw = pose.fit_whisker(_pose(x, y))
    cw = pose.fit_whisker(_pose(x, -y))

    assert ccw.curvature == pytest.approx(np.full(20, 1 / radius), rel=0.05)
    assert cw.curvature == pytest.approx(np.full(20, -1 / radius), rel=0.05)
    # the chord of an arc turns through half the arc's angle: 0.2 rad
    assert ccw.angle == pytest.approx(np.full(20, np.degrees(0.2)), abs=0.5)
    assert cw.angle == pytest.approx(-ccw.angle, abs=1e-9)


def test_fit_whisker_angle_rotates_with_the_camera() -> None:
    x, y = _arc(500.0)
    r = np.radians(40.0)
    xr = x * np.cos(r) - y * np.sin(r)
    yr = x * np.sin(r) + y * np.cos(r)
    base = pose.fit_whisker(_pose(x, y))
    turned = pose.fit_whisker(_pose(xr, yr))

    assert turned.angle - base.angle == pytest.approx(np.full(20, 40.0), abs=1e-8)
    assert turned.curvature == pytest.approx(base.curvature, abs=1e-12)


def test_fit_whisker_needs_frames_with_the_whole_chain() -> None:
    x, y = _straight(np.full(20, 30.0))
    lik = np.full(x.shape, 0.9)
    lik[:15, 0] = 0.1  # only 5 frames track every bodypart
    with pytest.raises(ValueError, match="only 5 frames"):
        pose.fit_whisker(_pose(x, y, lik))


def test_curve_comes_back_in_display_coordinates() -> None:
    x, y = _straight(np.full(20, 30.0))
    cx, cy = pose.fit_whisker(_pose(x, y)).curve(0, n=5)
    s = np.linspace(0.0, 200.0, 5)
    assert cx == pytest.approx(100.0 + s * np.cos(np.radians(30.0)), abs=1e-6)
    # Pose.y is positive up; the curve is handed back positive down
    assert cy == pytest.approx(-(50.0 + s * np.sin(np.radians(30.0))), abs=1e-6)


# ---------------------------------------------------------------- load_pose


def test_load_pose_orders_parts_and_flips_y(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("tables")
    parts_in_file = ["blob_end", "whisker_tip", *pose.WHISKER_PARTS[:3]]
    columns = pd.MultiIndex.from_product(
        [["DLC_net"], parts_in_file, ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    values = np.arange(3 * len(columns), dtype=float).reshape(3, len(columns))
    h5 = tmp_path / "whisker-1DLC_net.h5"
    pd.DataFrame(values, columns=columns).to_hdf(h5, key="df_with_missing")

    p = pose.load_pose(str(h5), pcutoff=0.5)
    assert p.scorer == "DLC_net"
    assert p.parts == pose.WHISKER_PARTS
    assert p.n_frames == 3
    # whisker_base is the third bodypart in the file: columns 6, 7, 8
    assert p.x[:, 0] == pytest.approx(values[:, 6])
    assert p.y[:, 0] == pytest.approx(-values[:, 7])
    assert p.lik[:, 0] == pytest.approx(values[:, 8])
    # blob_end is first in the file and last in WHISKER_PARTS
    assert p.x[:, 3] == pytest.approx(values[:, 0])

    with pytest.raises(KeyError, match="nose"):
        pose.load_pose(str(h5), parts=("whisker_base", "nose"))


# ---------------------------------------------------------------- find_pose_h5


def test_find_pose_h5_prefers_the_filtered_file(tmp_path: Path) -> None:
    video = str(tmp_path / "video" / "whisker-1.mp4")
    out = tmp_path / "dlc"
    out.mkdir()
    (out / "whisker-1DLC_net.h5").touch()
    filtered = out / "whisker-1DLC_net_filtered.h5"
    filtered.touch()
    (out / "pupil-1DLC_net.h5").touch()  # another video's: not a candidate

    assert Path(pose.find_pose_h5(video, search_dirs=[str(out)])) == filtered
    assert Path(pose.find_pose_h5(video, root=str(tmp_path))) == filtered


def test_find_pose_h5_takes_a_renamed_videos_output_only_if_alone(
    tmp_path: Path,
) -> None:
    video = str(tmp_path / "video" / "whisker-1.mp4")
    out = tmp_path / "dlc"
    out.mkdir()
    old_name = out / "antares-cam2DLC_net.h5"
    old_name.touch()

    with pytest.raises(FileNotFoundError, match="no DLC output for whisker-1.mp4"):
        pose.find_pose_h5(video, search_dirs=[str(out)])
    assert Path(pose.find_pose_h5(video, any_stem_dirs=[str(out)])) == old_name

    (out / "spica-cam2DLC_net.h5").touch()
    with pytest.raises(FileNotFoundError, match="output for 2 videos"):
        pose.find_pose_h5(video, any_stem_dirs=[str(out)])


# ---------------------------------------------------------------- rest


def test_resting_angle_follows_drift_through_a_displaced_stretch() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 600.0, 0.01)
    rest = 20.0 + 0.004 * t  # 2.4 deg of drift over the session
    angle = rest + rng.normal(0.0, 0.2, t.size)
    angle[(t >= 200) & (t < 290)] += 30.0  # stuck on the magnet for 90 s

    ref = pose.resting_angle(angle, t)
    assert np.abs(ref - rest).max() < 0.5


def test_resting_angle_at_the_wrap() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 300.0, 0.01)
    angle = pose.wrap180(179.5 + rng.normal(0.0, 0.5, t.size))  # straddles +/-180
    ref = pose.resting_angle(angle, t)
    assert np.abs(pose.wrap180(ref - 179.5)).max() < 0.5


def test_displaced_runs_bridges_tracking_gaps_and_drops_short_runs() -> None:
    t = np.arange(1000) * 0.01
    x = np.zeros(1000)
    x[100:300] = 25.0
    x[150:160] = np.nan  # tracking lost mid-run: still one run
    x[500:520] = 30.0  # 0.19 s: shorter than min_s
    x[700:800] = -22.0

    runs = pose.displaced_runs(x, t)
    assert runs["start_frame"].to_list() == [100, 700]
    assert runs["end_frame"].to_list() == [299, 799]
    assert runs["t_start"].to_numpy() == pytest.approx([1.0, 7.0], abs=1e-9)
    assert runs["dur_s"].to_numpy() == pytest.approx([1.99, 0.99], abs=1e-9)
    assert runs["median_deg"].to_list() == [25.0, -22.0]


def test_displaced_runs_with_nothing_displaced_keeps_numeric_columns() -> None:
    runs = pose.displaced_runs(np.zeros(1000), np.arange(1000) * 0.01)
    assert runs.height == 0
    assert runs.schema["median_deg"] == pl.Float64
    # what the template does with it next
    assert runs.with_columns(pl.col("median_deg").round(1)).height == 0


# ---------------------------------------------------------------- self_motion


def _session() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, 10.0, 0.002)  # 500 fps
    return t, np.zeros(t.size)


def test_self_motion_times_the_return_and_sees_prior_movement() -> None:
    t, x = _session()
    t_on = np.array([2.0, 5.0, 8.0])
    t_off = t_on + 0.02
    # The whisker starts to move 4 ms after the coil does (its electromechanical
    # delay). A step at t_on itself would not do: the pre window's last grid
    # point can land on t_on, and would then read the deflection as movement.
    x[(t >= 2.004) & (t < 2.034)] = 10.0  # released: back at once
    x[(t >= 5.004) & (t < 6.5)] = 10.0  # held out for 1.5 s
    moving = (t >= 7.6) & (t < 7.95)  # whisking before the third event
    x[moving] = 5.0 * np.sin(2 * np.pi * 10.0 * (t[moving] - 7.6))
    x[(t >= 8.004) & (t < 8.034)] = 10.0

    sm = pose.self_motion(x, t, t_on, t_off)
    pre, ret = sm["pre_range_deg"].to_list(), sm["return_ms"].to_list()

    assert pre[0] == pytest.approx(0.0, abs=1e-9)
    assert pre[1] == pytest.approx(0.0, abs=1e-9)
    assert pre[2] == pytest.approx(10.0, abs=0.5)  # peak to peak of a 5 deg sine
    # the deflection outlasts the 20 ms pulse by 14 ms; smoothing shifts it a little
    assert ret[0] == pytest.approx(14.0, abs=6.0)
    assert ret[1] == float("inf")
    assert ret[2] == pytest.approx(14.0, abs=6.0)


def test_self_motion_cannot_judge_a_window_with_no_frames() -> None:
    t, x = _session()
    keep = ~((t >= 3.7) & (t < 4.0))  # 300 ms of dropped frames before the event
    sm = pose.self_motion(x[keep], t[keep], np.array([4.0]), np.array([4.02]))
    assert sm["pre_range_deg"][0] is None
    assert sm.schema["pre_range_deg"] == pl.Float64


def test_return_limit_s_is_set_by_the_fast_majority() -> None:
    # four events return in 10 ms, one is held: lower quartile is still 10 ms
    assert pose.return_limit_s([10, 10, 10, 10, 400, np.inf, np.nan]) == (
        pytest.approx(2.0 * 0.010 + 0.05, abs=1e-12)
    )
    assert pose.return_limit_s([np.inf, np.nan]) == float("inf")


def test_wrap180() -> None:
    got = pose.wrap180([190.0, -190.0, 180.0, 540.0, 0.0])
    assert got == pytest.approx([-170.0, 170.0, -180.0, -180.0, 0.0], abs=1e-12)
    assert np.isnan(pose.wrap180(np.nan))
