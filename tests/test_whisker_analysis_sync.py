from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wisco_slap.whisker_analysis import sync

FS = 25_000.0  # strobe store sample rate
FPS = 500.0  # camera frame rate -> 50 samples per frame
PERIOD = int(FS / FPS)
FIRST = 100  # sample of the first strobe pulse


def _strobe(n_pulses: int, stray_at: int | None = None) -> np.ndarray:
    """A strobe line: unit pulses every PERIOD samples on a settling baseline."""
    n = FIRST + PERIOD * (n_pulses + 20)
    x = 0.6 * np.exp(-np.arange(n) / 250.0)  # AC-coupled input settling to 0
    for k in range(n_pulses):
        x[FIRST + PERIOD * k : FIRST + PERIOD * k + 12] = 1.0
    if stray_at is not None:
        x[stray_at : stray_at + 12] = 1.0
    return x


def _write_cam(
    root: Path, n_frames: int, dropped: tuple[int, ...] = (), info: bool = True
) -> None:
    """frames.csv (and info.json) for a cam2 of `n_frames` exposures, no mp4."""
    k = np.arange(n_frames)
    written = ~np.isin(k, dropped)
    pl.DataFrame({
        "frame_id": k,
        "status": np.where(written, "written", "dropped_queue_full"),
        "written_index": np.where(written, np.cumsum(written) - 1, -1),
        # stamped 3-6 ms after the exposure, never before it
        "host_time_s": k / FPS + 0.003 + (k % 7) * 0.0005,
        "camera_timestamp": k * 2_000_000,  # ns
    }).write_csv(root / "s-cam2.frames.csv")
    if info:
        (root / "s-cam2.info.json").write_text(
            json.dumps({
                "camera_fps": FPS,
                "applied_settings": {"exposure_us": 500.0},
                "start_wall_time_unix": 1_000_000.0,
            })
        )


def _block(x: np.ndarray) -> SimpleNamespace:
    """Stand-in for a tdt.read_block result carrying a Wav2 strobe."""
    return SimpleNamespace(streams=SimpleNamespace(Wav2=SimpleNamespace(data=x, fs=FS)))


def _cam_sync(exposure_times: np.ndarray, written: np.ndarray) -> sync.CamSync:
    return sync.CamSync(
        cam="cam2",
        stem="s-cam2",
        df=pl.DataFrame(),
        info={},
        fs=FS,
        period=PERIOD,
        onsets=exposure_times * FS,
        exposure_times=exposure_times,
        written=written,
        frame_times=exposure_times[written],
        video_path="",
        tdt_to_unix=1000.0,
    )


# ---------------------------------------------------------------- strobe


def test_strobe_onsets_keeps_opening_pulses_on_a_settling_baseline() -> None:
    # The baseline starts at 0.6 of the pulse height: a fixed re-arm threshold
    # would sit below it and miss the first pulses, shifting every frame.
    onsets = sync.strobe_onsets(_strobe(200), PERIOD)
    assert np.array_equal(onsets, FIRST + PERIOD * np.arange(200))


def test_main_pulse_train_drops_a_stray_pulse() -> None:
    stray = FIRST + PERIOD * 210
    onsets = sync.strobe_onsets(_strobe(200, stray_at=stray), PERIOD)
    assert stray in onsets
    train = sync.main_pulse_train(onsets, PERIOD)
    assert np.array_equal(train, FIRST + PERIOD * np.arange(200))


# ---------------------------------------------------------------- sync_camera


def test_sync_camera_places_written_frames_on_the_block_clock(
    tmp_path: Path,
) -> None:
    _write_cam(tmp_path, 100, dropped=(40, 41))
    # one pulse more than logged frames: the exposure EndAcquisition cut off
    cs = sync.sync_camera(_block(_strobe(101)), tmp_path, cam="cam2")

    expected = (FIRST + PERIOD * np.arange(100)) / FS
    assert cs.n_exposures == 100
    assert cs.n_frames == 98
    assert cs.n_surplus_pulses == 1
    assert cs.exposure_times == pytest.approx(expected, abs=1e-12)
    assert cs.frame_times == pytest.approx(np.delete(expected, [40, 41]), abs=1e-12)
    assert not cs.written[[40, 41]].any()
    # host stamps lag by at least 3 ms and the first pulse is at 4 ms
    assert cs.tdt_to_unix == pytest.approx(1_000_000.0 + 0.003 - 0.004, abs=1e-6)


def test_sync_camera_rejects_a_pulse_count_that_does_not_match(
    tmp_path: Path,
) -> None:
    _write_cam(tmp_path, 100)
    dat = _block(_strobe(105))
    with pytest.raises(ValueError, match="105 strobe pulses vs 100 logged frames"):
        sync.sync_camera(dat, tmp_path, cam="cam2")

    cs = sync.sync_camera(dat, tmp_path, cam="cam2", tail_surplus=True)
    assert cs.n_surplus_pulses == 5
    assert cs.frame_times[0] == pytest.approx(FIRST / FS, abs=1e-12)
    assert cs.n_frames == 100


def test_sync_camera_without_info_json_needs_an_exposure(tmp_path: Path) -> None:
    _write_cam(tmp_path, 100, info=False)
    dat = _block(_strobe(100))
    with pytest.raises(FileNotFoundError, match="info.json"):
        sync.sync_camera(dat, tmp_path, cam="cam2")

    cs = sync.sync_camera(dat, tmp_path, cam="cam2", exposure_us=500)
    assert cs.info["camera_fps"] == pytest.approx(FPS)
    assert cs.period == pytest.approx(PERIOD)
    assert np.isnan(cs.tdt_to_unix)
    assert cs.n_frames == 100


# ---------------------------------------------------------------- coil TTL


def test_deflection_pulses_groups_a_burst_into_one_event() -> None:
    fs = 1000.0
    mag = np.zeros(10_000)
    mag[1000:1020] = 1  # a single
    for start in (3000, 3100, 3200):  # a burst, pulses 100 ms apart
        mag[start : start + 20] = 1
    mag[9990:] = 1  # still high when the block ends

    t_on, t_off, event = sync.deflection_pulses(mag, fs)
    assert t_on == pytest.approx([1.0, 3.0, 3.1, 3.2, 9.99], abs=1e-9)
    assert t_off == pytest.approx([1.02, 3.02, 3.12, 3.22, 10.0], abs=1e-9)
    assert event.tolist() == [0, 1, 1, 1, 2]

    # a store read as (1, n_samples) gives the same answer
    t_on_2d, _, event_2d = sync.deflection_pulses(mag[None, :], fs)
    assert t_on_2d == pytest.approx(t_on, abs=1e-12)
    assert event_2d.tolist() == event.tolist()


def test_deflection_pulses_on_a_silent_line() -> None:
    t_on, t_off, event = sync.deflection_pulses(np.zeros(100), 1000.0)
    assert t_on.size == t_off.size == event.size == 0


def test_deflection_frames_matches_pulses_to_exposures() -> None:
    exposure_times = 0.002 + 0.002 * np.arange(10)  # 2, 4, ... 20 ms
    written = np.ones(10, dtype=bool)
    written[4] = False  # the 10 ms exposure was dropped
    cs = _cam_sync(exposure_times, written)

    fs = 10_000.0
    mag = np.zeros(400)
    for start in (10, 71, 113):  # onsets at 1.0, 7.1 and 11.3 ms
        mag[start : start + 10] = 1
    log = pl.DataFrame(
        {
            "host_time_unix": [1000.0, 1000.010],
            "mode": ["single", "burst"],
            "strength_pct": [50, 100],
            "force_pct": [None, None],
        },
        schema_overrides={"force_pct": pl.Float64},
    )

    d = sync.deflection_frames(mag, fs, cs, log, gap_s=0.003)
    assert d.height == 3
    assert d["event_idx"].to_list() == [0, 1, 2]
    assert d["width_ms"].to_numpy() == pytest.approx([1.0, 1.0, 1.0], abs=1e-9)

    # before the first exposure: no frame to give it
    before = d.row(0, named=True)
    assert before["exposure_idx"] == -1
    assert before["frame_idx"] == -1
    assert not before["in_video"]
    assert np.isnan(before["dt_ms"])

    # 7.1 ms: inside the 6 ms exposure, which is mp4 frame 2
    hit = d.row(1, named=True)
    assert hit["exposure_idx"] == 2
    assert hit["frame_idx"] == 2
    assert hit["in_video"]
    assert hit["dt_ms"] == pytest.approx(1.1, abs=1e-6)

    # 11.3 ms: inside the dropped 10 ms exposure -> last written frame before it
    dropped = d.row(2, named=True)
    assert dropped["exposure_idx"] == 4
    assert dropped["frame_idx"] == 3
    assert not dropped["in_video"]
    assert dropped["dt_ms"] == pytest.approx(1.3, abs=1e-6)

    # each event takes the latest log row at or before it
    assert d["mode"].to_list() == ["single", "single", "burst"]
    assert d["strength_pct"].to_list() == [50, 50, 100]


# ---------------------------------------------------------------- clocks


def _pulses_and_log(seed: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
    """40 irregular coil pulses and the unix time each was logged at."""
    rng = np.random.default_rng(seed)
    fs = 1000.0
    onset = np.cumsum(rng.integers(1500, 6000, size=40))  # samples; gaps 1.5-6 s
    mag = np.zeros(onset[-1] + 1000)
    for s in onset:
        mag[s : s + 20] = 1
    lag = rng.uniform(0.0, 0.12, size=40)  # each row is written 0-120 ms late
    lag[0] = 0.0
    return mag, fs, onset / fs + lag


def _log(host: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"host_time_unix": host})


def test_tdt_unix_offset_from_log_pairs_rows_by_position() -> None:
    mag, fs, logged = _pulses_and_log()
    offset = 1_700_000_000.0
    got = sync.tdt_unix_offset_from_log(mag, fs, _log(logged + offset))
    assert got == pytest.approx(offset, abs=1e-5)


def test_tdt_unix_offset_from_log_survives_unlogged_pulses() -> None:
    # five pulses have no log row, so row k is no longer pulse k
    mag, fs, logged = _pulses_and_log()
    offset = 1_700_000_000.0
    kept = np.delete(logged, [7, 8, 20, 31, 39])
    got = sync.tdt_unix_offset_from_log(mag, fs, _log(kept + offset))
    assert got == pytest.approx(offset, abs=0.02)


def test_tdt_unix_offset_from_log_rejects_another_blocks_log() -> None:
    mag, fs, _ = _pulses_and_log(seed=0)
    _, _, other = _pulses_and_log(seed=1)
    with pytest.raises(ValueError, match="not this block's deflections"):
        sync.tdt_unix_offset_from_log(mag, fs, _log(other[:33] + 1_700_000_000.0))


def test_floor_fit_follows_the_floor_of_late_running_stamps() -> None:
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 100.0, 2001)
    slope, intercept = 1.00002, 1_700_000_000.0
    jitter = rng.exponential(0.01, size=x.size)  # stamps run late, never early
    fn, got_slope = sync.floor_fit(x, intercept + slope * x + jitter)

    assert got_slope == pytest.approx(slope, abs=2e-5)
    # a plain fit would sit the mean jitter (10 ms) above the true line
    assert fn(50.0) == pytest.approx(intercept + slope * 50.0, abs=2e-3)


# ---------------------------------------------------------------- files


def _touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_find_session_finds_the_block_and_every_run_log(tmp_path: Path) -> None:
    block = _touch(tmp_path / "ephys" / "ephys-1" / "blk.tsq").parent
    run1 = _touch(tmp_path / "whisker_stim" / "stim" / "run1" / "deflections.csv")
    run2 = _touch(tmp_path / "whisker_stim" / "stim" / "run2" / "deflections.csv")
    _touch(tmp_path / ".venv" / "junk" / "deflections.csv")  # hidden: not entered

    with pytest.raises(FileNotFoundError, match="2 deflections.csv"):
        sync.find_session(tmp_path)

    paths = sync.find_session(tmp_path, many_logs=True)
    assert Path(paths.block) == block.resolve()
    assert [Path(d) for d in paths.log_dirs] == [
        run1.parent.resolve(),
        run2.parent.resolve(),
    ]
    assert paths.log_dir == paths.log_dirs[0]

    only = sync.find_session(tmp_path, log_dir=run2.parent)
    assert only.log_dirs == (str(run2.parent),)


def test_find_session_without_a_stimulator_log(tmp_path: Path) -> None:
    _touch(tmp_path / "blk.tsq")
    paths = sync.find_session(tmp_path)
    assert paths.log_dir is None
    assert paths.log_dirs == ()


def test_load_deflection_log_merges_runs_in_time_order(tmp_path: Path) -> None:
    header = "seq,pc_unix_s,mode,strength_pct\n"
    late = _touch(
        tmp_path / "run1" / "deflections.csv",
        header + "0,300.5,burst,100\n1,301.5,burst,100\n",
    )
    early = _touch(
        tmp_path / "run2" / "deflections.csv", header + "0,100.25,single,50\n"
    )

    log = sync.load_deflection_log([late.parent, early.parent])
    assert log.columns == ["host_time_unix", "mode", "strength_pct", "force_pct"]
    assert log["host_time_unix"].to_list() == [100.25, 300.5, 301.5]
    assert log["mode"].to_list() == ["single", "burst", "burst"]
    assert log["strength_pct"].to_list() == [50, 100, 100]
    assert log.schema["force_pct"] == pl.Float64
    assert log["force_pct"].null_count() == 3
