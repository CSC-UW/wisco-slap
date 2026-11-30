"""Align FLIR camera frames, TDT strobe channels, and whisker-stimulator events.

Every camera exposure raises a strobe pulse on a TDT analog channel, so the
strobe train is the bridge between the video's frame index and the TDT block
clock. The frames.csv written alongside each video says which of those
exposures actually reached the mp4.

Nothing here reads the block itself: the functions take the object returned by
``tdt.read_block`` (or a store's samples), so the caller chooses which stores
to load.
"""

from __future__ import annotations

import fnmatch
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.ndimage import maximum_filter1d, minimum_filter1d

# Which TDT stream carries each camera's exposure strobe.
CAM_STORES = {"cam1": "Wav1", "cam2": "Wav2"}

# What each camera's files are called, less the .frames.csv / .mp4 / .info.json
# ending: "<session>-cam2" as the recording script writes them, "whisker-1" /
# "pupil-1" once they are filed in an experiment folder.
CAM_FILES = {"cam1": ("*-cam1", "pupil-[0-9]*"), "cam2": ("*-cam2", "whisker-[0-9]*")}


def strobe_onsets(
    x, period_samples, window_periods=3.0, hi_frac=0.60, lo_frac=0.30, min_amp_frac=0.40
):
    """Sample index of each strobe pulse's rising edge (Schmitt trigger).

    Thresholds follow a *local* baseline and pulse amplitude rather than being
    fixed. That matters at acquisition start: the input is AC-coupled, so the
    baseline settles over the first ~15 frames while the pulse tops stay put.
    Any global re-arm threshold sits below that early baseline and swallows the
    opening pulses -- 7 of them on cam2 of whisker_test3, which would have
    shifted the whole video by 8 frames against the traces.

    `min_amp_frac` gates out stretches with no real pulse activity, including
    the DC level the input settles to after acquisition ends.
    """
    x = np.asarray(x, dtype=float)
    w = max(3, int(round(window_periods * period_samples)) | 1)  # odd window
    base = minimum_filter1d(x, w, mode="nearest")
    peak = maximum_filter1d(x, w, mode="nearest")
    amp = peak - base

    mark = np.zeros(x.size, dtype=np.int8)  # +1 above hi, -1 below lo, 0 between
    mark[x > base + hi_frac * amp] = 1
    mark[x < base + lo_frac * amp] = -1
    idx = np.flatnonzero(mark)
    if idx.size == 0:
        return np.empty(0, dtype=np.int64)
    vals = mark[idx]
    first_of_run = np.concatenate([[True], vals[1:] != vals[:-1]])
    onsets = idx[first_of_run][vals[first_of_run] == 1].astype(np.int64)
    return onsets[amp[onsets] >= min_amp_frac * np.percentile(amp, 90)]


def main_pulse_train(onsets, period_samples, gap_factor=1.5):
    """Longest run of regularly spaced onsets, discarding strays."""
    if onsets.size == 0:
        return onsets
    brk = np.flatnonzero(np.diff(onsets) > gap_factor * period_samples)
    starts = np.concatenate([[0], brk + 1])
    ends = np.concatenate([brk, [onsets.size - 1]])
    k = int(np.argmax(ends - starts))
    return onsets[starts[k] : ends[k] + 1]


def find_files(root, pattern):
    """Every file under `root`, at any depth, whose name matches `pattern`.

    `pattern` may be several patterns; a file matching any of them counts.
    Hidden folders (.venv, .git, ...) are not entered.
    """
    patterns = (pattern,) if isinstance(pattern, str) else tuple(pattern)
    hits = []
    for d, subdirs, files in os.walk(root):
        subdirs[:] = [s for s in subdirs if not s.startswith(".")]
        hits += [
            Path(d) / f for f in files if any(fnmatch.fnmatch(f, p) for p in patterns)
        ]
    return sorted(hits)


def find_one(root, pattern, what, fix=""):
    """The single file under `root` matching `pattern`; raise if 0 or several."""
    hits = find_files(root, pattern)
    if len(hits) == 1:
        return hits[0]
    found = (
        "none" if not hits else f"{len(hits)}:\n    " + "\n    ".join(map(str, hits))
    )
    name = pattern if isinstance(pattern, str) else " or ".join(pattern)
    raise FileNotFoundError(
        f"expected one {what} ({name}) under {root}, found {found}"
        + (f"\n{fix}" if fix else "")
    )


@dataclass
class SessionPaths:
    """Where one session's files are, however its folder is arranged."""

    root: str  # folder everything was searched from
    block: str  # folder holding the TDT block (.tsq/.tev/...)
    log_dir: str | None  # folder holding deflections.csv; None for an older
    # stimulator, which wrote a *-whisker.csv instead
    log_dirs: tuple = ()  # every such folder, when the stimulator was started
    # more than once during the block; log_dir is the first


def find_session(root, block=None, log_dir=None, many_logs=False):
    """Locate a session's TDT block and stimulator log anywhere under `root`.

    Nothing is assumed about subfolders: the block is whichever folder holds a
    ``.tsq``, the stimulator log whichever holds a ``deflections.csv``. Camera
    files are found the same way by `load_cam`, and the DLC ``.h5`` by
    :func:`wisco_slap.whisker_analysis.pose.find_pose_h5` (``root=...``). Pass
    `block` / `log_dir` only to choose between several under one root.

    `many_logs` accepts several ``deflections.csv`` under one root -- one TDT
    block spanning several runs of the stimulator -- and returns them all in
    ``log_dirs``, for `load_deflection_log`. `log_dir` may then be a list too.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"session folder {root} does not exist")
    if block is None:
        block = find_one(
            root,
            "*.tsq",
            "TDT block",
            "Point SESSION_DIR at one session, or set BLOCK_PATH.",
        ).parent
    if log_dir is None:
        logs = find_files(root, "deflections.csv")
        if len(logs) > 1 and not many_logs:
            raise FileNotFoundError(
                f"{len(logs)} deflections.csv under {root}:\n    "
                + "\n    ".join(map(str, logs))
                + "\nPoint SESSION_DIR at one session, or set LOG_DIR."
            )
        log_dirs = tuple(str(p.parent) for p in logs)
    elif isinstance(log_dir, (str, os.PathLike)):
        log_dirs = (str(log_dir),)
    else:
        log_dirs = tuple(str(d) for d in log_dir)
    return SessionPaths(
        root=str(root),
        block=str(block),
        log_dir=log_dirs[0] if log_dirs else None,
        log_dirs=log_dirs,
    )


def load_deflection_log(log_dirs):
    """Every ``deflections.csv`` in `log_dirs` as one log, in firing order.

    One row per deflection, on the host PC unix clock, with the columns
    `deflection_frames` expects. The file has no force column, so `force_pct`
    is null. Several folders are several runs of the stimulator during one
    block; their rows are put in time order.
    """
    return pl.concat([
        pl.read_csv(Path(d) / "deflections.csv", infer_schema_length=None).select(
            host_time_unix=pl.col("pc_unix_s").cast(pl.Float64),
            mode=pl.col("mode").cast(pl.String),
            strength_pct=pl.col("strength_pct").cast(pl.Int64),
            force_pct=pl.lit(None, dtype=pl.Float64),
        )
        for d in log_dirs
    ]).sort("host_time_unix")


def info_from_frames(df, exposure_us):
    """Stand-in for a missing info.json, from what frames.csv can supply.

    The recording script writes info.json as it exits, so a run that was
    killed has none. The frame rate is recovered from the camera's hardware
    timestamps; the exposure cannot be and has to be given. There is no
    ``start_wall_time_unix``, so such a camera cannot place the TDT clock on
    the host clock -- see `tdt_unix_offset_from_log`.
    """
    fid = df["frame_id"].to_numpy()
    ts = df["camera_timestamp"].to_numpy()
    step = np.diff(fid)
    ok = step > 0
    return {
        "camera_fps": float(1e9 / np.median(np.diff(ts)[ok] / step[ok])),
        "applied_settings": {"exposure_us": float(exposure_us)},
        "reconstructed": True,
    }


def _cam_files(root, cam, exposure_us=None):
    """frames.csv, info and the mp4 path for one camera, found under `root`."""
    csv = find_one(
        root,
        [f"{p}.frames.csv" for p in CAM_FILES.get(cam, (f"*-{cam}",))],
        f"{cam} frame log",
        "Point SESSION_DIR at one session.",
    )
    stem = csv.name.removesuffix(".frames.csv")
    df = pl.read_csv(csv)

    def beside_or_under(name):
        if (csv.parent / name).exists():
            return csv.parent / name
        hits = find_files(root, name)
        return hits[0] if hits else None

    info_path = beside_or_under(f"{stem}.info.json")
    if info_path is not None:
        info = json.loads(info_path.read_text())
    elif exposure_us is not None:
        info = info_from_frames(df, exposure_us)
    else:
        raise FileNotFoundError(
            f"{cam}: no {stem}.info.json under {root} (the recording script "
            f"writes it on exit). Pass exposure_us to go on without it."
        )
    video = beside_or_under(f"{stem}.mp4") or csv.parent / f"{stem}.mp4"
    return df, info, stem, str(video)


def load_cam(root, cam, exposure_us=None):
    """frames.csv, info.json, and filename stem for one camera of this session.

    The files may sit anywhere under `root` -- in the TDT block folder, beside
    it, or in a folder of their own.
    """
    return _cam_files(root, cam, exposure_us)[:3]


def video_frame_count(path):
    """Frames that can be read from an mp4; None if it is absent or will not open.

    The container's own count is checked against the last 60 frames, since a
    repaired file can list a final frame that does not decode.
    """
    import cv2

    if not Path(path).exists():
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = max(n - 60, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        k = 0
        while cap.grab():
            k += 1
        if k == 0 and start > 0:  # count is off by more than that: decode it all
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            start = 0
            while cap.grab():
                k += 1
        return start + k
    finally:
        cap.release()


def _written_mask(df, video_path, cam):
    """Bool per exposure: did it reach the mp4. Also how many did not flush.

    frames.csv marks a frame "written" when it is handed to the encoder. If
    the recording was killed before the encoder finished, the last of those
    never reached the file, so the mp4 is shorter than the log says. They are
    taken to be the final ones and cleared here, which keeps `written` and
    `frame_times` 1:1 with the video (and with a DLC .h5 made from it).
    """
    w = df.filter(pl.col("status") == "written")
    written = np.zeros(df.height, dtype=bool)
    written[w["frame_id"].to_numpy()] = True
    n_video = video_frame_count(video_path)
    if n_video is None and Path(video_path).exists():
        # frame times for a video nobody can read would be unchecked against
        # it, and wrong by the unflushed frames once it is repaired
        raise ValueError(
            f"{cam}: {Path(video_path).name} will not open (not "
            f"finalised? no moov atom). Repair it, or move it out "
            f"of the session folder to sync without the video"
        )
    if n_video is None or n_video == w.height:
        return written, 0
    if n_video > w.height:
        raise ValueError(
            f"{cam}: the mp4 has {n_video} frames but frames.csv "
            f"marks only {w.height} as written"
        )
    written[w.filter(pl.col("written_index") >= n_video)["frame_id"].to_numpy()] = False
    return written, w.height - n_video


def tdt_unix_offset(exposure_onsets, df, fs, info, pct=1.0):
    """Seconds to add to a TDT time to get host unix time.

    Anchored on the camera, which straddles both clocks: every exposure has a
    strobe pulse (TDT) and a host_time_s (PC), so their difference is the
    offset. host_time_s is stamped after exposure + transfer, so it runs late
    by a positive latency -- a low percentile is nearer the truth than the
    median. Don't use the TDT block's own start_date: utc_start_time is only
    1-second resolution, coarser than the whole alignment.
    """
    host = df["host_time_s"].to_numpy()
    off = info["start_wall_time_unix"] + host - exposure_onsets[: df.height] / fs
    return float(np.percentile(off, pct))


def tdt_unix_offset_from_log(mag, fs_mag, log, gap_s=0.25):
    """Seconds to add to a TDT time to get host unix time, from the stimulator.

    For a session whose camera has no info.json and so no host start time.
    Needs a per-deflection log (deflections.csv): row k is paired with TTL
    pulse k, and each row is written 0-120 ms after its pulse (a sine gate at
    its end, ~2 s), so the smallest difference is the nearest to the truth.
    Good to a few tens of ms, which is all the mode/strength labelling needs.

    When the counts differ -- pulses fired outside any logged run, or a log
    with rows from before the block -- rows cannot be paired by position. The
    offset is then the one difference that most row/pulse pairs share: the
    gaps between deflections are irregular, so only the true offset lines up
    more than a handful of them.
    """
    t_on, _, _ = deflection_pulses(mag, fs_mag, gap_s=gap_s)
    host = log["host_time_unix"].to_numpy()
    if host.size == 0 or t_on.size == 0:
        raise ValueError(
            f"{host.size} log rows vs {t_on.size} TTL pulses: "
            f"cannot pair them to place the TDT clock"
        )
    if host.size == t_on.size:
        d = host - t_on
        if d.max() - d.min() <= 3.0:
            return float(d.min())
    bin_s = 0.5
    d = (host[:, None] - t_on[None, :]).ravel()
    d0 = d.min()
    keys, counts = np.unique(
        np.floor((d - d0) / bin_s).astype(np.int64), return_counts=True
    )
    # the true offset can straddle two bins, so score each bin with its neighbour
    pair = counts + np.where(
        np.append(np.diff(keys) == 1, False), np.append(counts[1:], 0), 0
    )
    k = int(np.argmax(pair))
    if pair[k] < 0.5 * min(host.size, t_on.size):
        raise ValueError(
            f"{host.size} log rows vs {t_on.size} TTL pulses, and no single clock "
            f"offset lines up even half of them (best: {pair[k]}): this log is "
            f"not this block's deflections"
        )
    lo = d0 + keys[k] * bin_s
    return float(np.percentile(d[(d >= lo - bin_s) & (d < lo + 2 * bin_s)], 1.0))


@dataclass
class CamSync:
    """One camera's frames placed on the TDT block clock."""

    cam: str
    stem: str
    df: pl.DataFrame
    info: dict
    fs: float
    period: float  # strobe samples per frame
    onsets: np.ndarray  # sample index per exposure (index == frame_id)
    exposure_times: np.ndarray  # seconds per exposure, dropped ones included
    written: np.ndarray  # bool per exposure: did it reach the mp4
    frame_times: np.ndarray  # seconds per mp4 frame (1:1 with the video)
    video_path: str
    tdt_to_unix: float  # NaN when the camera has no info.json to give it
    n_surplus_pulses: int = 0  # strobe pulses after the last logged frame
    n_unflushed: int = 0  # logged as written but absent from the mp4

    @property
    def n_exposures(self):
        return self.exposure_times.size

    @property
    def n_frames(self):
        return self.frame_times.size

    @property
    def out_stem(self):
        """Path prefix for files written beside this camera's video."""
        return f"{Path(self.video_path).parent.as_posix()}/{self.stem}"


def sync_camera(
    dat, root, cam="cam2", store=None, tail_surplus=False, exposure_us=None
):
    """Build a :class:`CamSync` from a loaded TDT block.

    `dat` is the object from ``tdt.read_block``; it must include the camera's
    strobe store (Wav1 for cam1, Wav2 for cam2). `root` is any folder the
    camera's files sit under, at any depth -- the block folder or the session
    folder above it.

    Two allowances for a recording that was not shut down cleanly, both off
    unless asked for:

    `tail_surplus`: accept more strobe pulses than logged frames. The camera
    kept exposing after the frame log stopped, so the extra pulses trail the
    last frame; frame 0 stays on the first pulse of the train. The count
    check this relaxes is the only thing that catches a mis-detected strobe,
    so confirm the result against the video (`pulse_motion`).

    `exposure_us`: used, with a frame rate taken from the camera timestamps,
    when there is no info.json. `tdt_to_unix` is then NaN.
    """
    store = store or CAM_STORES[cam]
    df, info, stem, video_path = _cam_files(root, cam, exposure_us)
    st = getattr(dat.streams, store)
    x = np.asarray(st.data)
    x = x[0] if x.ndim > 1 else x
    fs = float(st.fs)
    period = fs / info["camera_fps"]

    onsets = main_pulse_train(strobe_onsets(x, period), period)
    n = df.height
    if not np.array_equal(df["frame_id"].to_numpy(), np.arange(n)):
        raise ValueError(
            f"{cam}: frame_id in frames.csv is not contiguous from 0, "
            f"so frames cannot be matched to strobe pulses by count"
        )
    # The strobe fires on ExposureActive, so a final exposure cut off by
    # EndAcquisition pulses with no frame behind it. frame_id is contiguous
    # from 0 with lost_before_host == 0, so any surplus is at the tail.
    if onsets.size not in (n, n + 1) and not (tail_surplus and onsets.size > n):
        raise ValueError(
            f"{cam}: {onsets.size} strobe pulses vs {n} logged frames"
            + (
                "; if the camera went on exposing after its log stopped, "
                "tail_surplus=True ignores the extra pulses"
                if onsets.size > n
                else ""
            )
        )
    surplus = onsets.size - n
    onsets = onsets[:n]

    written, unflushed = _written_mask(df, video_path, cam)

    return CamSync(
        cam=cam,
        stem=stem,
        df=df,
        info=info,
        fs=fs,
        period=period,
        onsets=onsets,
        exposure_times=onsets / fs,
        written=written,
        frame_times=onsets[written] / fs,
        video_path=video_path,
        tdt_to_unix=(
            tdt_unix_offset(onsets, df, fs, info)
            if "start_wall_time_unix" in info
            else float("nan")
        ),
        n_surplus_pulses=surplus,
        n_unflushed=unflushed,
    )


def floor_fit(x, y, keep_pct=10.0, floor_pct=1.0, iters=5):
    """Line along the floor of y(x), for y that runs late by a positive jitter.

    Host timestamps are stamped after exposure + transfer + scheduling, so they
    scatter above the true line, never below it. Refitting on the lowest
    `keep_pct` of residuals walks the fit down onto that floor; the intercept
    is then set so `floor_pct` of points sit under it. Returns
    ``(fn, slope)``, where ``fn(x)`` evaluates the line.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x0, y0 = x[0], y[0]  # centre: unix seconds lose precision in polyfit
    X, Y = x - x0, y - y0
    m = np.ones(X.size, dtype=bool)
    for _ in range(iters):
        b, a = np.polyfit(X[m], Y[m], 1)
        r = Y - (a + b * X)
        m = r <= np.percentile(r, keep_pct)
    b, a = np.polyfit(X[m], Y[m], 1)
    a += np.percentile(Y - (a + b * X), floor_pct)
    return (lambda xx: y0 + a + b * (np.asarray(xx, dtype=float) - x0)), b


def clock_exposure_times(block_path, cam, ref: CamSync):
    """Exposure times for `cam` on the TDT clock, without its strobe.

    Two hops, each a floor fit so host-stamp jitter drops out:
      camera hardware clock -> PC clock   (this camera's frames.csv)
      PC clock -> TDT clock               (`ref`, a camera whose strobe WAS
                                           recorded)
    Both correct for clock drift (~15 ppm camera vs TDT, ~20 ppm PC vs TDT),
    which a frame_id / fps count would not: over a 48 min session that alone
    is ~40 ms.

    What the hops cannot recover is a constant: each camera's host stamps lag
    its exposure by a different latency, and the two cameras' start stamps are
    not taken together. On sessions with both strobes recorded the result came
    out early by a constant 58.5-58.7 ms with only +-0.25 ms (p1-p99) of
    per-frame error, so add a calibrated `offset_s` -- see
    `sync_camera_from_clock`.
    """
    df, info, stem, video_path = _cam_files(block_path, cam)
    if "start_wall_time_unix" not in ref.info:
        raise ValueError(
            f"{ref.cam} has no info.json, so it cannot carry "
            f"{cam}'s clock onto the TDT block"
        )
    pc_of_tdt, rate = floor_fit(
        ref.exposure_times,
        ref.info["start_wall_time_unix"] + ref.df["host_time_s"].to_numpy(),
    )
    cam_s = (df["camera_timestamp"].to_numpy() - df["camera_timestamp"][0]) * 1e-9
    pc_of_cam, _ = floor_fit(
        cam_s, info["start_wall_time_unix"] + df["host_time_s"].to_numpy()
    )
    return (pc_of_cam(cam_s) - pc_of_tdt(0.0)) / rate, df, info, stem, video_path


def sync_camera_from_clock(dat, block_path, cam, ref: CamSync, offset_s, store=None):
    """A :class:`CamSync` for a camera whose strobe was not recorded.

    Exposure times come from `clock_exposure_times`, shifted by `offset_s`.
    Calibrate `offset_s` against something visible in the video that is
    locked to a TDT event -- the whisker's motion onset after a coil pulse, via
    `pulse_motion` -- and say where the number came from. `onsets` are
    synthetic sample indices on the camera's strobe store, kept so the result
    is a drop-in for `sync_camera`'s.
    """
    t, df, info, stem, video_path = clock_exposure_times(block_path, cam, ref)
    t = t + offset_s
    st = getattr(dat.streams, store or CAM_STORES.get(cam, ""), None)
    fs = float(st.fs) if st is not None else float("nan")
    written, unflushed = _written_mask(df, video_path, cam)
    return CamSync(
        cam=cam,
        stem=stem,
        df=df,
        info=info,
        fs=fs,
        period=fs / info["camera_fps"],
        onsets=t * fs,
        exposure_times=t,
        written=written,
        frame_times=t[written],
        video_path=video_path,
        tdt_to_unix=ref.tdt_to_unix,
        n_unflushed=unflushed,
    )


def synthetic_strobe(sync: CamSync, t):
    """0/1 on the `t` axis, high while each exposure's shutter is open.

    For display: what the strobe line would have recorded, drawn from
    `sync.exposure_times`. Dropped exposures are included -- the camera still
    exposed them -- just as a real strobe would show them.
    """
    t = np.asarray(t, dtype=float)
    exp_s = sync.info["applied_settings"]["exposure_us"] * 1e-6
    on = np.searchsorted(t, sync.exposure_times)
    off = np.searchsorted(t, sync.exposure_times + exp_s)
    d = np.zeros(t.size + 1, dtype=np.int32)
    np.add.at(d, on, 1)
    np.add.at(d, off, -1)
    return (np.cumsum(d[:-1]) > 0).astype(np.float32)


def pulse_motion(
    sync: CamSync,
    t_on,
    win=(-0.2, 0.25),
    base=(-0.2, -0.12),
    n_roi=80,
    roi_frac=0.01,
    ds=2,
    bin_s=0.0005,
):
    """Pulse-locked whisker motion in the video, on the sync's clock.

    For each pulse onset in `t_on` (TDT s), reads the frames in `win` and
    measures mean |frame - pre-pulse baseline| over an ROI: the `roi_frac` of
    pixels that change most after the first `n_roi` pulses, i.e. the whisker.
    Frames are placed at their exposure midpoint, and because pulses land at
    random phase within the 2 ms frame period, binning over many pulses
    resolves the onset well below one frame.

    Returns ``(centres_s, curve, onsets)``: the binned, 2.5 ms-smoothed curve
    and the times it first crosses 10 / 20 / 50 % of its peak. On a correctly
    synced camera the 10 % onset is the coil's electromechanical delay -- 2.8
    ms on whisker_test3, where cam2's strobe was recorded.
    """
    import cv2

    mid = sync.exposure_times + sync.info["applied_settings"]["exposure_us"] * 5e-7
    mp4 = np.cumsum(sync.written) - 1
    cap = cv2.VideoCapture(sync.video_path)

    def frames(t0):
        ids = np.arange(
            np.searchsorted(mid, t0 + win[0]), np.searchsorted(mid, t0 + win[1])
        )
        ids = ids[sync.written[ids]]
        if ids.size == 0:
            return None, None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(mp4[ids[0]]))  # frame-exact on these mp4s
        st = []
        for _ in range(mp4[ids[-1]] - mp4[ids[0]] + 1):
            ok, im = cap.read()
            if not ok:
                break
            st.append(
                cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[::ds, ::ds].astype(np.float32)
            )
        n = len(st)
        return mid[ids[:n]] - t0, np.stack(st)

    t_on = np.asarray(t_on, dtype=float)
    t_on = t_on[(t_on + win[0] > mid[0]) & (t_on + win[1] < mid[-1])]
    acc = 0.0
    for t0 in t_on[np.linspace(0, t_on.size - 1, min(n_roi, t_on.size)).astype(int)]:
        rel, st = frames(t0)
        if rel is None:  # every frame around this pulse was dropped
            continue
        pre = (rel >= base[0]) & (rel < base[1])
        post = (rel >= 0) & (rel < 0.15)
        if not pre.any() or not post.any():
            continue
        b = st[pre].mean(0)
        acc = acc + np.abs(st[post] - b).mean(0) - np.abs(st[pre] - b).mean(0)
    if np.isscalar(acc):
        raise ValueError("no pulse has video frames both before and after it")
    roi = acc >= np.quantile(acc, 1 - roi_frac)

    rels, vals = [], []
    for t0 in t_on:
        rel, st = frames(t0)
        if rel is None:
            continue
        pre = (rel >= base[0]) & (rel < base[1])
        if not pre.any():  # no baseline frames survived for this pulse
            continue
        v = np.abs(st - st[pre].mean(0))[:, roi].mean(1)
        rels.append(rel)
        vals.append(v - v[pre].mean())
    cap.release()
    rel, val = np.concatenate(rels), np.concatenate(vals)

    edges = np.arange(win[0], win[1] + bin_s, bin_s)
    idx = np.digitize(rel, edges) - 1
    m = np.bincount(idx, val, edges.size)[:-1] / np.maximum(
        np.bincount(idx, None, edges.size)[:-1], 1
    )
    c = edges[:-1] + bin_s / 2
    k = np.convolve(m, np.ones(5) / 5, "same")
    pk = int(np.argmax(k))
    onsets = {}
    for f in (0.1, 0.2, 0.5):
        j = pk
        while j > 0 and k[j] > f * k[pk]:
            j -= 1
        onsets[f] = c[j] + (f * k[pk] - k[j]) / (k[j + 1] - k[j]) * bin_s
    return c, k / k[pk], onsets


def deflection_pulses(mag, fs, gap_s=0.25):
    """Edges of the Whis TTL line, grouped into events by `gap_s` of silence.

    Whis is a clean 0/1 line carrying one ~20 ms pulse per deflection in single
    and burst mode (a burst being 20 pulses 100 ms apart), and a single ~2000 ms
    gate per sine sweep -- so in sine mode a "pulse" is the whole sweep window,
    not one deflection.
    """
    mag = np.asarray(mag)
    if mag.ndim > 1:
        mag = mag[0]
    b = mag > 0.5
    rise = np.flatnonzero(~b[:-1] & b[1:]) + 1
    fall = np.flatnonzero(b[:-1] & ~b[1:]) + 1
    if b.size and b[-1]:  # line still high when block ended
        fall = np.append(fall, b.size)
    fall = fall[np.searchsorted(fall, rise)]  # first fall after each rise
    t_on, t_off = rise / fs, fall / fs
    event = (
        np.concatenate([[0], np.cumsum(np.diff(t_on) > gap_s)])
        if rise.size
        else np.empty(0, dtype=int)
    )
    return t_on, t_off, event


def deflection_frames(mag, fs_mag, sync: CamSync, log, gap_s=0.25):
    """One row per whisker-deflection TTL pulse, matched to a video frame.

    Deflection times and exposure times are both TDT-block seconds, so the
    frame match is exact -- no clock conversion is involved in it. The whisker
    log lives on the host unix clock, so `sync.tdt_to_unix` is used only to
    label each event with the board mode/strength. That alignment is good to
    ~0.1 s: ample for second-scale mode epochs, but not frame-accurate, so the
    label is taken once per event (at its median pulse) rather than per pulse.
    Labelling per pulse would put the first pulse of a burst in the previous
    mode, since the board acks a mode change ~0.09 s after it takes effect.

    Columns beyond the pulse geometry
    ---------------------------------
    exposure_idx : camera exposure (== frame_id) whose period contains the onset
    in_video     : whether that exposure survived to the mp4
    frame_idx    : mp4 frame index -- that exposure when `in_video`, otherwise
                   the last written one before it (so it is always seekable)
    dt_ms        : how far into the exposure's period the pulse began
    """
    t_on, t_off, event = deflection_pulses(mag, fs_mag, gap_s=gap_s)
    exposure_times = sync.exposure_times
    written = sync.written

    exp_idx = np.searchsorted(exposure_times, t_on, side="right") - 1
    valid = exp_idx >= 0  # pulses before the first exposure
    safe = np.clip(exp_idx, 0, exposure_times.size - 1)
    mp4_of_exposure = np.cumsum(written) - 1  # last written frame at/before each

    d = pl.DataFrame({
        "pulse_idx": np.arange(t_on.size),
        "event_idx": event,
        "t_on": t_on,
        "t_off": t_off,
        "width_ms": (t_off - t_on) * 1e3,
        "exposure_idx": np.where(valid, exp_idx, -1),
        "in_video": np.where(valid, written[safe], False),
        "frame_idx": np.where(valid, mp4_of_exposure[safe], -1),
        "dt_ms": np.where(valid, (t_on - exposure_times[safe]) * 1e3, np.nan),
    }).with_columns(
        n_pulses_in_event=pl.len().over("event_idx"),
        pulse_in_event=pl.int_range(pl.len()).over("event_idx"),
    )

    state = (
        log
        .select(
            t=pl.col("host_time_unix") - sync.tdt_to_unix,
            log_mode="mode",
            log_strength_pct="strength_pct",
            log_force_pct="force_pct",
        )
        .drop_nulls("t")
        .sort("t")
    )
    ev = (
        d
        .group_by("event_idx")
        .agg(t_mid=pl.col("t_on").median())
        .sort("t_mid")
        .join_asof(state, left_on="t_mid", right_on="t", strategy="backward")
        .select(
            "event_idx",
            mode=pl.col("log_mode"),
            strength_pct=pl.col("log_strength_pct"),
            force_pct=pl.col("log_force_pct"),
        )
    )
    return d.join(ev, on="event_idx", how="left").sort("pulse_idx")


def load_whisker_log(root):
    """The stimulator's session log (mode/strength changes, not per-deflection).

    Found anywhere under `root`.
    """
    return pl.read_csv(find_one(root, "*-whisker.csv", "stimulator log"))
