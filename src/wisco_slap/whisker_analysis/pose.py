"""Whisker shape and deflection angle from DeepLabCut pose output.

The painted-mask pipeline measured *how much the picture changed* inside a
hand-drawn region. This measures the whisker itself: DLC gives a handful of
points along it every frame, a low-order polynomial through those points is the
whisker's shape, and the change in that shape's angle away from a per-event
reference frame is the deflection, in degrees.

Everything here works on the DLC ``.h5`` alone -- no video decoding -- so a
whole video is measured in well under a second.

Image coordinates have y pointing down. Every y in this module is negated on
load, so angles are the ordinary counter-clockwise-positive ones you would read
off the displayed frame.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl

#: Bodyparts used to build the whisker, ordered base -> tip.
#:
#: The project also labels ``tip_blob_midpoint`` and ``whisker_tip``, and both
#: are deliberately left out: their likelihood collapses exactly when the
#: whisker is pushed hardest (on W1S1, ``tip_blob_midpoint`` is present in 94%
#: of resting frames but only 8% of frames deflected past 25 deg). A point set
#: that thins out with deflection makes the estimator's *definition* depend on
#: the thing it is measuring -- dropping that one point shifts the fitted angle
#: by ~2.5 deg, seven times the frame-to-frame noise. The four kept here are
#: present in >93% of even the largest deflections. Run :func:`coverage` on a
#: new video before trusting the default.
WHISKER_PARTS = ("whisker_base", "blob_base_midpoint", "blob_start", "blob_end")

PCUTOFF = 0.6  # matches pcutoff in the DLC project config.yaml


def find_pose_h5(video_path, search_dirs=(), root=None, any_stem_dirs=()):
    """Locate the DLC ``.h5`` for `video_path`, preferring a filtered one.

    DLC writes ``<stem>DLC_<net>_<task><date>shuffle<n>_<snapshot>.h5`` beside
    the video, or in whatever ``destfolder`` was passed to ``analyze_videos``,
    so pass extra directories in `search_dirs` when it is not next to the mp4,
    or a `root` to search every folder beneath it.

    A video renamed after it was analysed no longer shares its stem with the
    ``.h5``. For that, a folder in `any_stem_dirs` is accepted when it holds
    DLC output for exactly one video, whatever that video was called. Nothing
    but the caller's frame-count check then ties the two together.
    """
    stem = os.path.splitext(os.path.basename(video_path))[0]
    dirs = [os.path.dirname(video_path), *search_dirs]
    if root is not None:
        for d, subdirs, _ in os.walk(root):
            subdirs[:] = [s for s in subdirs if not s.startswith(".")]
            dirs.append(d)
    hits = []
    for d in dict.fromkeys(os.path.normpath(d) for d in dirs):
        hits += glob.glob(os.path.join(d, stem + "DLC*.h5"))
    if not hits:
        for d in dict.fromkeys(os.path.normpath(str(d)) for d in any_stem_dirs):
            found = glob.glob(os.path.join(d, "*DLC*.h5"))
            videos = sorted({os.path.basename(p).split("DLC")[0] for p in found})
            if len(videos) > 1:
                raise FileNotFoundError(
                    "no DLC output named for "
                    + os.path.basename(video_path)
                    + ", and "
                    + d
                    + " holds output for "
                    + str(len(videos))
                    + " videos ("
                    + ", ".join(videos)
                    + "), so which one is "
                    "this video's cannot be told. Give the .h5 itself."
                )
            hits += found
    if not hits:
        raise FileNotFoundError(
            "no DLC output for " + os.path.basename(video_path) + ". Analyse it "
            "first, in the environment that has deeplabcut installed:\n"
            "    import deeplabcut\n"
            "    deeplabcut.analyze_videos(CONFIG, [r'" + video_path + "'])"
        )
    # a *_filtered.h5 is the median/ARIMA-smoothed version; prefer it
    return sorted(hits, key=lambda p: ("_filtered" not in p, p))[0]


@dataclass
class Pose:
    """Tracked points along the whisker, one row per video frame."""

    parts: tuple[str, ...]
    x: np.ndarray  # (n_frames, n_parts), image px
    y: np.ndarray  # (n_frames, n_parts), px, positive UP
    lik: np.ndarray  # (n_frames, n_parts)
    pcutoff: float
    path: str
    scorer: str

    @property
    def n_frames(self):
        return self.x.shape[0]

    @property
    def ok(self):
        """Boolean (n_frames, n_parts): point is confident enough to use."""
        return self.lik >= self.pcutoff


def load_pose(h5_path, parts=WHISKER_PARTS, pcutoff=PCUTOFF):
    """Read a DLC ``.h5`` into a :class:`Pose`, keeping `parts` in that order."""
    df = pd.read_hdf(h5_path)
    scorer = df.columns.get_level_values(0)[0]
    df = df.droplevel(0, axis=1)
    have = list(df.columns.get_level_values(0).unique())
    missing = [p for p in parts if p not in have]
    if missing:
        raise KeyError(f"{h5_path} has no bodypart(s) {missing}; it has {have}")

    def grab(coord):
        return np.stack([df[(p, coord)].to_numpy(float) for p in parts], axis=1)

    return Pose(
        parts=tuple(parts),
        x=grab("x"),
        y=-grab("y"),
        lik=grab("likelihood"),
        pcutoff=pcutoff,
        path=h5_path,
        scorer=scorer,
    )


def coverage(pose, angle_deg=None, deflected_deg=10.0):
    """Per-bodypart likelihood coverage, optionally split by deflection size.

    Pass `angle_deg` -- from a first :func:`fit_whisker` pass, or any rough angle
    trace -- to see whether a bodypart drops out when the whisker moves. That is
    the one failure mode that biases the measurement rather than just adding
    noise to it, so it is worth checking on every new video.
    """
    rows = {
        "bodypart": list(pose.parts),
        "median_lik": np.median(pose.lik, axis=0).round(3),
        "frac_ok": pose.ok.mean(axis=0).round(3),
    }
    if angle_deg is not None:
        dev = np.abs(np.asarray(angle_deg, float) - np.nanmedian(angle_deg))
        rest, big = dev < deflected_deg, dev >= deflected_deg
        rows["ok_at_rest"] = pose.ok[rest].mean(axis=0).round(3)
        rows[f"ok_over_{deflected_deg:g}deg"] = pose.ok[big].mean(axis=0).round(3)
    return pl.DataFrame(rows)


@dataclass
class WhiskerFit:
    """A parametric whisker per frame, plus the angle and curvature read off it.

    The whisker is fitted as two polynomials in normalised arc length
    ``s in 0..1``: ``x(s)`` and ``y(s)``, with ``s = 0`` at the follicle and
    ``s = 1`` at the most distal tracked bodypart. Arc length is used rather
    than a projection onto some fixed axis because a whisker rotates but does
    not stretch, so ``s`` means the same place on the whisker no matter how far
    the deflection has swung it -- a projected axis would shrink by ``cos`` of
    the deflection and turn the reported angle into an extrapolation exactly
    when the whisker moves most.

    Fitting x and y separately also makes the whole thing rotation-equivariant:
    rotate the camera and every reported angle shifts by exactly that rotation,
    which is what lets a per-event difference cancel it out.
    """

    table: pl.DataFrame  # frame_idx, n_pts, angle_deg, curvature, rmse_px
    cx: np.ndarray  # (n_frames, deg+1) coefficients of x(s), ascending
    cy: np.ndarray  # (n_frames, deg+1) coefficients of y(s), ascending
    arc_s: np.ndarray  # (n_parts,) resting arc length of each bodypart, px
    arc_px: float  # arc_s[-1]: the span the chord angle is read over
    pose: Pose

    @property
    def angle(self):
        """(n_frames,) whisker angle in degrees, CCW-positive on screen, NaN gaps."""
        return self.table["angle_deg"].to_numpy()

    @property
    def curvature(self):
        """(n_frames,) signed curvature at mid-span, 1/px."""
        return self.table["curvature"].to_numpy()

    def curve(self, frame, n=60):
        """The fitted whisker for one frame as image-coordinate ``(x, y)``.

        y comes back in *display* convention (positive down), so it overlays a
        frame straight from ``cv2`` / ``imshow`` without further flipping.
        """
        cx, cy = self.cx[frame], self.cy[frame]
        if not (np.isfinite(cx).all() and np.isfinite(cy).all()):
            return np.array([]), np.array([])
        s = np.linspace(0, 1, n)
        return np.polyval(cx[::-1], s), -np.polyval(cy[::-1], s)


def fit_whisker(pose, deg=2):
    """Fit a degree-`deg` whisker to every frame; return a :class:`WhiskerFit`.

    Each bodypart is placed at a fixed arc length from the follicle, measured
    once from the frames where the whole chain was tracked, and ``x(s)``,
    ``y(s)`` are then least-squares polynomials weighted by DLC likelihood.
    Points below ``pose.pcutoff`` get weight zero; a frame with fewer than
    ``deg + 1`` usable points falls back to a straight line, and one with fewer
    than two gives NaN.

    ``angle_deg`` is the direction of the chord of the *fitted* curve from
    ``s = 0`` to ``s = 1``. Reading a chord of the fit rather than its tangent
    at the base matters: the tracked base jitters by ~7 px and the next point is
    only ~65 px out, so a base tangent carries well over a degree of noise,
    while the chord over the full span is quiet to ~0.35 deg frame to frame.
    """
    if len(pose.parts) < deg + 1:
        raise ValueError(
            f"a degree-{deg} fit needs at least {deg + 1} bodyparts, got {pose.parts}"
        )
    ok, w = pose.ok, np.where(pose.ok, pose.lik, 0.0)
    n_pts = ok.sum(axis=1)

    # where each bodypart sits along the whisker, from the frames that tracked
    # the whole chain. Fixed for the video, so `s` is the same material point
    # in every frame however the whisker is bent.
    full = ok.all(axis=1)
    if full.sum() < 10:
        raise ValueError(
            f"only {full.sum()} frames have all of {pose.parts} "
            f"above pcutoff={pose.pcutoff}; check coverage()"
        )
    seg = np.hypot(np.diff(pose.x[full], axis=1), np.diff(pose.y[full], axis=1))
    arc_s = np.concatenate([[0.0], np.median(seg, axis=0).cumsum()])
    arc_px = float(arc_s[-1])
    s = arc_s / arc_px  # 0 .. 1, conditioning

    A = s[:, None] ** np.arange(deg + 1)  # (n_parts, deg+1)
    x = np.where(ok, pose.x, 0.0)
    y = np.where(ok, pose.y, 0.0)

    def solve(d_):
        Ad = A[:, : d_ + 1]
        M = np.einsum("fp,pi,pj->fij", w, Ad, Ad)
        bx = np.einsum("fp,pi,fp->fi", w, Ad, x)
        by = np.einsum("fp,pi,fp->fi", w, Ad, y)
        good = n_pts >= d_ + 1
        cx = np.full((pose.n_frames, d_ + 1), np.nan)
        cy = np.full((pose.n_frames, d_ + 1), np.nan)
        if good.any():
            rhs = np.stack([bx[good], by[good]], axis=-1)
            out = np.linalg.solve(M[good], rhs)
            cx[good], cy[good] = out[..., 0], out[..., 1]
        return cx, cy

    cx = np.full((pose.n_frames, deg + 1), np.nan)
    cy = np.full((pose.n_frames, deg + 1), np.nan)
    lx, ly = solve(1)
    cx[:, :2], cy[:, :2] = lx, ly
    cx[:, 2:], cy[:, 2:] = 0.0, 0.0
    if deg >= 2:
        qx, qy = solve(deg)
        use = n_pts >= deg + 1
        cx[use], cy[use] = qx[use], qy[use]
    cx[n_pts < 2], cy[n_pts < 2] = np.nan, np.nan

    # chord of the fitted curve, follicle (s=0) to distal end (s=1): every
    # coefficient above the constant, since s=1 makes each power 1
    angle = np.degrees(np.arctan2(cy[:, 1:].sum(1), cx[:, 1:].sum(1)))

    # signed curvature of the fitted curve at mid-span, 1/px
    k = np.arange(deg + 1)
    d1 = k[1:] * 0.5 ** (k[1:] - 1)
    d2 = k[2:] * (k[2:] - 1) * 0.5 ** (k[2:] - 2)
    xp, yp = (cx[:, 1:] * d1).sum(1) / arc_px, (cy[:, 1:] * d1).sum(1) / arc_px
    xpp = (cx[:, 2:] * d2).sum(1) / arc_px**2
    ypp = (cy[:, 2:] * d2).sum(1) / arc_px**2
    curv = (xp * ypp - yp * xpp) / (xp**2 + yp**2) ** 1.5

    rx = x - np.einsum("pi,fi->fp", A, cx)
    ry = y - np.einsum("pi,fi->fp", A, cy)
    rmse = np.sqrt(np.where(ok, rx**2 + ry**2, 0.0).sum(1) / np.maximum(n_pts, 1))

    table = pl.DataFrame({
        "frame_idx": np.arange(pose.n_frames, dtype=np.int64),
        "n_pts": n_pts.astype(np.int8),
        "angle_deg": angle,
        "curvature": curv,
        "rmse_px": np.where(n_pts >= 2, rmse, np.nan),
    })
    return WhiskerFit(table=table, cx=cx, cy=cy, arc_s=arc_s, arc_px=arc_px, pose=pose)


def resting_angle(angle, t, window_s=60.0, tol_deg=8.0, min_frac=0.2):
    """(n_frames,) resting whisker angle, tracking slow drift, in degrees.

    A per-event reference taken just before each stimulus inherits whatever
    state the whisker was already in -- stuck on the magnet, it reads 0 deg
    for the whole time it stays stuck. This is an absolute reference instead.

    The session mode of the angle is the rest position; frames within
    `tol_deg` of it count as "at rest". Their median in each `window_s` bin
    follows the slow (~1-2 deg) drift. A bin with fewer than `min_frac` of its
    frames at rest -- the whisker displaced for most of it -- takes the value
    interpolated from its neighbours, so a long stuck period cannot drag the
    reference along with it.
    """
    angle = np.asarray(angle, float)
    t = np.asarray(t, float)
    fin = np.isfinite(angle)
    # centre on the circular mean first so a rest near +/-180 does not split
    c = np.degrees(np.angle(np.exp(1j * np.radians(angle[fin])).mean()))
    dev = wrap180(angle - c)
    h, e = np.histogram(dev[fin], bins=np.arange(-180, 180.25, 0.25))
    mode = e[h.argmax()] + 0.125
    rest = fin & (np.abs(dev - mode) < tol_deg)

    edges = np.arange(t[0], t[-1] + window_s, window_s)
    b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, edges.size - 2)
    n_all = np.bincount(b, minlength=edges.size - 1)
    centres, vals = [], []
    for k in np.flatnonzero(n_all):
        m = rest & (b == k)
        if m.sum() >= min_frac * n_all[k]:
            # median around this bin's own mode: a whisker sitting a few deg
            # off rest for part of the bin would bias a plain median
            hk, ek = np.histogram(
                dev[m], bins=np.arange(mode - tol_deg, mode + tol_deg + 0.25, 0.25)
            )
            lm = ek[hk.argmax()] + 0.125
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            vals.append(np.median(dev[m][np.abs(dev[m] - lm) < 3.0]))
    if not vals:
        return np.full(angle.shape, wrap180(c + mode))
    # a bin that barely passed min_frac can still be pulled several deg by a
    # partly displaced whisker; real drift is slow, so drop a bin that
    # disagrees with its neighbours by more than drift could explain
    vals = np.asarray(vals)
    nb = np.array([np.median(vals[max(i - 2, 0) : i + 3]) for i in range(vals.size)])
    ok = np.abs(vals - nb) < 2.0
    return wrap180(c + np.interp(t, np.asarray(centres)[ok], vals[ok]))


def displaced_runs(from_rest, t, thresh_deg=20.0, min_s=0.5):
    """Stretches where the whisker stays more than `thresh_deg` from rest.

    `from_rest` is the per-frame angle from :func:`resting_angle`'s reference.
    A frame lost to tracking (NaN) inherits the state before it, so a dropout
    in the middle of a stuck period does not split it in two. Returns one row
    per run lasting at least `min_s`, with mp4 frame and time bounds and the
    median displacement, sign kept (positive = CCW on screen).
    """
    x = np.asarray(from_rest, float)
    t = np.asarray(t, float)
    fin = np.isfinite(x)
    # forward-fill NaN with the last tracked frame's state
    last = np.where(fin, np.arange(x.size), 0)
    np.maximum.accumulate(last, out=last)
    v = (np.abs(x) > thresh_deg)[last] & fin[last]
    edge = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
    st, en = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1
    keep = (t[en] - t[st]) >= min_s
    st, en = st[keep], en[keep]
    return pl.DataFrame({
        "start_frame": st.astype(np.int64),
        "end_frame": en.astype(np.int64),
        "t_start": t[st],
        "t_end": t[en],
        "dur_s": t[en] - t[st],
        # typed, so a session with no displaced run still has a numeric column
        "median_deg": pl.Series(
            [float(np.nanmedian(x[a : b + 1])) for a, b in zip(st, en, strict=True)],
            dtype=pl.Float64,
        ),
    })


def _rolling_median(x, n):
    """Centred running median over `n` (odd) samples, edges held."""
    xp = np.pad(x, n // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, n), axis=1)


def self_motion(
    from_rest,
    t,
    t_on,
    t_off,
    pre_s=0.3,
    return_frac=1 / 3,
    return_tol_deg=3.0,
    search_s=1.0,
    fs=500.0,
    min_cover=0.5,
    max_gap_s=0.025,
):
    """Per event: how far the whisker moved just before it, how soon it came back.

    Two things stop a deflection being a measurement of the coil, and both show
    in the stretches where nothing is driving the whisker:

    pre_range_deg  peak-to-peak angle over the `pre_s` before `t_on`. A whisker
                   already on the move when the stimulus arrives adds its own
                   angle to the response and takes the reference frame with it.
    return_ms      how long after `t_off` the whisker is first back within
                   `return_frac` of its peak excursion (never less than
                   `return_tol_deg`) of the level it started from. Left alone it
                   comes back as fast as the circuit releases it; held out by
                   the mouse, the deflection lasts far longer than the coil
                   made it. `inf` when it is not back within `search_s`, or by
                   the time the next event starts.

    Deliberately not judged: what the whisker does once it HAS come back (a
    clean deflection followed by whisking is still a clean deflection), and
    anything during a burst or sine, where the whisker's own movement cannot be
    told from the drive. In those the peak is the largest excursion of the
    whole train and the return is timed from the end of it.

    `from_rest` and `t` are per mp4 frame (angle from :func:`resting_angle`'s
    reference, and frame times); `t_on` / `t_off` bound each event's drive, in
    the same seconds, in time order. Everything is read off a 10 ms running
    median on a uniform `fs` grid, so dropped frames do not shorten a window
    and one mistracked frame cannot set a range. Grid points more than
    `max_gap_s` from any tracked frame are holes: a pre window with under
    `min_cover` of its points (or of its length, where the previous event
    crowds it) is null, and so is a return with a hole before the whisker is
    back. Null means "could not be judged", not "fine".
    """
    x = np.asarray(from_rest, float)
    t = np.asarray(t, float)
    t_on = np.asarray(t_on, float)
    t_off = np.asarray(t_off, float)
    fin = np.isfinite(x)
    n_smooth = int(round(0.01 * fs)) | 1
    lead_s = 0.05  # the level it started from: median over this

    def trace(a, b):
        """Smoothed angle on the grid over [a, b), NaN in holes."""
        g = np.arange(a, b, 1.0 / fs)
        m = fin & (t >= a - 2 * max_gap_s) & (t < b + 2 * max_gap_s)
        tm = t[m]
        if g.size == 0 or tm.size < 3:
            return g, np.full(g.size, np.nan)
        y = _rolling_median(np.interp(g, tm, x[m]), n_smooth)
        k = np.clip(np.searchsorted(tm, g), 1, tm.size - 1)
        y[np.minimum(np.abs(g - tm[k - 1]), np.abs(tm[k] - g)) > max_gap_s] = np.nan
        return g, y

    pre, ret = [], []
    for i in range(t_on.size):
        prev_end = t_off[i - 1] + 0.1 if i > 0 else -np.inf
        next_on = t_on[i + 1] if i + 1 < t_on.size else np.inf

        a = max(t_on[i] - pre_s, prev_end)
        _, y = trace(a, t_on[i])
        ok = np.isfinite(y)
        if t_on[i] - a < min_cover * pre_s or ok.sum() < max(min_cover * y.size, 3):
            pre.append(None)
        else:
            pre.append(float(y[ok].max() - y[ok].min()))

        g, y = trace(t_on[i] - lead_s, min(t_off[i] + search_s, next_on))
        before = y[g < t_on[i]]
        # a single often peaks just after its pulse ends, hence the 30 ms
        drive = y[(g >= t_on[i]) & (g <= t_off[i] + 0.03)]
        after = g >= t_off[i]
        if (
            np.isfinite(before).sum() < 3
            or not np.isfinite(drive).any()
            or not after.any()
        ):
            ret.append(None)
            continue
        base = np.nanmedian(before)
        peak = (drive - base)[np.nanargmax(np.abs(drive - base))]
        # what is left of the deflection, positive on the side it went to
        left = np.sign(peak) * (y[after] - base)
        back = np.flatnonzero(left < max(return_tol_deg, return_frac * abs(peak)))
        upto = back[0] + 1 if back.size else left.size
        if not np.isfinite(left[:upto]).all():
            ret.append(None)
        elif back.size:
            ret.append(float((g[after][back[0]] - t_off[i]) * 1e3))
        else:
            ret.append(float("inf"))
    return pl.DataFrame(
        {"pre_range_deg": pre, "return_ms": ret},
        schema={"pre_range_deg": pl.Float64, "return_ms": pl.Float64},
    )


def return_limit_s(return_ms, factor=2.0, margin_s=0.05):
    """How long a clean deflection may take to come back, from the session itself.

    How fast a whisker returns once the drive ends belongs to the circuit: about
    10 ms where the coil current is cut, about 200 ms where a capacitor lets it
    die away. Most events return as fast as the circuit allows and the ones the
    mouse holds out take longer, so the lower quartile of `return_ms` (from
    :func:`self_motion`) is the circuit's own release time, and stays so with
    up to three events in four held. The limit is `factor` times that plus
    `margin_s`, in seconds; `inf` when no event came back at all.
    """
    r = np.asarray(return_ms, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("inf")
    return float(factor * np.quantile(r, 0.25) / 1e3 + margin_s)


def wrap180(a):
    """Wrap degrees into [-180, 180); NaN in, NaN out."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0
