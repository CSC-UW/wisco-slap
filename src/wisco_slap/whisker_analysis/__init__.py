"""Whisker deflection angle from DeepLabCut pose, aligned to the TDT block.

For whisker-stimulation sessions: an electromagnet deflects a whisker, a
high-speed camera films it, and DeepLabCut tracks a few points along it. This
subpackage turns that into a deflection angle per video frame on the TDT block
clock, with each deflection matched to the stimulator's log.

This is separate from the whisking measure in :mod:`wisco_slap.pns` (``whisk_df``,
from a mask drawn on the video): that one measures how much the picture changes
inside a region, this one measures the whisker's own angle in degrees.

- :mod:`~wisco_slap.whisker_analysis.sync` -- camera frames onto the TDT clock
  from the exposure strobe (:func:`~wisco_slap.whisker_analysis.sync.sync_camera`),
  the coil TTL split into deflections
  (:func:`~wisco_slap.whisker_analysis.sync.deflection_frames`), and the
  stimulator's logs. Also finds a session's files under one folder
  (:func:`~wisco_slap.whisker_analysis.sync.find_session`).
- :mod:`~wisco_slap.whisker_analysis.pose` -- the DLC ``.h5`` into a fitted
  whisker per frame (:func:`~wisco_slap.whisker_analysis.pose.fit_whisker`), its
  resting angle, and per-event checks for a whisker that was already moving or
  did not come back.

Neither module imports anything else from ``wisco_slap``.

``notebooks/dlc_whisker_template.ipynb`` is the analysis itself, start to
finish: copy it beside a session's DLC output, set ``SESSION_DIR`` in its
Config cell to the experiment's data folder, and run it. It needs ``tdt`` to
read the block and ``loupe`` for the viewer in its last section.

Time-axis contract
------------------
Every time is TDT-block seconds. The stimulator's logs are on the host PC's
unix clock and are used only to label each deflection with its mode and
strength, which needs the two clocks matched to a few tens of ms, not to a
frame.
"""

from . import pose as pose
from . import sync as sync

__all__ = ["pose", "sync"]
