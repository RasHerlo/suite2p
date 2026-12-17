"""mc_v2 shift choice.

Estimate ChanA and ChanB independently (the caller does that). On a frame
where those shifts disagree and one channel's defringe_v4 ``removed_rms``
is clearly higher, keep the other channel's shift for both movies. Without
a defringe record, ``shift_jumps`` gives the per-frame score instead.

mc_v1 is not this function. mc_v1 copies the neuron channel's shift onto
every frame.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

_Q_RE = re.compile(r"(fy|fx)\s+q=([0-9.]+)", re.I)


def load_removed_rms(csv_path) -> np.ndarray:
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "removed_rms" not in rows[0]:
        raise ValueError(f"{path} has no removed_rms column")
    rms = np.array([float(row["removed_rms"]) for row in rows], dtype=np.float64)
    return rms


def frame_qs(csv_path, frames, min_fraction: float = 0.10) -> tuple[list[float], list[float]]:
    """q values that recur on the given frames.

    A one-off detection is not a band. A q is kept when it appears on at
    least ``min_fraction`` of ``frames``.
    """
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    want = set(int(i) for i in np.asarray(frames).tolist())
    counts: dict[tuple[str, int], int] = {}
    for row in rows:
        if int(row["frame"]) not in want:
            continue
        seen = set()
        for axis, q in _Q_RE.findall(row.get("accepted") or ""):
            seen.add((axis.lower(), int(round(float(q)))))
        for key in seen:
            counts[key] = counts.get(key, 0) + 1
    need = max(1, int(np.ceil(min_fraction * max(len(want), 1))))
    fy = [float(q) for (axis, q), n in counts.items() if axis == "fy" and n >= need]
    fx = [float(q) for (axis, q), n in counts.items() if axis == "fx" and n >= need]
    return fy, fx


def shift_jumps(off, window: int = 7, min_px: float = 1.0) -> np.ndarray:
    """Per-frame distance (px) of a channel's shift from its own running median.

    Stand-in for ``removed_rms`` when there is no defringe record. Real motion
    is smooth over a few frames, and the median keeps genuine steps, so a
    large value marks a short excursion such as a fringe pull. Excursions
    longer than ``window // 2`` frames are absorbed by the median and not
    flagged. Values under ``min_px`` count as 0.
    """
    from scipy.ndimage import median_filter

    y = np.asarray(off["yoff"], dtype=np.float64)
    x = np.asarray(off["xoff"], dtype=np.float64)
    jy = y - median_filter(y, size=window, mode="nearest")
    jx = x - median_filter(x, size=window, mode="nearest")
    jump = np.hypot(jy, jx)
    jump[jump < min_px] = 0.0
    return jump


def choose_shifts(
    off_a,
    off_b,
    rms_a,
    rms_b,
    neuron: str,
    disagree_px: float = 1.0,
    rms_ratio: float = 1.5,
) -> dict:
    """Per-frame shift for both channels.

    ``rms_a`` / ``rms_b`` are per-frame badness scores: defringe
    ``removed_rms``, or ``shift_jumps`` when there is no defringe record.
    A frame is eligible when the rounded shifts differ by at least
    ``disagree_px`` and the larger score is at least
    ``rms_ratio`` times the smaller and at least that channel's median.
    On those frames the shift comes from the lower-rms channel. Every
    other frame keeps the neuron channel's shift (mc_v1).
    """
    neuron = neuron.upper()
    if neuron not in ("A", "B"):
        raise ValueError(f"neuron channel must be A or B, got {neuron}")
    ya = np.rint(np.asarray(off_a["yoff"], dtype=np.float64))
    xa = np.rint(np.asarray(off_a["xoff"], dtype=np.float64))
    yb = np.rint(np.asarray(off_b["yoff"], dtype=np.float64))
    xb = np.rint(np.asarray(off_b["xoff"], dtype=np.float64))
    rms_a = np.asarray(rms_a, dtype=np.float64)
    rms_b = np.asarray(rms_b, dtype=np.float64)
    n = ya.size
    if not (xa.size == yb.size == xb.size == rms_a.size == rms_b.size == n):
        raise ValueError(
            f"length mismatch yA={ya.size} xA={xa.size} yB={yb.size} "
            f"xB={xb.size} rmsA={rms_a.size} rmsB={rms_b.size}"
        )
    # Each channel's shifts are relative to its own reference frame, so the
    # two traces can differ by a constant even when the motion agrees.
    # Disagreement is what remains after that constant is removed.
    y_delta = ya - yb
    x_delta = xa - xb
    y_delta = y_delta - np.median(y_delta)
    x_delta = x_delta - np.median(x_delta)
    disagree = (np.abs(y_delta) >= disagree_px) | (np.abs(x_delta) >= disagree_px)
    a_higher = rms_a >= rms_b
    larger = np.where(a_higher, rms_a, rms_b)
    smaller = np.where(a_higher, rms_b, rms_a)
    ratio = larger / np.maximum(smaller, 1e-6)
    med_a = float(np.median(rms_a))
    med_b = float(np.median(rms_b))
    above_median = np.where(a_higher, rms_a >= med_a, rms_b >= med_b)
    clear = disagree & (ratio >= rms_ratio) & above_median
    high = np.where(a_higher, "A", "B")
    low = np.where(a_higher, "B", "A")
    source = np.full(n, neuron, dtype="U1")
    source[clear] = low[clear]
    use_a = source == "A"
    y = np.where(use_a, ya, yb)
    x = np.where(use_a, xa, xb)
    return {
        "yoff": y.astype(np.float64),
        "xoff": x.astype(np.float64),
        "source": source,
        "disagree": disagree,
        "clear": clear,
        "high": high,
        "low": low,
        "rms_ratio": ratio,
        "disagree_px": float(disagree_px),
        "rms_ratio_min": float(rms_ratio),
        "median_rms_a": med_a,
        "median_rms_b": med_b,
        "neuron": neuron,
    }


def offsets_for_apply(off_a, off_b, choice) -> dict:
    """Shift dict for ``estimate_and_apply``.

    ``yoff`` and ``xoff`` are the chosen trace. ``cmax`` and ``good`` come
    from the channel that supplied each frame, which that function requires.
    """
    use_a = np.asarray(choice["source"]) == "A"
    return {
        "yoff": np.asarray(choice["yoff"], dtype=np.float64),
        "xoff": np.asarray(choice["xoff"], dtype=np.float64),
        "cmax": np.where(use_a, np.asarray(off_a["cmax"], dtype=np.float64), np.asarray(off_b["cmax"], dtype=np.float64)),
        "good": np.where(use_a, np.asarray(off_a["good"]), np.asarray(off_b["good"])),
    }
