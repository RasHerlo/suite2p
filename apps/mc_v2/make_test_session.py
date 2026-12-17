"""Write a small synthetic ThorImage-style session for smoke tests.

    python apps/mc_v2/make_test_session.py OUT_ROOT [--frames 300] [--size 128] [--no-csv] [--no-xml] [--basic]

Layout (what the defringe app delivers)::

    OUT_ROOT/session01/Experiment.xml
    OUT_ROOT/session01/DATA/ChanA|B/defringe_v4/Chan*_stk_defringed_v4.tif + per_frame.csv
    OUT_ROOT/session01/DATA/ChanA|B/Chan*_stk.tif          with --basic (same movie)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile

XML = """<?xml version="1.0"?>
<ThorImageExperiment>
  <Computer name="THORLABS_30_016" />
  <LSM pixelX="{size}" pixelY="{size}" widthUM="{width:.3f}" pixelSizeUM="0.935" frameRate="29.595" averageNum="2" />
</ThorImageExperiment>
"""


def _movie(rng, n, size, n_cells, shifts):
    yy, xx = np.mgrid[:size, :size]
    base = np.full((size, size), 200.0)
    cells = []
    for _ in range(n_cells):
        cy, cx = rng.uniform(12, size - 12, 2)
        cells.append(np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 2.5 ** 2)))
        base += 400 * cells[-1]
    mov = np.empty((n, size, size), np.float32)
    for t in range(n):
        frame = base.copy()
        for cell in cells:
            if rng.random() < 0.03:
                frame += 1500 * cell
        frame = np.roll(frame, shifts[t], axis=(0, 1))
        mov[t] = rng.poisson(frame)
    return np.clip(mov, 0, 65535).astype(np.uint16)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--no-xml", action="store_true")
    p.add_argument("--basic", action="store_true", help="also write the raw ChanX/ChanX_stk.tif")
    a = p.parse_args(argv)
    rng = np.random.default_rng(0)
    session = Path(a.out) / "session01"
    shifts = [tuple(int(v) for v in rng.integers(-3, 4, 2)) for _ in range(a.frames)]
    # On a few frames ChanA is pulled off (as a fringe would) and its removed_rms is high,
    # so mc_v2 has frames to hand over to ChanB.
    bad = set(rng.choice(a.frames, max(1, a.frames // 20), replace=False).tolist())
    for letter, n_cells in (("A", 25), ("B", 15)):
        folder = session / "DATA" / f"Chan{letter}" / "defringe_v4"
        folder.mkdir(parents=True, exist_ok=True)
        own = [(y + 5, x) if letter == "A" and t in bad else (y, x) for t, (y, x) in enumerate(shifts)]
        mov = _movie(rng, a.frames, a.size, n_cells, own)
        tifffile.imwrite(folder / f"Chan{letter}_stk_defringed_v4.tif", mov)
        if a.basic:
            tifffile.imwrite(folder.parent / f"Chan{letter}_stk.tif", mov)
        if not a.no_csv:
            rms = rng.gamma(4.0, 0.25, a.frames)
            if letter == "A":
                rms[sorted(bad)] *= 4
            with open(folder / "per_frame.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["frame", "removed_rms", "accepted"])
                for i, r in enumerate(rms):
                    w.writerow([i, f"{r:.4f}", ""])
    if not a.no_xml:
        (session / "Experiment.xml").write_text(
            XML.format(size=a.size, width=a.size * 0.935), encoding="utf-8")
    print(f"wrote {session}")


if __name__ == "__main__":
    main()
