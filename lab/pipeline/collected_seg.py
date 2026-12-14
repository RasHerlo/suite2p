"""Temporal + anatomical detection and F/Fneu on a registered collected movie.

Shared by ``run_collected.py`` and ``apps/segmentation``. Input is the
registration-only plane that ``collected_mc`` leaves behind::

    DATA/ChanX/suite2p_temp/plane0/{data.bin, ops.npy}

Temporal detection runs in that plane. ``suite2p_anat/plane0`` gets a
hardlink of the same ``data.bin`` (copy if the volume refuses links), then
Cellpose runs there. OASIS off.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from lab.configs.defaults import SEG_EVAL, apply_s2p_ops, apply_seg_eval_ops
from lab.pipeline.collected_mc import LETTERS, COLLECTED_FOLDERS, chan_dir, collected_plane
from suite2p import default_ops
from suite2p.run_s2p import run_s2p

METHODS = tuple(SEG_EVAL["methods"])


def plane0_is_complete(plane: Path) -> bool:
    return all((Path(plane) / name).exists() for name in SEG_EVAL["plane0_required"])


def results_predate_movie(plane: Path, src_plane: Path) -> bool:
    """True if ``stat.npy`` is older than the registered movie (MC was rerun)."""
    stat = Path(plane) / "stat.npy"
    movie = Path(src_plane) / "data.bin"
    return stat.exists() and movie.exists() and stat.stat().st_mtime < movie.stat().st_mtime


def write_empty_plane(plane: Path) -> None:
    """suite2p raises if detection finds nothing; still write a GUI-openable folder."""
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    nframes = int(ops["nframes"])
    np.save(plane / "stat.npy", np.array([], dtype=object))
    np.save(plane / "F.npy", np.zeros((0, nframes), np.float32))
    np.save(plane / "Fneu.npy", np.zeros((0, nframes), np.float32))
    np.save(plane / "iscell.npy", np.zeros((0, 2), np.float32))
    np.save(plane / "spks.npy", np.zeros((0, nframes), np.float32))
    print(f"  wrote empty plane0 (0 ROIs) at {plane}")


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def clone_plane(src_plane: Path, dest_plane: Path) -> Path:
    dest_plane.mkdir(parents=True, exist_ok=True)
    _hardlink_or_copy(src_plane / "data.bin", dest_plane / "data.bin")
    shutil.copy2(src_plane / "ops.npy", dest_plane / "ops.npy")
    for name in ("stat.npy", "F.npy", "Fneu.npy", "iscell.npy", "spks.npy"):
        leftover = dest_plane / name
        if leftover.exists():
            leftover.unlink()
    return dest_plane


def run_seg_arm(data: Path, letter: str, method: str, mapping: dict,
                overwrite: bool, acquisition: dict | None = None) -> Path:
    """One detection arm on one channel.

    ``acquisition`` (``fs``, ``um_per_px``) is what was recorded with the
    movie. When given it wins over Experiment.xml.
    """
    src = collected_plane(data, letter, "temporal")
    plane = collected_plane(data, letter, method)
    save_folder = COLLECTED_FOLDERS[method]
    chan = chan_dir(data, letter)
    if not (src / "data.bin").exists():
        raise FileNotFoundError(f"missing {src / 'data.bin'}")
    if plane0_is_complete(plane) and not overwrite:
        if not results_predate_movie(plane, src):
            print(f"  skip complete {plane}")
            return plane
        print(f"  ROIs in {plane} predate its data.bin; redoing")
    print(f"\n======== {data.parent.name} Chan{letter} {method} -> {save_folder} ========")
    if plane != src:
        clone_plane(src, plane)
    ops = apply_s2p_ops(default_ops(), tif_path=None, output_dir=chan, start=src)
    if acquisition:
        for key in ("fs", "um_per_px"):
            if acquisition.get(key):
                ops[key] = float(acquisition[key])
        print(f"  recorded acquisition: fs={ops.get('fs')} Hz  um/px={ops.get('um_per_px')}")
    ops["channel_cell_types"] = mapping
    apply_seg_eval_ops(
        ops,
        method=method,
        channel_letter=letter,
        computer=ops.get("computer"),
        start=None if acquisition else src,
        channel_cell_types=mapping,
    )
    ops["do_registration"] = 0
    ops["roidetect"] = True
    ops["spikedetect"] = False
    ops["save_path0"] = str(chan)
    ops["save_folder"] = save_folder
    ops["fast_disk"] = str(chan)
    try:
        run_s2p(
            ops=ops,
            db={
                "save_path0": str(chan),
                "save_folder": save_folder,
                "fast_disk": str(chan),
                "data_path": [str(src)],
            },
        )
    except ValueError as exc:
        if "no ROIs were found" not in str(exc):
            raise
        print("  detect found 0 ROIs")
        write_empty_plane(plane)
    missing = [n for n in SEG_EVAL["plane0_required"] if not (plane / n).exists()]
    if missing:
        raise FileNotFoundError(f"{plane} missing {missing}")
    print(f"  s2p_Trace_Curation opens {plane.parent}; pickle in {chan}")
    return plane


def write_manifest(data: Path, mapping: dict) -> Path:
    non_align = "B"
    src = data / "SOURCE.json"
    if src.exists():
        align = json.loads(src.read_text(encoding="utf-8")).get("align_channel", "A")
        non_align = "B" if align == "A" else "A"
    man = {
        "data": str(data),
        "cell_type_by_channel": mapping,
        "mc": {
            "A": str(chan_dir(data, "A")),
            "B": str(chan_dir(data, "B")),
            "compare_AB": str(data / "compare_AB.png"),
            "independent_guide": str(chan_dir(data, non_align) / "independent_meanImg.png"),
        },
        "seg": {},
        "trace_curation": {},
        "pickle_dir": {
            "A": str(chan_dir(data, "A")),
            "B": str(chan_dir(data, "B")),
        },
        "pickle_hint": (
            "Open suite2p_temp / suite2p_anat (parent of plane0). "
            "Leave trc_curation.pkl in DATA/ChanA|B beside those folders."
        ),
    }
    for letter in LETTERS:
        for method in METHODS:
            plane = collected_plane(data, letter, method)
            man["seg"][f"{letter}_{method}"] = str(plane)
            man["trace_curation"][f"{letter}_{method}"] = str(plane.parent)
    path = data / "MANIFEST.json"
    path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return path


def run_seg_session(data: Path, mapping: dict, overwrite: bool,
                    acquisition: dict | None = None, methods=METHODS) -> dict:
    rec = {"output": str(data), "arms": {}}
    for letter in LETTERS:
        for method in METHODS:
            if method not in methods:
                continue
            plane = run_seg_arm(data, letter, method, mapping, overwrite, acquisition=acquisition)
            rec["arms"][f"{letter}_{method}"] = str(plane)
    rec["manifest"] = str(write_manifest(data, mapping))
    rec["status"] = "ok"
    return rec
