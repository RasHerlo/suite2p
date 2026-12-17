"""mc_v2 motion correction for one collected session (ChanA + ChanB).

Shared by ``run_collected.py`` and ``apps/mc_v2``. Imports registration code
only (no suite2p detection, no Cellpose).

Per Chan folder this writes::

    DATA/ChanX/
      independent_mc/          this channel registered on its own (inputs to the choice)
      offsets.npz, ops.npy     shifts actually applied
      MeanImg.png, mean_unregistered.npy, diagnostics_register.png
      suite2p_temp/plane0/     data.bin + ops.npy, no ROIs yet
    DATA/mc_v2_choice.json     rule and counts
    DATA/mc_v2_choice.npz      per-frame source channel and chosen shift
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from lab.configs.defaults import REGISTRATION, SEG_EVAL
from lab.pipeline.fringe_robust_register import (
    _offsets_from_dir,
    process_tiff,
    run_independent_nonalign,
)
from lab.pipeline.mc_v2 import choose_shifts, load_removed_rms, offsets_for_apply, shift_jumps

LETTERS = ("A", "B")
COLLECTED_FOLDERS = SEG_EVAL["collected_folders"]
MODES = ("defringed", "basic")
# Basic mode (stacks not defringed) writes the same tree under DATA/mc_basic/,
# so it never overwrites a defringed run.
BASIC_FOLDER = "mc_basic"


def mode_root(data: Path, mode: str) -> Path:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return Path(data) / BASIC_FOLDER if mode == "basic" else Path(data)


def chan_dir(data: Path, letter: str) -> Path:
    return Path(data) / f"Chan{letter}"


def collected_plane(data: Path, letter: str, method: str) -> Path:
    folder = COLLECTED_FOLDERS[method]
    return chan_dir(data, letter) / folder / "plane0"


def mc_v2_marker(data: Path) -> Path:
    return Path(data) / "mc_v2_choice.json"


def mc_v2_already_done(data: Path) -> bool:
    if not mc_v2_marker(data).is_file():
        return False
    return all((collected_plane(data, letter, "temporal") / "data.bin").is_file() for letter in LETTERS)


def per_frame_csv(tif: Path) -> Path:
    return Path(tif).parent / "per_frame.csv"


def removed_rms_for(tifs: dict) -> dict | None:
    """defringe_v4 ``removed_rms`` per channel, or None if a ``per_frame.csv`` is missing."""
    paths = {letter: per_frame_csv(tifs[letter]) for letter in LETTERS}
    if not all(p.is_file() for p in paths.values()):
        return None
    return {letter: load_removed_rms(paths[letter]) for letter in LETTERS}


def mc_cfg(template: str, mapping: dict, write_registered_tif: bool = False):
    cfg = deepcopy(REGISTRATION)
    cfg["share_shifts_across_channels"] = False
    cfg["write_registered_tif"] = bool(write_registered_tif)
    cfg["write_data_bin"] = True
    cfg["input_tiff_template"] = template
    cfg["input_tiff_names"] = ()
    cfg["channel_cell_types"] = mapping
    cfg["bin_save_folder"] = COLLECTED_FOLDERS["temporal"]
    return cfg


def estimate_independent(tif: Path, out_dir: Path, letter: str, cfg: dict, overwrite: bool,
                         n_frames: int | None = None):
    indep_dir = Path(out_dir) / "independent_mc"
    cfg_ind = deepcopy(cfg)
    cfg_ind["write_registered_tif"] = False
    cfg_ind["write_data_bin"] = False
    if (indep_dir / "offsets.npz").is_file() and not overwrite:
        print(f"  reuse independent Chan{letter} {indep_dir}")
        return _offsets_from_dir(indep_dir)
    print(f"  independent Chan{letter} estimate")
    return process_tiff(
        tif, output_dir=indep_dir, channel_letter=letter, cfg=cfg_ind, n_frames=n_frames,
    )


def run_mc_v2(data: Path, tifs: dict, cfg: dict, overwrite: bool,
              use_nframes: int | None = None, rms: dict | None = None,
              use_shift_jumps: bool = False) -> dict:
    """Estimate both channels, choose one shift per frame, apply it to both movies.

    ``data`` is where outputs go; ``tifs`` may live elsewhere. With
    ``rms=None`` (no defringe ``per_frame.csv``) every frame keeps the neuron
    channel's shift (mc_v1), unless ``use_shift_jumps`` scores each channel
    by its own shift jumps instead (mc_v2_jumps).
    """
    data = Path(data)
    neuron = str(cfg.get("align_channel", "A")).upper()
    limit = None if use_nframes is None else int(use_nframes)
    tifs = {letter: Path(tifs[letter]) for letter in LETTERS}
    estimates = {
        letter: estimate_independent(
            tifs[letter], chan_dir(data, letter), letter, cfg, overwrite, n_frames=limit,
        )
        for letter in LETTERS
    }
    if rms is not None:
        rule, evidence = "mc_v2", "removed_rms (defringe per_frame.csv)"
        if limit is not None:
            rms = {letter: np.asarray(rms[letter])[:limit] for letter in LETTERS}
    elif use_shift_jumps:
        rule, evidence = "mc_v2_jumps", "shift jumps (distance from own 7-frame running median)"
        rms = {letter: shift_jumps(estimates[letter]) for letter in LETTERS}
    else:
        rule, evidence = "mc_v1", None
        n = len(np.asarray(estimates[neuron]["yoff"]))
        rms = {letter: np.ones(n) for letter in LETTERS}
    choice = choose_shifts(estimates["A"], estimates["B"], rms["A"], rms["B"], neuron)
    apply_off = offsets_for_apply(estimates["A"], estimates["B"], choice)
    n_switch = int((choice["source"] != neuron).sum())
    print(
        f"  {rule} neuron=Chan{neuron}  disagree={int(choice['disagree'].sum())}  "
        f"switched={n_switch} frames onto the other channel"
    )
    cfg_apply = deepcopy(cfg)
    cfg_apply["write_data_bin"] = True
    for letter in LETTERS:
        process_tiff(
            tifs[letter],
            output_dir=chan_dir(data, letter),
            channel_letter=letter,
            cfg=cfg_apply,
            offsets=apply_off,
            n_frames=limit,
        )
    other = "B" if neuron == "A" else "A"
    run_independent_nonalign(
        tifs[other],
        chan_dir(data, other),
        apply_off,
        cfg,
        letter=other,
        align_letter=neuron,
        overwrite=False,
        n_frames=limit,
    )
    record = {
        "rule": rule,
        "evidence": evidence,
        "neuron": neuron,
        "n_frames": int(choice["source"].size),
        "n_disagree": int(choice["disagree"].sum()),
        "n_clear": int(choice["clear"].sum()),
        "n_switched": n_switch,
        "disagree_px": choice["disagree_px"],
        "rms_ratio_min": choice["rms_ratio_min"],
    }
    if rule == "mc_v1":
        record["reason"] = "no defringe per_frame.csv; neuron shift on every frame"
    if limit is not None:
        record["use_nframes"] = limit
        record["dropped_last_chanb_frame"] = True
    np.savez(
        data / "mc_v2_choice.npz",
        source=choice["source"],
        disagree=choice["disagree"],
        clear=choice["clear"],
        yoff=choice["yoff"],
        xoff=choice["xoff"],
        score_A=np.asarray(rms["A"], dtype=np.float64),
        score_B=np.asarray(rms["B"], dtype=np.float64),
    )
    mc_v2_marker(data).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
