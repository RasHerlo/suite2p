#!/usr/bin/env python3
"""Collected mc_v2 registration plus locked temporal/anatomical extraction.

Walk a ThorImage tree. Inputs are ``ChanA/B_stk_defringed_v4.tif`` and
``per_frame.csv`` under ``DATA/ChanA|B/defringe_v4/``.

Both channels are estimated. Both movies then use the neuron channel's
shift, except on frames where the estimates disagree and the neuron
channel's ``removed_rms`` is clearly worse. Those frames use the other
channel's shift for both movies.

Outputs stay in the Chan folders (not inside ``defringe_v4/``) so
s2p_Trace_Curation can open both arms and write its pickle beside them::

    DATA/ChanA/
      defringe_v4/ChanA_stk_defringed_v4.tif
      MeanImg.png
      suite2p_temp/plane0/   temporal ROIs + F/Fneu
      suite2p_anat/plane0/   anatomical ROIs + F/Fneu
    DATA/ChanB/              same + independent_meanImg.png (fringe guide)

``data.bin`` is written once under ``suite2p_temp`` and hardlinked into
``suite2p_anat``. OASIS off. fs / µm/px from Experiment.xml.

    python lab/pipeline/run_collected.py --gui
    python lab/pipeline/run_collected.py --root PATH
    python lab/pipeline/run_collected.py --root PATH --inventory
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tifffile import TiffFile

from lab.configs.defaults import (
    DEFAULT_INPUT_TIFF_TEMPLATE,
    SENSOR_TO_CELL_TYPE,
    acquisition_from_xml,
    apply_microscope_to_registration,
    mapping_from_emission,
    microscope_for_path,
    pmt_colors,
    pmt_roles,
)
from lab.pipeline.collected_mc import (
    COLLECTED_FOLDERS,
    LETTERS,
    chan_dir,
    collected_plane,
    mc_cfg,
    mc_v2_already_done as _mc_v2_already_done,
    per_frame_csv,
    run_mc_v2,
)
from lab.pipeline.collected_seg import (
    METHODS,
    clone_plane,
    run_seg_arm,
    run_seg_session,
    write_manifest,
)
from lab.pipeline.compare_mc_channels import compare
from lab.pipeline.fringe_robust_register import find_input_tiff
from lab.pipeline.mc_v2 import load_removed_rms


def tiff_nframes(path: Path) -> int | None:
    if path is None or not Path(path).is_file():
        return None
    with TiffFile(str(path)) as tf:
        if tf.series:
            shape = tf.series[0].shape
            if len(shape) >= 3:
                return int(shape[0])
        return int(len(tf.pages))


def input_name(letter: str, template: str) -> str:
    return template.format(letter=letter, Letter=letter)


def data_root(session: Path) -> Path | None:
    session = Path(session)
    if (session / "DATA" / "ChanA").is_dir() and (session / "DATA" / "ChanB").is_dir():
        return session / "DATA"
    if (session / "ChanA").is_dir() and (session / "ChanB").is_dir():
        return session
    return None


def tiff_for(session: Path, letter: str, template: str) -> Path | None:
    root = data_root(session)
    if root is None:
        return None
    folder = root / f"Chan{letter}"
    cfg = {"input_tiff_template": template, "input_tiff_names": ()}
    return find_input_tiff(folder, cfg, letter=letter)


def is_session(folder: Path, template: str) -> bool:
    folder = Path(folder)
    try:
        if not (folder / "Experiment.xml").is_file():
            return False
        return all(tiff_for(folder, L, template) for L in LETTERS)
    except OSError as exc:
        print(f"  unreadable session {folder}: {exc}")
        return False


def _session_dirs(root: Path) -> list[Path]:
    """Session folders that contain Experiment.xml.

    A directory that Windows cannot read is logged and skipped. One bad
    folder must not stop the rest of the mouse.
    """
    import os

    found = []

    def onerror(err: OSError) -> None:
        print(f"  unreadable directory: {err}")

    for dirpath, _dirnames, filenames in os.walk(root, onerror=onerror):
        if "Experiment.xml" in filenames:
            found.append(Path(dirpath))
    return found


def discover_sessions(root: Path, template: str) -> list[Path]:
    root = Path(root)
    if is_session(root, template):
        return [root]
    found = []
    for session in _session_dirs(root):
        if "mc_runs" in session.parts:
            continue
        if is_session(session, template):
            found.append(session)
    return sorted(set(found))


def mapping_from_cells(chan_a: str, chan_b: str) -> dict:
    a, b = str(chan_a).lower(), str(chan_b).lower()
    if {a, b} != {"neuron", "astrocyte"}:
        raise ValueError(
            "ChanA and ChanB must be one neuron and one astrocyte "
            f"(got ChanA={a!r}, ChanB={b!r})"
        )
    return {"A": a, "B": b}


def session_mapping(session: Path, green_cell: str, red_cell: str) -> dict:
    computer = (microscope_for_path(session) or {}).get("computer")
    return mapping_from_emission(green_cell, red_cell, computer)


def session_sensors(session: Path, green_sensor: str | None, red_sensor: str | None) -> dict:
    computer = (microscope_for_path(session) or {}).get("computer")
    colors = pmt_colors(computer)
    return {colors["green"]: green_sensor, colors["red"]: red_sensor}


def infer_cell_type(sensor: str, fallback: str) -> str:
    return SENSOR_TO_CELL_TYPE.get(sensor, fallback)


def _run_mc_v2(data: Path, info: dict, cfg: dict, overwrite: bool) -> None:
    tifs = {letter: Path(info["tiffs"][letter]) for letter in LETTERS}
    rms = {}
    for letter in LETTERS:
        csv_path = per_frame_csv(tifs[letter])
        if not csv_path.is_file():
            raise FileNotFoundError(f"mc_v2 needs {csv_path}")
        rms[letter] = load_removed_rms(csv_path)
    run_mc_v2(data, tifs, cfg, overwrite, use_nframes=info.get("use_nframes"), rms=rms)


def inspect_session(session: Path, template: str, mapping: dict,
                    min_nframes: int = 500, accept_one_extra_chanb: bool = False) -> dict:
    session = Path(session)
    rec = {
        "session": str(session),
        "status": "ok",
        "reason": None,
        "tiffs": {},
        "nframes": {},
        "acquisition": acquisition_from_xml(session),
        "microscope": microscope_for_path(session),
    }
    for letter in LETTERS:
        tif = tiff_for(session, letter, template)
        rec["tiffs"][letter] = str(tif) if tif else None
        rec["nframes"][letter] = tiff_nframes(tif) if tif else None
    if not rec["tiffs"]["A"] or not rec["tiffs"]["B"]:
        rec["status"] = "skip"
        rec["reason"] = f"missing {template} under ChanA/ChanB"
        return rec
    na, nb = rec["nframes"]["A"], rec["nframes"]["B"]
    if na is None or nb is None or na != nb:
        if accept_one_extra_chanb and na is not None and nb is not None and nb == na + 1:
            rec["nframes_on_disk"] = {"A": na, "B": nb}
            rec["use_nframes"] = int(na)
            rec["nframes"]["B"] = int(na)
            nb = int(na)
        else:
            rec["status"] = "skip"
            rec["reason"] = f"unequal nframes A={na} B={nb} (assemble/preview?)"
            return rec
    if min_nframes and min(na, nb) < int(min_nframes):
        rec["status"] = "skip"
        rec["reason"] = f"nframes {na} < min_nframes {min_nframes}"
        return rec
    rec["roles"] = pmt_roles(
        computer=(rec["microscope"] or {}).get("computer"),
        channel_cell_types=mapping,
    )
    rec["cell_type"] = {"A": mapping["A"], "B": mapping["B"]}
    rec["pmt_color"] = pmt_colors((rec["microscope"] or {}).get("computer"))
    rec["align_channel"] = rec["roles"]["neuron"]
    return rec


def run_mc_session(session: Path, template: str, mapping: dict,
                   overwrite: bool, write_registered_tif: bool = False,
                   min_nframes: int = 500, accept_one_extra_chanb: bool = False) -> dict:
    info = inspect_session(
        session, template, mapping, min_nframes=min_nframes,
        accept_one_extra_chanb=accept_one_extra_chanb,
    )
    if info["status"] != "ok":
        return info
    data = data_root(session)
    cfg = apply_microscope_to_registration(
        mc_cfg(template, mapping, write_registered_tif=write_registered_tif),
        session,
        channel_cell_types=mapping,
    )
    source = {
        "input_data": str(data),
        "input_template": template,
        "tiffs": info["tiffs"],
        "nframes": info["nframes"],
        "acquisition": info["acquisition"],
        "cell_type_by_channel": mapping,
        "align_channel": cfg.get("align_channel"),
        "protocol": (
            "mc_v2: neuron shift on both movies, except frames where the "
            "estimates disagree and the neuron removed_rms is clearly worse"
        ),
        "suite2p_temp": COLLECTED_FOLDERS["temporal"],
        "suite2p_anat": COLLECTED_FOLDERS["cyto3"],
    }
    (data / "SOURCE.json").write_text(json.dumps(source, indent=2, default=str), encoding="utf-8")
    print(f"\n######## MC {session.name} -> {data} ########")
    if not overwrite and _mc_v2_already_done(data):
        print("  skip existing mc_v2 data.bin")
        info["mc_wrote"] = False
    else:
        _run_mc_v2(data, info, cfg, overwrite)
        info["mc_wrote"] = True
    a_bin = collected_plane(data, "A", "temporal") / "data.bin"
    b_bin = collected_plane(data, "B", "temporal") / "data.bin"
    if not a_bin.exists() or not b_bin.exists():
        info["status"] = "failed"
        info["reason"] = "MC did not write both data.bin files"
        return info
    try:
        compare(data, out_path=data / "compare_AB.png")
    except Exception as exc:
        print(f"  compare_AB skipped: {exc}")
    info["status"] = "ok"
    info["output"] = str(data)
    info["data_bin"] = {"A": str(a_bin), "B": str(b_bin)}
    non_align = "B" if cfg.get("align_channel") == "A" else "A"
    info["shift_warning"] = (chan_dir(data, non_align) / "SHIFT_AGREEMENT_WARNING.txt").exists()
    info["independent_guide"] = str(chan_dir(data, non_align) / "independent_meanImg.png")
    return info


def run_tree(
    root: Path,
    *,
    template: str = DEFAULT_INPUT_TIFF_TEMPLATE,
    green_cell: str = "astrocyte",
    red_cell: str = "neuron",
    green_sensor: str | None = "G-Flamp",
    red_sensor: str | None = "jRGECO",
    chan_a_cell: str | None = None,
    chan_b_cell: str | None = None,
    chan_a_sensor: str | None = None,
    chan_b_sensor: str | None = None,
    do_mc: bool = True,
    do_seg: bool = True,
    overwrite: bool = False,
    inventory: bool = False,
    write_registered_tif: bool = False,
    min_nframes: int = 500,
    on_session=None,
) -> list[dict]:
    root = Path(root)
    letter_override = chan_a_cell is not None or chan_b_cell is not None
    if letter_override:
        mapping_from_cells(chan_a_cell, chan_b_cell)
    else:
        mapping_from_emission(green_cell, red_cell)
    sessions = discover_sessions(root, template)
    print(f"Found {len(sessions)} session(s) under {root}")
    if letter_override:
        print(
            f"  ChanA={chan_a_sensor or '?'}/{chan_a_cell}  "
            f"ChanB={chan_b_sensor or '?'}/{chan_b_cell}  (PMT-letter override)"
        )
    else:
        print(f"  emission: green={green_sensor}/{green_cell}  red={red_sensor}/{red_cell}")
    summary = []
    for session in sessions:
        data = data_root(session)
        if letter_override:
            mapping = mapping_from_cells(chan_a_cell, chan_b_cell)
        else:
            mapping = session_mapping(session, green_cell, red_cell)
        rec = inspect_session(session, template, mapping, min_nframes=min_nframes)
        rec["data"] = str(data) if data else None
        if chan_a_sensor is not None or chan_b_sensor is not None:
            rec["sensors"] = {"A": chan_a_sensor, "B": chan_b_sensor}
        else:
            rec["sensors"] = session_sensors(session, green_sensor, red_sensor)
        rec["suite2p_temp"] = COLLECTED_FOLDERS["temporal"]
        rec["suite2p_anat"] = COLLECTED_FOLDERS["cyto3"]
        if inventory or rec["status"] != "ok":
            print(f"  {rec['status']:6} {session}  {rec.get('reason') or ''}")
            summary.append(rec)
            if on_session is not None:
                on_session(rec)
            continue
        try:
            if do_mc:
                rec = run_mc_session(
                    session, template, mapping, overwrite,
                    write_registered_tif=write_registered_tif,
                    min_nframes=min_nframes,
                )
                rec["data"] = str(data)
            if do_seg:
                temp_bin = collected_plane(data, "A", "temporal") / "data.bin"
                if not temp_bin.exists():
                    rec["status"] = "failed"
                    rec["reason"] = "seg requested but MC data.bin missing"
                else:
                    seg = run_seg_session(data, mapping, overwrite or bool(rec.get("mc_wrote")))
                    rec["seg"] = seg
                    rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "failed"
            rec["reason"] = str(exc)
            print(f"  FAILED {session}: {exc}")
        summary.append(rec)
        print(f"  -> {rec.get('status')}  {session.name}")
        if on_session is not None:
            on_session(rec)
    summary_path = root / "collected_summary.json"
    try:
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {summary_path}")
    except OSError as exc:
        print(f"Could not write summary: {exc}")
    return summary


def parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="mc_v2 registration, then locked temporal + anatomical extraction."
    )
    p.add_argument("--root", default=None, help="Session or parent tree to walk")
    p.add_argument("--gui", action="store_true", help="Open the initiator window")
    p.add_argument("--inventory", action="store_true", help="List sessions; do not run")
    p.add_argument("--skip-mc", action="store_true")
    p.add_argument("--skip-seg", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--save-stack", action="store_true",
                   help="Also write combined_registered.tif (large)")
    p.add_argument("--green-cell", default="astrocyte", choices=["neuron", "astrocyte"])
    p.add_argument("--red-cell", default="neuron", choices=["neuron", "astrocyte"])
    p.add_argument("--green-sensor", default="G-Flamp")
    p.add_argument("--red-sensor", default="jRGECO")
    p.add_argument("--chanA-cell", default=None, choices=["neuron", "astrocyte"],
                   help="Override: cell type on ChanA (use with --chanB-cell)")
    p.add_argument("--chanB-cell", default=None, choices=["neuron", "astrocyte"],
                   help="Override: cell type on ChanB (use with --chanA-cell)")
    p.add_argument("--chanA-sensor", default=None,
                   help="Override: fluorophore on ChanA, e.g. G-Flamp")
    p.add_argument("--chanB-sensor", default=None,
                   help="Override: fluorophore on ChanB, e.g. jRGECO")
    p.add_argument(
        "--input-template",
        default=DEFAULT_INPUT_TIFF_TEMPLATE,
        help="TIFF name with {letter}, default Chan{letter}_stk_defringed_v4.tif",
    )
    p.add_argument("--min-nframes", type=int, default=500,
                   help="Skip sessions shorter than this (wavelength tests)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if (args.chanA_cell is None) != (args.chanB_cell is None):
        print("ERROR: --chanA-cell and --chanB-cell must be set together")
        return 1
    if args.gui or args.root is None:
        from lab.pipeline.collected_gui import launch

        return launch(args)
    if not Path(args.root).exists():
        print(f"ERROR: {args.root} does not exist")
        return 1
    run_tree(
        Path(args.root),
        template=args.input_template,
        green_cell=args.green_cell,
        red_cell=args.red_cell,
        green_sensor=args.green_sensor,
        red_sensor=args.red_sensor,
        chan_a_cell=args.chanA_cell,
        chan_b_cell=args.chanB_cell,
        chan_a_sensor=args.chanA_sensor,
        chan_b_sensor=args.chanB_sensor,
        do_mc=not args.skip_mc,
        do_seg=not args.skip_seg,
        overwrite=args.overwrite,
        inventory=args.inventory,
        write_registered_tif=args.save_stack,
        min_nframes=args.min_nframes,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
