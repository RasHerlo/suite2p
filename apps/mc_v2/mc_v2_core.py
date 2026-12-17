"""Two-channel (ChanA + ChanB) mc_v2 motion correction, without the full suite2p package.

Runs the same code as ``lab/pipeline/run_collected.py`` (``lab.pipeline.collected_mc``),
with the neuron / astrocyte channel chosen by the user instead of the microscope lookup.
Writes the registration-only ``suite2p_temp/plane0`` that the segmentation app reads,
plus ``SOURCE.json`` recording cell types, fs and µm/px.

Two input modes. ``defringed``: defringe_v4 stacks, per-frame choice from
``per_frame.csv``. ``basic``: raw ``DATA/ChanX/ChanX_stk.tif``, per-frame choice
from each channel's shift jumps, outputs under ``DATA/mc_basic/``.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np

# torch and numpy/MKL can each ship an OpenMP runtime on Windows; avoid the hard abort.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_TEMPLATE = "Chan{letter}_stk_defringed_v4.tif"
BASIC_TEMPLATE = "Chan{letter}_stk.tif"
CELL_TYPES = ("neuron", "astrocyte")
SKIP_DIRS = {"independent_mc", "mc_runs", "suite2p_temp", "suite2p_anat", "mc_basic"}


def _install_registration_only_suite2p():
    """Register stand-in suite2p packages so only the registration modules load.

    ``import suite2p`` pulls in Cellpose, detection, nwb, etc., which this app
    does not need and which would bloat the .exe.
    """
    if "suite2p.registration.register" in sys.modules:
        return
    root = None
    for cand in (getattr(sys, "_MEIPASS", None), str(REPO_ROOT)):
        if cand and (Path(cand) / "suite2p" / "registration" / "register.py").exists():
            root = Path(cand)
            break
    if root is None:
        return

    import importlib

    def _pkg(name, path):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
        return m

    s2p = _pkg("suite2p", root / "suite2p")
    ver = types.ModuleType("suite2p.version")
    ver.version = "bundled"
    sys.modules["suite2p.version"] = ver
    s2p.version = ver.version
    s2p.default_ops = importlib.import_module("suite2p.default_ops").default_ops
    io_pkg = _pkg("suite2p.io", root / "suite2p" / "io")
    io_pkg.BinaryFile = importlib.import_module("suite2p.io.binary").BinaryFile
    s2p.io = io_pkg
    _pkg("suite2p.registration", root / "suite2p" / "registration")
    importlib.import_module("suite2p.registration.register")


_install_registration_only_suite2p()

from tifffile import TiffFile  # noqa: E402

from lab.configs.defaults import (  # noqa: E402
    acquisition_from_xml,
    apply_microscope_to_registration,
    microscope_for_path,
)
from lab.pipeline.collected_mc import (  # noqa: E402
    COLLECTED_FOLDERS,
    LETTERS,
    MODES,
    chan_dir,
    collected_plane,
    mc_cfg,
    mc_v2_already_done,
    mc_v2_marker,
    mode_root,
    per_frame_csv,
    removed_rms_for,
    run_mc_v2,
)
from lab.pipeline.fringe_robust_register import find_input_tiff  # noqa: E402


def input_name(template: str, mode: str) -> str:
    return BASIC_TEMPLATE if mode == "basic" else template


def find_tiff(data: Path, letter: str, template: str, mode: str = "defringed") -> Path | None:
    if mode == "basic":
        # Only the raw stack directly in ChanX/; never a defringed subfolder.
        path = Path(data) / f"Chan{letter}" / BASIC_TEMPLATE.format(letter=letter)
        return path if path.is_file() else None
    cfg = {"input_tiff_template": template, "input_tiff_names": ()}
    return find_input_tiff(Path(data) / f"Chan{letter}", cfg, letter=letter)


def tiff_nframes(path: Path) -> int:
    with TiffFile(str(path)) as tf:
        if tf.series and len(tf.series[0].shape) >= 3:
            return int(tf.series[0].shape[0])
        return int(len(tf.pages))


def find_sessions(root: Path, template: str = DEFAULT_TEMPLATE,
                  mode: str = "defringed") -> tuple[list[Path], list[Path]]:
    """Folders holding ChanA/ and ChanB/. Returns (with both stacks, missing a stack)."""
    ready, incomplete = [], []

    def onerror(err):
        print(f"  unreadable directory: {err}")

    for dirpath, dirnames, _files in os.walk(Path(root), onerror=onerror):
        if "ChanA" in dirnames and "ChanB" in dirnames:
            data = Path(dirpath)
            if data.name in SKIP_DIRS:
                dirnames[:] = []
                continue
            if all(find_tiff(data, letter, template, mode) for letter in LETTERS):
                ready.append(data)
            else:
                incomplete.append(data)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
    return sorted(ready), sorted(incomplete)


def microscope_mapping(data: Path) -> dict | None:
    """ChanA/B cell types implied by the Experiment.xml microscope, if it is a known rig."""
    info = microscope_for_path(data)
    if not info or not info.get("neuron"):
        return None
    return {info["neuron"]: "neuron", info["astrocyte"]: "astrocyte"}


def inspect_session(data: Path, template: str = DEFAULT_TEMPLATE, mode: str = "defringed") -> dict:
    data = Path(data)
    tifs = {letter: find_tiff(data, letter, template, mode) for letter in LETTERS}
    info = {
        "data": str(data),
        "mode": mode,
        "output_root": str(mode_root(data, mode)),
        "tiffs": {k: str(v) if v else None for k, v in tifs.items()},
        "nframes": {k: tiff_nframes(v) if v else None for k, v in tifs.items()},
        "per_frame_csv": {
            k: bool(mode == "defringed" and v and per_frame_csv(v).is_file()) for k, v in tifs.items()
        },
        "acquisition": acquisition_from_xml(data),
        "microscope_mapping": microscope_mapping(data),
        "mc_done": mc_v2_already_done(mode_root(data, mode)),
    }
    return info


def describe(info: dict) -> str:
    n, csv, acq = info["nframes"], info["per_frame_csv"], info["acquisition"]
    xml = (
        f"fs={acq['fs']:.3f} Hz, {acq['um_per_px']:.3f} um/px" if acq and acq.get("fs") and acq.get("um_per_px")
        else "no usable Experiment.xml"
    )
    rig = info["microscope_mapping"]
    rig_s = f"  rig: ChanA={rig['A']}, ChanB={rig['B']}" if rig else ""
    done = "  [MC already done]" if info["mc_done"] else ""
    evidence = (
        "evidence: shift jumps" if info.get("mode") == "basic"
        else f"per_frame.csv A/B={'yes' if csv['A'] else 'no'}/{'yes' if csv['B'] else 'no'}"
    )
    return (
        f"{info['data']}\n"
        f"    frames A/B={n['A']}/{n['B']}  {evidence}  {xml}{rig_s}{done}"
    )


def check_mapping(mapping: dict) -> dict:
    mapping = {str(k).upper(): str(v).lower() for k, v in mapping.items()}
    if sorted(mapping.get(L) or "" for L in LETTERS) != ["astrocyte", "neuron"]:
        raise ValueError(f"ChanA and ChanB must be one neuron and one astrocyte (got {mapping})")
    return {L: mapping[L] for L in LETTERS}


def resolve_acquisition(xml_acq: dict | None, fs: float | None, um_per_px: float | None) -> dict:
    """fs / µm/px for the handoff. Values typed in the app win over Experiment.xml."""
    acq = dict(xml_acq or {})
    acq["source"] = "Experiment.xml" if xml_acq else None
    if fs:
        acq["fs"], acq["source"] = float(fs), "user"
    if um_per_px:
        acq["um_per_px"], acq["source"] = float(um_per_px), "user"
    missing = [k for k in ("fs", "um_per_px") if not acq.get(k)]
    if missing:
        raise ValueError(
            f"no {' / '.join(missing)} (no usable Experiment.xml found). "
            "Enter fs and um/px in the app; segmentation converts its locked sizes with them."
        )
    return acq


def _record_in_ops(data: Path, mapping: dict, acq: dict) -> None:
    for letter in LETTERS:
        for path in (chan_dir(data, letter) / "ops.npy",
                     collected_plane(data, letter, "temporal") / "ops.npy"):
            ops = np.load(path, allow_pickle=True).item()
            ops["fs"] = float(acq["fs"])
            ops["um_per_px"] = float(acq["um_per_px"])
            ops["cell_type"] = mapping[letter]
            ops["channel_cell_types"] = dict(mapping)
            np.save(path, ops)


def run_session(data: Path, *, mapping: dict, template: str = DEFAULT_TEMPLATE,
                fs: float | None = None, um_per_px: float | None = None,
                overwrite: bool = False, write_registered_tif: bool = False,
                drop_extra_chanb: bool = False, allow_mc_v1: bool = False,
                mode: str = "defringed") -> dict:
    """``data`` is the folder holding ChanA/ and ChanB/; outputs go to ``mode_root(data, mode)``."""
    data = Path(data)
    mapping = check_mapping(mapping)
    basic = mode == "basic"
    name = input_name(template, mode)
    info = inspect_session(data, template, mode)
    out = Path(info["output_root"])
    tifs = {L: Path(info["tiffs"][L]) for L in LETTERS if info["tiffs"][L]}
    if len(tifs) != 2:
        raise FileNotFoundError(f"missing {name} under ChanA or ChanB")
    na, nb = info["nframes"]["A"], info["nframes"]["B"]
    use_nframes = None
    if na != nb:
        if basic:
            raise ValueError(
                f"ChanA has {na} frames and ChanB has {nb}. Rebuild Chan*_stk.tif with the "
                "stacking app so both channels have the same frames."
            )
        if drop_extra_chanb and nb == na + 1:
            use_nframes = na
            print(f"  ChanB has one extra frame ({nb} vs {na}); using the first {na} frames")
        else:
            hint = " (enable 'Drop one extra ChanB frame' to use the first frames)" if nb == na + 1 else ""
            raise ValueError(f"ChanA has {na} frames and ChanB has {nb}{hint}")
    problems = []
    try:
        acq = resolve_acquisition(info["acquisition"], fs, um_per_px)
    except ValueError as exc:
        problems.append(str(exc))
    rms = None if basic else removed_rms_for(tifs)
    if not basic and rms is None and not allow_mc_v1:
        missing = [str(per_frame_csv(t)) for t in tifs.values() if not per_frame_csv(t).is_file()]
        problems.append(
            "mc_v2 needs the defringe per_frame.csv next to each stack; missing "
            + ", ".join(missing)
            + ". Enable 'mc_v1 fallback' to use the neuron channel's shift on every frame."
        )
    if problems:
        raise ValueError(" | ".join(problems))
    rule = "mc_v2_jumps" if basic else ("mc_v2" if rms is not None else "mc_v1")
    if not overwrite and mc_v2_already_done(out):
        print(f"  skip: motion correction already done in {out} (enable Overwrite to redo)")
        return {"data": str(data), "mode": mode, "status": "skipped"}

    rig = info["microscope_mapping"]
    if rig and rig != mapping:
        print(f"  NOTE: Experiment.xml rig default is ChanA={rig['A']}, ChanB={rig['B']}; "
              f"using your choice ChanA={mapping['A']}, ChanB={mapping['B']}")
    cfg = apply_microscope_to_registration(
        mc_cfg(name, mapping, write_registered_tif=write_registered_tif),
        data,
        channel_cell_types=mapping,
    )
    neuron = cfg["align_channel"]
    protocols = {
        "mc_v2": "mc_v2: neuron shift on both movies, except frames where the "
                 "estimates disagree and the neuron removed_rms is clearly worse",
        "mc_v2_jumps": "mc_v2_jumps (basic mode, stacks not defringed): neuron shift on both "
                       "movies, except frames where the estimates disagree and the neuron "
                       "shift jumps clearly more from its neighbouring frames",
        "mc_v1": "mc_v1: neuron shift on both movies on every frame (no defringe per_frame.csv)",
    }
    source = {
        "mode": mode,
        "input_data": str(data),
        "output_root": str(out),
        "input_template": name,
        "tiffs": info["tiffs"],
        "nframes": info["nframes"],
        "acquisition": acq,
        "cell_type_by_channel": mapping,
        "align_channel": neuron,
        "rule": rule,
        "protocol": protocols[rule],
        "suite2p_temp": COLLECTED_FOLDERS["temporal"],
        "suite2p_anat": COLLECTED_FOLDERS["cyto3"],
        "written_by": "apps/mc_v2",
    }
    if use_nframes is not None:
        source["use_nframes"] = use_nframes
    print(f"\n######## {rule} {data} ########")
    if basic:
        print(f"  basic mode: inputs not defringed; outputs in {out}")
    print(f"  neuron=Chan{neuron}  fs={acq['fs']:.3f} Hz  um/px={acq['um_per_px']:.3f} ({acq['source']})")
    out.mkdir(parents=True, exist_ok=True)
    mc_v2_marker(out).unlink(missing_ok=True)
    (out / "SOURCE.json").write_text(json.dumps(source, indent=2, default=str), encoding="utf-8")
    record = run_mc_v2(out, tifs, cfg, overwrite, use_nframes=use_nframes,
                       rms=rms if rule == "mc_v2" else None, use_shift_jumps=basic)
    _record_in_ops(out, mapping, acq)
    try:
        from lab.pipeline.compare_mc_channels import compare
        compare(out, out_path=out / "compare_AB.png")
    except Exception as exc:  # noqa: BLE001
        print(f"  compare_AB skipped: {exc}")
    other = "B" if neuron == "A" else "A"
    warn = chan_dir(out, other) / "SHIFT_AGREEMENT_WARNING.txt"
    if warn.exists():
        print(f"  WARNING: see {warn}")
    for letter in LETTERS:
        print(f"  Chan{letter} ({mapping[letter]}): {collected_plane(out, letter, 'temporal')}")
    return {
        "data": str(data),
        "mode": mode,
        "status": "ok",
        "rule": rule,
        "record": record,
        "data_bin": {L: str(collected_plane(out, L, "temporal") / "data.bin") for L in LETTERS},
        "shift_warning": warn.exists(),
    }


def run_tree(root: Path, *, mapping: dict, template: str = DEFAULT_TEMPLATE,
             mode: str = "defringed", **kwargs) -> list[dict]:
    root = Path(root)
    mapping = check_mapping(mapping)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    name = input_name(template, mode)
    ready, incomplete = find_sessions(root, template, mode)
    print(f"Found {len(ready)} session(s) under {root} ({mode} mode)")
    for data in incomplete:
        print(f"  skip (missing {name} in ChanA or ChanB): {data}")
    summary = []
    for data in ready:
        try:
            rec = run_session(data, mapping=mapping, template=template, mode=mode, **kwargs)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED {data}: {exc}")
            rec = {"data": str(data), "mode": mode, "status": "failed", "reason": str(exc)}
        summary.append(rec)
    n_ok = sum(r["status"] == "ok" for r in summary)
    n_skip = sum(r["status"] == "skipped" for r in summary)
    print(f"\nFinished: {n_ok} done, {n_skip} skipped, {len(summary) - n_ok - n_skip} failed")
    try:
        (root / "mc_v2_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        print(f"Could not write summary: {exc}")
    return summary
