"""Temporal + anatomical (Cellpose cyto3) ROIs and F/Fneu on mc_v2-registered movies.

Runs the same code as ``lab/pipeline/run_collected.py`` (``lab.pipeline.collected_seg``).
Input per channel is ``DATA/ChanX/suite2p_temp/plane0/{data.bin, ops.npy}`` from the
mc_v2 app (or the collected pipeline); in basic mode the same tree under
``DATA/mc_basic/``. Cell types, fs and µm/px come from ``SOURCE.json`` in that
tree, else Experiment.xml, unless the user overrides them.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

# torch and numpy/MKL can each ship an OpenMP runtime on Windows; avoid the hard abort.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_BUNDLE = getattr(sys, "_MEIPASS", None)
if _BUNDLE and (Path(_BUNDLE) / "cellpose_models").is_dir():
    # Cellpose reads this at import time; the bundled cyto3 weights avoid a download.
    os.environ.setdefault("CELLPOSE_LOCAL_MODELS_PATH", str(Path(_BUNDLE) / "cellpose_models"))


def _ensure_suite2p_version():
    """suite2p/version.py reads installed package metadata, which a frozen app lacks."""
    try:
        from importlib_metadata import metadata
        metadata("suite2p")
    except Exception:  # noqa: BLE001
        ver = types.ModuleType("suite2p.version")
        ver.version = "bundled"
        sys.modules["suite2p.version"] = ver


_ensure_suite2p_version()

from lab.configs.defaults import acquisition_from_xml, microscope_for_path  # noqa: E402
from lab.pipeline.collected_mc import BASIC_FOLDER, LETTERS, MODES, collected_plane  # noqa: E402

CELL_TYPES = ("neuron", "astrocyte")
METHOD_LABELS = {"temporal": "suite2p_temp (temporal)", "cyto3": "suite2p_anat (Cellpose cyto3)"}
SKIP_DIRS = {"independent_mc", "mc_runs", "suite2p_temp", "suite2p_anat", BASIC_FOLDER}


def has_movie(data: Path, letter: str) -> bool:
    plane = collected_plane(data, letter, "temporal")
    return (plane / "data.bin").is_file() and (plane / "ops.npy").is_file()


def find_sessions(root: Path, mode: str = "defringed") -> list[Path]:
    """Folders whose ChanA/ and ChanB/ both hold a registered suite2p_temp movie.

    Basic mode returns ``DATA/mc_basic`` for each ``DATA`` that has one.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    found = []

    def onerror(err):
        print(f"  unreadable directory: {err}")

    for dirpath, dirnames, _files in os.walk(Path(root), onerror=onerror):
        if "ChanA" in dirnames and "ChanB" in dirnames:
            data = Path(dirpath)
            if mode == "basic" and data.name != BASIC_FOLDER:
                data = data / BASIC_FOLDER
            elif mode == "defringed" and data.name == BASIC_FOLDER:
                dirnames[:] = []
                continue
            if all(has_movie(data, letter) for letter in LETTERS):
                found.append(data)
            elif any(has_movie(data, letter) for letter in LETTERS):
                print(f"  only one channel is motion-corrected, skipped: {data}")
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
    return sorted(found)


def recorded_settings(data: Path) -> dict:
    """Cell types and fs / µm/px stored with the movie (SOURCE.json), else Experiment.xml."""
    data = Path(data)
    out = {"mapping": None, "fs": None, "um_per_px": None, "source": None}
    src = data / "SOURCE.json"
    if src.is_file():
        rec = json.loads(src.read_text(encoding="utf-8"))
        mapping = rec.get("cell_type_by_channel") or None
        if mapping:
            out["mapping"] = {str(k).upper(): str(v).lower() for k, v in mapping.items()}
        acq = rec.get("acquisition") or {}
        out["fs"], out["um_per_px"] = acq.get("fs"), acq.get("um_per_px")
        out["source"] = "SOURCE.json"
    if not out["fs"] or not out["um_per_px"]:
        acq = acquisition_from_xml(data) or {}
        out["fs"] = out["fs"] or acq.get("fs")
        out["um_per_px"] = out["um_per_px"] or acq.get("um_per_px")
        if acq:
            out["source"] = (out["source"] + " + Experiment.xml") if out["source"] else "Experiment.xml"
    if not out["mapping"]:
        info = microscope_for_path(data)
        if info and info.get("neuron"):
            out["mapping"] = {info["neuron"]: "neuron", info["astrocyte"]: "astrocyte"}
    return out


def arm_status(data: Path, letter: str, method: str) -> str:
    from lab.pipeline.collected_seg import plane0_is_complete, results_predate_movie

    plane = collected_plane(data, letter, method)
    if not plane0_is_complete(plane):
        return "to do"
    if results_predate_movie(plane, collected_plane(data, letter, "temporal")):
        return "stale (movie is newer)"
    return "done"


def describe(data: Path) -> str:
    rec = recorded_settings(data)
    m = rec["mapping"]
    cells = f"ChanA={m['A']}, ChanB={m['B']}" if m else "cell types not recorded"
    acq = (f"fs={rec['fs']:.3f} Hz, {rec['um_per_px']:.3f} um/px"
           if rec["fs"] and rec["um_per_px"] else "fs / um/px not recorded")
    arms = "  ".join(
        f"{letter}/{'temp' if method == 'temporal' else 'anat'}: {arm_status(data, letter, method)}"
        for letter in LETTERS for method in METHOD_LABELS
    )
    return f"{data}\n    {cells}  {acq}  ({rec['source'] or 'no record'})\n    {arms}"


def check_mapping(mapping: dict | None) -> dict:
    mapping = {str(k).upper(): str(v).lower() for k, v in (mapping or {}).items()}
    if sorted(mapping.get(L) or "" for L in LETTERS) != ["astrocyte", "neuron"]:
        raise ValueError(f"ChanA and ChanB must be one neuron and one astrocyte (got {mapping or 'nothing'})")
    return {L: mapping[L] for L in LETTERS}


def run_session(data: Path, *, mapping: dict | None = None, fs: float | None = None,
                um_per_px: float | None = None, methods=tuple(METHOD_LABELS),
                overwrite: bool = False) -> dict:
    """``mapping`` / ``fs`` / ``um_per_px`` override what was recorded with the movie."""
    from lab.pipeline.collected_seg import run_seg_session

    data = Path(data)
    rec = recorded_settings(data)
    if mapping and rec["mapping"] and check_mapping(mapping) != rec["mapping"]:
        print(f"  NOTE: overriding recorded cell types {rec['mapping']} with {check_mapping(mapping)}")
    mapping = check_mapping(mapping or rec["mapping"])
    acquisition = {"fs": fs or rec["fs"], "um_per_px": um_per_px or rec["um_per_px"]}
    missing = [k for k, v in acquisition.items() if not v]
    if missing:
        raise ValueError(
            f"no {' / '.join(missing)} recorded for {data}. Enter fs and um/px in the app."
        )
    acquisition = {k: float(v) for k, v in acquisition.items()}
    print(f"\n######## segmentation {data} ########")
    print(f"  ChanA={mapping['A']}  ChanB={mapping['B']}  "
          f"fs={acquisition['fs']:.3f} Hz  um/px={acquisition['um_per_px']:.3f}")
    rec = run_seg_session(data, mapping, overwrite, acquisition=acquisition, methods=tuple(methods))
    rec["data"] = str(data)
    return rec


def run_tree(root: Path, mode: str = "defringed", **kwargs) -> list[dict]:
    root = Path(root)
    sessions = find_sessions(root, mode)
    print(f"Found {len(sessions)} motion-corrected session(s) under {root} ({mode} mode)")
    summary = []
    for data in sessions:
        try:
            rec = run_session(data, **kwargs)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED {data}: {exc}")
            rec = {"data": str(data), "status": "failed", "reason": str(exc)}
        summary.append(rec)
    n_ok = sum(r["status"] == "ok" for r in summary)
    print(f"\nFinished: {n_ok} done, {len(summary) - n_ok} failed")
    try:
        (root / "segmentation_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        print(f"Could not write summary: {exc}")
    return summary
