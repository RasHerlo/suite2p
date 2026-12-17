# Suite2p Segmentation (suite2p_temp + suite2p_anat)

Finds ROIs and extracts fluorescence traces from ChanA and ChanB movies that were
motion-corrected by the mc_v2 app. It is the last step of three separate apps:

1. **Defringe** (separate app): writes `ChanX/defringe_v4/`.
2. **mc_v2 Motion Correction** (`MC_v2_GUI` release): writes the registered movie
   `ChanX/suite2p_temp/plane0/data.bin`.
3. **Segmentation** (this app): two ROI sets per channel, both on that same movie:
   - `suite2p_temp`: suite2p's temporal (activity-based) detection.
   - `suite2p_anat`: Cellpose `cyto3` on the mean image (shape-based detection).

Each result is a normal suite2p folder that opens in the suite2p GUI and in s2p_Trace_Curation.

## Download and install

1. Open the [Releases page](https://github.com/RasHerlo/suite2p/releases) and pick the newest
   release whose name starts with **`Seg_GUI`**. (`MC_v2_GUI` is the motion-correction app,
   `Simple_MC_GUI` the single-channel one.)
2. Under **Assets**, download **`Suite2pSegmentation-win64.zip`**.
3. Right-click the zip, choose **Properties**, tick **Unblock** if it is shown, and press OK.
4. Right-click the zip, choose **Extract All...**, and extract to a short path such as `C:\Apps\`.
5. Open `C:\Apps\Suite2pSegmentation\` and double-click **`Suite2pSegmentation.exe`**.

Requirements: 64-bit Windows 10 or 11 and about 1 GB free for the app. Python is not needed,
and the Cellpose model is included, so no internet connection is needed. The app runs on the
CPU only, so a GPU is not used even if you have one.

Keep the folder together: `Suite2pSegmentation.exe` needs the `_internal` folder next to it.
To make a shortcut, right-click the exe and choose **Send to > Desktop (create shortcut)**; do
not move the exe itself.

## Input

Run the mc_v2 app first. Then point this app at the same folder (or any folder above it). It
searches all subfolders for sessions where both `ChanA` and `ChanB` have a registered movie:

```
session01\                              raw data folder from ThorImage
  Experiment.xml
  DATA\
    SOURCE.json                         written by mc_v2: cell types, frame rate, pixel size
    ChanA\suite2p_temp\plane0\data.bin, ops.npy
    ChanB\suite2p_temp\plane0\data.bin, ops.npy
```

If mc_v2 ran in **Basic** mode (raw stacks, not defringed), the same files are under
`DATA\mc_basic\` instead (`DATA\mc_basic\SOURCE.json`, `DATA\mc_basic\ChanX\suite2p_temp\...`).
Choose the same input mode in this app.

The cell types, frame rate and pixel size are read from `SOURCE.json`. If it is missing (e.g.
the movie was registered by the older pipeline), the frame rate and pixel size are read from
`Experiment.xml` in the raw data folder. The cell types can then only be inferred for the two
recognised microscopes, Shinano (ChanA neuron, ChanB astrocyte) and Musashi (the reverse);
for any other microscope, set them with **Override**.

## Running

1. **Data folder**: press **Browse...** and choose the folder. The app lists every session it
   found with its recorded cell types, frame rate and pixel size, and the state of each of the
   four results (ChanA/ChanB x temp/anat): `to do`, `done`, or `stale (movie is newer)`.
   **Input mode**: **Defringed** (default) or **Basic**, matching the mode used in mc_v2.
   Press **Find sessions** after changing it.
2. **Cell types**: shown as recorded by motion correction. Tick **Override** only if a
   recording was labelled wrongly; your choice then applies to every session in the run.
3. **Acquisition**: leave blank to use the recorded frame rate and pixel size. Fill them in
   only if the list says `fs / um/px not recorded`, or to correct them.
4. **Detection**: both are ticked by default. Untick one to run only the other.
   **Overwrite finished folders** redoes results that are already done.
5. Press **Run segmentation**. The bar moves while it works and the log shows progress. A
   message box reports how many sessions succeeded or failed.

Finished results are skipped, so you can rerun the app after adding sessions. A result whose
movie was motion-corrected again afterwards (`stale`) is redone automatically.

### Detection settings

The cell type of each channel selects the detection settings. They are given in µm and seconds
and converted with the pixel size and frame rate, which is why those must be correct:

- **Astrocyte channel**: temporal detection with a 1 s time constant and a 5.6 µm spatial
  scale; Cellpose diameter 8.4 µm, flow threshold 0.4.
- **Neuron channel**: suite2p's automatic spatial scale; Cellpose automatic diameter, flow
  threshold 1.5.

These are fixed in the app. OASIS spike deconvolution is off, so `spks.npy` is all zeros.

## Outputs

Per channel:

```
DATA\ChanX\suite2p_temp\plane0\   ROIs from temporal detection, added next to the movie
DATA\ChanX\suite2p_anat\plane0\   ROIs from Cellpose cyto3
```

In Basic mode these are under `DATA\mc_basic\` instead.

Each `plane0` holds `ops.npy`, `stat.npy`, `F.npy`, `Fneu.npy`, `iscell.npy`, `spks.npy` and
`data.bin`. The `data.bin` in `suite2p_anat` is a hardlink to the one in `suite2p_temp`: the
same file on disk, so it takes no extra space. On drives without hardlinks it is copied
instead (see Troubleshooting).

Also written:

- `DATA\MANIFEST.json` lists the result folders of the session.
- `segmentation_summary.json` in the data folder you chose lists each session with its status
  and the reason for any failure.

To view the ROIs, open the suite2p GUI, choose **File > Load processed data**, and pick
`stat.npy` in a `plane0` folder.

## Running without the window (command line)

Useful for batches or for a full error log. The exe is a windowed program, so use
`Start-Process -Wait` in PowerShell, or PowerShell returns before it finishes:

```powershell
Start-Process -Wait C:\Apps\Suite2pSegmentation\Suite2pSegmentation.exe -ArgumentList '--cli', 'D:\my_experiment'
```

Optional flags: `--mode defringed|basic` (default `defringed`), `--methods temporal` or `--methods cyto3` (default: both), `--chanA neuron
--chanB astrocyte` (override the recorded cell types; give both), `--fs HZ`, `--um UM_PER_PX`,
`--overwrite`. Everything is logged to `D:\my_experiment\segmentation_cli_log.txt`, including
full error tracebacks.

## Troubleshooting

**"Windows protected your PC" when starting the app.** The app is not code-signed. Click
**More info**, then **Run anyway**.

**The exe disappears, or antivirus reports it.** Some antivirus programs flag apps packaged
with PyInstaller. Restore the file from quarantine and allow it, or ask your IT department to.

**Nothing happens, or "Failed to load Python DLL".** The app was started from inside the zip,
or the exe was moved away from its `_internal` folder. Extract the whole zip (step 4 of the
install) and start the exe inside the extracted folder. If it still fails, extract to a
shorter path such as `C:\Apps\`, because very long paths can break the extraction.

**"Segmentation could not start" with a block of error text.** Part of the app is missing or
damaged. Delete the folder, download the zip again, unblock it, and extract it again.

**The app is slow to open, or the first run pauses for a while.** Starting can take up to a
minute, mostly on the first launch. The first run also compiles some code before the log
moves. Both are faster afterwards.

**"Found 0 motion-corrected session(s)".** Run the mc_v2 app on the folder first. Each
session needs `suite2p_temp\plane0\data.bin` and `ops.npy` in both `ChanA` and `ChanB`.
Check that **Input mode** matches the mode used in mc_v2.

**"only one channel is motion-corrected, skipped".** One channel's motion correction is
missing or did not finish. Rerun the mc_v2 app on that session with **Overwrite** ticked.

**"ChanA and ChanB must be one neuron and one astrocyte (got nothing)".** The cell types were
not recorded: there is no `SOURCE.json`, and the microscope in `Experiment.xml` is neither
Shinano nor Musashi. Tick **Override** and choose them.

**"no fs / um_per_px recorded".** Type the frame rate and pixel size under **Acquisition**, or
check that `Experiment.xml` is in the raw data folder that holds `DATA`.

**A result has 0 ROIs.** This is not an error: the folder is still complete, just empty. If
you expected ROIs, check that the cell types and pixel size are right, because they set the
expected cell size.

**The run takes a long time.** Cellpose runs on the CPU. Untick **suite2p_anat (Cellpose
cyto3)** to run only temporal detection, and run Cellpose later.

**Extra disk space is used for `suite2p_anat`.** Hardlinks only work on NTFS drives. On exFAT
or FAT32 drives (common for external USB disks) and on many network drives, `data.bin` is
copied, which uses its size again per channel.

**The run fails part-way with a disk or memory error.** Free disk space or close other large
programs, then run again with the same settings. Finished results are skipped.

**Asking for help.** Include the release name (e.g. `Seg_GUI-1.0`), the error text from the
log window or message box, and `segmentation_summary.json`. For a full traceback, run the same
folder from the command line and include `segmentation_cli_log.txt`.

## For developers

The app runs the same code as `lab/pipeline/run_collected.py` (`lab/pipeline/collected_seg.py`)
and gives the same ROIs and traces.

- Run from source: `python apps/segmentation/app.py` (Python 3.10 or older, with suite2p and
  Cellpose 3 installed). This fork's `suite2p/detection/stats.py` does not import on 3.11+.
- Build the exe: `powershell -File apps/segmentation/build_exe.ps1` (requirements are listed in
  the script). The `cyto3` weights are bundled from `~/.cellpose/models`. Output:
  `apps/segmentation/dist/Suite2pSegmentation/`.
- Release: push a tag starting with `Seg_GUI`, e.g. `git tag Seg_GUI-1.0; git push origin Seg_GUI-1.0`.
  The workflow `.github/workflows/release_seg_gui.yml` builds, smoke-tests, and publishes the
  zip with this README.
