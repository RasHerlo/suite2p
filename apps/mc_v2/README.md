# Suite2p mc_v2 Motion Correction (ChanA + ChanB)

Motion-corrects the two channels of a two-photon recording together, with the lab's mc_v2 rule.
It is the middle step of three separate apps:

1. **Defringe** (separate app): writes `ChanX/defringe_v4/` with the defringed stack and `per_frame.csv`.
2. **mc_v2 Motion Correction** (this app): registers ChanA and ChanB and writes `suite2p_temp/plane0/data.bin`.
3. **Segmentation** (`Seg_GUI` release): finds ROIs and extracts traces into `suite2p_temp` and `suite2p_anat`.

How the rule works: each channel is registered on its own first. Both movies then get the
neuron channel's shift on every frame, except frames where the two channels disagree and the
neuron channel's shift is clearly less trustworthy. On those frames the astrocyte channel's
shift is used. The source TIFFs are never modified.

There are two input modes, chosen in the app:

- **Defringed** (default): stacks from the Defringe app. "Less trustworthy" means the
  neuron channel was clearly noisier during defringe (`per_frame.csv`).
- **Basic**: raw `ChanX_stk.tif` stacks that were not defringed. There is no `per_frame.csv`,
  so "less trustworthy" means the neuron channel's shift jumps clearly more away from its
  neighbouring frames than the astrocyte channel's does. Real motion is smooth over a few
  frames; a short pull by fringes is not. The fringes stay in the movie.

## Download and install

1. Open the [Releases page](https://github.com/RasHerlo/suite2p/releases) and pick the newest
   release whose name starts with **`MC_v2_GUI`**. (`Simple_MC_GUI` is the single-channel app,
   `Seg_GUI` is the segmentation app.)
2. Under **Assets**, download **`Suite2pMcV2-win64.zip`**.
3. Right-click the zip, choose **Properties**, tick **Unblock** if it is shown, and press OK.
4. Right-click the zip, choose **Extract All...**, and extract to a short path such as `C:\Apps\`.
5. Open `C:\Apps\Suite2pMcV2\` and double-click **`Suite2pMcV2.exe`**.

Requirements: 64-bit Windows 10 or 11, about 1 GB free for the app, plus space for the output
(see [Disk space](#disk-space)). Python is not needed. The app runs on the CPU only, so a GPU
is not used even if you have one.

Keep the folder together: `Suite2pMcV2.exe` needs the `_internal` folder next to it. To make a
shortcut, right-click the exe and choose **Send to > Desktop (create shortcut)**; do not move
the exe itself.

## Input folder layout

Point the app at any folder; it searches all subfolders for sessions. A session is a folder
holding both `ChanA` and `ChanB` (the names must match exactly). The usual layout is the
ThorImage raw data folder with a `DATA` folder inside it:

```
my_experiment\
  session01\                            raw data folder from ThorImage
    Experiment.xml                      gives frame rate, pixel size and microscope
    DATA\
      ChanA\defringe_v4\ChanA_stk_defringed_v4.tif
      ChanA\defringe_v4\per_frame.csv
      ChanB\defringe_v4\ChanB_stk_defringed_v4.tif
      ChanB\defringe_v4\per_frame.csv
  session02\
    ...
```

- Stacks are looked for in `ChanX\defringe_v4\` first, then directly in `ChanX\`.
- `Experiment.xml` is read from the raw data folder, the folder that holds `DATA`.
- `per_frame.csv` comes from the Defringe app. Without it the run stops, unless you tick
  **mc_v1 fallback**.

In **Basic** mode the app reads only the raw stacks, directly in the channel folders:

```
      ChanA\ChanA_stk.tif
      ChanB\ChanB_stk.tif
```

Defringed stacks in the same session are ignored. ChanA and ChanB must have the same number
of frames; otherwise the session fails and the stacks must be rebuilt with the stacking app.

## Running

1. **Data folder**: press **Browse...** and choose the folder. The app lists every session it
   found, with frame counts, whether `per_frame.csv` is present, and the frame rate and pixel
   size read from `Experiment.xml`.
2. **Input mode**: **Defringed** or **Basic** (see above). Press **Find sessions** after changing it.
3. **Input TIFF name** (Defringed mode only): leave the default unless your stacks are named
   differently. `{letter}` stands for A or B, e.g. `Chan{letter}_registered.tif`. Press
   **Find sessions** after changing it.
4. **Cell types**: choose which channel is the neuron and which the astrocyte. The other
   dropdown flips automatically. Only two microscopes are recognised so far, and for those the
   app prefills the dropdowns from `Experiment.xml`: Shinano is ChanA neuron, ChanB astrocyte;
   Musashi is the reverse. For any other microscope, set them yourself. Check them anyway if
   your sensors are not the usual ones. One choice applies to every session in the run.
5. **Acquisition**: leave blank to use `Experiment.xml`. Type the frame rate (Hz, after line
   averaging) and pixel size (µm/px) only if there is no `Experiment.xml`, or to correct it.
   They are stored with the result, and the segmentation app uses them to set its ROI sizes.
6. **Options** (all off by default):
   - **Write registered TIFF**: also saves `ChanX\combined_registered.tif` for viewing in
     Fiji/ImageJ. Not needed for segmentation, and it takes as much disk space as the input.
   - **Overwrite existing motion correction**: redo sessions that are already done in the
     chosen mode.
   - **Drop one extra ChanB frame** (Defringed mode only): for recordings where ChanB has
     exactly one frame more than ChanA. The last ChanB frame is ignored.
   - **mc_v1 fallback** (Defringed mode only): run without `per_frame.csv`, using the neuron
     shift on every frame.
7. Press **Run motion correction**. The bar moves while it works and the log shows progress.
   A message box reports how many sessions succeeded or failed.

Sessions that are already done are skipped, so you can rerun the app on a folder after adding
new sessions.

## Outputs

Per session, next to the inputs:

```
DATA\SOURCE.json                  cell types, frame rate, pixel size, rule used (read by Segmentation)
DATA\mc_v2_choice.json            rule and how many frames used the other channel's shift
DATA\mc_v2_choice.npz             per frame: which channel's shift was used, and the shift
DATA\compare_AB.png               quick visual check of the two channels
DATA\ChanX\suite2p_temp\plane0\   data.bin + ops.npy: the registered movie, ready for Segmentation
DATA\ChanX\independent_mc\        this channel registered on its own (input to the choice)
DATA\ChanX\offsets.npz, ops.npy   the shifts actually applied
DATA\ChanX\MeanImg.png, diagnostics_register.png
DATA\ChanX\combined_registered.tif   only with "Write registered TIFF"
```

In **Basic** mode the same files go under `DATA\mc_basic\` instead (e.g.
`DATA\mc_basic\SOURCE.json`, `DATA\mc_basic\ChanX\suite2p_temp\plane0\`), so a Basic run never
overwrites a Defringed run of the same session. `SOURCE.json` and `mc_v2_choice.json` record
the mode and rule (`mc_v2`, `mc_v2_jumps` for Basic, or `mc_v1`). `mc_v2_choice.npz` also holds
the per-frame score of each channel (`score_A`, `score_B`).

In the data folder you chose, `mc_v2_summary.json` lists each session with its status
(`ok`, `skipped` or `failed`) and the reason for any failure.

Next step: run the **Segmentation** app on the same folder, in the same input mode.

## Disk space

`data.bin` is about the size of the input TIFF, per channel. **Write registered TIFF** adds
another copy of that size. A 1,500-frame 512 x 512 stack is about 0.8 GB, so expect about
1.6 GB per session, or 3.2 GB with the TIFF.

## Running without the window (command line)

Useful for batches or for a full error log. The exe is a windowed program, so use
`Start-Process -Wait` in PowerShell, or PowerShell returns before it finishes:

```powershell
Start-Process -Wait C:\Apps\Suite2pMcV2\Suite2pMcV2.exe -ArgumentList '--cli', 'D:\my_experiment', '--chanA', 'neuron', '--chanB', 'astrocyte'
```

Optional flags: `--mode defringed|basic` (default `defringed`), `--template NAME`, `--fs HZ`, `--um UM_PER_PX`, `--overwrite`, `--write-tif`,
`--drop-extra-chanb`, `--allow-mc-v1`. Everything is logged to
`D:\my_experiment\mc_v2_cli_log.txt`, including full error tracebacks.

## Troubleshooting

**"Windows protected your PC" when starting the app.** The app is not code-signed. Click
**More info**, then **Run anyway**.

**The exe disappears, or antivirus reports it.** Some antivirus programs flag apps packaged
with PyInstaller. Restore the file from quarantine and allow it, or ask your IT department to.

**Nothing happens, or "Failed to load Python DLL".** The app was started from inside the zip,
or the exe was moved away from its `_internal` folder. Extract the whole zip (step 4 of the
install) and start the exe inside the extracted folder. If it still fails, extract to a
shorter path such as `C:\Apps\`, because very long paths can break the extraction.

**"mc_v2 could not start" with a block of error text.** Part of the app is missing or damaged.
Delete the folder, download the zip again, unblock it, and extract it again.

**The app is slow to open, or the first run pauses for a while.** Starting can take up to a
minute, mostly on the first launch. The first run also compiles some code before the log
moves. Both are faster afterwards.

**"Found 0 session(s)".** Check that each session has folders named exactly `ChanA` and
`ChanB`. Folders named `independent_mc`, `mc_runs`, `suite2p_temp`, `suite2p_anat`, or
starting with a dot, are not searched.

**"missing Chan{letter}_stk_defringed_v4.tif in ChanA or ChanB".** The stacks have another
name, or one channel has no stack. Change **Input TIFF name** to match, using `{letter}` for A/B.

**"mc_v2 needs the defringe per_frame.csv next to each stack".** Run the Defringe app first.
To motion-correct without it, tick **mc_v1 fallback**; `SOURCE.json` then records `mc_v1`.

**"no fs / um_per_px (no usable Experiment.xml found)".** Check that `Experiment.xml` is in
the raw data folder that holds `DATA`. It goes missing when `DATA` is copied somewhere on its
own; copy `Experiment.xml` along, or type the frame rate and pixel size under **Acquisition**.
Use the effective frame rate: the scan frame rate divided by the number of averaged frames.

**"ChanA has N frames and ChanB has M".** The two stacks must have the same length. If ChanB
has exactly one frame more, tick **Drop one extra ChanB frame**. Otherwise check the defringe
output of the shorter channel. In Basic mode, rebuild `Chan*_stk.tif` with the stacking app
(for example, a preview frame was included in one channel).

**"missing Chan{letter}_stk.tif in ChanA or ChanB" (Basic mode).** Basic mode only reads
`ChanA\ChanA_stk.tif` and `ChanB\ChanB_stk.tif`, directly in the channel folders.

**"skip: motion correction already done".** Tick **Overwrite existing motion correction** to
redo it. After that, the Segmentation app redoes that session automatically.

**"NOTE: Experiment.xml rig default is ...".** Your cell-type choice differs from the
microscope's usual setup. This is only a reminder; check that your choice is correct.

**"WARNING: see ...SHIFT_AGREEMENT_WARNING.txt".** The two channels disagreed on the motion
more than usual. The run still finished. Look at `compare_AB.png` and the warning file, and
check the registered movie before relying on it.

**The run fails part-way with a disk or memory error.** Free disk space (see
[Disk space](#disk-space)) or close other large programs, then run again with the same
settings. Finished sessions are skipped.

**Asking for help.** Include the release name (e.g. `MC_v2_GUI-1.0`), the error text from the
log window or message box, and `mc_v2_summary.json`. For a full traceback, run the same folder
from the command line and include `mc_v2_cli_log.txt`.

## For developers

The app runs the same code as `lab/pipeline/run_collected.py` (`lab/pipeline/collected_mc.py`)
and gives byte-identical `data.bin` files. Only the registration modules of suite2p are loaded,
which keeps the exe small.

- Run from source: `python apps/mc_v2/app.py` (needs numpy, scipy, numba, torch, tifffile, matplotlib).
- Test data: `python apps/mc_v2/make_test_session.py OUT` writes a small synthetic session;
  add `--basic` to also write the raw `ChanX_stk.tif` stacks.
- Build the exe: `powershell -File apps/mc_v2/build_exe.ps1` (needs `pip install pyinstaller`;
  `$env:BUILD_PYTHON` picks the interpreter). Output: `apps/mc_v2/dist/Suite2pMcV2/`.
- Release: push a tag starting with `MC_v2_GUI`, e.g. `git tag MC_v2_GUI-1.0; git push origin MC_v2_GUI-1.0`.
  The workflow `.github/workflows/release_mc_v2_gui.yml` builds, smoke-tests, and publishes the
  zip with this README.
