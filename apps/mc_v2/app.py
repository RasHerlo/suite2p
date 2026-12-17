"""GUI: mc_v2 motion correction of ChanA + ChanB stacks, ready for the segmentation app."""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# A windowed .exe has no console; libraries that write to stderr would otherwise fail.
if sys.stdout is None or sys.stderr is None:
    sys.stdout = sys.stderr = open(os.devnull, "w")
# numba/LLVM compilation recurses deeply; the default worker-thread stack on Windows overflows.
threading.stack_size(64 * 1024 * 1024)

try:
    import mc_v2_core as core  # noqa: E402
    IMPORT_ERROR = None
except Exception:  # noqa: BLE001
    import traceback

    core = None
    IMPORT_ERROR = traceback.format_exc()


class _QueueWriter:
    """stdout replacement: the lab code reports progress with print()."""

    encoding = "utf-8"

    def __init__(self, q):
        self.q = q

    def isatty(self):
        return False

    def write(self, text):
        if text:
            self.q.put(("text", text))

    def flush(self):
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Suite2p mc_v2 Motion Correction (ChanA + ChanB)")
        self.geometry("760x720")
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        pad = {"padx": 6, "pady": 3}

        f = ttk.Frame(self)
        f.pack(fill="x", **pad)
        ttk.Label(f, text="Data folder").grid(row=0, column=0, sticky="w", **pad)
        self.root_var = tk.StringVar()
        ttk.Entry(f, textvariable=self.root_var, width=62).grid(row=0, column=1, **pad)
        ttk.Button(f, text="Browse...", command=self.pick_root).grid(row=0, column=2, **pad)
        ttk.Label(f, text="Input mode").grid(row=1, column=0, sticky="w", **pad)
        self.mode_var = tk.StringVar(value="defringed")
        m = ttk.Frame(f)
        m.grid(row=1, column=1, columnspan=2, sticky="w", **pad)
        for value, text in (("defringed", "Defringed (defringe_v4 stacks + per_frame.csv)"),
                            ("basic", "Basic (ChanX_stk.tif, not defringed)")):
            ttk.Radiobutton(m, text=text, value=value, variable=self.mode_var,
                            command=self._mode_changed).pack(side="left", padx=(0, 12))
        ttk.Label(f, text="Input TIFF name").grid(row=2, column=0, sticky="w", **pad)
        self.template_var = tk.StringVar(value=core.DEFAULT_TEMPLATE)
        self.template_entry = ttk.Entry(f, textvariable=self.template_var, width=62)
        self.template_entry.grid(row=2, column=1, **pad)
        ttk.Button(f, text="Find sessions", command=self.find).grid(row=2, column=2, **pad)
        self.help_var = tk.StringVar()
        ttk.Label(f, foreground="#555", textvariable=self.help_var, wraplength=700).grid(
            row=3, column=0, columnspan=3, sticky="w", **pad)

        c = ttk.LabelFrame(self, text="Cell types (the neuron channel's shift is the default for both movies)")
        c.pack(fill="x", **pad)
        self.cell = {"A": tk.StringVar(value="neuron"), "B": tk.StringVar(value="astrocyte")}
        for i, letter in enumerate(core.LETTERS):
            ttk.Label(c, text=f"Chan{letter}").grid(row=0, column=2 * i, sticky="w", **pad)
            cb = ttk.Combobox(c, textvariable=self.cell[letter], values=core.CELL_TYPES,
                              state="readonly", width=12)
            cb.grid(row=0, column=2 * i + 1, sticky="w", **pad)
            cb.bind("<<ComboboxSelected>>", lambda _e, L=letter: self._keep_opposite(L))
        self.rig_var = tk.StringVar(value="")
        ttk.Label(c, textvariable=self.rig_var, foreground="#555").grid(
            row=1, column=0, columnspan=4, sticky="w", **pad)

        a = ttk.LabelFrame(self, text="Acquisition (leave blank to read Experiment.xml)")
        a.pack(fill="x", **pad)
        self.fs_var, self.um_var = tk.StringVar(), tk.StringVar()
        ttk.Label(a, text="Frame rate fs (Hz)").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(a, textvariable=self.fs_var, width=10).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(a, text="Pixel size (um/px)").grid(row=0, column=2, sticky="w", **pad)
        ttk.Entry(a, textvariable=self.um_var, width=10).grid(row=0, column=3, sticky="w", **pad)

        o = ttk.LabelFrame(self, text="Options")
        o.pack(fill="x", **pad)
        self.write_tif = tk.BooleanVar(value=False)
        self.overwrite = tk.BooleanVar(value=False)
        self.drop_extra = tk.BooleanVar(value=False)
        self.allow_v1 = tk.BooleanVar(value=False)
        self.defringed_only = []
        for i, (var, text) in enumerate([
            (self.write_tif, "Write registered TIFF (ChanX/combined_registered.tif)"),
            (self.overwrite, "Overwrite existing motion correction"),
            (self.drop_extra, "Drop one extra ChanB frame (defringed mode)"),
            (self.allow_v1, "mc_v1 fallback if per_frame.csv is missing (defringed mode)"),
        ]):
            cb = ttk.Checkbutton(o, text=text, variable=var)
            cb.grid(row=i // 2, column=i % 2, sticky="w", **pad)
            if var in (self.drop_extra, self.allow_v1):
                self.defringed_only.append(cb)

        b = ttk.Frame(self)
        b.pack(fill="x", **pad)
        self.run_btn = ttk.Button(b, text="Run motion correction", command=self.run)
        self.run_btn.pack(side="left")
        self.bar = ttk.Progressbar(b, mode="indeterminate", length=250)
        self.bar.pack(side="left", padx=12)

        self.log = tk.Text(self, height=18, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True, **pad)
        self.after(100, self.poll)
        self._mode_changed()
        self.write("Pick a data folder and input mode, press 'Find sessions', check the cell types, then Run.\n")

    def _mode_changed(self):
        basic = self.mode_var.get() == "basic"
        self.template_entry.configure(state="disabled" if basic else "normal")
        for cb in self.defringed_only:
            cb.configure(state="disabled" if basic else "normal")
        if basic:
            self.help_var.set(
                "Searches the folder for ChanA/ + ChanB/ pairs holding ChanX/ChanX_stk.tif. "
                "Where the two channels' shifts disagree, the channel whose shift jumps less "
                "from its neighbouring frames is used. Outputs go to DATA/mc_basic/.")
        else:
            self.help_var.set(
                "Searches the folder for ChanA/ + ChanB/ pairs. Stacks are looked up in "
                "ChanX/defringe_v4/ first, then ChanX/. {letter} = A or B.")

    def _keep_opposite(self, letter):
        other = "B" if letter == "A" else "A"
        self.cell[other].set("astrocyte" if self.cell[letter].get() == "neuron" else "neuron")

    def pick_root(self):
        p = filedialog.askdirectory()
        if p:
            self.root_var.set(p)
            self.find()

    def write(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def poll(self):
        try:
            while True:
                kind, msg = self.q.get_nowait()
                if kind == "text":
                    self.write(msg)
                elif kind == "mapping":
                    for letter in core.LETTERS:
                        self.cell[letter].set(msg[letter])
                    self.rig_var.set(f"Prefilled from Experiment.xml: ChanA={msg['A']}, ChanB={msg['B']}")
                else:
                    self.busy = False
                    self.bar.stop()
                    self.run_btn.configure(state="normal")
                    if kind == "error":
                        self.write(f"\nERROR: {msg}\n")
                        messagebox.showerror("mc_v2", msg)
                    elif msg:
                        messagebox.showinfo("mc_v2", msg)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def _start(self, work):
        if self.busy:
            return
        self.busy = True
        self.run_btn.configure(state="disabled")
        self.bar.start(15)

        def wrapped():
            old = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = _QueueWriter(self.q)
            try:
                self.q.put(("done", work()))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("error", str(exc)))
            finally:
                sys.stdout, sys.stderr = old

        threading.Thread(target=wrapped, daemon=True).start()

    def _data_root(self):
        root = self.root_var.get().strip()
        if not root or not Path(root).is_dir():
            messagebox.showwarning("Data folder", "Choose an existing data folder first.")
            return None
        return Path(root)

    def find(self):
        root = self._data_root()
        if root is None:
            return
        template = self.template_var.get().strip() or core.DEFAULT_TEMPLATE
        mode = self.mode_var.get()
        name = core.input_name(template, mode)

        def work():
            ready, incomplete = core.find_sessions(root, template, mode)
            print(f"\nFound {len(ready)} session(s) with both stacks under {root} ({mode} mode)\n")
            rigs = set()
            first_rig = None
            for data in ready:
                info = core.inspect_session(data, template, mode)
                print(core.describe(info) + "\n")
                if info["microscope_mapping"]:
                    rigs.add(tuple(sorted(info["microscope_mapping"].items())))
                    first_rig = first_rig or info["microscope_mapping"]
            for data in incomplete:
                print(f"missing {name} in ChanA or ChanB: {data}\n")
            if len(rigs) > 1:
                print("NOTE: sessions come from rigs with different ChanA/ChanB defaults. "
                      "One cell-type choice applies to every session in this run.\n")
            if first_rig:
                self.q.put(("mapping", first_rig))
            return ""

        self._start(work)

    def run(self):
        root = self._data_root()
        if root is None:
            return
        try:
            fs = float(self.fs_var.get()) if self.fs_var.get().strip() else None
            um = float(self.um_var.get()) if self.um_var.get().strip() else None
        except ValueError:
            messagebox.showwarning("Acquisition", "fs and um/px must be numbers (or blank).")
            return
        mapping = {L: self.cell[L].get() for L in core.LETTERS}
        basic = self.mode_var.get() == "basic"
        kwargs = dict(
            mapping=mapping,
            mode=self.mode_var.get(),
            template=self.template_var.get().strip() or core.DEFAULT_TEMPLATE,
            fs=fs, um_per_px=um,
            overwrite=self.overwrite.get(),
            write_registered_tif=self.write_tif.get(),
            drop_extra_chanb=self.drop_extra.get() and not basic,
            allow_mc_v1=self.allow_v1.get() and not basic,
        )

        def work():
            summary = core.run_tree(root, **kwargs)
            n_ok = sum(r["status"] == "ok" for r in summary)
            n_fail = sum(r["status"] == "failed" for r in summary)
            return f"{n_ok} session(s) motion-corrected, {n_fail} failed. See the log."

        self._start(work)


def _cli(argv):
    p = argparse.ArgumentParser(description="Headless mc_v2 run; log goes to <root>/mc_v2_cli_log.txt")
    p.add_argument("--cli", required=True, metavar="ROOT")
    p.add_argument("--chanA", choices=("neuron", "astrocyte"), required=True)
    p.add_argument("--chanB", choices=("neuron", "astrocyte"), required=True)
    p.add_argument("--mode", choices=("defringed", "basic"), default="defringed")
    p.add_argument("--template", default="Chan{letter}_stk_defringed_v4.tif")
    p.add_argument("--fs", type=float, default=None)
    p.add_argument("--um", type=float, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--write-tif", action="store_true")
    p.add_argument("--drop-extra-chanb", action="store_true")
    p.add_argument("--allow-mc-v1", action="store_true")
    a = p.parse_args(argv)
    root = Path(a.cli)
    with open(root / "mc_v2_cli_log.txt", "w", encoding="utf-8") as lf:
        sys.stdout = sys.stderr = lf
        if IMPORT_ERROR:
            print(IMPORT_ERROR)
            return 2
        try:
            summary = core.run_tree(
                root, mapping={"A": a.chanA, "B": a.chanB}, mode=a.mode, template=a.template,
                fs=a.fs, um_per_px=a.um, overwrite=a.overwrite, write_registered_tif=a.write_tif,
                drop_extra_chanb=a.drop_extra_chanb, allow_mc_v1=a.allow_mc_v1,
            )
            return 0 if summary and all(r["status"] != "failed" for r in summary) else 1
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return 1


if __name__ == "__main__":
    if "--cli" in sys.argv:
        sys.exit(_cli(sys.argv[1:]))
    if IMPORT_ERROR:
        tk.Tk().withdraw()
        messagebox.showerror("mc_v2 could not start", IMPORT_ERROR[-3000:])
        sys.exit(2)
    App().mainloop()
