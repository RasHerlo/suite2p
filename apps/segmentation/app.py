"""GUI: suite2p_temp + suite2p_anat ROIs and traces on mc_v2-registered ChanA/ChanB movies."""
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
    import seg_core as core  # noqa: E402
    IMPORT_ERROR = None
except Exception:  # noqa: BLE001
    import traceback

    core = None
    IMPORT_ERROR = traceback.format_exc()


class _QueueWriter:
    """stdout replacement: suite2p and the lab code report progress with print()."""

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
        self.title("Suite2p Segmentation (suite2p_temp + suite2p_anat)")
        self.geometry("760x690")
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
        m.grid(row=1, column=1, sticky="w", **pad)
        for value, text in (("defringed", "Defringed (DATA/ChanX)"),
                            ("basic", "Basic (DATA/mc_basic/ChanX)")):
            ttk.Radiobutton(m, text=text, value=value, variable=self.mode_var).pack(side="left", padx=(0, 12))
        ttk.Button(f, text="Find sessions", command=self.find).grid(row=1, column=2, **pad)
        ttk.Label(
            f, foreground="#555", wraplength=560,
            text="Searches the folder for ChanA/ + ChanB/ pairs that already hold "
                 "suite2p_temp/plane0/data.bin from the mc_v2 app, in the same input mode "
                 "that was used for motion correction.",
        ).grid(row=2, column=0, columnspan=3, sticky="w", **pad)

        c = ttk.LabelFrame(self, text="Cell types (default: what motion correction recorded)")
        c.pack(fill="x", **pad)
        self.override_cells = tk.BooleanVar(value=False)
        ttk.Checkbutton(c, text="Override", variable=self.override_cells,
                        command=self._toggle_cells).grid(row=0, column=0, sticky="w", **pad)
        self.cell = {"A": tk.StringVar(value="neuron"), "B": tk.StringVar(value="astrocyte")}
        self.cell_boxes = []
        for i, letter in enumerate(core.LETTERS):
            ttk.Label(c, text=f"Chan{letter}").grid(row=0, column=1 + 2 * i, sticky="w", **pad)
            cb = ttk.Combobox(c, textvariable=self.cell[letter], values=core.CELL_TYPES,
                              state="disabled", width=12)
            cb.grid(row=0, column=2 + 2 * i, sticky="w", **pad)
            cb.bind("<<ComboboxSelected>>", lambda _e, L=letter: self._keep_opposite(L))
            self.cell_boxes.append(cb)

        a = ttk.LabelFrame(self, text="Acquisition (leave blank to use what motion correction recorded)")
        a.pack(fill="x", **pad)
        self.fs_var, self.um_var = tk.StringVar(), tk.StringVar()
        ttk.Label(a, text="Frame rate fs (Hz)").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(a, textvariable=self.fs_var, width=10).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(a, text="Pixel size (um/px)").grid(row=0, column=2, sticky="w", **pad)
        ttk.Entry(a, textvariable=self.um_var, width=10).grid(row=0, column=3, sticky="w", **pad)

        o = ttk.LabelFrame(self, text="Detection")
        o.pack(fill="x", **pad)
        self.methods = {m: tk.BooleanVar(value=True) for m in core.METHOD_LABELS}
        for i, (m, label) in enumerate(core.METHOD_LABELS.items()):
            ttk.Checkbutton(o, text=label, variable=self.methods[m]).grid(row=0, column=i, sticky="w", **pad)
        self.overwrite = tk.BooleanVar(value=False)
        ttk.Checkbutton(o, text="Overwrite finished folders", variable=self.overwrite).grid(
            row=1, column=0, sticky="w", **pad)

        b = ttk.Frame(self)
        b.pack(fill="x", **pad)
        self.run_btn = ttk.Button(b, text="Run segmentation", command=self.run)
        self.run_btn.pack(side="left")
        self.bar = ttk.Progressbar(b, mode="indeterminate", length=250)
        self.bar.pack(side="left", padx=12)

        self.log = tk.Text(self, height=18, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True, **pad)
        self.after(100, self.poll)
        self.write("Pick the folder you motion-corrected, press 'Find sessions', then Run.\n")

    def _toggle_cells(self):
        state = "readonly" if self.override_cells.get() else "disabled"
        for cb in self.cell_boxes:
            cb.configure(state=state)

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
                    if not self.override_cells.get():
                        for letter in core.LETTERS:
                            self.cell[letter].set(msg[letter])
                else:
                    self.busy = False
                    self.bar.stop()
                    self.run_btn.configure(state="normal")
                    if kind == "error":
                        self.write(f"\nERROR: {msg}\n")
                        messagebox.showerror("Segmentation", msg)
                    elif msg:
                        messagebox.showinfo("Segmentation", msg)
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

        mode = self.mode_var.get()

        def work():
            sessions = core.find_sessions(root, mode)
            print(f"\nFound {len(sessions)} motion-corrected session(s) under {root} ({mode} mode)\n")
            mappings = []
            for data in sessions:
                print(core.describe(data) + "\n")
                m = core.recorded_settings(data)["mapping"]
                if m and m not in mappings:
                    mappings.append(m)
            if len(mappings) > 1:
                print("NOTE: sessions recorded different cell types; each session uses its own "
                      "unless you tick Override.\n")
            if mappings:
                self.q.put(("mapping", mappings[0]))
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
        methods = tuple(m for m, v in self.methods.items() if v.get())
        if not methods:
            messagebox.showwarning("Detection", "Tick at least one detection.")
            return
        mapping = {L: self.cell[L].get() for L in core.LETTERS} if self.override_cells.get() else None
        kwargs = dict(mode=self.mode_var.get(), mapping=mapping, fs=fs, um_per_px=um,
                      methods=methods, overwrite=self.overwrite.get())

        def work():
            summary = core.run_tree(root, **kwargs)
            n_ok = sum(r["status"] == "ok" for r in summary)
            return f"{n_ok} session(s) segmented, {len(summary) - n_ok} failed. See the log."

        self._start(work)


def _cli(argv):
    p = argparse.ArgumentParser(description="Headless run; log goes to <root>/segmentation_cli_log.txt")
    p.add_argument("--cli", required=True, metavar="ROOT")
    p.add_argument("--chanA", choices=("neuron", "astrocyte"), default=None)
    p.add_argument("--chanB", choices=("neuron", "astrocyte"), default=None)
    p.add_argument("--mode", choices=("defringed", "basic"), default="defringed")
    p.add_argument("--fs", type=float, default=None)
    p.add_argument("--um", type=float, default=None)
    p.add_argument("--methods", default="temporal,cyto3")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if (a.chanA is None) != (a.chanB is None):
        p.error("--chanA and --chanB go together")
    root = Path(a.cli)
    with open(root / "segmentation_cli_log.txt", "w", encoding="utf-8") as lf:
        sys.stdout = sys.stderr = lf
        if IMPORT_ERROR:
            print(IMPORT_ERROR)
            return 2
        try:
            summary = core.run_tree(
                root,
                mode=a.mode,
                mapping={"A": a.chanA, "B": a.chanB} if a.chanA else None,
                fs=a.fs, um_per_px=a.um,
                methods=tuple(m.strip() for m in a.methods.split(",") if m.strip()),
                overwrite=a.overwrite,
            )
            return 0 if summary and all(r["status"] == "ok" for r in summary) else 1
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return 1


if __name__ == "__main__":
    if "--cli" in sys.argv:
        sys.exit(_cli(sys.argv[1:]))
    if IMPORT_ERROR:
        tk.Tk().withdraw()
        messagebox.showerror("Segmentation could not start", IMPORT_ERROR[-3000:])
        sys.exit(2)
    App().mainloop()
