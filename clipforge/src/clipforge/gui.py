"""Minimal Tkinter GUI (ships with Python on macOS and Windows; no extra GUI dependency)."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import Settings
from .pipeline import run


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ClipForge")
        self.geometry("640x520")
        self.s = Settings.load()
        self.q: queue.Queue = queue.Queue()
        self.video = tk.StringVar()
        self.out = tk.StringVar()
        self.key = tk.StringVar(value=self.s.anthropic_api_key)
        self.count = tk.IntVar(value=self.s.clip_count)
        self.whisper = tk.StringVar(value=self.s.whisper_model)
        self.captions = tk.BooleanVar(value=self.s.captions)
        self.reframe = tk.BooleanVar(value=self.s.reframe)

        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Video").grid(row=0, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.video).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Browse", command=self.pick_video).grid(row=0, column=2)
        ttk.Label(f, text="Output folder").grid(row=1, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.out).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Browse", command=self.pick_out).grid(row=1, column=2)
        ttk.Label(f, text="Anthropic API key").grid(row=2, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.key, show="*").grid(row=2, column=1, sticky="ew", padx=6)
        ttk.Label(f, text="(optional; blank = offline heuristic)").grid(row=2, column=2, sticky="w")
        opts = ttk.Frame(f)
        opts.grid(row=3, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Label(opts, text="Clips").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=20, width=4, textvariable=self.count).pack(side="left", padx=6)
        ttk.Label(opts, text="Whisper").pack(side="left")
        ttk.Combobox(opts, width=9, textvariable=self.whisper, state="readonly",
                     values=["tiny", "base", "small", "medium", "large-v3"]).pack(side="left", padx=6)
        ttk.Checkbutton(opts, text="Captions", variable=self.captions).pack(side="left", padx=6)
        ttk.Checkbutton(opts, text="Face reframe", variable=self.reframe).pack(side="left", padx=6)
        self.btn = ttk.Button(f, text="Create clips", command=self.start)
        self.btn.grid(row=4, column=0, columnspan=3, sticky="ew")
        self.bar = ttk.Progressbar(f, maximum=1.0)
        self.bar.grid(row=5, column=0, columnspan=3, sticky="ew", pady=8)
        self.log = tk.Text(f, height=16, state="disabled")
        self.log.grid(row=6, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(6, weight=1)
        self.after(100, self.poll)

    def pick_video(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi *.webm"), ("All", "*.*")])
        if p:
            self.video.set(p)
            if not self.out.get():
                self.out.set(str(Path(p).with_name(Path(p).stem + "_clips")))

    def pick_out(self):
        p = filedialog.askdirectory()
        if p:
            self.out.set(p)

    def write(self, msg: str):
        self.q.put(("log", msg))

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log.config(state="normal")
                    self.log.insert("end", val + "\n")
                    self.log.see("end")
                    self.log.config(state="disabled")
                elif kind == "progress":
                    self.bar["value"] = val
                elif kind == "done":
                    self.btn.config(state="normal")
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def start(self):
        if not self.video.get() or not Path(self.video.get()).exists():
            messagebox.showerror("ClipForge", "Choose a video file first.")
            return
        s = self.s
        s.anthropic_api_key = self.key.get().strip()
        s.clip_count, s.whisper_model = self.count.get(), self.whisper.get()
        s.captions, s.reframe = self.captions.get(), self.reframe.get()
        s.save()
        self.btn.config(state="disabled")

        def work():
            try:
                files = run(Path(self.video.get()), Path(self.out.get()), s, self.write,
                            lambda f: self.q.put(("progress", f)))
                self.write(f"Done. {len(files)} clips saved to {self.out.get()}")
            except Exception as e:
                self.write(f"ERROR: {e}")
            self.q.put(("done", None))

        threading.Thread(target=work, daemon=True).start()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
