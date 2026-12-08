"""Step 4 - hand-label a gold set (small desktop app).

Shows test-split images one at a time. Your labels become the *ground truth*
the type classifier is scored against, and they override CLIP's pseudo-labels.

LABELING RULES (also shown in the app) - label by subject and intent, never by framing:
  1 portrait   people are the reason the photo was taken; scenery incidental (selfies, groups included)
  2 landscape  the place is the subject (nature, sea, countryside, skylines); people absent/incidental
  3 mix        people AND place are both deliberately the subject (hiker on a summit, person at a landmark)
  4 other      animals, food, plants, objects, buildings, interiors, vehicles, events, documents, ...
  0 unsure     skip rather than guess
To keep the gold labels independent of optics, the app does NOT show the camera
or focal length, and hides CLIP's guess unless you pass --show-guess (anchoring).

How much to label - aim for ~150 per class:
  * --mode stratified (default): round-robin over CLIP's guesses, so the rare class
    (mix) gets enough examples for per-class scores.
  * --mode random: the natural class mix. Label a few hundred this way too - it is
    the only unbiased estimate of overall accuracy, and it finds the mixes /
    portraits CLIP filed under "other". The queue mode is saved with each label.

Keys:  1 portrait   2 landscape   3 mix   4 other   0 / s  unsure (skip)
       Backspace  undo last       q / Esc  quit (progress is saved after every key)

Run:  python scripts/04_label_tool.py                 # stratified by CLIP's guess (default)
      python scripts/04_label_tool.py --mode random   # natural class mix
"""
import argparse
import csv
import time
import tkinter as tk

import pandas as pd
from PIL import Image, ImageTk

from flickrfocal import data, paths
from flickrfocal.labeling import LABELING_RULES

KEYS = {"1": "portrait", "2": "landscape", "3": "mix", "4": "other", "0": "skip", "s": "skip"}


def queue(mode: str, seed: int) -> pd.DataFrame:
    t = data.load_table()
    t = t[t["split"].eq("test")]
    if paths.GOLD_LABELS.exists():
        t = t[~t["flickr_id"].isin(pd.read_csv(paths.GOLD_LABELS)["flickr_id"])]
    t = t.sample(frac=1, random_state=seed)
    if mode == "stratified" and t["pseudo_label"].notna().any():
        # round-robin over CLIP's guesses so rare classes (mix!) get labeled too
        t["_r"] = t.groupby("pseudo_label").cumcount()
        t = t.sort_values(["_r", "pseudo_label"]).drop(columns="_r")
    return t.reset_index(drop=True)


class App:
    def __init__(self, root: tk.Tk, q: pd.DataFrame, mode: str = "stratified", show_guess: bool = False):
        self.root, self.q, self.i, self.history = root, q, 0, []
        self.mode, self.show_guess = mode, show_guess
        root.title("Label image type")
        root.configure(bg="#1e1e1e")
        self.info = tk.Label(root, fg="#ddd", bg="#1e1e1e", font=("Segoe UI", 11), justify="left")
        self.info.pack(anchor="w", padx=10, pady=(8, 0))
        body = tk.Frame(root, bg="#1e1e1e")
        body.pack(padx=10, pady=8)
        self.canvas = tk.Label(body, bg="#1e1e1e")
        self.canvas.pack(side="left")
        tk.Label(body, text=LABELING_RULES, fg="#bbb", bg="#1e1e1e", font=("Segoe UI", 9), justify="left",
                 wraplength=330).pack(side="left", padx=(12, 0), anchor="n")
        tk.Label(root, text="1 portrait   2 landscape   3 mix   4 other   0 unsure   Backspace undo   q quit",
                 fg="#9cf", bg="#1e1e1e", font=("Segoe UI", 11)).pack(pady=(0, 8))
        root.bind("<Key>", self.on_key)
        new = not paths.GOLD_LABELS.exists()
        self.counts = {} if new else pd.read_csv(paths.GOLD_LABELS)["label"].value_counts().to_dict()
        self.fh = open(paths.GOLD_LABELS, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.fh)
        if new:
            self.w.writerow(["flickr_id", "label", "pseudo_label", "queue_mode", "labeled_at"])
        self.show()

    def show(self):
        if self.i >= len(self.q):
            self.info.config(text="All test-split images labeled - download more or quit.")
            self.canvas.config(image="")
            return
        r = self.q.iloc[self.i]
        im = Image.open(paths.ROOT / r["image_path"]).convert("RGB")
        im.thumbnail((1000, 720))
        self.tk_im = ImageTk.PhotoImage(im)
        self.canvas.config(image=self.tk_im)
        guess = "" if not self.show_guess or pd.isna(r.get("pseudo_label")) else \
            f"   |   CLIP guess: {r['pseudo_label']} ({r['pseudo_conf']:.0%})"
        tally = "   ".join(f"{c} {self.counts.get(c, 0)}" for c in paths.TYPE_CLASSES)
        self.info.config(text=f"#{self.i + 1}/{len(self.q)}  ({self.mode} queue){guess}\n"
                              f"labeled so far: {tally}   (target ~150 each)")

    def on_key(self, e):
        k = e.keysym
        if k in ("q", "Escape"):
            self.fh.close()
            self.root.destroy()
            return
        if k == "BackSpace" and self.history:
            self.fh.close()
            g = pd.read_csv(paths.GOLD_LABELS)
            last = g.iloc[-1]["label"]
            self.counts[last] = self.counts.get(last, 1) - 1
            g.iloc[:-1].to_csv(paths.GOLD_LABELS, index=False)
            self.fh = open(paths.GOLD_LABELS, "a", newline="", encoding="utf-8")
            self.w = csv.writer(self.fh)
            self.i = self.history.pop()
            self.show()
            return
        if e.char in KEYS and self.i < len(self.q):
            r = self.q.iloc[self.i]
            self.w.writerow([r["flickr_id"], KEYS[e.char], r.get("pseudo_label", ""), self.mode,
                             time.strftime("%Y-%m-%dT%H:%M:%S")])
            self.fh.flush()
            self.counts[KEYS[e.char]] = self.counts.get(KEYS[e.char], 0) + 1
            self.history.append(self.i)
            self.i += 1
            self.show()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stratified", "random"], default="stratified")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-guess", action="store_true", help="show CLIP's guess (anchors you - off by default)")
    ap.add_argument("--dry-run", action="store_true", help="print the queue size and exit")
    args = ap.parse_args()
    paths.ensure_dirs()
    q = queue(args.mode, args.seed)
    print(f"{len(q):,} unlabeled test-split images queued ({args.mode})")
    if args.dry_run or q.empty:
        print(q[["flickr_id", "pseudo_label"]].head(8).to_string() if not q.empty else "")
        return
    print(LABELING_RULES)
    root = tk.Tk()
    App(root, q, args.mode, args.show_guess)
    root.mainloop()


if __name__ == "__main__":
    main()
