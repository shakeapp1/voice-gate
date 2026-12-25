#!/usr/bin/env python
"""Listen and print who is speaking, live. Also the measuring tool for calibration.

  .venv/bin/python monitor.py --name owner                 # live, just watch
  .venv/bin/python monitor.py --name owner --tag me        # only YOU speak: scores logged as "me"
  .venv/bin/python monitor.py --name owner --tag other     # only OTHERS speak: logged as "other"
  .venv/bin/python monitor.py --name owner --wav x.wav     # run on a file instead of the microphone

Every event is appended to logs/events.csv; calibrate.py turns the tagged ones into a threshold.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from voicegate.audio import file_frames, mic_frames
from voicegate.core import Gate
from voicegate.embed import Embedder
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)
LABELS = {"owner": "owner", "other": "someone else", "short": "too short"}


def fmt(x):
    return "  -- " if x is None else f"{x:5.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", default="", help="me | other - who is speaking during this run")
    ap.add_argument("--wav", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--ticks", action="store_true", help="also print the in-segment updates")
    a = ap.parse_args()

    cfg_path = ROOT / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    thr = a.threshold if a.threshold is not None else cfg.get("threshold", 0.25)
    src = "calibrated" if "threshold" in cfg and a.threshold is None else "PROVISIONAL - not calibrated"
    profile = np.load(ROOT / "profiles" / f"{a.name}.npy")

    print("loading models...")
    gate = Gate(Embedder(), profile, threshold=thr)
    print(f"threshold {thr:.2f} ({src}). Ctrl-C to stop.\n")
    print("  time   dur  score  contin  label")

    (ROOT / "logs").mkdir(exist_ok=True)
    log = ROOT / "logs" / "events.csv"
    new = not log.exists()
    run = time.strftime("%Y%m%d-%H%M%S")
    frames = file_frames(a.wav) if a.wav else mic_frames(a.device)
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "tag", "source", "kind", "t", "dur", "score", "continuity", "label"])

        def emit(ev):
            w.writerow([run, a.tag, a.wav or "mic", ev.kind, ev.t, ev.dur,
                        "" if ev.score is None else f"{ev.score:.4f}",
                        "" if ev.continuity is None else f"{ev.continuity:.4f}", ev.label])
            f.flush()
            if ev.kind == "end" or a.ticks:
                mark = "■" if ev.kind == "end" else "·"
                print(f"{mark} {ev.t:6.1f} {ev.dur:5.1f}  {fmt(ev.score)}  {fmt(ev.continuity)}   "
                      f"{LABELS[ev.label]}", flush=True)

        t = 0.0
        try:
            for frame, t in frames:
                for ev in gate.feed(frame, t):
                    emit(ev)
        except KeyboardInterrupt:
            pass
        for ev in gate.flush(t):
            emit(ev)


if __name__ == "__main__":
    main()
