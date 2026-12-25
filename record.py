#!/usr/bin/env python
"""Record raw audio from the microphone into recordings/<name>.wav (16 kHz mono).
Used to measure the gate on real voices. Recordings stay on this machine (git-ignored).

  .venv/bin/python record.py --name me --seconds 90
  .venv/bin/python record.py --name other --seconds 90
"""
import argparse
from pathlib import Path

import soundfile as sf

from voicegate.audio import record
from voicegate.embed import SR
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    out = ROOT / "recordings"
    out.mkdir(exist_ok=True)
    input(f"press Enter, then {a.seconds:.0f} seconds are recorded... ")
    print("recording...")
    wave = record(a.seconds, a.device)
    sf.write(out / f"{a.name}.wav", wave, SR)
    print(f"saved recordings/{a.name}.wav")


if __name__ == "__main__":
    main()
