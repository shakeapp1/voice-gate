#!/usr/bin/env python
"""Create a voice profile.

  .venv/bin/python enroll.py --name owner            # 5 recordings from the microphone
  .venv/bin/python enroll.py --name test a.wav b.wav  # from files (offline tests)

Saves profiles/<name>.npy (mean vector) and profiles/<name>.parts.npy (one vector per recording).
The profile is a 192-number vector, not audio; it stays on this machine (profiles/ is git-ignored).
"""
import argparse
from voicegate.i18n import t
from pathlib import Path

import numpy as np

from voicegate.audio import load_wav, record
from voicegate.core import Vad, speech_only
from voicegate.embed import SR, Embedder, cosine
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--auto", action="store_true", help="no Enter key: record one after another with a short pause")
    ap.add_argument("wavs", nargs="*")
    a = ap.parse_args()

    print(t("loading models...", "טוען מודלים..."))
    emb, vad = Embedder(), Vad()
    parts = []
    if a.wavs:
        waves = [load_wav(p) for p in a.wavs]
    else:
        waves = []
        print(t(f"\n{a.count} recordings of {a.seconds:.0f} s. Speak normally, from where you usually sit.",
                f"\n{a.count} הקלטות של {a.seconds:.0f} שניות. לדבר רגיל, מהמקום שבו יושבים בדרך כלל."))
        for i in range(a.count):
            if a.auto:
                import time
                print(t(f"[{i + 1}/{a.count}] recording starts in 2 seconds - then talk for {a.seconds:.0f} seconds",
                        f"[{i + 1}/{a.count}] ההקלטה מתחילה בעוד 2 שניות - ואז לדבר {a.seconds:.0f} שניות"), flush=True)
                time.sleep(2)
            else:
                input(t(f"[{i + 1}/{a.count}] press Enter and talk for {a.seconds:.0f} seconds... ",
                        f"[{i + 1}/{a.count}] ללחוץ Enter ולדבר {a.seconds:.0f} שניות... "))
            waves.append(record(a.seconds, a.device))
            print(t("   recorded", "   הוקלט"))
    for i, w in enumerate(waves):
        sp = speech_only(w, vad)
        if len(sp) < 1.5 * SR:
            print(t(f"   recording {i + 1}: only {len(sp) / SR:.1f} s of speech - skipped",
                    f"   הקלטה {i + 1}: רק {len(sp) / SR:.1f} שניות של דיבור - דולגה"))
            continue
        parts.append(emb.embed(sp))
        print(t(f"   recording {i + 1}: {len(sp) / SR:.1f} s of speech", f"   הקלטה {i + 1}: {len(sp) / SR:.1f} שניות של דיבור"))
    if len(parts) < 2:
        raise SystemExit("need at least 2 usable recordings")

    parts = np.stack(parts)
    profile = parts.mean(axis=0)
    profile /= np.linalg.norm(profile)
    out = ROOT / "profiles"
    out.mkdir(exist_ok=True)
    np.save(out / f"{a.name}.npy", profile)
    np.save(out / f"{a.name}.parts.npy", parts)
    # three seconds of the voice itself, for the optional extractor (kept on this Mac like the profile)
    import soundfile as sf
    from voicegate.extract import loudest
    sf.write(out / f"{a.name}.sample.wav", loudest(max(waves, key=lambda w: float((w ** 2).mean()))), SR)

    # leave-one-out: how each recording scores against a profile built from the others
    loo = []
    for i in range(len(parts)):
        rest = np.delete(parts, i, axis=0).mean(axis=0)
        loo.append(cosine(parts[i], rest))
    print(t(f"\nsaved profiles/{a.name}.npy from {len(parts)} recordings", f"\nנשמר profiles/{a.name}.npy מתוך {len(parts)} הקלטות"))
    print(t("self-consistency (each recording vs the others): ", "עקביות (כל הקלטה מול האחרות): ")
          + "  ".join(f"{s:.2f}" for s in loo) + f"   min {min(loo):.2f}")


if __name__ == "__main__":
    main()
