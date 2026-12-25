#!/usr/bin/env python
"""Measure the pass-through gate on a spliced conversation with known ground truth.

Takes one recording where only the owner speaks and one where only others speak, cuts both into
turns of 1-6 s and alternates them with short pauses. Because the splice is ours, we know for every
frame who is speaking, and can count:

  leak - seconds of someone else's speech that passed, per turn of theirs
  clip - seconds of the owner's speech that were muted, per turn of the owner's

Settings are chosen on the first half of each recording and reported on the second half, so the
reported numbers are not the ones the settings were tuned on.

  .venv/bin/python evaluate.py --name owner --me recordings/me.wav --other recordings/other.wav
  ... --write   saves the chosen settings into config.json
  ... --render out.wav   writes the held-out splice after gating, to listen to
"""
import argparse
import json
from pathlib import Path

import numpy as np

from voicegate.audio import load_wav
from voicegate.core import FRAME, Vad, speech_only
from voicegate.embed import SR, Embedder
from voicegate.gate import Latch, ScoreStream
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)
OWNER, OTHER = 1, 2


def splice(me, other, rng):
    """Alternate turns. Returns (wave, labels per frame, turns [(label, first_frame, last_frame)])."""
    parts, labels, turns = [], [], []
    src = {OWNER: me, OTHER: other}
    pos = {OWNER: 0, OTHER: 0}
    who = OWNER
    nf = 0
    while True:
        n = int(rng.uniform(1.0, 6.0) * SR) // FRAME * FRAME
        if pos[who] + n > len(src[who]):
            break
        parts.append(src[who][pos[who]:pos[who] + n])
        pos[who] += n
        turns.append((who, nf, nf + n // FRAME))
        labels += [who] * (n // FRAME)
        nf += n // FRAME
        gap = int(rng.choice([0.0, 0.15, 0.3, 0.6, 1.0]) * SR) // FRAME * FRAME
        if gap:
            parts.append(np.zeros(gap, np.float32))
            labels += [0] * (gap // FRAME)
            nf += gap // FRAME
        who = OTHER if who == OWNER else OWNER
    return np.concatenate(parts), np.array(labels), turns


def score_track(wave, emb, profile, vad_flags, window):
    ss = ScoreStream(emb, profile, None, window=window)
    out = []
    for k, i in enumerate(range(0, len(wave) - FRAME + 1, FRAME)):
        out.append(ss.feed(wave[i:i + FRAME], bool(vad_flags[k])))
    return out


def simulate(track, labels, turns, close_thr, open_thr, start_open):
    latch = Latch(close_thr, open_thr, start_open)
    state = np.array([latch.update(sp, sc) for sp, sc in track])
    sec = FRAME / SR
    leaks = [state[a:b].sum() * sec for who, a, b in turns if who == OTHER]
    clips = [(~state[a:b]).sum() * sec for who, a, b in turns if who == OWNER]
    tot_other = sum(b - a for who, a, b in turns if who == OTHER) * sec
    tot_owner = sum(b - a for who, a, b in turns if who == OWNER) * sec
    return dict(leak_med=float(np.median(leaks)), leak_p90=float(np.percentile(leaks, 90)),
                leak_share=float(sum(leaks) / tot_other),
                clip_med=float(np.median(clips)), clip_p90=float(np.percentile(clips, 90)),
                clip_share=float(sum(clips) / tot_owner), state=state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--me", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--render", default=None)
    a = ap.parse_args()

    print("loading models...")
    emb, vad = Embedder(), Vad()
    profile = np.load(ROOT / "profiles" / f"{a.name}.npy")
    me, other = speech_only(load_wav(a.me), vad), speech_only(load_wav(a.other), vad)
    print(f"speech found: owner {len(me) / SR:.0f} s, others {len(other) / SR:.0f} s")
    halves = []
    for h in (0, 1):
        m = me[:len(me) // 2] if h == 0 else me[len(me) // 2:]
        o = other[:len(other) // 2] if h == 0 else other[len(other) // 2:]
        wave, labels, turns = splice(m, o, np.random.default_rng(a.seed + h))
        vad.__init__(vad.threshold)  # fresh VAD state per splice
        flags = [vad.is_speech(wave[i:i + FRAME]) for i in range(0, len(wave) - FRAME + 1, FRAME)]
        halves.append((wave, labels, turns, flags))
    for nm, (w, l, t, f) in zip(("tuning half", "held-out half"), halves):
        print(f"{nm}: {len(w) / SR:.0f} s, {sum(1 for x in t if x[0] == OWNER)} owner turns, "
              f"{sum(1 for x in t if x[0] == OTHER)} other turns")

    windows = (0.4, 0.6, 0.8, 1.0)
    thrs = np.round(np.arange(0.05, 0.451, 0.05), 2)
    rows = []
    tracks = {}
    for win in windows:
        tracks[win] = [score_track(w, emb, profile, f, win) for w, l, t, f in halves]
        for start_open in (True, False):
            for c in thrs:
                for gap in (0.0, 0.05, 0.1):
                    r = simulate(tracks[win][0], halves[0][1], halves[0][2], c, c + gap, start_open)
                    # one number to rank by: seconds lost per turn, leak and clip weighted equally
                    rows.append((r["leak_share"] + r["clip_share"], win, start_open, c, round(c + gap, 2)))
    rows.sort()

    def show(title, picks):
        print(f"\n{title}")
        print(" window start   close open | leak/turn med  p90  share | clip/turn med  p90  share")
        for _, win, so, c, o in picks:
            r = simulate(tracks[win][1], halves[1][1], halves[1][2], c, o, so)
            print(f"  {win:4.1f}  {'open  ' if so else 'closed'}  {c:4.2f}  {o:4.2f} |"
                  f"        {r['leak_med']:5.2f} {r['leak_p90']:5.2f}  {r['leak_share']:5.1%} |"
                  f"        {r['clip_med']:5.2f} {r['clip_p90']:5.2f}  {r['clip_share']:5.1%}")

    best = {}
    for row in rows:                       # best setting per (window, start policy) on the tuning half
        best.setdefault((row[1], row[2]), row)
    show("best setting per window and start policy (chosen on the tuning half, MEASURED ON THE HELD-OUT HALF)",
         sorted(best.values(), key=lambda r: (r[2], r[1])))

    top = rows[0]
    if a.write:
        cfg_path = ROOT / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        cfg["gate"] = dict(window=top[1], start_open=bool(top[2]), close_thr=float(top[3]), open_thr=float(top[4]))
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"\ngate settings written to config.json: {cfg['gate']}")
    if a.render:
        import soundfile as sf

        wave, labels, turns, flags = halves[1]
        r = simulate(tracks[top[1]][1], labels, turns, top[3], top[4], top[2])
        gain = np.repeat(r["state"].astype(np.float32), FRAME)
        k = np.ones(160, np.float32) / 160  # 10 ms ramps so mutes do not click
        sf.write(a.render, wave[:len(gain)] * np.convolve(gain, k, mode="same"), SR)
        print(f"rendered {a.render} (held-out splice after gating)")


if __name__ == "__main__":
    main()
