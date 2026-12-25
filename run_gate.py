#!/usr/bin/env python
"""Run the gate live: real microphone in, gated audio out to a virtual microphone.

  .venv/bin/python run_gate.py --list                      # show audio devices
  .venv/bin/python run_gate.py --name owner               # mic -> first virtual device found
  .venv/bin/python run_gate.py --name owner --out "BlackHole 2ch" --in "MacBook"
  .venv/bin/python run_gate.py --name owner --wav in.wav --save out.wav   # same code on a file

Then choose the virtual device as the microphone in the app you talk to.
Settings (window, thresholds, delay) come from config.json, written by evaluate.py.
"""
import argparse
from voicegate.i18n import t
import json
import queue
import signal
import time
from pathlib import Path

import numpy as np

from voicegate.core import FRAME, Vad
from voicegate.embed import SR, Embedder
from voicegate.adapt import Adapter
from voicegate.gate import DelayedGate
from voicegate.turns import TurnLog
from voicegate import tune
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)
VIRTUAL = ("blackhole", "loopback", "vb-cable", "zoomaudio")


def find(sd, want, kind):
    key = "max_input_channels" if kind == "in" else "max_output_channels"
    devs = [(i, d) for i, d in enumerate(sd.query_devices()) if d[key] > 0]
    if want:
        hit = [(i, d) for i, d in devs if want.lower() in d["name"].lower()]
    elif kind == "out":
        hit = [(i, d) for i, d in devs if any(v in d["name"].lower() for v in VIRTUAL)]
    else:  # the real microphone: never a virtual device, or the gate would listen to itself
        hit = [(i, d) for i, d in devs if not any(v in d["name"].lower() for v in VIRTUAL)]
    if not hit:
        raise SystemExit(f"no {'input' if kind == 'in' else 'output'} device matches "
                         f"{want or 'a virtual microphone'} - run with --list")
    return hit[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wav", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--delay", type=float, default=None)
    ap.add_argument("--restore-input", default=None,
                    help="when the gate stops for any reason, make this device the default input again")
    ap.add_argument("--aec", action="store_true",
                    help="capture through macOS echo cancellation, so what this Mac plays is removed from the microphone")
    ap.add_argument("--tune", action="store_true", help="start from the thresholds that earlier runs measured")
    ap.add_argument("--no-tune", action="store_true", help="keep the thresholds of config.json, ignore what earlier runs measured")
    ap.add_argument("--learn", action="store_true", help="learn during a --wav run too (for testing)")
    ap.add_argument("--extract", action="store_true",
                    help="first pull the owner's voice out of the mix (people talking at once), then gate it")
    ap.add_argument("--no-extract", action="store_true", help="plain gate even if config.json turns extraction on")
    ap.add_argument("--no-learn", action="store_true", help="do not keep learning the owner's voice during this run")
    ap.add_argument("--record", action="store_true", help="also keep the raw microphone audio of this run (for diagnosis)")
    a = ap.parse_args()

    if a.list:
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            print(f"{i:2d}  in {d['max_input_channels']}  out {d['max_output_channels']}  {d['name']}")
        return
    if not a.name:
        raise SystemExit("--name is required")

    cfg_file = ROOT / "config.json"
    cfg = (json.loads(cfg_file.read_text()) if cfg_file.exists() else {}).get("gate")
    if not cfg:
        # starting point measured on one speaker in one room (2026-12); evaluate.py --write replaces it
        cfg = dict(window=0.8, start_open=True, close_thr=0.25, open_thr=0.30, delay=0.4)
        print(t("using the built-in starting settings (not calibrated for this voice)", "משתמש בהגדרות ההתחלה המובנות (לא כוילו לקול הזה)"))
    extract = (a.extract or cfg.get("extract")) and not a.no_extract
    if extract:
        # after the extractor the scores sit differently; measured 2026-12-25 (see README): 0.10/0.15
        cfg = dict(cfg, close_thr=cfg.get("extract_close_thr", 0.10), open_thr=cfg.get("extract_open_thr", 0.15))
    delay = a.delay if a.delay is not None else cfg.get("delay", 0.4)
    tuner = tune.Tuner(ROOT / "state")
    # measured 2026-12-24 on a held-out splice: the tuned pair muted the owner less (3.9% -> 2.5%) but let
    # others through a little more (2.9% -> 3.4%) - a trade, not a clear gain, so it is applied only on request
    found = tuner.thresholds()
    tuned = found if found and (a.tune or cfg.get("auto_tune")) and not a.no_tune else None
    if tuned:
        cfg = dict(cfg, close_thr=tuned[0], open_thr=tuned[1])
    elif found:
        print(t(f"earlier runs suggest thresholds {found[0]}/{found[1]} (not applied; --tune or \"auto_tune\": true applies them)",
                f"ריצות קודמות מציעות ספים {found[0]}/{found[1]} (לא הופעלו; ‎--tune או ‎\"auto_tune\": true מפעילים אותם)"))
    print(t("loading models...", "טוען מודלים..."))
    emb = Embedder()
    names = [n.strip() for n in a.name.split(",") if n.strip()]   # several enrolled speakers: a,b,c
    adapters = [Adapter(emb, ROOT / "profiles" / f"{n}.npy", accept=cfg.get("learn_accept", 0.45)) for n in names]
    profiles = lambda: np.stack([ad.profile() for ad in adapters])
    gate = DelayedGate(emb, profiles(), Vad(), cfg["close_thr"], cfg["open_thr"],
                       cfg["window"], cfg["start_open"], delay,
                       reset_silence=cfg.get("reset_silence", 0.6), min_speech=cfg.get("min_speech", 0.4))
    front = None
    if extract:
        from voicegate import extract as ex
        from voicegate.audio import load_wav
        mdir = ROOT / "models" / "voxlock"
        sample = ROOT / "profiles" / f"{names[0]}.sample.wav"
        if len(names) > 1:
            print(t("extraction works for one voice; several are enrolled, so this run is a plain gate",
                    "החילוץ עובד לקול אחד; רשומים כמה קולות, ולכן הריצה הזו היא שער רגיל"))
        elif not sample.exists() or not (mdir / "chunk_int8.onnx").exists():
            raise SystemExit("extraction is not ready: " + ("run `voicegate setup --extract`" if sample.exists()
                             else f"no voice sample for {names[0]} - enrol again (voicegate enroll)"))
        else:
            front = ex.Front(ex.Extractor(mdir / "enroll.onnx", mdir / "chunk_int8.onnx", load_wav(sample)),
                             keep_db=cfg.get("extract_keep_db", -10.0))
            a.no_tune, a.tune = True, False       # the evidence piles were measured without the extractor
            print(t("voice extraction: on", "חילוץ קול: פועל"))
    learn = not a.no_learn and (not a.wav or a.learn) and front is None   # the profile is learned from the raw microphone only
    print(t("allowed voices: ", "קולות שעוברים: ") + ", ".join(f"{n} ({t('learned', 'נלמדו')} {len(ad.bank)})" for n, ad in zip(names, adapters))
          + ("" if learn else t(" - learning is off for this run", " - הלמידה כבויה בריצה הזו")))
    print(t(f"window {cfg['window']} s, thresholds {cfg['close_thr']}/{cfg['open_thr']}", f"חלון {cfg['window']} שניות, ספים {cfg['close_thr']}/{cfg['open_thr']}")
          + (t(" (tuned from earlier runs)", " (כוונו מריצות קודמות)") if tuned else "") + t(f", delay {gate.delay:.2f} s", f", השהיה {gate.delay:.2f} שניות"))

    state = {"open": gate.open, "n": 0, "last": None}
    t_start = time.time()
    # who spoke when, for the assistant's session (a file run keeps its own clock: start + audio time)
    def on_turn(rec, i0, i1, sim):   # a long turn far from every enrolled voice: evidence of "others"
        if learn and sim is not None and sim < tune.OTHER_TURN_MAX and rec["dur"] >= 1.5:
            tuner.mark("others", i0, i1)

    turns = TurnLog(emb, names, lambda: gate.gate.scores.profile, ROOT / "state" / "turns.jsonl",
                    id_thr=cfg["open_thr"], on_turn=on_turn,
                    clock=(lambda: t_start + state["n"] * FRAME / SR) if a.wav else time.time)
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = (ROOT / "logs" / f"gate-{stamp}.csv").open("w")
    log.write("t,score,open,best\n")           # every measurement, not only the state changes
    raw = []
    chunk0 = [0] * len(names)

    def steps(frame):
        """One microphone frame in; the frames to play out (one, or none while the extractor starts)."""
        if a.record:
            raw.append(frame)
        return [step(f) for f in (front.feed(frame) if front else [frame])]

    def step(frame):
        out = gate.feed(frame)
        state["n"] += 1
        turns.feed(frame, gate.speech, gate.open)
        if learn:
            for i, ad in enumerate(adapters):   # only the speaker who is talking now may learn
                if not ad._n:
                    chunk0[i] = state["n"]
                new = ad.feed(frame, gate.speech, gate.score, gate.open and gate.who == i)
                if new is not None:
                    tuner.mark("owner", chunk0[i], state["n"])
                    gate.set_profile(profiles())
                    print(f"{state['n'] * FRAME / SR:7.1f} s  " + t(f"learned {names[i]} ({len(ad.bank)} in the bank)", f"נלמד {names[i]} ({len(ad.bank)} במאגר)"), flush=True)
        if gate.score is not None and gate.score is not state["last"]:
            state["last"] = gate.score
            tuner.score(state["n"], gate.score)
            log.write(f"{state['n'] * FRAME / SR:.2f},{gate.score:.3f},{int(gate.open)},{names[gate.who]}\n")
            log.flush()
        if gate.open != state["open"]:
            state["open"] = gate.open
            s = "  -- " if gate.score is None else f"{gate.score:5.2f}"
            if gate.gate.latch.by_pause:
                s = t("  (after a pause, no decision yet)", "  (אחרי הפסקה, עוד אין החלטה)")
            who = f"  {names[gate.who]}" if gate.open and len(names) > 1 else ""
            print(f"{state['n'] * FRAME / SR:7.1f} s  {t('open ', 'פתוח') if gate.open else t('muted', 'מושתק')}  {t('score', 'ציון')} {s}{who}", flush=True)
        return out

    if a.wav:
        import soundfile as sf
        from voicegate.audio import file_frames

        outs = [y for f, _ in file_frames(a.wav) for y in steps(f)]
        turns.flush()
        tuner.save()
        if a.save:
            sf.write(a.save, np.concatenate(outs), SR)
            print(f"saved {a.save}")
        return

    import sounddevice as sd

    def _term(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    (ii, di), (oi, do) = find(sd, a.inp, "in"), find(sd, a.out, "out")
    print(t(f"in:  {di['name']}\nout: {do['name']}\nCtrl-C to stop.\n", f"קלט: {di['name']}\nפלט: {do['name']}\nCtrl-C לעצירה.\n"))
    q = queue.Queue()
    ch = min(2, do["max_output_channels"])
    import contextlib

    @contextlib.contextmanager
    def aec_input():
        # the helper captures the same microphone through the system's voice-processing unit
        import subprocess
        import threading
        from voicegate import macaudio
        from voicegate.paths import CODE

        helper = CODE / "helper" / "vgmic"
        if not helper.exists():
            raise SystemExit("helper/vgmic is not built: swiftc -O helper/vgmic.swift -o helper/vgmic")
        dev = next(d["id"] for d in macaudio.devices() if d["name"] == di["name"])
        p = subprocess.Popen([str(helper), "--device-id", str(dev)], stdout=subprocess.PIPE)

        def pump():
            while True:
                b = p.stdout.read(FRAME * 4)
                if len(b) < FRAME * 4:
                    break
                q.put(np.frombuffer(b, dtype=np.float32).copy())

        threading.Thread(target=pump, daemon=True).start()
        try:
            yield
        finally:
            p.terminate()

    mic = aec_input() if (a.aec or cfg.get("aec")) else sd.InputStream(
        samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, device=ii,
        callback=lambda d, n, t, s: q.put(d[:, 0].copy()))
    if a.aec:
        print(t("echo cancelling: on", "ביטול הד: פועל"), flush=True)
    try:
      with mic, \
           sd.OutputStream(samplerate=SR, channels=ch, dtype="float32", blocksize=FRAME, device=oi) as out:
        late = skipped = 0
        slow = {"step": 0.0, "write": 0.0, "wait": 0.0}
        t_prev = time.perf_counter()
        try:
            while True:
                frame = q.get()
                t0 = time.perf_counter()
                if q.qsize() > 30:          # more than a second behind: drop the backlog, stay live
                    late += q.qsize()
                    while q.qsize():
                        q.get_nowait()
                    print(f"  (fell behind, dropped audio; total frames dropped {late}; slowest since the last report: "
                          + ", ".join(f"{k} {1000 * v:.0f} ms" for k, v in slow.items()) + f"; silent frames skipped {skipped})",
                          flush=True)
                    slow = dict.fromkeys(slow, 0.0)
                ys = steps(frame)
                t1 = time.perf_counter()
                for y in ys:
                    if q.qsize() > 3 and not np.abs(y).max() > 0.004:
                        skipped += 1        # behind, and this frame is silence: leave it out and catch up unheard
                    else:
                        out.write(np.repeat(y[:, None], ch, axis=1))
                t2 = time.perf_counter()
                slow["wait"], slow["step"], slow["write"] = max(slow["wait"], t0 - t_prev), max(slow["step"], t1 - t0), max(slow["write"], t2 - t1)
                t_prev = t2
        except KeyboardInterrupt:
            pass
    finally:
        if a.restore_input:
            # never leave the Mac listening to a virtual microphone that nothing feeds
            from voicegate import macaudio
            try:
                print(t("default input back to: ", "קלט ברירת המחדל חזר ל: ") + macaudio.set_default_input(a.restore_input), flush=True)
            except Exception as e:
                print(t("COULD NOT restore the default input: ", "לא הצלחתי להחזיר את קלט ברירת המחדל: ") + str(e), flush=True)
    tuner.save()
    if skipped or late:
        print(f"caught up by leaving out {skipped} silent frames; dropped {late} frames")
    if raw:
        import soundfile as sf

        (ROOT / "recordings").mkdir(exist_ok=True)
        sf.write(ROOT / "recordings" / f"live-{stamp}.wav", np.concatenate(raw), SR)
        print(f"\nsaved recordings/live-{stamp}.wav")


if __name__ == "__main__":
    main()
