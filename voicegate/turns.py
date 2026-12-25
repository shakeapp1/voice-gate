"""A written record of who spoke when - the side channel. The audio that reaches a voice call
cannot carry a label, so the gate writes one line per turn of speech to a small file, and a
plugin hook hands the recent lines to the assistant's session as context.

Enrolled voices get their name. Voices nobody enrolled are grouped as they appear: a turn that
resembles an earlier unknown voice joins it, otherwise it becomes "speaker N". Groups live for one
run of the gate. Thresholds measured 2026-12 on 1.5 s turns: same speaker p5 0.39, different
speakers p95 0.15-0.33 - so 0.36, and a new speaker is only created from 1.5 s or more.
"""
import json
import time

import numpy as np

from .embed import SR


class TurnLog:
    def __init__(self, embedder, names, get_profiles, path, id_thr=0.30, same_thr=0.36,
                 end_silence=0.6, min_turn=0.8, new_speaker=1.5, clock=time.time,
                 on_turn=None):
        self.emb, self.names, self.get_profiles, self.path = embedder, names, get_profiles, path
        self.id_thr, self.same_thr = id_thr, same_thr
        self.end_n, self.min_n, self.new_n = int(end_silence * SR), int(min_turn * SR), int(new_speaker * SR)
        self.clock = clock
        self.on_turn = on_turn       # called with (record, first frame number, last frame number, best similarity)
        self._i = self._i0 = 0
        self._sim = None
        self.unknown = []            # [centroid sum, count] per unknown speaker
        self._buf, self._n, self._silence = [], 0, 0
        self._open = None
        self._start = None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")          # a new run starts a new record

    def feed(self, frame, speech, is_open):
        self._i += 1
        if self._n and (is_open != self._open):
            self._close()            # the gate changed its mind: a different voice from here on
        if speech:
            if not self._n:
                self._start, self._open, self._i0 = self.clock(), is_open, self._i
            self._buf.append(frame)
            self._n += len(frame)
            self._silence = 0
        elif self._n:
            self._silence += len(frame)
            if self._silence >= self.end_n:
                self._close()

    def _label(self, wave):
        self._sim = None
        if len(wave) < self.min_n:
            return "unclear (too short)"
        e = self.emb.embed(wave)
        sims = np.atleast_2d(self.get_profiles()) @ e
        self._sim = float(sims.max())
        if sims.max() >= self.id_thr:
            return self.names[int(sims.argmax())]
        best, score = None, -1.0
        for i, (s, c) in enumerate(self.unknown):
            v = float((s / np.linalg.norm(s)) @ e)
            if v > score:
                best, score = i, v
        if best is not None and score >= self.same_thr:
            self.unknown[best][0] += e
            self.unknown[best][1] += 1
            return f"speaker {best + 1}"
        if len(wave) < self.new_n:
            return "unclear (too short)"
        self.unknown.append([e.copy(), 1])
        return f"speaker {len(self.unknown)}"

    def _close(self):
        wave = np.concatenate(self._buf)
        rec = {"start": round(self._start, 2), "dur": round(len(wave) / SR, 2),
               "who": self._label(wave), "passed": bool(self._open)}
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.on_turn:
            self.on_turn(rec, self._i0, self._i, self._sim)
        self._buf, self._n, self._silence = [], 0, 0

    def flush(self):
        if self._n:
            self._close()
