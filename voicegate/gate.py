"""The pass-through gate: audio flows with no delay; the gate only decides, frame by frame,
whether the output is open (pass) or closed (mute).

The decision comes from the identity score over a SHORT window of the most recent speech, so that
after the voice changes the window fills with the new voice quickly. Two parts, kept separate so the
expensive one (scores) can be computed once and many threshold settings tried on top of it:

  ScoreStream - frames in, (is_speech, score or None) out
  Latch       - open/closed state with hysteresis
"""
import numpy as np

from .core import FRAME
from .embed import SR, cosine


class ScoreStream:
    def __init__(self, embedder, profile, vad, window=0.6, hop=0.1, min_speech=0.3, clear_silence=0.4):
        self.emb, self.vad = embedder, vad
        self.profile = profile          # one vector, or one row per enrolled speaker
        self.who = 0                    # which enrolled speaker scored highest at the last measurement
        self.win_n, self.hop_n = int(window * SR), int(hop * SR)
        self.min_n, self.clear_n = int(min_speech * SR), int(clear_silence * SR)
        self._buf = np.zeros(0, np.float32)
        self._since = 0
        self._silence = 0

    def feed(self, frame, speech=None):
        """Returns (is_speech, score). score is None unless a new measurement was made on this frame."""
        if speech is None:
            speech = self.vad.is_speech(frame)
        score = None
        if speech:
            self._silence = 0
            self._buf = np.concatenate([self._buf, frame])[-self.win_n:]
            self._since += len(frame)
            if self._since >= self.hop_n and len(self._buf) >= self.min_n:
                self._since = 0
                sims = np.atleast_2d(self.profile) @ self.emb.embed(self._buf)   # all vectors are unit length
                self.who = int(np.argmax(sims))
                score = float(sims[self.who])
        else:
            self._silence += len(frame)
            if self._silence >= self.clear_n and len(self._buf):
                # a real pause: do not mix what comes next with the voice before it
                self._buf = np.zeros(0, np.float32)
                self._since = 0
        return speech, score


class Latch:
    def __init__(self, close_thr, open_thr, start_open=True, reset_silence=2.0):
        self.close_thr, self.open_thr = close_thr, open_thr
        self.start_open, self.reset_n = start_open, int(reset_silence * SR)
        self.open = start_open
        self.by_pause = False   # the last change was the return to the default after a pause
        self._silence = 0

    def update(self, speech, score, n=FRAME):
        if speech:
            self._silence = 0
        else:
            self._silence += n
            if self._silence >= self.reset_n:
                if self.open != self.start_open:
                    self.by_pause = True
                self.open = self.start_open   # long quiet: back to the default state
        if score is not None:
            if self.open and score < self.close_thr:
                self.open, self.by_pause = False, False
            elif not self.open and score >= self.open_thr:
                self.open, self.by_pause = True, False
        return self.open


class PassGate:
    def __init__(self, embedder, profile, vad, close_thr, open_thr, window=0.6, start_open=True,
                 reset_silence=0.6, min_speech=0.4, **kw):
        # After 0.6 s of quiet the gate goes back to open, and no decision is made on less than 0.4 s
        # of speech: a short answer ("yes") after someone else spoke must not be lost. The price:
        # anyone's utterance shorter than ~0.4 s passes. Measured 2026-12-23 on 20 utterances per
        # length: owner's 0.35 s passed 20/20 (was 3/14), others' 0.5 s passed 4/20, 0.8 s 0/20.
        self.scores = ScoreStream(embedder, profile, vad, window=window, min_speech=min_speech, **kw)
        self.latch = Latch(close_thr, open_thr, start_open, reset_silence)

    def feed(self, frame):
        """Returns (open, is_speech, score)."""
        speech, score = self.scores.feed(frame)
        return self.latch.update(speech, score, len(frame)), speech, score


class DelayedGate:
    """PassGate plus a short fixed delay: the audio leaves `delay` seconds late, so a decision made
    now can still act on what was said `delay` seconds ago. feed() takes one frame and returns one
    frame (silence until the delay line fills)."""

    def __init__(self, embedder, profile, vad, close_thr, open_thr, window=0.8, start_open=True,
                 delay=0.4, **kw):
        from collections import deque

        self.gate = PassGate(embedder, profile, vad, close_thr, open_thr, window, start_open, **kw)
        self.k = max(0, round(delay * SR / FRAME))   # delay in whole frames (32 ms each)
        self._line = deque()
        self._gain = 1.0 if start_open else 0.0
        self.open = start_open
        self.speech = False
        self.who = 0
        self.score = None

    @property
    def delay(self):
        return self.k * FRAME / SR

    def feed(self, frame):
        self.open, self.speech, score = self.gate.feed(frame)
        self.who = self.gate.scores.who
        if score is not None:
            self.score = score
        self._line.append(frame)
        if len(self._line) <= self.k:
            return np.zeros_like(frame)
        out = self._line.popleft()
        target = 1.0 if self.open else 0.0
        ramp = np.linspace(self._gain, target, len(out), dtype=np.float32)  # no clicks on open/close
        self._gain = target
        return out * ramp

    def set_profile(self, profile):
        self.gate.scores.profile = profile
