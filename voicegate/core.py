"""The gate itself: frames in, speaker events out. It does not know where audio comes from
(microphone or file), so the same code is measured offline and used live.

Two measurements per stretch of speech:
  score      - cosine between the last ~1.5 s of speech and the enrolled profile ("is it the owner?").
               Needs about 1 s of speech before it means much.
  continuity - cosine between the newest ~0.5 s and the speech just before it ("did the voice change?").
               Available sooner than score, but noisier: half-second embeddings are unstable,
               so its threshold must come from measurements, not from a guess.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .embed import SR, cosine

FRAME = 512  # samples per VAD frame at 16 kHz (32 ms) - the size silero-vad expects


@dataclass
class Event:
    kind: str            # "tick" while speech goes on, "end" when the segment closes
    t: float             # seconds since start, at the moment of the event
    dur: float           # speech seconds in the segment so far
    score: float | None  # vs the owner's profile; None when too short to embed
    continuity: float | None
    label: str           # "owner" | "other" | "short"

    def row(self):
        return asdict(self)


class Vad:
    def __init__(self, threshold=0.5):
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()
        self.threshold = threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        with self._torch.no_grad():
            p = self._model(self._torch.from_numpy(frame), SR).item()
        return p >= self.threshold


class Gate:
    def __init__(self, embedder, profile, vad=None, threshold=0.25, id_window=1.5, min_id=1.0,
                 change_window=0.5, hop=0.25, end_silence=0.4, min_embed=0.4):
        self.emb, self.profile, self.vad = embedder, profile, vad or Vad()
        self.threshold = threshold
        self.id_n, self.min_id = int(id_window * SR), min_id
        self.cw_n = int(change_window * SR)
        self.hop_n, self.end_n = int(hop * SR), int(end_silence * SR)
        self.min_embed_n = int(min_embed * SR)
        self._seg = np.zeros(0, np.float32)   # speech samples of the open segment
        self._since_eval = 0
        self._silence = 0
        self._prev_tail = None                # embedding of the previous segment (for cross-pause change)

    def _measure(self, kind, t):
        seg = self._seg
        dur = len(seg) / SR
        score = continuity = None
        if len(seg) >= self.min_embed_n:
            window = seg[-self.id_n:] if kind == "tick" else seg[-4 * SR:]
            score = cosine(self.emb.embed(window), self.profile)
            if len(seg) >= 2 * self.cw_n:
                # inside one segment: newest half second vs what came before it
                continuity = cosine(self.emb.embed(seg[-self.cw_n:]),
                                    self.emb.embed(seg[-(self.cw_n + self.id_n):-self.cw_n]))
            elif self._prev_tail is not None and len(seg) >= self.cw_n:
                # start of a new segment: its first half second vs the previous segment
                continuity = cosine(self.emb.embed(seg[:self.cw_n]), self._prev_tail)
        if score is None or dur < self.min_id:
            label = "short"
        else:
            label = "owner" if score >= self.threshold else "other"
        return Event(kind, round(t, 2), round(dur, 2), score, continuity, label)

    def feed(self, frame: np.ndarray, t: float) -> list[Event]:
        """frame: FRAME float32 samples. t: time of the end of this frame."""
        out = []
        if self.vad.is_speech(frame):
            self._seg = np.concatenate([self._seg, frame])
            self._silence = 0
            self._since_eval += len(frame)
            if self._since_eval >= self.hop_n and len(self._seg) >= self.min_embed_n:
                self._since_eval = 0
                out.append(self._measure("tick", t))
        elif len(self._seg):
            self._silence += len(frame)
            if self._silence >= self.end_n:
                out.append(self._measure("end", t))
                if len(self._seg) >= self.min_embed_n:
                    self._prev_tail = self.emb.embed(self._seg[-self.id_n:])
                self._seg = np.zeros(0, np.float32)
                self._since_eval = self._silence = 0
        return out

    def flush(self, t: float) -> list[Event]:
        if not len(self._seg):
            return []
        ev = self._measure("end", t)
        self._seg = np.zeros(0, np.float32)
        return [ev]


def speech_only(wave: np.ndarray, vad: Vad) -> np.ndarray:
    """Drop non-speech frames (used at enrolment so silence does not dilute the profile)."""
    keep = [wave[i:i + FRAME] for i in range(0, len(wave) - FRAME + 1, FRAME)
            if vad.is_speech(wave[i:i + FRAME])]
    return np.concatenate(keep) if keep else np.zeros(0, np.float32)
