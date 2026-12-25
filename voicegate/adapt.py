"""Slow, guarded learning of the owner's voice while the gate runs.

The enrolment profile stays untouched as an anchor. Stretches of a few seconds during which the gate stayed open, and which as a whole score well
above the gate threshold, are embedded and kept in a bank; the working profile is the anchor blended with the bank.
Guards against learning the wrong voice:
  - a stretch is accepted only if it scores >= accept against the ANCHOR, not against the working
    profile, so the profile cannot walk away step by step;
  - the bank never outweighs the anchor;
  - the bank is a separate file - delete it to return to the enrolment profile.
"""
from pathlib import Path

import numpy as np

from .embed import SR, cosine


class Adapter:
    def __init__(self, embedder, profile_path, accept=0.45, chunk=3.0, max_bank=200):
        self.emb = embedder
        self.anchor = np.load(profile_path)
        self.bank_path = Path(str(profile_path)[:-4] + ".adapt.npy")
        self.bank = list(np.load(self.bank_path)) if self.bank_path.exists() else []
        self.accept, self.chunk_n, self.max_bank = accept, int(chunk * SR), max_bank
        self._buf = []
        self._n = 0
        self.added = 0

    def profile(self):
        if not self.bank:
            return self.anchor
        b = np.mean(self.bank, axis=0)
        b /= np.linalg.norm(b)
        w = min(1.0, len(self.bank) / 20)      # grows in slowly; at most equal weight with the anchor
        p = self.anchor + w * b
        return p / np.linalg.norm(p)

    def feed(self, frame, speech, score, is_open):
        """Call once per frame. Returns a new working profile when one was learned, else None."""
        if not is_open:
            self._buf, self._n = [], 0         # the gate closed: drop what was collected
            return None
        if not speech:
            return None
        self._buf.append(frame)
        self._n += len(frame)
        if self._n < self.chunk_n:
            return None
        # the decision is made on the whole stretch (seconds, not a short window), against the anchor
        e = self.emb.embed(np.concatenate(self._buf))
        self._buf, self._n = [], 0
        if cosine(e, self.anchor) < self.accept:
            return None
        self.bank = (self.bank + [e])[-self.max_bank:]
        self.added += 1
        np.save(self.bank_path, np.stack(self.bank))
        return self.profile()
