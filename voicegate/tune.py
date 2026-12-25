"""Thresholds that follow the evidence instead of staying where they started.

While the gate runs it sorts some of its own short-window scores into two piles, using decisions
that are far more reliable than a single short window:
  owner   scores measured during a stretch of seconds that the learner accepted (the whole stretch
          scored high against the enrolment anchor);
  others  scores measured during a turn whose whole-turn embedding is far from every enrolled voice.
Everything in between is ignored. The piles are kept between runs (the most recent KEEP scores of
each). When both hold enough, the next run starts from thresholds computed from them:
  open_thr   just above what other voices reach (their 99th percentile + margin)
  close_thr  just below what the owner drops to (5th percentile - margin), and below open_thr
both held inside fixed bounds, so a bad pile can only move them a little.
"""
import json
import time

import numpy as np

KEEP = 20000          # scores per pile (0.1 s apart: about half an hour of speech)
NEED = 600            # a minute of speech in each pile before anything changes
OPEN_BOUNDS = (0.22, 0.40)
CLOSE_FLOOR = 0.17
OTHER_TURN_MAX = 0.20  # a whole turn scoring below this against every enrolled voice is somebody else


def compute(owner, others):
    """-> (close_thr, open_thr) or None when there is not enough evidence."""
    if len(owner) < NEED or len(others) < NEED:
        return None
    open_thr = float(np.clip(np.percentile(others, 99) + 0.02, *OPEN_BOUNDS))
    close_thr = float(np.clip(min(np.percentile(owner, 5) - 0.02, open_thr - 0.03), CLOSE_FLOOR, open_thr - 0.03))
    return round(close_thr, 2), round(open_thr, 2)


class Tuner:
    def __init__(self, state_dir):
        self.file = state_dir / "tune.npz"
        self.report = state_dir / "tuned.json"
        self.piles = {"owner": np.zeros(0, np.float32), "others": np.zeros(0, np.float32)}
        if self.file.exists():
            with np.load(self.file) as z:
                self.piles = {k: z[k] for k in self.piles}
        self._recent = []            # (frame number, score) of this run, trimmed as it is used
        self._dirty = 0

    def thresholds(self):
        return compute(self.piles["owner"], self.piles["others"])

    def score(self, n, score):
        self._recent.append((n, score))
        if len(self._recent) > 6000:
            del self._recent[:3000]

    def mark(self, pile, n0, n1):
        """The scores measured between frames n0 and n1 belong to this pile."""
        got = [s for n, s in self._recent if n0 <= n <= n1]
        if not got:
            return
        self.piles[pile] = np.concatenate([self.piles[pile], np.asarray(got, np.float32)])[-KEEP:]
        self._dirty += len(got)
        if self._dirty >= 100:
            self.save()

    def save(self):
        if not self._dirty:
            return
        self._dirty = 0
        np.savez(self.file, **self.piles)
        o, x = self.piles["owner"], self.piles["others"]
        thr = self.thresholds()
        self.report.write_text(json.dumps({
            "updated": time.strftime("%Y-%m-%d %H:%M"), "owner_scores": len(o), "others_scores": len(x),
            "owner_p5": round(float(np.percentile(o, 5)), 3) if len(o) else None,
            "others_p99": round(float(np.percentile(x, 99)), 3) if len(x) else None,
            "next_run": {"close_thr": thr[0], "open_thr": thr[1]} if thr else "not enough evidence yet",
        }, indent=1))
