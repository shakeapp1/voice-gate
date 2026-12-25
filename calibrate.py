#!/usr/bin/env python
"""Turn tagged monitor runs (--tag me / --tag other) into thresholds, from measurements only.

  .venv/bin/python calibrate.py            # show the distributions and the suggested threshold
  .venv/bin/python calibrate.py --write    # also save it to config.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from voicegate.paths import DATA

ROOT = DATA  # the user's data folder (profiles, settings, logs)


def describe(name, xs):
    if not len(xs):
        print(f"  {name:6s} no measurements")
        return
    q = np.percentile(xs, [0, 5, 50, 95, 100])
    print(f"  {name:6s} n={len(xs):4d}  min {q[0]:.2f}  p5 {q[1]:.2f}  median {q[2]:.2f}  p95 {q[3]:.2f}  max {q[4]:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--source", default="mic", help="mic (default) or a file path used in a test run")
    a = ap.parse_args()

    log = ROOT / "logs" / "events.csv"
    if not log.exists():
        raise SystemExit("no logs/events.csv yet - run monitor.py with --tag me and --tag other first")
    rows = [r for r in csv.DictReader(log.open()) if r["tag"] in ("me", "other") and r["source"] == a.source]
    col = lambda tag, key, kind: np.array([float(r[key]) for r in rows
                                           if r["tag"] == tag and r["kind"] == kind and r[key]
                                           and float(r["dur"]) >= a.min_dur])

    print(f"identity score, speech of at least {a.min_dur:.1f} s (all in-segment updates):")
    me, other = col("me", "score", "tick"), col("other", "score", "tick")
    describe("me", me)
    describe("other", other)
    if len(me) < 20 or len(other) < 20:
        print("\nnot enough measurements for a threshold (need 20+ of each). Nothing written.")
        return
    lo, hi = np.percentile(other, 95), np.percentile(me, 5)
    thr = float((lo + hi) / 2)
    frr = float((me < thr).mean())
    far = float((other >= thr).mean())
    if hi <= lo:
        print(f"\nOVERLAP: 5% of your scores fall below {hi:.2f} while 5% of others rise above {lo:.2f}.")
    print(f"\nsuggested threshold {thr:.2f}: you rejected {frr:.1%} of the time, others accepted {far:.1%}")

    print("\ncontinuity (newest 0.5 s vs the speech before it), same speaker only:")
    describe("me", col("me", "continuity", "tick"))
    describe("other", col("other", "continuity", "tick"))
    print("  (a change threshold needs runs where the speaker really changes - not measured here)")

    if a.write:
        (ROOT / "config.json").write_text(json.dumps(
            {"threshold": round(thr, 3), "me_n": int(len(me)), "other_n": int(len(other)),
             "false_reject": round(frr, 4), "false_accept": round(far, 4)}, indent=2))
        print("\nwritten to config.json")


if __name__ == "__main__":
    main()
