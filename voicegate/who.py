"""Print who spoke since the last time this was asked (standard library only, so it is fast).
Used by the plugin's UserPromptSubmit hook: its output becomes context for the assistant.
Prints nothing when the gate is not running, so it costs nothing in ordinary sessions."""
import json
import os
import sys
import time

from .paths import DATA

STATE = DATA / "state"


def gate_running():
    try:
        os.kill(int((STATE / "gate.pid").read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def summary(since, until):
    turns = []
    try:
        for line in (STATE / "turns.jsonl").read_text().splitlines():
            r = json.loads(line)
            if since <= r["start"] + r["dur"] and r["start"] <= until:
                turns.append(r)
    except (OSError, ValueError):
        return ""
    if not turns:
        return ""
    agg = {}
    for r in turns:
        k = (r["who"], r["passed"])
        agg[k] = agg.get(k, 0) + r["dur"]
    order = [f"{r['who']}{'' if r['passed'] else ' [muted]'}" for r in turns]
    seq = [order[0]] + [b for a, b in zip(order, order[1:]) if a != b]
    parts = [f"{who}: {d:.0f} s, {'reached the call' if p else 'muted by the gate, did not reach the call'}"
             for (who, p), d in sorted(agg.items(), key=lambda x: -x[1])]
    return ("[voice gate] Speech at the microphone since the previous message - " + "; ".join(parts)
            + ". Order: " + " -> ".join(seq[-12:])
            + ". Labels come from voice matching and can be wrong, especially for turns under 1.5 s; "
              "'speaker N' is a voice nobody enrolled.")


def main():
    if "--all" not in sys.argv and not gate_running():
        return
    now = time.time()
    mark = STATE / "who.last"
    try:
        since = max(float(mark.read_text()), now - 300)
    except (OSError, ValueError):
        since = now - 120
    if "--all" in sys.argv:
        since = 0
    else:
        try:
            mark.write_text(str(now))
        except OSError:
            pass
    out = summary(since, now)
    if out:
        print(out)


if __name__ == "__main__":
    main()
