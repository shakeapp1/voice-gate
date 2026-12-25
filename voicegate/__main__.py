"""One entry point:  python -m voicegate start | stop | status   [--name owner]

start   runs the gate in the background, then makes the virtual microphone the Mac's default input
stop    puts the previous microphone back, then stops the gate
status  says whether the gate runs, which input is the default, and how much it has learned
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import macaudio
from .i18n import t
from .paths import CODE, DATA

ROOT = DATA
STATE = ROOT / "state"
PID, INFO, LOG = STATE / "gate.pid", STATE / "gate.json", STATE / "gate.log"
VIRTUAL = "BlackHole"


def running():
    try:
        pid = int(PID.read_text())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def default_name():
    profs = sorted(p.stem for p in (ROOT / "profiles").glob("*.npy") if "." not in p.stem)
    profs = [p for p in profs if p != "synth"]
    if not profs:
        raise SystemExit(t("no voice is enrolled yet - run: voicegate enroll", "עוד לא נרשם קול - להריץ: voicegate enroll"))
    return ",".join(profs)   # every enrolled voice is allowed through


def start(a):
    if running():
        return print(t(f"already running (pid {running()})", f"השער כבר רץ (pid {running()})"))
    if not any(VIRTUAL.lower() in d["name"].lower() and d["can_be_default_input"] for d in macaudio.devices()):
        raise SystemExit(t(f"{VIRTUAL} is not installed - the gate needs it as a virtual microphone", f"{VIRTUAL} לא מותקן - השער צריך אותו כמיקרופון וירטואלי"))
    name = a.name or default_name()
    prev = macaudio.default_input()
    if VIRTUAL.lower() in prev.lower():   # left over from an earlier run: fall back to a real microphone
        prev = next(d["name"] for d in macaudio.devices()
                    if d["can_be_default_input"] and VIRTUAL.lower() not in d["name"].lower())
    STATE.mkdir(exist_ok=True)
    cmd = [sys.executable, "-u", str(CODE / "run_gate.py"), "--name", name, "--out", VIRTUAL,
           "--in", prev, "--restore-input", prev] + (["--aec"] if a.aec else []) + (["--tune"] if a.tune else []) + (["--extract"] if a.extract else [])
    with LOG.open("w") as log:
        p = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    PID.write_text(str(p.pid))
    INFO.write_text(json.dumps({"name": name, "previous_input": prev, "started": time.time()}))
    t0 = time.time()
    while time.time() - t0 < 180:         # the models take a while to load
        if p.poll() is not None:
            raise SystemExit(t("the gate stopped while starting:", "השער נעצר בזמן ההפעלה:") + "\n" + LOG.read_text()[-1500:])
        if "Ctrl-C" in LOG.read_text():
            break
        time.sleep(0.5)
    else:
        p.terminate()
        raise SystemExit(t("the gate did not become ready in 3 minutes; stopped it", "השער לא היה מוכן תוך 3 דקות; עצרתי אותו"))
    print(t(f"gate running (pid {p.pid}), listening to: {prev}", f"השער רץ (pid {p.pid}), מקשיב ל: {prev}"))
    new = macaudio.set_default_input(VIRTUAL)
    print(t(f"default input is now: {new}", f"קלט ברירת המחדל עכשיו: {new}"))
    print(t("A voice call that is already open keeps its old microphone: start a new call.",
            "שיחת קול שכבר פתוחה נשארת על המיקרופון הקודם: צריך לפתוח שיחה חדשה."))


def stop(a):
    pid = running()
    info = json.loads(INFO.read_text()) if INFO.exists() else {}
    if info.get("previous_input"):
        try:
            back = macaudio.set_default_input(info["previous_input"])
            print(t(f"default input back to: {back}", f"קלט ברירת המחדל חזר ל: {back}"))
        except Exception as e:
            print(t(f"could not restore the default input: {e}", f"לא הצלחתי להחזיר את קלט ברירת המחדל: {e}"))
    if not pid:
        return print(t("the gate was not running", "השער לא רץ"))
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not running():
            break
        time.sleep(0.1)
    PID.unlink(missing_ok=True)
    print(t("gate stopped", "השער נעצר"))


def status(a):
    pid = running()
    print(t(f"gate: {'running (pid %d)' % pid if pid else 'not running'}", f"השער: {'רץ (pid %d)' % pid if pid else 'לא רץ'}"))
    cur = macaudio.default_input()
    print(t(f"default input: {cur}", f"קלט ברירת המחדל: {cur}"))
    if VIRTUAL.lower() in cur.lower() and not pid:
        print(t("WARNING: the default input is the virtual microphone but the gate is not running - "
                "nothing on this Mac can hear you. Run: voicegate stop",
                "אזהרה: קלט ברירת המחדל הוא המיקרופון הווירטואלי אבל השער לא רץ - "
                "שום דבר במק הזה לא שומע אותך. להריץ: voicegate stop"))
    for p in sorted((ROOT / "profiles").glob("*.adapt.npy")):
        import numpy as np
        who, k = p.name.split(".")[0], len(np.load(p))
        print(t(f"learned for {who}: {k} stretches", f"נלמד עבור {who}: {k} קטעים"))
    tf = STATE / "tuned.json"
    if tf.exists():
        d = json.loads(tf.read_text())
        print(t(f"threshold evidence: owner {d['owner_scores']} scores (5% below {d['owner_p5']}), "
                f"others {d['others_scores']} (1% above {d['others_p99']}); suggested: {d['next_run']}",
                f"ראיות לספים: {d['owner_scores']} ציונים של בעל הקול (5% מתחת ל-{d['owner_p5']}), "
                f"{d['others_scores']} של אחרים (1% מעל {d['others_p99']}); מוצע: {d['next_run']}"))
    if pid and LOG.exists():
        print(t("last lines:", "שורות אחרונות:") + "\n  " + "\n  ".join(LOG.read_text().splitlines()[-4:]))


def main():
    ap = argparse.ArgumentParser(prog="voicegate")
    ap.add_argument("cmd", choices=["start", "stop", "status"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--aec", action="store_true", help="remove what this Mac plays from the microphone (needs the built helper)")
    ap.add_argument("--extract", action="store_true",
                    help="pull the owner's voice out when people talk at once (needs: voicegate setup --extract)")
    ap.add_argument("--tune", action="store_true", help="use the thresholds that earlier runs measured")
    a = ap.parse_args()
    {"start": start, "stop": stop, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
