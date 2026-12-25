"""Where things live. CODE is the program (read-only when installed as a plugin).
DATA is everything that belongs to one user - voice profiles, settings, logs, models, state -
and is taken from $VOICEGATE_HOME, or from the program folder when that is not set."""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("VOICEGATE_HOME") or CODE).expanduser()
DATA.mkdir(parents=True, exist_ok=True)
