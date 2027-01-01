"""Where the application reads and writes its data, in one place.

OLLAMA_VOICE_DATA, when set, sends everything that is written there (data, OpenCode, engine logs, the user's
Documents folders) to that folder instead: tests and trials never touch the real data. Without it, the paths are
those of the installed application. The voices are not moved: they are downloaded files, only read once present.
"""
import os
import re
import sys
from pathlib import Path

_FROZEN = bool(getattr(sys, "frozen", False))
APP = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
TEST = (os.environ.get("YARN_DATA") or os.environ.get("OLLAMA_VOICE_DATA") or "").strip()
if os.name == "nt":
    LOCAL = Path(os.environ.get("LOCALAPPDATA") or Path.home())
else:
    LOCAL = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))

DATA = Path(TEST).resolve() if TEST else LOCAL / "yarn"  # settings, context, conversations, app.log
_BESIDE = DATA if (TEST or _FROZEN) else APP.parent  # the installed app sits inside DATA: its neighbours are data too
OPENCODE = _BESIDE / "opencode"  # OpenCode's settings, sessions and the history of its changes
PROJECTS = _BESIDE / "projets"  # one memory per project (memory.py)
WEBCACHE = _BESIDE / "webcache"  # web libraries kept to check the pages without network
ENGINE_LOGS = _BESIDE / "engines"  # logs of Basalt, Strata and ComfyUI
VOICES = LOCAL / "yarn" / "voices"


def documents_folder():
    """The user's Documents (the Assistant folder and what the app makes are there)."""
    if TEST:
        return DATA / "documents"
    if os.name == "nt":
        import ctypes
        buffer = ctypes.create_unicode_buffer(260)
        ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer)  # the user's Documents
        return Path(buffer.value or Path.home() / "Documents")
    user_dirs = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "user-dirs.dirs"
    try:
        text = user_dirs.read_text(encoding="utf-8", errors="replace")
        match = re.search(r'^XDG_DOCUMENTS_DIR="?([^"\n]+)"?', text, re.M)
        if match:
            found = match.group(1).replace("$HOME", str(Path.home()))
            return Path(os.path.expandvars(found))
    except OSError:
        pass
    return Path.home() / "Documents"
