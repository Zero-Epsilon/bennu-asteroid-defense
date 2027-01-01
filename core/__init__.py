"""Bennu defense core library.

Windows: Python there reads and writes text in the console's code page (cp1252 in most Western set-ups), so
a non-ASCII character (β, σ, →, …) printed to a pipe or an IDE console raised UnicodeEncodeError, and the
d3-celestial constellation names (Greek, Cyrillic, Chinese) could not be read. Every process of the app
imports this package first, so it switches its own console streams to UTF-8 here, and asks Python's UTF-8
mode for the worker processes it starts (they inherit the environment). File reads and writes also name
the encoding explicitly.
"""

import os as _os
import sys as _sys

if _sys.platform == "win32":
    _os.environ.setdefault("PYTHONUTF8", "1")  # worker processes (multiprocessing "spawn") start in UTF-8 mode
    for _stream in (_sys.stdout, _sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):  # replaced or closed streams (pythonw, IDE runners)
            pass
