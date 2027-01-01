"""Is this checkout ready to run? The data/ folder is not in the repository (about 190 MB, rebuilt from JPL
data by four setup scripts), so a fresh clone started with `python -m app.main` failed deep inside a worker
process with a FileNotFoundError. The app now checks first and says what to run (app/main.py), and
`python -m scripts.check_setup` reports the whole set-up (packages, data, MuJoCo, OpenGL).
"""

import os
import sys

from core.constants import ASSET_DIR, DATA_DIR

# data file -> the setup command that writes it (run in this order)
DATA_FILES = {
    "ephemeris.npz": "python -m scripts.fetch_data --only ephem",
    "ephemeris_meta.json": "python -m scripts.fetch_data --only ephem",
    "sbdb_bennu.json": "python -m scripts.fetch_data --only ephem",
    "bennu_nongrav_fit.json": "python -m scripts.fit_bennu",
    "bennu_nominal.npz": "python -m scripts.precompute",
    "scenario_keyhole.json": "python -m scripts.make_scenario",
    "bennu_vi.npz": "python -m scripts.make_scenario",
}
# committed to the repository: if one is missing the clone is incomplete (or Git LFS / a zip lost it)
ASSET_FILES = ["bennu_display.vtp", "bennu_physics.npz", "bennu_props.json", "bennu_radius_map.npy",
               "milkyway_8k.jpg", "osiris_rex.glb", "sky.npz", "spacecraft_props.json", "tagsite.npz",
               "tagsite_display.vtp"]


def run_prefix():
    """'uv run ' when started through uv (uv sets UV), else '' (a plain venv made with pip)."""
    return "uv run " if os.environ.get("UV") else ""


def install_hint():
    return "run `uv sync`" if os.environ.get("UV") else "run `pip install -r requirements.txt` in the active venv"


def dll_block_hint(messages):
    """Windows refused to load a package's compiled library: say the usual cause (Smart App Control)."""
    text = " ".join(messages)
    if sys.platform != "win32" or "DLL load failed" not in text:
        return ""
    return ("Windows refused to load the compiled libraries above. If the message says an Application Control "
            "policy blocked the file, that is Windows 11 Smart App Control (or, on a work or school PC, the "
            "organization's App Control policy): it blocks unsigned libraries it has no reputation for, such as "
            "the MuJoCo and VTK wheels. Reinstalling does not help. Turn it off in Windows Security > App & "
            "browser control > Smart App Control settings, or run the project in WSL (Ubuntu), where it does "
            "not apply. See docs/mission_simulator.md, 'Running on Windows or Linux'.")


def missing_data():
    return [name for name in DATA_FILES if not (DATA_DIR / name).exists()]


def missing_assets():
    return [name for name in ASSET_FILES if not (ASSET_DIR / name).exists()]


def setup_message(missing=None):
    """What to run, in order, to create the missing data files (empty string if nothing is missing)."""
    missing = missing_data() if missing is None else missing
    if not missing:
        return ""
    steps = []
    for name in missing:
        if DATA_FILES[name] not in steps:
            steps.append(DATA_FILES[name])
    order = list(dict.fromkeys(DATA_FILES.values()))
    first = min(order.index(s) for s in steps)
    todo = order[first:]  # later steps depend on earlier ones: rerun from the first missing one
    uv = run_prefix()
    where = "Run, in the project folder:" if uv else "Run, in the project folder with the venv active:"
    if uv and sys.platform == "win32":
        where = "Run setup_windows.bat, or in the project folder:"
    lines = [f"The data/ folder is incomplete (missing: {', '.join(missing)}).",
             "It is not in the repository; it is built once from JPL data (internet needed, about 20 minutes the first "
             "time: make_scenario's scan is most of it).",
             where]
    lines += [f"    {uv}{s}" for s in todo]
    lines.append("Or copy the data/ folder from a machine where the project already runs (the files are the "
                 "same on macOS, Windows and Linux).")
    return "\n".join(lines)
