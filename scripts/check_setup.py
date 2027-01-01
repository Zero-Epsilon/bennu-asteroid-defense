"""Check that this machine can run the simulator, one step at a time, and say what failed.

    uv run python -m scripts.check_setup          # everything (~30 s; the first run also compiles numba kernels)
    uv run python -m scripts.check_setup --quick  # packages and files only

Each check prints OK or FAIL with the reason. If something fails, send the whole output: it names the
system, the Python and package versions, which data files exist, and the first error of each check.
"""

import argparse
import importlib
import os
import platform
import sys
import time
import traceback

PACKAGES = ["numpy", "scipy", "matplotlib", "h5py", "numba", "mujoco", "trimesh", "pyvista", "vtk", "pyvistaqt",
            "PySide6", "pyqtgraph", "cvxpy", "clarabel", "astropy", "requests", "imageio", "PIL"]

results = []


def check(name):
    def wrap(fn):
        t = time.perf_counter()
        try:
            detail = fn() or ""
            results.append((name, True))
            print(f"[ OK ] {name} ({time.perf_counter() - t:.1f} s) {detail}", flush=True)
        except Exception as exc:  # report and go on: the other checks still tell us something
            results.append((name, False))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
            last = traceback.extract_tb(exc.__traceback__)[-1]
            print(f"       at {last.filename}, line {last.lineno}", flush=True)
        return fn
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="packages and files only")
    args = ap.parse_args()

    print(f"System: {platform.platform()} ({platform.machine()}), {os.cpu_count()} logical CPUs")
    print(f"Python: {sys.version.split()[0]} at {sys.executable}")
    print(f"Folder: {os.getcwd()} ({len(os.getcwd())} characters)", flush=True)
    if sys.version_info[:2] != (3, 12):
        print("[WARN] the project pins Python 3.12; run through `uv run` so uv picks it, or make the venv with "
              "Python 3.12 (Windows: `py -3.12 -m venv .venv`)", flush=True)
    if sys.platform == "win32" and len(os.getcwd()) > 80:
        print("[WARN] a long folder path can break package installs on Windows; a short one such as "
              "C:\\egt is safer", flush=True)
    if "onedrive" in os.getcwd().lower():
        print("[WARN] the project is inside OneDrive: syncing can lock files the app writes; "
              "a folder outside OneDrive is safer", flush=True)

    @check("packages")
    def _():
        from core.setup_check import dll_block_hint, install_hint

        missing, versions = [], []
        for p in PACKAGES:
            try:
                m = importlib.import_module(p)
                versions.append(f"{p} {getattr(m, '__version__', '?')}")
            except Exception as exc:
                missing.append(f"{p} ({type(exc).__name__}: {exc})")
        print("       " + ", ".join(versions))
        if missing:
            hint = dll_block_hint(missing) or install_hint()
            raise ImportError("not importable: " + "; ".join(missing) + "\n       -> " + hint)

    @check("assets (in the repository)")
    def _():
        from core.setup_check import missing_assets

        miss = missing_assets()
        if miss:
            raise FileNotFoundError(f"assets/ is missing {miss}: re-download or re-clone the repository")

    @check("data/ (built by the setup scripts)")
    def _():
        from core.setup_check import missing_data, setup_message

        if missing_data():
            raise FileNotFoundError("\n" + setup_message())

    if args.quick:
        return _summary()

    @check("numba kernels (polyhedron gravity at the Nightingale site)")
    def _():
        import numpy as np

        from core.assets import tagsite
        from core.dynamics.fastgrav import BennuGravity

        s = tagsite()
        up = np.asarray(s["R"], float)[:, 2]
        a = BennuGravity().accel_body(np.asarray(s["origin"], float) + 1.0 * up)  # body frame, 1 m up
        return f"|g| = {np.linalg.norm(a):.3e} m/s^2 (gravity only; about 6e-5 to 9e-5 expected)"

    @check("MuJoCo boulder capture (20 t boulder, 10 s of the sequence)")
    def _():
        import numpy as np

        from core.proximity.capture import Capture

        m_sc, m_b = 10_000.0, 20_000.0
        c = Capture(m_sc, m_b, thrust_max=1.3 * (m_sc + m_b) * 7.3e-5)
        c.advance(10.0)
        p, v = c.bus_state()
        if not np.all(np.isfinite(p)):
            raise RuntimeError("non-finite bus state")
        return f"stage {c.stage}, bus at z = {p[2]:.2f} m"

    @check("OpenGL rendering (PyVista off screen)")
    def _():
        import pyvista as pv

        pl = pv.Plotter(off_screen=True, window_size=(200, 150))
        pl.add_mesh(pv.Sphere())
        img = pl.screenshot(return_img=True)
        pl.close()
        return f"rendered {img.shape[1]}x{img.shape[0]}"

    @check("Qt (PySide6) application")
    def _():
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        return f"platform plugin {app.platformName()}"

    return _summary()


def _summary():
    bad = [n for n, ok in results if not ok]
    print("\nAll checks passed." if not bad else f"\n{len(bad)} check(s) failed: {', '.join(bad)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
