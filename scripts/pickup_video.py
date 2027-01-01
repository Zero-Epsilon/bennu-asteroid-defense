"""Presentation video of the Boulder Pickup (Project 2): about a minute, 1920x1080, captioned.

    python -m scripts.pickup_video            # every part, then joins them: outs/pickup/presentation.mp4
    python -m scripts.pickup_video --part light      # one part only (title, heavy, card, light, nofilter, end)
    python -m scripts.pickup_video --join            # join the parts already made
    python -m scripts.pickup_video --test 20         # time 20 frames (no video)

The story, in the Boulder Pickup window itself (detailed graphics), time-lapsed stage by stage:
  title     what it is
  heavy     a 21 t boulder (the scan says 20 t): tare, reach, grip, weigh -> too heavy for the 20 t limit: not lifted
  card      "a lighter boulder"
  light     a 17 t boulder (the scan says 18 t): tare, reach, grip, weigh -> lift 3 m -> an operator dashes sideways
            and dives at the ground; the safety filter stops the boulder above the keep-out layer
  nofilter  the same boulder and the same dive with the safety filter off: it hits the ground
  end       the experiments' numbers (outs/pickup/exp1.json, exp2.json; docs/boulder_pickup.md)
The simulation is the window's (same physics, control and filter); only the time-lapse rate changes per stage
(shown at the bottom left as x N). The runs are deterministic (fixed seeds): light and nofilter are identical
until the operator's dive. Rendering is done off screen (Linux: xvfb-run -a -s "-screen 0 2000x1200x24").
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from app.pickup import GREEN, INK, M_LIMIT, RED, PickupWindow, _palette

OUT = Path("outs/pickup/video")
FINAL = Path("outs/pickup/presentation.mp4")
W, H, FPS = 1920, 1080, 30
PARTS = ["title", "heavy", "card", "light", "nofilter", "end"]
MSAA = 0  # multisampling off, FXAA on: ~as smooth at 1080p and much cheaper off screen

# simulated seconds per video frame, by stage (x 30 = the time-lapse factor)
RATE = {"tare": 3.6, "deploy": 2.0, "ready": 2.0, "reach": 1.6, "grip": 1.2, "settle": 1.0, "await_lift": 1.0,
        "weigh": 0.7, "lift": 6.0, "operator": 2.4}
RATE_LIGHT = dict(RATE, tare=9.0, deploy=4.0, reach=2.5)  # the second run: tare and reach seen already

CAPTION = {
    "tare": (1, "Tare", "The spacecraft hovers alone and pulses its thrusters to learn how strong they really are."),
    "deploy": (2, "Reach", "The arm swings over the boulder. The operator presses Grip."),
    "reach": (2, "Reach", "The arm reaches down to the boulder."),
    "grip": (3, "Grip", "The claws close. The operator presses Lift."),
    "weigh": (4, "Weigh", "One steady push: how fast spacecraft and boulder rise gives the mass (Kalman filter)."),
    "lift": (6, "Lift", "Up 3 m, with the thrust planned for the weighed mass."),
    "operator": (7, "Fly", "An operator dashes sideways, then dives at the ground. The safety filter keeps the "
                           "boulder above the red keep-out layer."),
}
CAPTION.update(ready=CAPTION["deploy"], settle=CAPTION["grip"], await_lift=CAPTION["grip"])


def video_operator(t, state):
    """The scripted operator (time since the lift ended): a sideways dash, then a dive at the ground."""
    if t < 120.0:
        return np.array([0.02, 0.0, 0.0])
    if t < 600.0:
        return np.array([0.0, 0.0, -0.03])
    return np.zeros(3)


def _qimage(arr):
    h, w, _ = arr.shape
    return QtGui.QImage(arr.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def _array(img):
    img = img.convertToFormat(QtGui.QImage.Format_RGB888)
    w, h = img.width(), img.height()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, :w * 3]
    return a.reshape(h, w, 3).copy()


def _font(px, bold=False):
    f = QtGui.QFont()
    f.setPixelSize(px)
    f.setBold(bold)
    return f


class Director:
    def __init__(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        _palette(self.app)
        w = PickupWindow("adaptive", 20.0, 21.0, 60.0, 1, detailed=True, multi_samples=MSAA)
        w.timer.stop()
        w.show_caption = False
        w.resize(W, H)
        w.show()
        self.w = w
        self.pump(10)
        self.writer = None
        self.caption = None
        self.frames = 0
        self._decided = False

    def pump(self, n=1):
        for _ in range(n):
            self.app.processEvents()

    # ---------------------------------------------------------------------------------------------- runs
    def start(self, true_t, scan_t, safety, seed):
        w = self.w
        w.true_random.setChecked(False)
        w.scan.setValue(scan_t)
        w.true.setValue(true_t)
        w.safety_box.setChecked(safety)
        w.rng = np.random.default_rng(seed)
        w.new_boulder()
        w.cap.operator = video_operator
        cam = w.view.camera
        cam.position = (-15.0, -20.0, 13.5)
        cam.focal_point = (0.0, 0.0, 3.5)
        self.pump(3)
        return w.cap

    def advance(self, rate):
        """One frame's worth of simulated time, pressing Grip and Lift when the sequence waits for them."""
        c = self.w.cap
        t_end = c.t + rate
        while c.t < t_end and c.stage != "finished":
            c.step()
            if c.stage == "ready":
                c.request_grip()
            elif c.stage == "await_lift":
                c.request_lift()
            if c.decision is not None and not getattr(self, "_decided", False):
                return True  # stop at the decision (held on screen)
        return False

    # ---------------------------------------------------------------------------------------------- frames
    def open(self, part):
        import imageio.v2 as imageio

        OUT.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(OUT / f"{part}.mp4", fps=FPS, codec="libx264", quality=8,
                                         macro_block_size=8, pixelformat="yuv420p")

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def frame(self, rate, orbit=0.035):
        w = self.w
        w.speed = rate * FPS  # the time-lapse factor, shown at the bottom left of the 3D view
        w._record_history()
        w.view.renderer.GetActiveCamera().Azimuth(orbit)
        w._update_scene()
        w._update_plots()
        w._update_status()
        self.pump()
        img = _qimage(w.grab_rgb())
        if img.width() != W or img.height() != H:
            img = img.scaled(W, H, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
        if self.caption:
            self._draw_caption(img, *self.caption)
        return img

    def write(self, img, n=1):
        a = _array(img)
        for _ in range(n):
            if self.writer is not None:
                self.writer.append_data(a)
            self.frames += 1

    def _view_rect(self):
        v = self.w.view.interactor
        p = v.mapTo(self.w, QtCore.QPoint(0, 0))
        return QtCore.QRect(p.x(), p.y(), v.width(), v.height())

    def _draw_caption(self, img, num, title, line, color=INK):
        r = self._view_rect()
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        pad, x0, y0 = 22, r.x() + 18, r.y() + 16
        wmax = r.width() - 36
        f_title, f_line = _font(34, True), _font(24)
        fm = QtGui.QFontMetrics(f_line)
        lines = _wrap(line, fm, wmax - 2 * pad)
        h = pad + 44 + len(lines) * 32 + pad - 6
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 165))
        p.drawRoundedRect(QtCore.QRectF(x0, y0, wmax, h), 14, 14)
        if num:
            p.setBrush(QtGui.QColor("#4c9be8"))
            p.drawEllipse(QtCore.QRectF(x0 + pad, y0 + pad - 2, 44, 44))
            p.setPen(QtGui.QColor("white"))
            p.setFont(_font(26, True))
            p.drawText(QtCore.QRectF(x0 + pad, y0 + pad - 2, 44, 44), QtCore.Qt.AlignCenter, str(num))
        p.setPen(QtGui.QColor(color))
        p.setFont(f_title)
        p.drawText(QtCore.QPointF(x0 + pad + (58 if num else 0), y0 + pad + 34), title)
        p.setPen(QtGui.QColor(INK))
        p.setFont(f_line)
        for i, ln in enumerate(lines):
            p.drawText(QtCore.QPointF(x0 + pad, y0 + pad + 44 + 26 + i * 32), ln)
        p.end()

    # ---------------------------------------------------------------------------------------------- parts
    def run(self, rates, stop, hold_decision=2.5, record=True, after=None, decided=False):
        c = self.w.cap
        self._decided = decided  # True: the decision was made off camera (not shown again)
        last = None
        while not stop(c):
            rate = rates.get(c.stage, 3.0)
            hit = self.advance(rate)
            self.w._record_history()
            if not record:
                self._decided = self._decided or hit
                continue
            self.caption = self._caption_for(c)
            img = self.frame(rate)
            self.write(img)
            last = img
            if hit:
                self._decided = True
                self.caption = self._decision_caption(c)
                img = self.frame(rate, orbit=0.0)
                self.write(img, int(hold_decision * FPS))
                last = img
        if after and last is not None:
            self.write(last, int(after * FPS))

    def _caption_for(self, c):
        if self._decided and c.stage in ("finished", "weigh"):
            return self._decision_caption(c)
        if c.stage == "operator" and not c.use_safety:
            return (7, "Fly, safety filter OFF", "The same dive without the filter: the boulder hits the ground.",
                    RED)
        return CAPTION.get(c.stage)

    def _decision_caption(self, c):
        kf, lim = c.kf, M_LIMIT / 1e3
        m, s = kf.m_boulder / 1e3, kf.sigma_boulder / 1e3
        if c.decision == "lift":
            return (5, "Decide: LIFT", f"Weighed {m:.1f} ± {s:.1f} t: under the {lim:.0f} t limit even at +3σ.",
                    GREEN)
        return (5, "Decide: NOT LIFTED", f"Weighed {m:.1f} ± {s:.1f} t: over the {lim:.0f} t the thrusters can "
                                         f"lift safely. The boulder stays down.", RED)

    def part_heavy(self):
        self.start(21.0, 20.0, True, seed=3)
        self.run(RATE, lambda c: c.stage == "finished", hold_decision=4.0)

    def part_light(self):
        self.start(17.0, 18.0, True, seed=4)
        self.run(RATE_LIGHT, lambda c: c.stage == "operator" and c.t - c.stage_t0 > 560.0, after=1.5)

    def part_nofilter(self):
        c = self.start(17.0, 18.0, False, seed=4)
        self.run(RATE_LIGHT, lambda c: c.stage == "operator", record=False)
        hit = [None]

        def stop(c):
            if hit[0] is None and c.clearance()[0] < 0.02:
                hit[0] = c.t
            return (hit[0] is not None and c.t - hit[0] > 45.0) or c.t - c.stage_t0 > 600.0

        self.run(RATE_LIGHT, stop, after=2.0, decided=True)
        return c

    def still(self, dim=0.35):
        """A dimmed frame of the scene (card background)."""
        c = self.start(17.0, 18.0, True, seed=4)
        self.caption = None
        for _ in range(3):
            c.step()
        img = self.frame(1.0, orbit=0.0)
        p = QtGui.QPainter(img)
        p.fillRect(img.rect(), QtGui.QColor(0, 0, 0, int(255 * (1 - dim))))
        p.end()
        return img

    def card(self, title, lines, seconds, sub=None):
        img = self.still(dim=0.22)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        top = 300 if len(lines) > 3 else 420
        h = 100 + (80 if sub else 0) + 56 * len(lines) + 40
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(12, 13, 16, 225))
        p.drawRoundedRect(QtCore.QRectF(90, top - 40, W - 180, h + 40), 22, 22)
        p.setPen(QtGui.QColor("white"))
        p.setFont(_font(64, True))
        y = 300 if len(lines) > 3 else 420
        p.drawText(QtCore.QRectF(0, y, W, 90), QtCore.Qt.AlignHCenter, title)
        y += 100
        if sub:
            p.setPen(QtGui.QColor("#b9c4d0"))
            p.setFont(_font(32))
            p.drawText(QtCore.QRectF(0, y, W, 50), QtCore.Qt.AlignHCenter, sub)
            y += 80
        for ln, col in lines:
            p.setPen(QtGui.QColor(col))
            p.setFont(_font(32))
            p.drawText(QtCore.QRectF(120, y, W - 240, 50), QtCore.Qt.AlignHCenter, ln)
            y += 56
        p.end()
        for i in range(int(seconds * FPS)):
            self.write(img)

    def part_title(self):
        self.card("Weigh, then lift", [("tare  ›  reach  ›  grip  ›  weigh  ›  decide  ›  lift  ›  fly", INK)],
                  3.5, sub="Mass-adaptive boulder pickup at asteroid Bennu, with operator override")

    def part_card(self):
        self.card("A lighter boulder", [("17 t (the scan says 18 t): can it be lifted?", INK)], 2.5)

    def part_end(self):
        import json

        d1 = json.loads(Path("outs/pickup/exp1.json").read_text(encoding="utf-8"))
        e1 = d1["summary"]
        e2 = json.loads(Path("outs/pickup/exp2.json").read_text(encoding="utf-8"))["summary"]
        a, s = e1["adaptive"]["outcomes"], e1["scan"]["outcomes"]
        on, off = e2["filter on"], e2["filter off"]
        lim = 20_000.0
        miss = [r["m_true"] for r in d1["runs"] if r["belief"] == "adaptive" and r["truly_liftable"]
                and r["decision"] != "lift"]
        miss_txt = (f" ({100 * (lim - max(miss)) / lim:.1f} % under the limit)" if len(miss) == 1 else "")
        w = e1["adaptive"]
        lines = [
            ("40 random boulders, mass known to ±15 % from the scan:", "#b9c4d0"),
            (f"weigh, then lift: {a['correct lift']} correct lifts, {a['correct refusal']} correct refusals, "
             f"{a['unsafe lift']} unsafe lifts, {a['missed']} missed{miss_txt}", GREEN),
            (f"trusting the scan: {s['unsafe lift']} unsafe lifts, {s['missed']} missed", RED),
            (f"weighed mass of the lifted boulders: {100 * w['lifted_err_rms']:.2f} % RMS error, "
             f"consistent with its ± (NEES {w['lifted_nees']:.2f})", INK),
            (f"aggressive operator: {on['keep_out_violations']} / {on['runs']} keep-out violations with the "
             f"safety filter, {off['ground_hits']} / {off['runs']} ground hits without it", INK),
        ]
        self.card("Results", lines, 7.0)


def _wrap(text, fm, width):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if fm.horizontalAdvance(t) > width and cur:
            lines.append(cur)
            cur = wd
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def join():
    import imageio_ffmpeg

    lst = OUT / "parts.txt"
    lst.write_text("".join(f"file '{(OUT / f'{p}.mp4').resolve().as_posix()}'\n" for p in PARTS), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(FINAL)], check=True)
    print("wrote", FINAL)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--join", action="store_true")
    ap.add_argument("--test", type=int, default=0, help="time this many frames of the light run, write nothing")
    a = ap.parse_args(argv)
    if a.join:
        join()
        return
    d = Director()
    if a.test:
        d.start(17.0, 18.0, True, seed=4)
        t0 = time.perf_counter()
        for _ in range(a.test):
            d.advance(3.0)
            d.caption = d._caption_for(d.w.cap)
            d.frame(3.0)
        print(f"{(time.perf_counter() - t0) / a.test:.2f} s per frame")
        d.frame(3.0).save(str(OUT.parent / "video_test_frame.png"))
        return
    for part in [a.part] if a.part else PARTS:
        t0 = time.perf_counter()
        d.frames = 0
        d.open(part)
        getattr(d, f"part_{part}")()
        d.close()
        print(f"{part}: {d.frames} frames ({d.frames / FPS:.1f} s) in {time.perf_counter() - t0:.0f} s", flush=True)
    if not a.part:
        join()


if __name__ == "__main__":
    main()
