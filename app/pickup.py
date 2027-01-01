"""Boulder Pickup window (Project 2): weigh-then-lift with operator override, in MuJoCo.

    python -m app.pickup                                # interactive (with uv: uv run python -m app.pickup)
    python -m app.pickup --scan 18 --true 17            # a boulder light enough to lift and fly
    python -m app.pickup --belief scan --scan 21 --true 19
    python -m app.pickup --demo                         # scripted run: Grip, Lift, an aggressive operator
    python -m app.pickup --demo --record outs/pickup/demo.mp4    # ... recorded, then it closes
    python -m app.pickup --plain                        # the plain look (MuJoCo's boxes; lighter on the GPU)

The autonomy flies the sequence (tare, deploy, reach, grip, weigh, decide, lift) but waits for the operator at two
points: Grip (the arm is over the boulder) and Lift (refused until the claws hold the boulder). After the lift the
keys fly the bus through the safety filter (switch it off to see the difference); Stow ends the run.
The mouse turns (left drag), pans (middle / Shift drag) and zooms (wheel) the view; it stays above the ground, and
Reset view brings back the starting view.

The strip at the top follows the sequence (Tare, Reach, Grip, Weigh, Decide, Lift, Fly); the card at the top right
gives the mass decision; "graphics" switches between the detailed look (app/scenes/pickup_scene.py) and the plain
one at any time: the simulation is the same.

Keys (operator phase): W / S north / south, A / D west / east, R / F up / down, Space stop; hold Shift for 2 cm/s.
They work only after a lift, and wherever the keyboard focus is: the 3D view does not take keys (VTK's own keys,
W wireframe, S surface, R reset camera, F fly to, Q / E quit, would otherwise act when it had the focus).
Needs no data/ folder (only assets/, which is in the repository).
"""

import argparse
import sys
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkTextActor  # not `import vtk`: that loads every VTK library (slow start)

from app.scenes.pickup_scene import PickupScene
from core.pickup.pickup import BELIEFS, LIFT_MARGIN, PickupCapture
from core.pickup.pointmass import G_SITE

M_SC = 10_000.0
G_ABS = float(np.linalg.norm(G_SITE))
F_MAX = 1.3 * (M_SC + 20_000.0) * G_ABS  # thrusters sized for a 20 t boulder (Project 1)
M_LIMIT = F_MAX / (LIFT_MARGIN * G_ABS) - M_SC  # heaviest boulder liftable with the 1.3x margin (20 t)
BELIEF_TEXT = {"oracle": "oracle: true mass (reference)", "scan": "scan estimate", "conservative": "scan + 2σ",
               "adaptive": "tare, weigh, decide (Project 2)"}
INK, DIM, BLUE, ORANGE, GREEN, RED = "#e8e6e1", "#8a8780", "#4c9be8", "#f08a4b", "#3fbf8f", "#e5534b"
PANEL, CARD = "#1b1c1e", "#232427"
OPERATOR_KEYS = {int(k) for k in (QtCore.Qt.Key_W, QtCore.Qt.Key_A, QtCore.Qt.Key_S, QtCore.Qt.Key_D,
                                  QtCore.Qt.Key_R, QtCore.Qt.Key_F, QtCore.Qt.Key_Space, QtCore.Qt.Key_Shift)}

# the sequence as the strip shows it: (label, the capture stages it covers)
STEPS = [("Tare", ("tare",)), ("Reach", ("deploy", "ready", "reach")), ("Grip", ("grip", "settle", "await_lift")),
         ("Weigh", ("weigh",)), ("Decide", ()), ("Lift", ("lift",)), ("Fly", ("operator",))]
STAGE_TEXT = {
    "tare": "Tare: hovering alone, pulsing the thrusters to learn how strong they really are",
    "deploy": "Moving the arm over the boulder",
    "ready": "Over the boulder: press Grip",
    "reach": "Reaching down to the boulder",
    "grip": "Closing the claws",
    "settle": "Letting the grip settle",
    "await_lift": "The grip holds: press Lift",
    "weigh": "Weighing: one steady thrust; how fast it rises gives the mass",
    "lift": "Lifting 3 m, planned with the weighed mass",
    "operator": "Operator flying, through the safety filter",
    "stow": "Stowing", "done": "Done", "finished": "Run finished",
}


def _palette(app):
    app.setStyle("Fusion")
    p = QtGui.QPalette()
    for role, c in [(QtGui.QPalette.Window, PANEL), (QtGui.QPalette.Base, "#141517"), (QtGui.QPalette.Text, INK),
                    (QtGui.QPalette.WindowText, INK), (QtGui.QPalette.Button, "#2a2b2e"),
                    (QtGui.QPalette.ButtonText, INK), (QtGui.QPalette.Highlight, BLUE)]:
        p.setColor(role, QtGui.QColor(c))
    app.setPalette(p)


def _text_actor(x, y, size, color=INK, right=False, top=False, bold=False):
    """VTK text at a fixed place in the 3D view (normalized coordinates), on a dark translucent box."""
    a = vtkTextActor()
    a.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    a.SetPosition(x, y)
    p = a.GetTextProperty()
    p.SetFontSize(size)
    p.SetColor(*QtGui.QColor(color).getRgbF()[:3])
    p.SetBold(bold)
    p.SetBackgroundColor(0.0, 0.0, 0.0)
    p.SetBackgroundOpacity(0.5)
    p.SetFrame(False)
    if right:
        p.SetJustificationToRight()
    if top:
        p.SetVerticalJustificationToTop()
    a.PickableOff()
    return a


class PickupWindow(QtWidgets.QMainWindow):
    def __init__(self, belief="adaptive", scan_t=20.0, true_t=None, speed=60.0, seed=1, demo=False, record=None,
                 detailed=True, multi_samples=4):
        super().__init__()
        self.setWindowTitle("Bennu boulder pickup: weigh, then lift (Project 2)")
        self.rng = np.random.default_rng(seed)
        self.speed = speed
        self.keys = set()
        self.demo = demo
        self.writer = None
        self.record_path = record
        self.paused = False
        self.show_caption = True  # the stage caption in the 3D view (the presentation video draws its own)
        self._t_finished = None
        self._build_ui(belief, scan_t, true_t, detailed, multi_samples)
        # the operator keys reach the bus wherever the focus is (a spin box, the 3D view): an application-wide
        # filter takes them first
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.new_boulder()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        if record:
            self.start_recording(record)

    # ---------------------------------------------------------------------------------------------- UI
    def _build_ui(self, belief, scan_t, true_t, detailed, multi_samples=4):
        central = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # the sequence strip
        strip = QtWidgets.QHBoxLayout()
        strip.setSpacing(4)
        self.step_labels = []
        for i, (name, _) in enumerate(STEPS):
            lab = QtWidgets.QLabel(f"{i + 1}  {name}")
            lab.setAlignment(QtCore.Qt.AlignCenter)
            lab.setMinimumHeight(30)
            strip.addWidget(lab, 1)
            self.step_labels.append(lab)
            if i < len(STEPS) - 1:
                arrow = QtWidgets.QLabel("›")
                arrow.setStyleSheet(f"color: {DIM}; font-size: 18px;")
                strip.addWidget(arrow)
        outer.addLayout(strip)

        lay = QtWidgets.QHBoxLayout()
        outer.addLayout(lay, 1)
        self.view = QtInteractor(central, multi_samples=multi_samples)
        if not multi_samples:
            self.view.enable_anti_aliasing("fxaa")  # cheap smoothing where multisampling is off
        self.view.setFocusPolicy(QtCore.Qt.NoFocus)  # mouse still turns and zooms; keys stay with the window
        lay.addWidget(self.view.interactor, 3)
        self.scene = PickupScene(self.view, detailed=detailed)

        side_w = QtWidgets.QWidget()
        side_w.setMaximumWidth(620)
        side = QtWidgets.QVBoxLayout(side_w)
        side.setContentsMargins(4, 0, 0, 0)
        lay.addWidget(side_w, 2)

        # decision card
        self.card = QtWidgets.QFrame()
        self.card.setObjectName("card")
        cl = QtWidgets.QVBoxLayout(self.card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(2)
        self.card_title = QtWidgets.QLabel()
        self.card_line = QtWidgets.QLabel()
        self.card_line.setWordWrap(True)
        cl.addWidget(self.card_title)
        cl.addWidget(self.card_line)
        side.addWidget(self.card)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"font-size: 12px; color: {DIM};")
        side.addWidget(self.status)
        self.msg = QtWidgets.QLabel()
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet(f"font-size: 13px; color: {ORANGE}; font-weight: 600;")
        side.addWidget(self.msg)

        box = QtWidgets.QGroupBox("setup")
        box.setStyleSheet(f"QGroupBox {{ color: {DIM}; border: 1px solid #2e2f33; border-radius: 6px; "
                          f"margin-top: 8px; padding-top: 6px; }} QGroupBox::title {{ left: 8px; }}")
        form = QtWidgets.QGridLayout(box)
        form.setVerticalSpacing(3)
        self.belief = QtWidgets.QComboBox()
        for b in BELIEFS:
            self.belief.addItem(BELIEF_TEXT[b], b)
        self.belief.setCurrentIndex(BELIEFS.index(belief))
        self.scan = QtWidgets.QDoubleSpinBox(decimals=1, minimum=10.0, maximum=30.0, singleStep=0.5, value=scan_t,
                                             suffix=" t")
        self.true = QtWidgets.QDoubleSpinBox(decimals=1, minimum=8.0, maximum=36.0, singleStep=0.5, suffix=" t")
        self.true.setValue(true_t if true_t else scan_t)
        self.true_random = QtWidgets.QCheckBox("random (scan ± 15 %)")
        self.true_random.setChecked(true_t is None)
        self.reveal = QtWidgets.QCheckBox("show the true mass")
        self.reveal.setChecked(True)
        self.safety_box = QtWidgets.QCheckBox("safety filter")
        self.safety_box.setChecked(True)
        self.safety_box.toggled.connect(lambda on: setattr(self.cap, "use_safety", on))
        self.speed_box = QtWidgets.QComboBox()
        speeds = (10, 30, 60, 120, 300)
        for s in speeds:
            self.speed_box.addItem(f"× {s}", s)
        self.speed_box.setCurrentIndex(speeds.index(int(self.speed)) if int(self.speed) in speeds else 2)
        self.speed_box.currentIndexChanged.connect(lambda i: setattr(self, "speed", self.speed_box.itemData(i)))
        self.gfx = QtWidgets.QComboBox()
        self.gfx.addItem("detailed (Bennu terrain, lighting)", True)
        self.gfx.addItem("plain (MuJoCo shapes, fastest)", False)
        self.gfx.setCurrentIndex(0 if detailed else 1)
        self.gfx.currentIndexChanged.connect(self._graphics_changed)
        rows = [("mass belief", self.belief), ("scan says", self.scan), ("true mass", self.true),
                ("", self.true_random), ("", self.reveal), ("operator", self.safety_box), ("time", self.speed_box),
                ("graphics", self.gfx)]
        for r, (lab, w) in enumerate(rows):
            form.addWidget(QtWidgets.QLabel(lab), r, 0)
            form.addWidget(w, r, 1)
        side.addWidget(box)

        btns = QtWidgets.QGridLayout()
        self.b_new = QtWidgets.QPushButton("New boulder")
        self.b_grip = QtWidgets.QPushButton("Grip")
        self.b_lift = QtWidgets.QPushButton("Lift")
        self.b_stow = QtWidgets.QPushButton("Stow")
        self.b_pause = QtWidgets.QPushButton("Pause")
        self.b_rec = QtWidgets.QPushButton("Record")
        self.b_rec.setCheckable(True)
        self.b_view = QtWidgets.QPushButton("Reset view")
        for i, (b, f) in enumerate([(self.b_new, self.new_boulder), (self.b_grip, self.grip), (self.b_lift, self.lift),
                                    (self.b_stow, self.stow), (self.b_pause, self.toggle_pause),
                                    (self.b_rec, self.toggle_record), (self.b_view, self.reset_view)]):
            b.clicked.connect(f)
            b.setFocusPolicy(QtCore.Qt.NoFocus)  # keys stay with the window (operator)
            b.setMinimumHeight(28)
            btns.addWidget(b, i // 3, i % 3)
        side.addLayout(btns)
        self.keys_label = QtWidgets.QLabel()
        self.keys_label.setWordWrap(True)
        side.addWidget(self.keys_label)

        pg.setConfigOptions(antialias=True, background="#141517", foreground=DIM)
        self.plots = pg.GraphicsLayoutWidget()
        side.addWidget(self.plots, 1)
        key = (f"boulder mass (t): <span style='color:{BLUE}'>━ scan, then weighed ± 2σ</span> "
               f"<span style='color:{ORANGE}'>━ planned with</span> <span style='color:{INK}'>┅ true</span> "
               f"<span style='color:{RED}'>━ limit {M_LIMIT / 1e3:.0f} t</span>")
        self.p_mass = self.plots.addPlot(row=0, col=0, title=key)
        self.p_thr = self.plots.addPlot(row=1, col=0, title="thrust (1 = the thrusters' limit)")
        self.p_h = self.plots.addPlot(row=2, col=0, title="boulder clearance above the ground (m)")
        for p in (self.p_mass, self.p_thr, self.p_h):
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setLabel("bottom", "time (min)")
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            for ax in ("bottom", "left"):
                p.getAxis(ax).enableAutoSIPrefix(False)  # no "(x0.001)" while the time axis is short
        self.c_lo = self.p_mass.plot(pen=pg.mkPen(BLUE, width=1))
        self.c_hi = self.p_mass.plot(pen=pg.mkPen(BLUE, width=1))
        self.p_mass.addItem(pg.FillBetweenItem(self.c_lo, self.c_hi, brush=pg.mkBrush(76, 155, 232, 60)))
        self.c_m = self.p_mass.plot(pen=pg.mkPen(BLUE, width=2))
        self.c_plan = self.p_mass.plot(pen=pg.mkPen(ORANGE, width=1.5))
        self.c_true = pg.InfiniteLine(angle=0, pen=pg.mkPen(INK, width=1, style=QtCore.Qt.DashLine))
        self.c_lim = pg.InfiniteLine(pos=M_LIMIT / 1e3, angle=0, pen=pg.mkPen(RED, width=1.2))
        self.p_mass.addItem(self.c_true)
        self.p_mass.addItem(self.c_lim)
        self.c_thr = self.p_thr.plot(pen=pg.mkPen(ORANGE, width=1.5))
        self.p_thr.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen(RED, width=1)))
        self.c_h = self.p_h.plot(pen=pg.mkPen(GREEN, width=1.5))
        self.p_h.addItem(pg.InfiniteLine(pos=0.5, angle=0, pen=pg.mkPen(RED, width=1),
                                         label="keep-out 0.5 m", labelOpts={"color": RED, "position": 0.12}))
        for row, k in enumerate((3, 2, 2)):  # the mass plot (the decision) gets the most room
            self.plots.ci.layout.setRowStretchFactor(row, k)
        self.setCentralWidget(central)
        self.setStyleSheet(f"QFrame#card {{ background: {CARD}; border-radius: 8px; border: 1px solid #303135; }}")
        self.resize(1600, 960)

    def _graphics_changed(self, i):
        self.scene.set_detailed(bool(self.gfx.itemData(i)))
        self._add_overlays()
        self._update_scene()

    def _add_overlays(self):
        ren = self.view.renderer
        self.ov_stage = _text_actor(0.012, 0.985, 17, INK, top=True, bold=True)
        self.ov_info = _text_actor(0.988, 0.015, 15, INK, right=True)
        self.ov_time = _text_actor(0.012, 0.015, 12, DIM)
        for a in (self.ov_stage, self.ov_info, self.ov_time):
            ren.AddViewProp(a)

    # ---------------------------------------------------------------------------------------------- sim
    def new_boulder(self):
        scan = self.scan.value() * 1e3
        if self.true_random.isChecked():
            true = float(scan * (1 + 0.15 * self.rng.standard_normal()))
            self.true.setValue(true / 1e3)
        else:
            true = self.true.value() * 1e3
        belief = self.belief.currentData()
        dg = 1.5e-6 * self.rng.standard_normal(3)
        kappa = 0.02 * self.rng.standard_normal()
        self.cap = PickupCapture(M_SC, true, F_MAX, belief, scan, 0.15 * scan, dg=dg, kappa=kappa,
                                 noise_seed=int(self.rng.integers(1 << 30)), manual=True, operator=self.operator_cmd,
                                 safety=self.safety_box.isChecked())
        self.hist = dict(t=[], m=[], s=[], plan=[], thr=[], h=[])
        self.scene.build(self.cap)
        self._add_overlays()
        self._t_last_plot = -1e9
        self._t_finished = None
        self.demo_state = 0
        self._update_plots(force=True)

    def operator_cmd(self, t, state):
        k = self.keys
        q = QtCore.Qt
        v = 0.02 if int(q.Key_Shift) in k else 0.01
        cmd = np.zeros(3)
        cmd[1] += v * ((int(q.Key_W) in k) - (int(q.Key_S) in k))
        cmd[0] += v * ((int(q.Key_D) in k) - (int(q.Key_A) in k))
        cmd[2] += v * ((int(q.Key_R) in k) - (int(q.Key_F) in k))
        if self.demo:
            cmd = self._demo_operator(t)
        return cmd

    def grip(self):
        self.cap.request_grip()

    def lift(self):
        self.cap.request_lift()

    def stow(self):
        self.cap.request_stow()

    def reset_view(self):
        self.scene.reset_view(self.cap)
        self.view.render()

    def toggle_pause(self):
        self.paused = not self.paused
        self.b_pause.setText("Resume" if self.paused else "Pause")

    def eventFilter(self, obj, e):
        t = e.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and int(e.key()) in OPERATOR_KEYS \
                and self.isActiveWindow():
            k = int(e.key())
            if t == QtCore.QEvent.KeyPress:
                if k == int(QtCore.Qt.Key_Space):
                    self.keys.clear()
                else:
                    self.keys.add(k)
            elif not e.isAutoRepeat():
                self.keys.discard(k)
            return True  # not to the 3D view (wireframe, reset camera ...) nor a focused check box (Space)
        return super().eventFilter(obj, e)

    def changeEvent(self, e):
        if e.type() == QtCore.QEvent.ActivationChange and not self.isActiveWindow():
            self.keys.clear()  # a key held while the window lost focus never sends its release
        super().changeEvent(e)

    # ---------------------------------------------------------------------------------------------- scene
    def _lifted(self):
        c = self.cap
        return c.stage in ("lift", "operator") and getattr(c, "attached", False) and c.decision == "lift"

    def _update_scene(self):
        c = self.cap
        self.scene.update(c, F_MAX, lifted=self._lifted())
        self.scene.follow(c)
        self._update_overlays()
        self.view.render()

    def _update_overlays(self):
        c = self.cap
        self.ov_stage.SetInput(STAGE_TEXT.get(c.stage, c.stage) if self.show_caption else "")
        info = []
        if c.kf is not None:
            info.append(f"boulder {c.kf.m_boulder / 1e3:.2f} ± {c.kf.sigma_boulder / 1e3:.2f} t"
                        + (" (on the ground: weighing paused)" if getattr(c, "weigh_paused", False) else ""))
        if self._lifted() or c.stage == "operator":
            info.append(f"clearance {c.clearance()[0]:.2f} m")
        if c.stage == "operator":
            info.append(f"safety filter {'ON' if c.use_safety else 'OFF'}")
        self.ov_info.SetInput("\n".join(info))
        self.ov_info.SetVisibility(bool(info))
        self.ov_time.SetInput(f"t = {c.t / 60:.1f} min  ·  ×{int(self.speed)}")

    # ---------------------------------------------------------------------------------------------- loop
    def tick(self):
        c = self.cap
        if not self.paused and c.stage != "finished":
            sim_dt = self.speed * 0.033
            t_end = c.t + sim_dt
            wall0 = time.perf_counter()
            while c.t < t_end and c.stage != "finished" and time.perf_counter() - wall0 < 0.12:
                c.step()
            self._record_history()
        if self.demo:
            self._demo_buttons()
        self._update_scene()
        if c.t - self._t_last_plot > max(2.0, self.speed * 0.2):
            self._update_plots()
            self._t_last_plot = c.t
        self._update_status()
        if self.writer is not None:
            self._write_frame()
        if c.stage == "finished" and self._t_finished is None:
            self._t_finished = time.perf_counter()
            self._update_plots(force=True)
        if self.demo and self.record_path and self._t_finished is not None \
                and time.perf_counter() - self._t_finished > 5.0:
            self.close()  # a recorded demo ends 5 s after the result (an interactive one stays open)

    def _record_history(self):
        c = self.cap
        h = self.hist
        if h["t"] and c.t - h["t"][-1] < 1.0:
            return
        if c.kf is not None:  # weighed
            m, s = c.kf.m_boulder, c.kf.sigma_boulder
        else:  # what the scan says
            m, s = c.prior.m_boulder, c.prior.sigma_boulder
        h["t"].append(c.t)
        h["m"].append(m / 1e3)
        h["s"].append(s / 1e3)
        h["plan"].append(c.m_boulder_belief() / 1e3)
        h["thr"].append(float(np.linalg.norm(getattr(c, "_F_cmd", np.zeros(3)))) / F_MAX)
        h["h"].append(c.clearance()[0])

    def _update_plots(self, force=False):
        h = self.hist
        t_now = max(self.cap.t / 60, 0.5)
        for p in (self.p_mass, self.p_thr, self.p_h):
            p.setXRange(0, t_now * 1.02, padding=0)
        self.p_mass.setYRange(8, 32, padding=0)
        self.p_thr.setYRange(0, 1.1, padding=0)
        self.c_true.setVisible(self.reveal.isChecked())
        self.c_true.setPos(self.cap.m_boulder / 1e3)
        if not h["t"]:
            for c in (self.c_m, self.c_lo, self.c_hi, self.c_plan, self.c_thr, self.c_h):
                c.setData([], [])
            self.p_h.setYRange(0, 1.0, padding=0)
            return
        t = np.array(h["t"]) / 60
        m, s = np.array(h["m"]), np.array(h["s"])
        self.c_m.setData(t, m)
        self.c_lo.setData(t, m - 2 * s)
        self.c_hi.setData(t, m + 2 * s)
        self.c_plan.setData(t, h["plan"])
        self.c_thr.setData(t, h["thr"])
        self.c_h.setData(t, h["h"])
        self.p_h.setYRange(0, max(1.0, 1.1 * max(h["h"])), padding=0)

    # ---------------------------------------------------------------------------------------------- panel
    def _steps(self):
        """State of each step: done, now, todo, fail or skip."""
        c = self.cap
        st, dec = c.stage, c.decision
        weighs = c.belief == "adaptive"
        now = None
        for i, (_, stages) in enumerate(STEPS):
            if st in stages:
                now = i
        states = []
        failed_at = {"rejected": 4, "refused": 4, "grasp failed": 2}.get(dec)
        for i, (name, _) in enumerate(STEPS):
            if name == "Weigh" and not weighs:
                states.append("skip")
            elif failed_at is not None:
                states.append("fail" if i == failed_at else "done" if i < failed_at else "todo")
            elif name == "Decide":
                states.append("done" if dec == "lift" else "todo")
            elif now is not None:
                states.append("done" if i < now else "now" if i == now else "todo")
            elif st in ("stow", "done", "finished") and dec == "lift":
                states.append("done")
            else:
                states.append("todo")
        return states

    def _update_steps(self):
        styles = {
            "done": f"color: {GREEN}; background: #1f2a25; border-radius: 6px;",
            "now": f"color: white; background: {BLUE}; border-radius: 6px; font-weight: 700;",
            "todo": f"color: {DIM}; background: #202124; border-radius: 6px;",
            "fail": f"color: white; background: {RED}; border-radius: 6px; font-weight: 700;",
            "skip": f"color: #55534f; background: #1d1e20; border-radius: 6px;",
        }
        marks = {"done": "✓ ", "fail": "✗ ", "now": "", "todo": "", "skip": ""}
        for i, (lab, state) in enumerate(zip(self.step_labels, self._steps())):
            name = STEPS[i][0]
            text = f"{marks[state]}{i + 1}  {name}" + ("  (skipped)" if state == "skip" else "")
            if lab.text() != text:
                lab.setText(text)
            lab.setStyleSheet("font-size: 14px; padding: 4px 6px; " + styles[state])

    def _card(self):
        """(title, colour, line) of the mass decision."""
        c = self.cap
        lim = M_LIMIT / 1e3
        kf = c.kf
        dec = c.decision
        if dec == "grasp failed":
            return "GRASP FAILED", RED, c.message.replace("grasp failed: ", "")
        if dec == "rejected":
            m, s = kf.m_boulder / 1e3, kf.sigma_boulder / 1e3
            why = (f"over the {lim:.0f} t limit" if m - 3 * s > lim else
                   f"too close to the {lim:.0f} t limit to be sure")
            return "NOT LIFTED  ✗", RED, f"weighed {m:.2f} ± {s:.2f} t: {why}. The boulder stays down."
        if dec == "refused":
            return "REFUSED  ✗", RED, (f"{BELIEF_TEXT[c.belief]}: {c.decision_mass / 1e3:.1f} t, over the "
                                       f"{lim:.0f} t limit")
        if dec == "lift":
            if kf is not None:
                m, s = kf.m_boulder / 1e3, kf.sigma_boulder / 1e3
                paused = " (weighing paused: the boulder touches the ground)" if getattr(c, "weigh_paused", False) else ""
                return "LIFT  ✓", GREEN, (f"weighed {m:.2f} ± {s:.2f} t: under the {lim:.0f} t limit even "
                                          f"at +3σ{paused}")
            return "LIFT  ✓", GREEN, f"planned with the {BELIEF_TEXT[c.belief]}: {c.m_boulder_belief() / 1e3:.1f} t"
        if kf is not None:
            return "WEIGHING …", BLUE, (f"{kf.m_boulder / 1e3:.2f} ± {kf.sigma_boulder / 1e3:.2f} t so far "
                                        f"(lift limit {lim:.0f} t)")
        return "NOT WEIGHED YET", INK, (f"the scan says {c.prior.m_boulder / 1e3:.1f} ± "
                                        f"{c.prior.sigma_boulder / 1e3:.1f} t; lift limit {lim:.0f} t")

    def _update_status(self):
        c = self.cap
        title, color, line = self._card()
        self.card_title.setText(title)
        self.card_title.setStyleSheet(f"font-size: 24px; font-weight: 800; color: {color};")
        self.card_line.setText(line)
        self.card_line.setStyleSheet(f"font-size: 14px; color: {INK};")
        self._update_steps()
        true = f"{c.m_boulder / 1e3:.1f} t" if self.reveal.isChecked() else "hidden"
        lines = [f"{c.stage} · t = {c.t / 60:.1f} min · belief: {BELIEF_TEXT[c.belief]}",
                 f"scan {c.prior.m_boulder / 1e3:.1f} ± {c.prior.sigma_boulder / 1e3:.1f} t · true {true} · "
                 f"lift limit {M_LIMIT / 1e3:.1f} t (1.3x thrust margin)"]
        if c.stage == "operator":
            h = c.clearance()[0]
            lines.append(f"operator · safety filter {'ON' if c.use_safety else 'OFF'} · clearance {h:.2f} m")
            if np.max(np.abs(c.data.xpos[c.boulder_id][:2])) > 9.0:
                lines.append(f"<span style='color:{ORANGE}'>near the edge of the mapped site (10 m from the start): "
                             "the simulated ground ends there; fly back towards the start</span>")
        self.status.setText("<br>".join(lines))
        msg = c.message
        if self.demo and self._t_finished is not None and not self.record_path:
            msg = "Demo finished: press New boulder for another run, or close the window."
        self.msg.setText(msg)
        live = c.stage == "operator"
        held = "".join(chr(k) for k in sorted(self.keys) if k < 128 and chr(k).isalpha())
        head = "<b>You have the controls:</b> " if live else "Operator keys (only after a lift): "
        self.keys_label.setText(head + "W/S north/south · A/D west/east · R/F up/down · Space stop · "
                                "hold Shift ×2" + (f" · held: {held}" if live and held else ""))
        self.keys_label.setStyleSheet(f"color: {GREEN if live else DIM}; font-size: {13 if live else 11}px;")

    # ---------------------------------------------------------------------------------------------- demo / video
    DEMO_SPEED = {"tare": 400, "deploy": 150, "ready": 60, "reach": 90, "grip": 60, "settle": 60, "await_lift": 60,
                  "weigh": 40, "lift": 300, "operator": 150, "stow": 400, "done": 400}

    def _demo_buttons(self):
        c = self.cap
        if c.stage != "finished":
            self.speed = self.DEMO_SPEED.get(c.stage, 200)
        if c.stage == "ready":
            self.grip()
        elif c.stage == "await_lift":
            self.lift()
        elif c.stage == "operator" and c.t - c.stage_t0 > 900.0:
            self.stow()

    def _demo_operator(self, t):
        if t < 300.0:
            return np.array([0.0, 0.0, -0.02])
        if t < 600.0:
            return np.array([0.02, 0.0, -0.01])
        return np.array([0.0, 0.0, 0.03])

    def start_recording(self, path):
        import imageio.v2 as imageio

        self.writer = imageio.get_writer(path, fps=30, codec="libx264", quality=7, macro_block_size=8)
        self.b_rec.setChecked(True)

    def toggle_record(self):
        if self.writer is None:
            path = self.record_path or time.strftime("outs/pickup/pickup_%Y%m%d_%H%M%S.mp4")
            from pathlib import Path

            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.start_recording(path)
        else:
            self.writer.close()
            self.writer = None
            self.b_rec.setChecked(False)

    def grab_rgb(self):
        """The window as an RGB array (height and width cut to multiples of 8, for the video encoder)."""
        img = self.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB888)
        w, h = img.width() // 8 * 8, img.height() // 8 * 8
        arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3]
        return arr.reshape(img.height(), img.width(), 3)[:h, :w].copy()

    def _write_frame(self):
        self.writer.append_data(self.grab_rgb())

    def closeEvent(self, e):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.timer.stop()
        self.view.close()
        super().closeEvent(e)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--belief", default="adaptive", choices=BELIEFS)
    ap.add_argument("--scan", type=float, default=None, help="scan estimate (t); default 20 (the demo: 18)")
    ap.add_argument("--true", type=float, default=None,
                    help="true mass (t); default random, scan +- 15 %% (the demo: 17, light enough to lift)")
    ap.add_argument("--speed", type=float, default=60.0, help="simulated seconds per second")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--demo", action="store_true", help="press Grip / Lift and fly an aggressive operator")
    ap.add_argument("--record", default=None, help="record the window to this MP4 (a demo then closes at the end)")
    ap.add_argument("--plain", action="store_true", help="start with the plain graphics")
    args = ap.parse_args(argv)
    scan = args.scan if args.scan is not None else (18.0 if args.demo else 20.0)
    true = args.true if args.true is not None else (17.0 if args.demo and args.scan is None else None)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    _palette(app)
    w = PickupWindow(args.belief, scan, true, args.speed, args.seed, args.demo, args.record, detailed=not args.plain)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
