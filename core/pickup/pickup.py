"""The boulder pickup in MuJoCo with a mass BELIEF in place of Project 1's true mass (Project 2, innovation 1).

Project 1's Capture gives its controllers the boulder's true mass in three places: the bus thrust (`_bus_wrench`),
the arm's merged-mass model (`ctrl_model`) and the lift timing. Here those three use a belief:

    oracle        the true mass (Project 1, a reference no real mission has)
    scan          the scan estimate m_hat (density unknown to +-15 %, 1-sigma)
    conservative  m_hat + 2 sigma (what Project 1's boulder choice assumes)
    adaptive      tare, then weigh: the bus alone flies a pulsed hover (known mass) before the reach; after the
                  grip a one-level weighing lift runs the mass filter (core/pickup/mass_kf.py) until the go / no-go
                  is clear at +-3 sigma, then the lift is re-planned with the weighed mass

Go / no-go. The thrusters are fixed (sized for a 20 t boulder). A boulder is lifted only if the thrust is at least
1.3 x the weight (Project 1's margin) for the mass the belief gives (adaptive: the weighed mass + 3 sigma). A belief
that says no stops before the lift ("refused"); adaptive can also refuse after weighing ("rejected").

Truth the controllers do not know: a gravity-model error dg (MuJoCo's gravity is g + dg), a thrust scale k and the
thrusters' execution noise (1 % magnitude, 0.3 deg pointing, re-drawn every 0.1 s control step). The bus thrust is
held for each control step, so the mass filter's zero-order-hold model is exact. Position ranging: 1 cm at 10 Hz.
"""

import numpy as np

from core.pickup.mass_kf import MassKF, MassPrior
from core.pickup.pointmass import tare_thrust_z
from core.pickup.safety import SafetyFilter, SafetyParams
from core.proximity.capture import FINGER_CLOSED, FINGER_OPEN, FINGERS, Capture

BELIEFS = ("oracle", "scan", "conservative", "adaptive")
LIFT_MARGIN = 1.3  # thrust >= 1.3 x weight (Project 1)
LIFT_HEIGHT = 3.0  # m
DECISION_K = 3.0  # go / no-go after weighing at +-3 sigma: the test looks at every measurement, so +-2 sigma (one look's
# 95 %) was crossed by chance (Experiment 1: a 17.7 t boulder rejected 24 s in, its estimate 2.5 sigma high)
DECISION_T_MIN = 20.0  # s of weighing before any decision
CONTACT_ACCEL = 3e-4  # m/s^2/sqrt(Hz): the ground's unknown push on the boulder, while it touches (weighing paused)


def quintic(p0, v0, pf, T):
    """Coefficients (per axis) of the quintic from (p0, v0, a0 = 0) to (pf, 0, 0) in time T. With v0 = 0 it is the
    min-jerk profile Project 1 uses; with v0 != 0 it continues a lift already under way without a jolt."""
    D = pf - p0
    return np.array([p0, v0, np.zeros_like(p0), (10 * D - 6 * v0 * T) / T**3, (-15 * D + 8 * v0 * T) / T**4,
                     (6 * D - 3 * v0 * T) / T**5])


def quintic_eval(c, tau):
    p = c[0] + tau * (c[1] + tau * (c[2] + tau * (c[3] + tau * (c[4] + tau * c[5]))))
    v = c[1] + tau * (2 * c[2] + tau * (3 * c[3] + tau * (4 * c[4] + tau * 5 * c[5])))
    return p, v


def hover_first(F_hover, F_pd, F_max):
    """F_hover + alpha F_pd with the largest alpha in [0, 1] that keeps |F| <= F_max (the hover alone, cut to F_max,
    if even it does not fit). Returns (F, saturated)."""
    F = F_hover + F_pd
    if np.linalg.norm(F) <= F_max:
        return F, False
    a2, ab, b2 = F_hover @ F_hover, F_hover @ F_pd, F_pd @ F_pd
    if a2 >= F_max**2 or b2 == 0.0:
        return F_hover * min(1.0, F_max / max(np.sqrt(a2), 1e-30)), True
    alpha = (-ab + np.sqrt(ab * ab - b2 * (a2 - F_max**2))) / b2  # |F_hover + alpha F_pd| = F_max
    return F_hover + float(np.clip(alpha, 0.0, 1.0)) * F_pd, True


class PickupCapture(Capture):
    def __init__(self, m_spacecraft, m_boulder, thrust_max, belief, m_hat, sigma_hat, dg=(0.0, 0.0, 0.0),
                 kappa=0.0, thrust_noise=0.01, point_noise_deg=0.3, sigma_pos=0.01, dt_ctrl=0.1, T_tare=360.0,
                 T_weigh_max=300.0, T_settle=15.0, measure="com", operator=None, safety=True, h_min=0.5,
                 T_operator=900.0, manual=False, noise_seed=0, **kw):
        if belief not in BELIEFS:
            raise ValueError(belief)
        super().__init__(m_spacecraft, m_boulder, thrust_max, **kw)
        self.belief = belief
        self.prior = MassPrior(float(m_hat), float(sigma_hat), float(m_spacecraft))
        self.g_model = self.gravity.copy()  # what the controllers and the filter use
        self.dg = np.asarray(dg, float)
        self.model.opt.gravity[:] = self.g_model + self.dg  # what the world does
        # A stiffer palm-boulder weld than Project 1's (time constant 0.02 s, two steps, instead of 0.2 s). MuJoCo
        # scales a constraint's softness by the light body it joins (the palm), so on a 19 t boulder the 0.2 s weld
        # kept stretching for ~20 s after the grip (48 mm; Project 1 counted it as "grip slip"). The weighing
        # assumes one rigid body; with 0.02 s the grip settles to 0.5 mm and then holds.
        import mujoco

        self.model.eq_solref[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "anchor")] = [0.02, 1.0]
        self.start_penetration = self._lift_out_of_terrain()
        self.kappa, self.thrust_noise = float(kappa), float(thrust_noise)
        self.point_noise = np.radians(point_noise_deg)
        self.sigma_pos = float(sigma_pos)
        self.measure = measure  # "com": center of mass from bus pose + joint angles + grasp; "bus": bus position
        self.rng = np.random.default_rng(noise_seed)
        self.n_ctrl = max(1, int(round(dt_ctrl / self.model.opt.timestep)))
        self.dt_ctrl = self.n_ctrl * self.model.opt.timestep
        self._k = 0
        self._F_cmd = np.zeros(3)
        self._T_cmd = np.zeros(3)
        self._F_true = np.zeros(3)
        self._sat = self._sat_now = False
        self.T_weigh_max = T_weigh_max
        self.T_settle = T_settle  # after the grip: hold still while the weld settles, then start weighing
        self.sat_by_stage = {}
        # operator override (innovation 2): after the lift, operator(t, state) -> velocity command (m/s)
        self.operator, self.use_safety, self.T_operator = operator, bool(safety), float(T_operator)
        self.safety = SafetyFilter(SafetyParams(F_max=float(thrust_max), h_min=float(h_min)))
        self.op = dict(steps=0, raw_over_limit=0, clipped=0, barrier_active=0, min_h=np.inf, ground_contact_s=0.0,
                       max_contact_speed=0.0, changed_N=0.0)
        self.z_grip = None
        self._terrain_map()
        # interactive use (app/pickup.py): hold before the reach until Grip, after the settle until Lift, and give the
        # bus to the operator after the lift until Stow
        self.manual = bool(manual)
        self.message = ""
        if self.manual:
            self.T_operator = np.inf
        self.g_abs = float(np.linalg.norm(self.g_model))
        # filters (adaptive only)
        self.tare_kf = None
        self.kf = None
        self.converged_t = None
        self.kf_log = []  # (t, m_boulder, sigma, nees)
        self.weigh_paused = False  # the boulder touches the ground: the weighing holds the mass
        self.stow_after_flight = False  # Stow pressed after the operator flew: stow where it is, hover first
        self._touched = False  # it touched at some physics step of this control interval (sliding contacts are short)
        # bookkeeping
        self.decision = None  # "lift" | "refused" | "rejected"
        self.decision_mass = None
        self.saturated_time = 0.0
        self.attach_t = None
        self.decide_t = None
        self.weighed = False  # the go / no-go has been made from the weighing
        self.lift_end_t = None
        self.lift_plan = None
        if belief == "adaptive":  # start with the tare: arm stowed, pulsed hover
            self._deploy_to = self.q_to.copy()
            self.stage = "tare"
            self.T_stage = float(T_tare)
            self.q_from = self.q_to = self.q_stow.copy()
            self.tare_kf = MassKF.tare(self.m_spacecraft, self.g_model, self.omega, self._measure(),
                                       sigma_pos=self.sigma_pos, thrust_noise=thrust_noise)

    def _lift_out_of_terrain(self, clearance=0.002):
        """Project 1 places the boulder by testing its hull's vertices against the terrain, but on a large boulder
        the terrain pokes up between vertices: from 20 t on it starts a few mm inside the ground and MuJoCo's
        contact launches it (4 cm/s at 23 t, 10 cm/s at 30 t; a 26 t boulder hit the stowed arm). Raise it until
        nothing penetrates; it then settles the last ~2 mm in a few seconds. Returns the initial penetration (m)."""
        import mujoco

        m, d = self.model, self.data
        bg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "boulder")
        tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        first, raised = None, 0.0
        for _ in range(50):
            mujoco.mj_forward(m, d)
            dists = [d.contact[j].dist for j in range(d.ncon) if {d.contact[j].geom1, d.contact[j].geom2} == {bg, tg}]
            worst = min(dists) if dists else 0.0
            first = worst if first is None else first
            if worst >= 0.0:
                break
            d.qpos[self.boulder_qadr + 2] += -worst + clearance
            raised += -worst + clearance
        d.qvel[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "boulder")]:][:6] = 0.0
        mujoco.mj_forward(m, d)
        self.boulder_top += raised
        return -min(first, 0.0)

    # ------------------------------------------------------------------ belief
    def m_boulder_belief(self):
        p = self.prior
        if self.belief == "oracle":
            return self.m_boulder
        if self.belief == "scan":
            return p.m_boulder
        if self.belief == "conservative" or self.kf is None or not self.weighed:
            return p.m_boulder + 2 * p.sigma_boulder  # adaptive before the go / no-go: worst case
        return self.kf.m_boulder  # (keyed to sigma < 3 % before, the bus kept the worst case when the go came first)

    def liftable(self, m_boulder):
        return self.thrust_max >= LIFT_MARGIN * (self.m_spacecraft + m_boulder) * self.g_abs

    def _set_ctrl_payload_mass(self, m_b):
        """The arm's merged-mass model carries the believed boulder mass (inertia scaled with it: same shape)."""
        import mujoco

        cm = self.ctrl_model
        pid = self.payload_id
        if not hasattr(self, "_payload_m0"):
            self._payload_m0 = float(cm.body_mass[pid])
            self._payload_I0 = cm.body_inertia[pid].copy()
        cm.body_mass[pid] = m_b
        cm.body_inertia[pid] = self._payload_I0 * (m_b / self._payload_m0)
        mujoco.mj_setConst(cm, self.cdata)

    # ------------------------------------------------------------------ sensing and actuation
    def _measure(self):
        """What navigation gives the filter. "com": the center of mass of spacecraft + arm (+ boulder once held),
        from the bus pose, the arm's joint angles and the grasp pose. The filter models one rigid body, and the
        boulder hangs ~5 m below the bus: a 0.5 deg wobble moves the bus ~3 cm about that center (weighing on the
        bus position: 9.5 % error, NEES 8.4; on this point: 1.8 %, NEES 0.3). The boulder enters with ONE fixed
        mass, the scan's m_hat: a mass error shifts the point by m_rest D (1/M - 1/W_hat), D the boulder's center
        minus the rest's. That offset turns with the assembly (it tilts a few degrees in the lift), so the filter
        models it: self.lever = (D, m_rest, W_hat) goes with each measurement (MassKF._lever_terms). (Using the
        controller's changing belief instead made the point jump when the belief changed.)"""
        d = self.data
        self.lever = None
        if self.measure == "bus":
            p = d.qpos[0:3]
        elif self.attached:
            import mujoco

            cm, cd = self.ctrl_model, self.cdata
            cd.qpos[:] = d.qpos[:cm.nq]
            mujoco.mj_kinematics(cm, cd)
            w = cm.body_mass[1:].copy()
            w[self.payload_id - 1] = self.prior.m_boulder
            X = cd.xipos[1:]
            p = (w[:, None] * X).sum(axis=0) / w.sum()
            rest = np.ones(len(w), bool)
            rest[self.payload_id - 1] = False
            m_rest = float(w[rest].sum())
            D = X[self.payload_id - 1] - (w[rest, None] * X[rest]).sum(axis=0) / m_rest
            self.lever = (D, m_rest, float(w.sum()))
        else:
            p = d.subtree_com[self.bus_id]  # spacecraft + arm: masses known
        return p + self.sigma_pos * self.rng.standard_normal(3)

    def _point_velocity(self):
        """Velocity of the measured point (center of mass with the scan's boulder mass) and dD/dt, from the bus's
        velocity and spin and the joint rates (the controller's model, as navigation would compute them)."""
        import mujoco

        cm, cd = self.ctrl_model, self.cdata
        cd.qpos[:] = self.data.qpos[:cm.nq]
        cd.qvel[:] = self.data.qvel[:cm.nv]
        mujoco.mj_kinematics(cm, cd)
        mujoco.mj_comPos(cm, cd)
        jp = np.zeros((3, cm.nv))
        V = np.zeros((cm.nbody - 1, 3))
        for body in range(1, cm.nbody):
            mujoco.mj_jacBodyCom(cm, cd, jp, None, body)
            V[body - 1] = jp @ cd.qvel
        w = cm.body_mass[1:].copy()
        w[self.payload_id - 1] = self.prior.m_boulder
        rest = np.ones(len(w), bool)
        rest[self.payload_id - 1] = False
        v_pt = (w[:, None] * V).sum(axis=0) / w.sum()
        D_rate = V[self.payload_id - 1] - (w[rest, None] * V[rest]).sum(axis=0) / w[rest].sum()
        return v_pt, D_rate

    def _execute(self, F):
        """Commanded thrust -> applied: scale error, 1 % magnitude and 0.3 deg pointing noise."""
        n = np.linalg.norm(F)
        if n == 0.0:
            return F.copy()
        mag = 1.0 + self.thrust_noise * self.rng.standard_normal()
        axis = np.cross(F / n, self.rng.standard_normal(3))
        na = np.linalg.norm(axis)
        ang = self.point_noise * self.rng.standard_normal()
        if na > 0:
            k = axis / na
            F = F * np.cos(ang) + np.cross(k, F) * np.sin(ang)
        return (1.0 + self.kappa) * mag * F

    def _bus_wrench(self, p_ref, v_ref):
        """Bus thrust with the BELIEVED mass (attitude torque as in Project 1)."""
        _, tau = super()._bus_wrench(p_ref, v_ref)
        d = self.data
        wn = 2 * np.pi / 120.0
        e, ed = p_ref - d.qpos[0:3], v_ref - d.qvel[0:3]
        if self.stage == "tare":  # bus alone: lateral hold, vertical pulsed hover (core/pickup/pointmass.py)
            m = self.m_spacecraft
            F = m * (wn**2 * e + 2 * wn * ed) - m * self.g_model
            F[2] = tare_thrust_z(self.t - self.stage_t0, e[2], -ed[2], m, self.thrust_max)
        elif self.stage == "weigh":  # settle, then one thrust level: 1.15 x the upper-bound weight (lifts off)
            m_up = self.m_spacecraft + self.prior.m_boulder + 2 * self.prior.sigma_boulder
            F = m_up * (wn**2 * e + 2 * wn * ed)
            F[2] = min(0.95 * self.thrust_max, 1.15 * m_up * self.g_abs)
        elif self.stage == "operator":
            return self._operator_wrench(tau)
        else:
            m_eff = self.m_spacecraft + (self.m_boulder_belief() if self.attached else 0.0)
            F_hover, F_pd = -m_eff * self.g_model, m_eff * (wn**2 * e + 2 * wn * ed)
            if self.stow_after_flight and self.stage in ("stow", "done", "finished") and self.attached:
                # holding the boulder up comes first: when the thrusters cannot give both, the correction is cut,
                # not the hover (scaling the whole vector sank it while the bus braked from the operator's flight).
                # Only after the operator: Project 1's stow at the lift's end point (Experiment 1) is unchanged.
                F, self._sat = hover_first(F_hover, F_pd, self.thrust_max)
                return F, tau
            F = F_pd + F_hover
        n = np.linalg.norm(F)
        if n > self.thrust_max:
            F *= self.thrust_max / n
            self._sat = True
        else:
            self._sat = False
        return F, tau

    def _terrain_map(self, r_env=3.0, smooth=1.0):
        """Navigation's terrain map (the shape model's heightfield, as MuJoCo's terrain) for the boulder's clearance,
        and the ENVELOPE the safety filter uses: every point raised to the highest ground within r_env (1 m), then
        smoothed. The real Nightingale terrain is rough: on the true map the filter only sees the local slope, so a
        rock a metre ahead appeared too late to climb over (2 cm clearance left in the sideways dash)."""
        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import gaussian_filter, maximum_filter

        from core.proximity.capture import _hfield

        g, Z = _hfield()
        dx = g[1] - g[0]
        k = int(np.ceil(r_env / dx))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        Zenv = gaussian_filter(maximum_filter(Z, footprint=(xx**2 + yy**2) <= k * k, mode="nearest"), smooth / dx)
        Zenv = np.maximum(Zenv, Z)
        self._tmap = RegularGridInterpolator((g, g), Z, bounds_error=False, fill_value=None)  # (y, x), as Project 1
        self._tenv = RegularGridInterpolator((g, g), Zenv, bounds_error=False, fill_value=None)
        self._tgrad_h = dx
        self._t_lim = (float(g[0]), float(g[-1]))
        self.r_env = r_env

    def terrain_height(self, x, y, envelope=False):
        """Ground height under (x, y). Beyond the map's edge (+-10 m, where MuJoCo's terrain ends too) the edge's
        height continues: extrapolating the edge's slope gave runaway heights there (a shadow projected past the
        edge reached -1e8 m and blanked the 3D view)."""
        f = self._tenv if envelope else self._tmap
        lo, hi = self._t_lim
        return f(np.column_stack([np.clip(np.atleast_1d(y), lo, hi), np.clip(np.atleast_1d(x), lo, hi)]))

    def clearance(self, with_slope=False, envelope=False, with_curvature=False):
        """Height of the boulder's lowest point above the terrain under it, and its rate (m, m/s): from the
        boulder's scanned shape at the grasp pose and the terrain map. The rate follows the lowest point:
        h' = v_z - grad(terrain) . v_xy (the slope matters: the operator's sideways dash crosses ~2 m of relief)."""
        d = self.data
        R = d.xmat[self.boulder_id].reshape(3, 3)
        V = d.xpos[self.boulder_id] + self.boulder_hull.vertices @ R.T
        T = lambda x, y: self.terrain_height(x, y, envelope)  # noqa: E731
        under = T(V[:, 0], V[:, 1])
        k = int(np.argmin(V[:, 2] - under))
        x, y = V[k, 0], V[k, 1]
        e = self._tgrad_h
        gx = (T(x + e, y)[0] - T(x - e, y)[0]) / (2 * e)
        gy = (T(x, y + e)[0] - T(x, y - e)[0]) / (2 * e)
        v = d.qvel[0:3]
        h, hdot = float(V[k, 2] - under[k]), float(v[2] - gx * v[0] - gy * v[1])
        if with_curvature:  # v_xy' H v_xy of the terrain under the lowest point (second differences)
            e2 = 2 * e
            Txx = (T(x + e2, y)[0] - 2 * T(x, y)[0] + T(x - e2, y)[0]) / e2**2
            Tyy = (T(x, y + e2)[0] - 2 * T(x, y)[0] + T(x, y - e2)[0]) / e2**2
            Txy = (T(x + e2, y + e2)[0] - T(x + e2, y - e2)[0] - T(x - e2, y + e2)[0] + T(x - e2, y - e2)[0]) / (4 * e2**2)
            curv = Txx * v[0] ** 2 + 2 * Txy * v[0] * v[1] + Tyy * v[1] ** 2
            return h, hdot, (float(gx), float(gy)), float(curv)
        return (h, hdot, (float(gx), float(gy))) if with_slope else (h, hdot)

    def mass_bounds(self):
        """[m_lo, m_up] of the total mass for the safety filter: the weighing's +-2 sigma once it has run,
        the scan's otherwise."""
        if self.kf is not None:
            return self.kf.lower_mass(), self.kf.upper_mass()
        p = self.prior
        return (self.m_spacecraft + max(p.m_boulder - 2 * p.sigma_boulder, 0.0),
                self.m_spacecraft + p.m_boulder + 2 * p.sigma_boulder)

    def _operator_wrench(self, tau):
        """The operator's velocity command -> the bus law's force F_op (believed mass) -> safety filter (or, with
        the filter off, the thrusters simply saturate)."""
        d = self.data
        v = d.qvel[0:3]
        h, hdot, slope, curv = self.clearance(with_slope=True, envelope=True, with_curvature=True)  # on the envelope
        state = dict(t=self.t - self.stage_t0, p=d.qpos[0:3].copy(), v=v.copy(), h=h)
        v_op = np.asarray(self.operator(state["t"], state), float)
        m_lo, m_up = self.mass_bounds()
        if self.use_safety:  # sideways speed the thrusters can stop within the envelope's look-ahead radius
            v_lim = self.safety.lateral_speed_limit(1.0 / m_up, self.g_abs, self.r_env)
            n_xy = np.linalg.norm(v_op[:2])
            if n_xy > v_lim:
                v_op[:2] *= v_lim / n_xy
        m_eff = self.m_spacecraft + self.m_boulder_belief()
        k_v = 2 * 2 * np.pi / 120.0
        F_op = m_eff * k_v * (v_op - v) - m_eff * self.g_model
        o = self.op
        o["steps"] += 1
        o["raw_over_limit"] += int(np.linalg.norm(F_op) > self.thrust_max)
        if self.use_safety:
            b = self.kf.x[7:10] if self.kf is not None else np.zeros(3)
            a_rest = self.g_model + b - 2 * np.cross(self.omega, v)  # acceleration other than thrust
            # h'' = a_z - grad T . a_xy - v' H v: the sideways part uses the operator's sideways thrust (the filter
            # leaves it alone unless the thrust limit cuts it)
            a_xy = a_rest[:2] + F_op[:2] / m_eff
            a_other = float(a_rest[2] - slope[0] * a_xy[0] - slope[1] * a_xy[1] - curv)
            F, info = self.safety.filter(F_op, h, hdot, 1.0 / m_up, 1.0 / m_lo, a_other, float(self.g_model[2]),
                                         dt=self.dt_ctrl, slope=slope, normal="vertical")
            o["barrier_active"] += int(info["barrier_active"])
            o["changed_N"] = max(o["changed_N"], info["changed"])
            self._sat = False
        else:
            F = F_op.copy()
            n = np.linalg.norm(F)
            self._sat = n > self.thrust_max
            if self._sat:
                F *= self.thrust_max / n
                o["clipped"] += 1
        return F, tau

    def _bus_reference(self):
        if self.stage == "lift" and self.lift_plan is not None:
            tau = min(self.t - self.stage_t0, self.T_stage)
            p, v = quintic_eval(self.lift_plan, tau)
            return p, (v if tau < self.T_stage else np.zeros(3))
        if self.stage == "weigh":
            return np.r_[self.bus_from[:2], self.data.qpos[2]], np.zeros(3)  # lateral hold; vertical open loop
        if self.stage in ("settle", "await_lift"):
            return self.data.qpos[0:3].copy(), np.zeros(3)  # only damp the velocity: stop where it is
        return super()._bus_reference()

    # ------------------------------------------------------------------ sequence
    def _plan_lift(self, m_b):
        """Quintic from the current state to the grip point + 3 m, its peak acceleration within half of what the
        thrusters give for mass m_b (Project 1's rule, which also keeps T >= 120 s)."""
        d = self.data
        a_avail = self.thrust_max / (self.m_spacecraft + m_b) - self.g_abs
        p0, v0 = d.qpos[0:3].copy(), d.qvel[0:3].copy()
        v0[:2] = 0.0
        remaining = max(self.bus_lift_to[2] - p0[2], 0.05)
        T = float(np.sqrt(5.77 * remaining / (0.5 * a_avail))) if a_avail > 0 else 1200.0
        T = max(T, 120.0 * remaining / LIFT_HEIGHT)
        self.lift_plan = quintic(np.r_[self.bus_from[:2], p0[2]], v0, self.bus_lift_to, T)
        self.T_stage = T
        self.stage_t0 = self.t

    # ------------------------------------------------------------------ interactive (operator buttons)
    def request_grip(self):
        if self.stage == "ready":
            self.stage = "deploy"  # Project 1's deploy -> reach transition starts the reach now
            self.T_stage = 0.0
            self.message = "reaching for the boulder"
            return True
        self.message = "Grip: the arm is not deployed over the boulder yet" if self.stage in ("tare", "deploy") else ""
        return False

    def request_lift(self):
        """The gate: Lift is refused until the claws hold the boulder (and the weld has settled)."""
        if self.stage == "await_lift":
            self.T_stage = 0.0
            self.message = "lift requested"
            return True
        self.message = ("Lift refused: the claws do not hold the boulder yet" if not self.attached else
                        "Lift: already under way" if self.stage in ("weigh", "lift", "operator") else
                        "Lift refused: the grip is still settling")
        return False

    def request_stow(self):
        if self.stage == "operator":
            self.message = "Stow: the arm folds with the boulder; the run ends"
            # Project 1's stow holds the bus at the lift's end point; after the operator has flown, that is metres
            # away, and the return saturated the thrusters and sank the boulder to the ground. Stow where it is.
            self.bus_lift_to = self.data.qpos[0:3].copy()
            self.stow_after_flight = True
            self.T_stage = 0.0
            self.operator = None  # next transition goes to Project 1's stow
            self.stage = "lift"
            return True
        return False

    def _next_stage(self):
        if self.manual and self.stage == "deploy" and self.T_stage > 0.0:
            self.stage = "ready"  # hold over the boulder until Grip
            self.stage_t0, self.T_stage = self.t, np.inf
            self.q_from = self.q_to.copy()  # the arm holds the pre-grasp pose
            self.message = "over the boulder: press Grip"
            return
        if self.stage == "ready":
            return
        if self.manual and self.stage == "settle":
            self.stage = "await_lift"
            self.stage_t0, self.T_stage = self.t, np.inf
            self.message = "grip holds: press Lift"
            return
        if self.stage == "await_lift":
            self.stage = "settle"  # continue as after the settle
        if self.stage == "tare":
            self.stage = "deploy"
            self.stage_t0 = self.t
            # aim at the boulder as it is now: it creeps down the slope (~0.3 mm/s), and a deploy aimed where it
            # was 6 minutes ago left the palm ~7 cm off; the reach then clipped its edge and pushed the bus away
            self._deploy_to = self._ik_pregrasp(0.8)
            self.q_from, self.q_to = self.q_stow.copy(), self._deploy_to
            self.T_stage = 90.0
            self.bus_ref = self.bus_ref0.copy()  # back to the hover point the reach was planned from
            return
        if self.stage in ("reach", "grip") and np.linalg.norm(self.data.qpos[0:3] - self.bus_ref0) > 2.0:
            self._grasp_failed("the reach pushed the bus %.1f m off its hover point" %
                               np.linalg.norm(self.data.qpos[0:3] - self.bus_ref0))
            return
        if self.stage == "grip" and not self._palm_contact() and self.reach_depth >= 0.4:
            # Project 1 attaches after its last retry even without contact; the weld then yanked the boulder to a
            # palm metres away and the simulation blew up (Experiment 2, boulder 9). Abort instead.
            self._grasp_failed("no contact after %d reaches" % (self.retries + 1))
            return
        if self.stage == "grip":
            before = self.stage
            super()._next_stage()  # attaches (or reaches again) and plans Project 1's lift with the true mass
            if self.stage != "lift" or before != "grip":
                return
            self.attach_t = self.t
            self.z_grip = float(self.data.qpos[2])
            self._set_ctrl_payload_mass(self.m_boulder_belief())
            # every belief: hold still while the weld settles. The palm's push lifts the bus (~1 cm/s at the
            # grip) and the weld then drags it to the boulder's speed; Project 1 planned the lift at the grip
            # instant from the bus's speed, and its bus fell 78 cm behind with the thrust saturated.
            self.stage = "settle"
            self.T_stage = self.T_settle
            return
        if self.stage == "settle":
            self.stage_t0 = self.t
            if self.belief == "adaptive":
                self.stage = "weigh"
                self.T_stage = self.T_weigh_max
                z = self._measure()
                # navigation's velocity of the same point (bus velocity and spin, joint rates), not the bus's: the
                # assembly may still swing after the settle, and the bus then moves mm/s about the center of mass
                v_pt, D_rate = self._point_velocity()
                v0 = v_pt + 1e-4 * self.rng.standard_normal(3)
                self.kf = MassKF.from_tare(self.tare_kf, self.prior, z, v0, sigma_v0=1e-3, lever=self.lever,
                                           lever_rate=D_rate)
                self.weigh_t0 = self.t
                self.message = "weighing: one steady thrust, watching how fast the bus and boulder rise"
                return
            m_b = self.m_boulder_belief()
            self.decision_mass = m_b
            if not self.liftable(m_b):
                self.decision = "refused"
                self.message = (f"refused: planned with {m_b / 1e3:.1f} t, over the {self._limit_t():.1f} t limit; "
                                "not lifted. Press New boulder")
                self._end()
                return
            self.decision = "lift"
            self.message = f"lifting with the {self.belief} mass, {m_b / 1e3:.1f} t"
            self.stage = "lift"
            self._plan_lift(m_b)
            return
        if self.stage == "weigh":  # time is up without convergence: decide on what is known
            self._decide_after_weighing()
            return
        if self.stage == "lift":
            self.lift_end_t = self.t
            if self.operator is not None:  # the operator takes the bus, the boulder 3 m up
                self.message = "lifted 3 m: fly with W/S, A/D, R/F (Space stops); Stow ends the run"
                self.stage = "operator"
                self.stage_t0 = self.t
                self.T_stage = self.T_operator
                self.q_from = self.q_to = self.data.qpos[self.arm_qpos].copy()
                return
        if self.stage == "operator":
            self.message = "operator time is up: run finished"
            self._end()
            return
        super()._next_stage()

    def _grasp_failed(self, why):
        self.decision = "grasp failed"
        self.message = "grasp failed: " + why
        self._end()

    def _decide_after_weighing(self):
        """Lift if m + 3 sigma has the margin; otherwise (clearly too heavy, or still unclear when the weighing
        time is up) reject: the safe answer."""
        kf = self.kf
        self.decide_t = self.t
        self.weighed = True
        self.kf_at_decision = (kf.m_boulder, kf.sigma_boulder, kf.nees_mass(self.m_spacecraft + self.m_boulder))
        m_up = kf.upper_mass(DECISION_K) - self.m_spacecraft
        self.decision_mass = m_up
        weighed = f"weighed {kf.m_boulder / 1e3:.2f} ± {kf.sigma_boulder / 1e3:.2f} t"
        if not self.liftable(m_up):
            self.decision = "rejected"
            low = kf.lower_mass(DECISION_K) - self.m_spacecraft
            why = ("too heavy" if not self.liftable(low) else "too close to the limit to be sure")
            self.message = (f"not lifted, {why}: {weighed}, limit {self._limit_t():.1f} t. "
                            "Press New boulder (untick random, set the true mass under the limit, to fly one)")
            self._end()
            return
        self.decision = "lift"
        self.message = f"safe to lift: {weighed}, limit {self._limit_t():.1f} t; lifting 3 m"
        self._set_ctrl_payload_mass(kf.m_boulder)
        self.stage = "lift"
        self._plan_lift(kf.m_boulder)

    def _limit_t(self):
        """Heaviest liftable boulder (t) with the thrust margin."""
        return (self.thrust_max / (LIFT_MARGIN * self.g_abs) - self.m_spacecraft) / 1e3

    def _end(self):
        self._finish()
        self.result["decision"] = self.decision

    # ------------------------------------------------------------------ stepping
    def step(self):
        import mujoco

        m, d = self.model, self.data
        if self.t - self.stage_t0 >= self.T_stage and self.stage != "finished":
            self._next_stage()
            if self.stage == "finished":
                return np.zeros(4), np.zeros(4), np.zeros(3)
        q_d, qd_d, qdd_d = self._arm_reference()
        tau = self._computed_torque(q_d, qd_d, qdd_d)
        if self._k == 0:  # bus control at 10 Hz; the thrust is held until the next update
            p_ref, v_ref = self._bus_reference()
            self._F_cmd, self._T_cmd = self._bus_wrench(p_ref, v_ref)
            self._F_true = self._execute(self._F_cmd)
            self._sat_now = self._sat
        self._coriolis()
        d.xfrc_applied[self.bus_id, :3] += self._F_true
        d.xfrc_applied[self.bus_id, 3:] += self._T_cmd
        d.ctrl[:4] = tau
        if self.stage in ("grip", "settle", "await_lift", "weigh", "lift", "operator", "stow", "done", "finished"):
            s = min(1.0, (self.t - self.stage_t0) / 30.0) if self.stage == "grip" else 1.0
            self.fingers = FINGER_OPEN + (FINGER_CLOSED - FINGER_OPEN) * s
        d.ctrl[4:4 + FINGERS] = self.fingers
        d.ctrl[4 + FINGERS:] = self.grip
        mujoco.mj_step(m, d)
        self.t += m.opt.timestep
        on_ground = None
        if self.kf is not None and self.stage in ("weigh", "lift", "operator"):
            on_ground = self._boulder_on_ground()
            self._touched |= on_ground
        self._k = (self._k + 1) % self.n_ctrl
        if self._k == 0:
            self._estimate()
        self.peak_tau = max(self.peak_tau, float(np.abs(tau).max()))
        if self.stage in ("deploy", "stow"):
            self.peak_track = max(self.peak_track, float(np.abs(q_d - d.qpos[self.arm_qpos]).max()))
        self.force_used += np.linalg.norm(self._F_cmd) * m.opt.timestep
        if self.stage == "operator":
            o = self.op
            o["min_h"] = min(o["min_h"], self.clearance()[0])
            if on_ground if on_ground is not None else self._boulder_on_ground():
                o["ground_contact_s"] += m.opt.timestep
                o["max_contact_speed"] = max(o["max_contact_speed"], float(np.linalg.norm(d.cvel[self.boulder_id][3:])))
        if self.attached and self._sat_now:
            self.saturated_time += m.opt.timestep
            self.sat_by_stage[self.stage] = self.sat_by_stage.get(self.stage, 0.0) + m.opt.timestep
        self._F = self._F_cmd
        return q_d, tau, self._F_cmd

    def _boulder_on_ground(self):
        import mujoco

        m, d = self.model, self.data
        if not hasattr(self, "_bt_geoms"):
            self._bt_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "boulder"),
                              mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")}
        return any({d.contact[j].geom1, d.contact[j].geom2} == self._bt_geoms for j in range(d.ncon))

    def _estimate(self):
        """End of a control step: propagate the active filter with the thrust that was held, then update it."""
        if self.stage == "tare" and self.tare_kf is not None:
            self.tare_kf.predict(self._F_cmd, self.dt_ctrl)
            self.tare_kf.update(self._measure())
        elif self.kf is not None and self.stage in ("weigh", "lift", "operator"):
            kf = self.kf
            # the weighing pauses while the boulder touches the ground (the arm's wrist load shows the ground
            # reaction): position and velocity are still tracked, through an unknown push, but the mass, thrust
            # scale and bias are held. Weighing through minutes of a boulder pressed into the ground (the operator
            # without the safety filter) took the mass to -5 t.
            self.weigh_paused = self._touched or self._boulder_on_ground()
            self._touched = False
            kf.predict(self._F_cmd, self.dt_ctrl, sigma_extra=CONTACT_ACCEL if self.weigh_paused else 0.0)
            z = self._measure()
            kf.update(z, self.lever, hold_mass=self.weigh_paused)
            self.kf_log.append((self.t, kf.m_boulder, kf.sigma_boulder, kf.nees_mass(self.m_spacecraft + self.m_boulder)))
            if self.stage == "weigh":
                if self.converged_t is None and kf.converged(0.03):
                    self.converged_t = self.t  # sigma < 3 %: the proposal's switch point (reported)
                # go / no-go as a sequential test: lift once even m + 3 sigma has the 1.3x margin, reject once even
                # m - 3 sigma lacks it, otherwise keep weighing (a decision at sigma < 3 % rejected a 19 t boulder
                # that the 20 t limit allows, because its + 2 sigma bound was 20.5 t)
                m_up = kf.upper_mass(DECISION_K) - self.m_spacecraft
                m_lo = kf.lower_mass(DECISION_K) - self.m_spacecraft
                if (self.t - self.weigh_t0 >= DECISION_T_MIN and not self.weigh_paused
                        and (self.liftable(m_up) or not self.liftable(m_lo))):
                    self._decide_after_weighing()

    def summary(self):
        """Per-run numbers for the experiments."""
        r = dict(self.result or {})
        r.update(belief=self.belief, decision=self.decision, m_true=self.m_boulder, m_hat=self.prior.m_boulder,
                 decision_mass=self.decision_mass, truly_liftable=self.liftable(self.m_boulder),
                 saturated_s=self.saturated_time, sat_by_stage=dict(self.sat_by_stage),
                 lift_s=(self.lift_end_t - self.attach_t) if (self.lift_end_t and self.attach_t) else None)
        if self.kf is not None:
            k = self.kf
            r.update(kf_m=k.m_boulder, kf_sigma=k.sigma_boulder, kf_err=(k.m_boulder - self.m_boulder) / self.m_boulder,
                     kf_nees=k.nees_mass(self.m_spacecraft + self.m_boulder),
                     weigh_s=(self.converged_t - self.weigh_t0) if self.converged_t else None,
                     decide_s=(self.decide_t - self.weigh_t0) if self.decide_t else None,
                     kf_m_decision=(self.kf_at_decision[0] if getattr(self, "kf_at_decision", None) else None),
                     kf_sigma_decision=(self.kf_at_decision[1] if getattr(self, "kf_at_decision", None) else None),
                     kf_nees_decision=(self.kf_at_decision[2] if getattr(self, "kf_at_decision", None) else None),
                     kf_rejected=k.rejected)
        if self.operator is not None:
            r["operator"] = dict(self.op, safety=self.use_safety)
        if self.tare_kf is not None:
            r.update(tare_k_err=self.tare_kf.k_est - (1 + self.kappa), tare_sigma_k=self.tare_kf.sigma_k_est)
        return r
