"""Rigid-body lift model (no MuJoCo): the spacecraft + arm + gripped boulder as one body of mass m, lifted
off the terrain by the bus thrusters in Bennu's rotating site frame. Used to design the weighing maneuver,
to test the mass filter and the safety filter, and as a cross-check of the MuJoCo pickup.

Truth model (site frame):  m a = (1 + kappa) R_err F + m (g + dg) - 2 m w x v + N
    kappa   thrust-scale calibration error (constant; unobservable from mass, see mass_kf.py)
    R_err   execution error, re-drawn every control step: 1 % magnitude, 0.3 deg pointing (Project 1's values)
    dg      gravity-model error (constant)
    N       terrain support while the boulder rests on the ground (it lifts off once the net force is up)
Sensor: bus position, 1 cm per axis (1-sigma) at 10 Hz (laser ranging to the terrain, an assumption).
"""

from dataclasses import dataclass, field

import numpy as np

from core.constants import ASSET_DIR, BENNU

M_SPACECRAFT = 10_000.0  # kg, bus + arm (Project 1)


def site_gravity_spin():
    """Effective gravity and Bennu's spin in the Nightingale site frame (x east, y north, z up), as the MuJoCo
    capture uses them (core/proximity/capture.py: site_frame): g = R^T g_eff, w = R^T [0, 0, omega]."""
    d = np.load(ASSET_DIR / "tagsite.npz")
    R = d["R"]
    return R.T @ d["g_eff"], R.T @ np.array([0.0, 0.0, BENNU["omega"]])


G_SITE, OMEGA_SITE = site_gravity_spin()  # (0, 0, -7.334e-5) m/s^2; (0, 1.47e-4, 3.79e-4) rad/s


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4, 60 * s - 180 * s**2 + 120 * s**3


@dataclass
class Truth:
    m_total: float
    g: np.ndarray = field(default_factory=lambda: G_SITE.copy())
    omega: np.ndarray = field(default_factory=lambda: OMEGA_SITE.copy())
    dg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    kappa: float = 0.0
    thrust_mag_sigma: float = 0.01
    thrust_point_sigma: float = np.radians(0.3)
    sigma_pos: float = 0.01
    seed: int = 0


class LiftBody:
    """The gripped system, resting on the terrain at z = z0 until the net vertical force lifts it."""

    def __init__(self, truth: Truth, p0=(0.0, 0.0, 0.0), on_ground=True, z_ground=None):
        self.tr = truth
        self.rng = np.random.default_rng(truth.seed)
        self.p = np.array(p0, float)
        self.v = np.zeros(3)
        # resting on the terrain at the start height; a body created in the air (the bus alone) has no ground
        # unless one is given
        self.z_ground = (self.p[2] if on_ground else -np.inf) if z_ground is None else float(z_ground)
        self.on_ground = on_ground
        self.t = 0.0
        self.F_applied = np.zeros(3)

    def _execution_error(self, F):
        n = np.linalg.norm(F)
        if n == 0.0:
            return F
        mag = 1.0 + self.tr.thrust_mag_sigma * self.rng.standard_normal()
        axis = np.cross(F / n, self.rng.standard_normal(3))
        na = np.linalg.norm(axis)
        ang = self.tr.thrust_point_sigma * self.rng.standard_normal()
        if na > 0 and ang != 0:  # small rotation of F about a random axis perpendicular to it
            k = axis / na
            F = F * np.cos(ang) + np.cross(k, F) * np.sin(ang)
        return (1.0 + self.tr.kappa) * mag * F

    def step(self, F_cmd, dt):
        """Hold F_cmd for dt (exact for the constant part; Coriolis by a midpoint step)."""
        tr = self.tr
        F = self._execution_error(np.asarray(F_cmd, float))
        self.F_applied = F
        g = tr.g + tr.dg
        a = F / tr.m_total + g - 2.0 * np.cross(tr.omega, self.v)
        if self.on_ground:
            if a[2] <= 0.0:  # the terrain holds it (no sliding while the boulder sits: microspine + friction)
                self.t += dt
                return
            self.on_ground = False
        v_mid = self.v + 0.5 * dt * a
        a = F / tr.m_total + g - 2.0 * np.cross(tr.omega, v_mid)
        self.p = self.p + dt * self.v + 0.5 * dt * dt * a
        self.v = self.v + dt * a
        if self.p[2] < self.z_ground:  # touched down again: a hard stop (counted by the experiments)
            self.p[2] = self.z_ground
            self.v[:] = 0.0
            self.on_ground = True
        self.t += dt

    def measure(self):
        return self.p + self.tr.sigma_pos * self.rng.standard_normal(3)


def weighing_profile(kind, W_up, F_max, T):
    """Open-loop vertical thrust schedule F_z(t) for the weighing maneuver (lateral handled by feedback).
    W_up = weight at the upper mass bound (m_known + m_hat + 2 sigma) |g|, so every profile starts lifting off.
        "one"   one level: 1.15 W_up for T
        "two"   two levels: 1.0 W_up then F_max (excitation that separates mass from an acceleration bias)
    """
    if kind == "one":
        return lambda t: 1.15 * W_up
    if kind == "two":
        return lambda t: (1.0 * W_up) if t < T / 2 else F_max
    raise ValueError(kind)


def tare_thrust_z(t, z_err, vz, m_bus, F_max, period=120.0, w_hold=2 * np.pi / 300.0):
    """Vertical thrust of the tare (bus alone, before the reach): a pulsed hover plus a gentle height hold.
    Full thrust for a fraction W_bus / F_max of each period, then none (mean = the weight): thrust 0 and F_max give
    the widest spread of accelerations (-g to +3.7 g for a 10 t bus with a 20 t boulder's thrusters), which
    separates the thrust scale from an acceleration bias. The hold (300 s period) keeps the bus within ~15 cm;
    without it the bus wandered 2 m and the stowed arm hit a large boulder.
    z_err = z_ref - z (estimated), vz = estimated vertical speed."""
    g = 7.3336e-5 if not np.isfinite(G_SITE[2]) else abs(G_SITE[2])
    duty = m_bus * g / F_max
    pulse = F_max if (t % period) < duty * period else 0.0
    return pulse + m_bus * (w_hold**2 * z_err - 2.0 * w_hold * vz)


def hold_lateral(p, v, m_plan, wn=2 * np.pi / 120.0):
    """Lateral PD that keeps the bus over the site (Project 1's bus law, horizontal part)."""
    return m_plan * (-(wn**2) * p[:2] - 2.0 * wn * v[:2])
