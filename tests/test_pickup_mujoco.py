"""Project 2 in MuJoCo: model fidelity and the pieces of the pickup (~1 min)."""

import mujoco
import numpy as np
import pytest

from core.pickup.pickup import PickupCapture, quintic, quintic_eval
from core.proximity.capture import Capture

G = 7.33362e-5
F_MAX = 1.3 * 30_000.0 * G


def _system_momentum(c):
    m, d = c.model, c.data
    mujoco.mj_subtreeVel(m, d)
    return d.subtree_linvel[0] * m.body_subtreemass[0], d.subtree_angmom[0].copy()


def _momentum_drift(integrator, dt=0.01, T=60.0):
    c = Capture(10_000.0, 20_000.0, F_MAX, gravity=np.zeros(3), terrain=False, coriolis=False, dt=dt)
    c.model.opt.integrator = integrator
    c._bus_wrench = lambda p_ref, v_ref: (np.zeros(3), np.zeros(3))
    p0, L0 = _system_momentum(c)
    dp = dL = speed = 0.0
    while c.t < T:
        c.step()
        p, L = _system_momentum(c)
        dp, dL = max(dp, np.linalg.norm(p - p0)), max(dL, np.linalg.norm(L - L0))
        speed = max(speed, float(np.abs(c.data.qvel[c.arm_dof]).max()))
    scale = 200.0 * 3.0 * speed  # the arm's own momentum: ~ arm mass x reach x joint speed
    assert speed > 1e-3  # the arm really moved
    return dp / scale, dL / scale


def test_momentum_is_conserved_when_only_internal_forces_act():
    """Thrusters, gravity, Coriolis and terrain off; the arm swings out under computed torque (internal forces only).
    With RK4 the total linear and angular momentum stay constant to ~1e-11 of the arm's momentum: the model
    conserves them. The faster implicitfast integrator the simulations use drifts ~4e-5 in 60 s, first order in
    the step (it halves with dt)."""
    dp, dL = _momentum_drift(mujoco.mjtIntegrator.mjINT_RK4)
    assert dp < 1e-9 and dL < 1e-9
    a = _momentum_drift(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, dt=0.01)
    b = _momentum_drift(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, dt=0.005)
    assert a[0] < 1e-4 and 1.6 < a[0] / b[0] < 2.4


def test_quintic_continues_a_moving_lift():
    p0, v0, pf, T = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 2e-3]), np.array([0.0, 0.0, 4.0]), 900.0
    c = quintic(p0, v0, pf, T)
    for tau, p_exp, v_exp in [(0.0, p0, v0), (T, pf, np.zeros(3))]:
        p, v = quintic_eval(c, tau)
        assert np.allclose(p, p_exp, atol=1e-9) and np.allclose(v, v_exp, atol=1e-12)
    h = 1e-3  # zero acceleration at both ends (no jolt)
    for tau in (h, T - h):
        a = (quintic_eval(c, tau + h)[1] - quintic_eval(c, tau - h)[1]) / (2 * h)
        assert np.all(np.abs(a) < 1e-9)


@pytest.mark.parametrize("m_b", [14_000.0, 26_000.0, 30_000.0])
def test_boulder_starts_out_of_the_terrain(m_b):
    """Project 1 placed large boulders a few mm inside the terrain and MuJoCo launched them (10 cm/s at 30 t)."""
    c = PickupCapture(10_000.0, m_b, F_MAX, "oracle", m_b, 0.15 * m_b)
    b0 = c.data.xpos[c.boulder_id].copy()
    for _ in range(1000):
        c.step()
    assert np.linalg.norm(c.data.xpos[c.boulder_id] - b0) < 0.01
    assert np.linalg.norm(c.data.cvel[c.boulder_id][3:]) < 1e-3


def test_tare_in_mujoco_is_consistent_and_finds_the_thrust_scale():
    """Bus alone, 6-minute pulsed hover in MuJoCo with a hidden gravity error and thrust scale: the innovations are
    white with the right size (mean NIS ~ 3 for 3 axes) and the thrust scale is found within 3 sigma."""
    c = PickupCapture(10_000.0, 20_000.0, F_MAX, "adaptive", 20_000.0, 3_000.0, dg=(0.0, 0.0, -1.5e-6),
                      kappa=0.015, noise_seed=3)
    while c.stage == "tare":
        c.step()
    k = c.tare_kf
    assert 2.5 < np.mean(k.nis) < 3.5
    assert abs(k.k_est - 1.015) < 3 * k.sigma_k_est
    assert k.sigma_k_est < 0.01


def test_after_the_go_every_controller_uses_the_weighed_mass():
    """Regression: the bus law kept the worst-case mass through the lift when the go came before sigma < 3 %."""
    c = PickupCapture(10_000.0, 18_400.0, F_MAX, "adaptive", 20_000.0, 3_000.0, noise_seed=3)
    while c.stage != "lift" and c.t < 3000.0:
        c.step()
    assert c.decision == "lift"
    c.step()
    assert c.m_boulder_belief() == pytest.approx(c.kf.m_boulder)
    assert c.ctrl_model.body_mass[c.payload_id] == pytest.approx(c.kf.m_boulder, rel=0.05)
    assert abs(c.kf.m_boulder - 18_400.0) < 3 * c.kf.sigma_boulder
