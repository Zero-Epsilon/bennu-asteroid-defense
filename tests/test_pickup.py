"""Project 2: the mass filter and the safety filter (no MuJoCo needed; ~30 s)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from core.pickup.mass_kf import MassKF, MassPrior, chi2_bounds
from core.pickup.pointmass import (G_SITE, M_SPACECRAFT, OMEGA_SITE, LiftBody, Truth, hold_lateral, tare_thrust_z,
                                   weighing_profile)
from core.pickup.safety import Gate, SafetyFilter, SafetyParams, project_ball_slab

G = float(np.linalg.norm(G_SITE))
PRIOR = MassPrior(20_000.0, 3_000.0, M_SPACECRAFT)
M_UP = PRIOR.m_total + 2 * PRIOR.sigma_boulder
F_MAX = 1.3 * M_UP * G


# ---------------------------------------------------------------------------------------------- mass filter
def test_discretization_is_exact():
    """The predict step (matrix exponential) equals a tight numerical integration of the same linear model."""
    kf = MassKF(PRIOR, G_SITE, OMEGA_SITE, np.zeros(3))
    x0 = kf.x.copy()
    x0[3:6] = [1e-3, -2e-3, 5e-4]
    x0[6], x0[7:10] = 0.97, [1e-6, -2e-6, 3e-6]
    F = np.array([0.3, -0.2, 2.5])
    Phi, u, _ = kf._discretize(F, 7.0)
    A, c, _ = kf._continuous(F)
    ref = solve_ivp(lambda t, x: A @ x + c, (0, 7.0), x0, rtol=1e-12, atol=1e-15).y[:, -1]
    assert np.allclose(Phi @ x0 + u, ref, rtol=1e-9, atol=1e-13)


def _weigh(seed, kf_factory, dg=np.zeros(3), kappa=0.0, T=150.0, dt=0.1):
    rng = np.random.default_rng(seed)
    m_b = PRIOR.m_boulder * (1 + 0.15 * rng.standard_normal())
    body = LiftBody(Truth(M_SPACECRAFT + m_b, dg=dg, kappa=kappa, seed=seed))
    kf = kf_factory(body)
    prof = weighing_profile("one", M_UP * G, F_MAX, T)
    t = 0.0
    while t < T - 1e-9:
        F = np.array([*hold_lateral(kf.x[0:3], kf.x[3:6], M_UP), prof(t)])
        body.step(F, dt)
        kf.predict(F, dt)
        kf.update(body.measure())
        t += dt
    return kf, M_SPACECRAFT + m_b


def test_mass_filter_consistent_when_model_exact():
    """Thrust and gravity exact: the filter's sigma matches its errors (average NEES inside the chi2 95 % band)
    and it reaches 3 % within the lift."""
    runs = 16
    nees, conv = [], []
    for s in range(runs):
        kf, m = _weigh(s, lambda b: MassKF(PRIOR, G_SITE, OMEGA_SITE, b.p, with_bias=False, sigma_k=0.0))
        nees.append(kf.nees_mass(m))
        conv.append(kf.converged(0.03))
    lo, hi = chi2_bounds(1, runs, p=0.99)
    assert lo < np.mean(nees) < hi
    assert all(conv)


def test_naive_filter_overconfident_with_gravity_error():
    """The proposal's filter as written: a 3 % gravity error biases the mass and the filter does not know it."""
    dg = np.array([0.0, 0.0, -0.03 * G])
    kf, m = _weigh(0, lambda b: MassKF(PRIOR, G_SITE, OMEGA_SITE, b.p, with_bias=False, sigma_k=0.0), dg=dg)
    assert abs(kf.m_total - m) > 4 * kf.sigma_total  # e.g. 494 kg off while claiming 94 kg (1-sigma)


def test_tare_recovers_thrust_scale_and_bias_then_weighs():
    """Bus alone, pulsed hover: thrust scale and gravity error found within 3 sigma; the weighing that starts
    from them is accurate and honest despite both errors."""
    dg, kappa = np.array([1e-6, -1.5e-6, 2e-6]), 0.025
    bus = LiftBody(Truth(M_SPACECRAFT, dg=dg, kappa=kappa, seed=11), p0=(0, 0, 3.0), on_ground=False)
    tk = MassKF.tare(M_SPACECRAFT, G_SITE, OMEGA_SITE, bus.p)
    t = 0.0
    while t < 360.0 - 1e-9:
        F = np.array([*hold_lateral(tk.x[0:3] - [0, 0, 3.0], tk.x[3:6], M_SPACECRAFT),
                      tare_thrust_z(t, 3.0 - tk.x[2], tk.x[5], M_SPACECRAFT, F_MAX)])
        bus.step(F, 0.1)
        tk.predict(F, 0.1)
        tk.update(bus.measure())
        t += 0.1
    assert abs(tk.k_est - (1 + kappa)) < 3 * tk.sigma_k_est
    sb = np.sqrt(np.diag(tk.P)[7:10])
    assert np.all(np.abs(tk.x[7:10] - dg) < 3 * sb)
    assert tk.sigma_k_est < 0.006
    kf, m = _weigh(3, lambda b: MassKF.from_tare(tk, PRIOR, b.p), dg=dg, kappa=kappa)
    assert abs(kf.m_total - m) < 3 * kf.sigma_total
    assert kf.relative_sigma() < 0.03


def test_from_tare_carries_correlation():
    """The weighing prior keeps the tare's k-b correlation (dropping it made sigma 2-3x too pessimistic)."""
    tk = MassKF.tare(M_SPACECRAFT, G_SITE, OMEGA_SITE, np.zeros(3))
    tk.P[tk.IK, 9] = tk.P[9, tk.IK] = -0.8 * np.sqrt(tk.P[tk.IK, tk.IK] * tk.P[9, 9])
    kf = MassKF.from_tare(tk, PRIOR, np.zeros(3))
    assert kf.P[6, 9] == pytest.approx(tk.P[tk.IK, 9])
    assert kf.P[kf.IK, 9] == pytest.approx(tk.P[tk.IK, 9])
    assert np.all(np.linalg.eigvalsh(kf.P) > -1e-18)


# ---------------------------------------------------------------------------------------------- safety filter
def test_projection_matches_numerical_optimum():
    rng = np.random.default_rng(1)
    for _ in range(300):
        r = rng.uniform(0.5, 3.0)
        u0 = rng.normal(0, 2.0, 3)
        lo = rng.uniform(-r, r) if rng.random() < 0.7 else -np.inf
        hi = rng.uniform(lo if np.isfinite(lo) else -r, r) if rng.random() < 0.5 else np.inf
        u, ok = project_ball_slab(u0, r, lo, hi)
        assert ok
        cons = [{"type": "ineq", "fun": lambda x: r * r - x @ x}]
        if np.isfinite(lo):
            cons.append({"type": "ineq", "fun": lambda x: x[2] - lo})
        if np.isfinite(hi):
            cons.append({"type": "ineq", "fun": lambda x: hi - x[2]})
        best = np.inf
        for start in (np.zeros(3), u):  # SLSQP from two starts; keep the better answer that is feasible
            res = minimize(lambda x: np.sum((x - u0) ** 2), start, constraints=cons, method="SLSQP",
                           options={"ftol": 1e-14, "maxiter": 500})
            if all(c["fun"](res.x) >= -1e-9 for c in cons):
                best = min(best, res.fun)
        assert np.sum((u - u0) ** 2) <= best * (1 + 1e-6) + 1e-9
        assert np.linalg.norm(u) <= r + 1e-9 and (not np.isfinite(lo) or u[2] >= lo - 1e-9)
        assert not np.isfinite(hi) or u[2] <= hi + 1e-9


def test_projection_leaves_safe_commands_alone():
    u0 = np.array([0.1, -0.2, 0.5])
    u, ok = project_ball_slab(u0, 2.0, 0.0, 1.0)
    assert ok and np.allclose(u, u0)


@pytest.mark.parametrize("m_rel", [-2.0, 0.0, 2.0])
def test_barrier_holds_against_a_pushing_operator(m_rel):
    """The operator pushes the held boulder down at full thrust from 2 m, already descending at 5 mm/s. For a true
    mass anywhere in m_hat +- 2 sigma, with thrust execution noise, the boulder stays above h_min = 0.5 m."""
    m_true = PRIOR.m_total + m_rel * PRIOR.sigma_boulder
    sf = SafetyFilter(SafetyParams(F_max=F_MAX, h_min=0.5))
    body = LiftBody(Truth(m_true, seed=4), p0=(0, 0, 0), on_ground=False, z_ground=0.0)
    body.p[2], body.v[2] = 2.0, -0.005
    th_lo, th_hi = 1 / M_UP, 1 / (PRIOR.m_total - 2 * PRIOR.sigma_boulder)
    h_min_seen, t, sat = np.inf, 0.0, 0
    while t < 3600.0:
        F_op = np.array([0.0, 0.0, -F_MAX])
        a_other = G_SITE[2] - 2 * np.cross(OMEGA_SITE, body.v)[2]
        F, info = sf.filter(F_op, body.p[2], body.v[2], th_lo, th_hi, a_other, G_SITE[2])
        assert info["feasible"]
        sat += info["barrier_saturated"]
        body.step(F, 0.1)
        h_min_seen = min(h_min_seen, body.p[2])
        t += 0.1
    assert h_min_seen > 0.5 - 0.01
    assert sat < 0.02 * 36000  # full braking only now and then, from thruster noise near h' = 0


def test_without_filter_the_same_operator_hits_the_ground():
    body = LiftBody(Truth(PRIOR.m_total, seed=4), p0=(0, 0, 0), on_ground=False, z_ground=0.0)
    body.p[2], body.v[2] = 2.0, -0.005
    for _ in range(36000):
        body.step(np.array([0.0, 0.0, -F_MAX]), 0.1)
        if body.on_ground:
            break
    assert body.on_ground


def test_gate():
    g = Gate()
    assert not g.request_lift(grip_holds=False)
    assert g.request_lift(grip_holds=True)
    assert Gate.vertical_cap(attached=True, mass_converged=False, F_weigh=2.0) == 2.0
    assert Gate.vertical_cap(attached=True, mass_converged=True, F_weigh=2.0) == np.inf
    assert Gate.vertical_cap(attached=False, mass_converged=False, F_weigh=2.0) == np.inf


def test_required_acceleration_is_the_barrier_boundary():
    """a_required meets B(x_{k+1}) = (1 - alpha dt) B(x_k) exactly (or stops the descent when that is the binding
    case); a little less acceleration breaks the condition."""
    sf = SafetyFilter(SafetyParams(F_max=F_MAX, h_min=0.5))
    rng = np.random.default_rng(2)
    a_b, dt = 1.0e-5, 0.1

    def B(h, v):
        return h - 0.5 - max(0.0, -v) ** 2 / (2 * a_b)

    for _ in range(500):
        h, v = rng.uniform(0.4, 3.0), rng.uniform(-0.01, 0.005)
        a = sf.a_required(h, v, a_b, dt)
        target = (1 - sf.p.alpha * dt) * B(h, v)

        def B1(acc):
            return B(h + v * dt + 0.5 * acc * dt * dt, v + acc * dt)

        assert B1(a) >= target - 1e-12
        eps = 1e-6 * max(abs(a), 1e-6)
        assert B1(a - eps) < target + 1e-12 or abs(a + v / dt) < 1e-6


def test_terrain_normal_barrier_brakes_a_sideways_push():
    """(The variant that was dropped, kept as a test of the rotated projection.) Terrain z = 0.36 x. The operator
    pushes the held boulder sideways uphill at full thrust, already moving at 7 mm/s toward the rising ground; the
    barrier along the terrain normal brakes sideways and the clearance stays above h_min."""
    s = 0.36
    sf = SafetyFilter(SafetyParams(F_max=F_MAX, h_min=0.5))
    body = LiftBody(Truth(PRIOR.m_total, seed=5), p0=(0, 0, 0), on_ground=False)
    body.p[:] = [-8.0, 0.0, 2.0 - 8.0 * s]
    body.v[:] = [0.007, 0.0, 0.0]
    th_lo, th_hi = 1 / M_UP, 1 / (PRIOR.m_total - 2 * PRIOR.sigma_boulder)
    n_raw = np.array([-s, 0.0, 1.0])
    worst, t = np.inf, 0.0
    while t < 3600.0:
        h = body.p[2] - s * body.p[0]
        hdot = body.v[2] - s * body.v[0]
        a_other = float(n_raw @ (G_SITE - 2 * np.cross(OMEGA_SITE, body.v)))
        F, info = sf.filter(np.array([F_MAX, 0.0, 0.0]), h, hdot, th_lo, th_hi, a_other, float(n_raw @ G_SITE),
                            slope=(s, 0.0), normal="terrain")
        body.step(F, 0.1)
        worst = min(worst, body.p[2] - s * body.p[0])
        t += 0.1
    assert worst > 0.5 - 0.01


def test_vertical_barrier_with_slope_terms_and_speed_limit_on_a_slope():
    """The design: terrain z = 0.36 x; the operator commands 2 cm/s uphill and down. Their sideways speed is cut to
    the stopping limit, the slope term enters h'', the barrier acts on F_z only: the clearance stays above h_min
    and the filter never adds sideways thrust of its own."""
    s = 0.36
    sf = SafetyFilter(SafetyParams(F_max=F_MAX, h_min=0.5))
    body = LiftBody(Truth(PRIOR.m_total, seed=6), p0=(0, 0, 0), on_ground=False)
    body.p[:] = [-6.0, 0.0, 2.5 - 6.0 * s]
    th_lo, th_hi = 1 / M_UP, 1 / (PRIOR.m_total - 2 * PRIOR.sigma_boulder)
    v_lim = sf.lateral_speed_limit(th_lo, G, reach=3.0)
    assert 0.005 < v_lim < 0.02
    m_hat, k_v = PRIOR.m_total, 2 * 2 * np.pi / 120
    worst, t = np.inf, 0.0
    while t < 1800.0:
        v_cmd = np.array([0.02, 0.0, -0.02])
        v_cmd[:2] *= min(1.0, v_lim / np.linalg.norm(v_cmd[:2]))
        F_op = m_hat * k_v * (v_cmd - body.v) - m_hat * G_SITE
        h, hdot = body.p[2] - s * body.p[0], body.v[2] - s * body.v[0]
        a_other = G_SITE[2] - 2 * np.cross(OMEGA_SITE, body.v)[2] - s * (F_op[0] / m_hat)
        F, info = sf.filter(F_op, h, hdot, th_lo, th_hi, a_other, G_SITE[2], slope=(s, 0.0))
        assert np.allclose(F[:2], F_op[:2]) or np.linalg.norm(F) > 0.97 * F_MAX  # sideways only shrunk by the limit
        body.step(F, 0.1)
        worst = min(worst, body.p[2] - s * body.p[0])
        t += 0.1
    assert worst > 0.5 - 0.01


def _weigh_lever(seed, use_lever, T=300.0, dt=0.1, tilt=np.radians(6.0), arm=6.0):
    """Weighing on the center of mass computed with the scan's boulder mass while the assembly tilts by `tilt`
    (the boulder hangs `arm` m below the rest): the measured point slides about the true center (see
    MassKF._lever_terms)."""
    rng = np.random.default_rng(seed)
    m_b = PRIOR.m_boulder * (1 + 0.15 * rng.standard_normal())
    M, W_hat = M_SPACECRAFT + m_b, PRIOR.m_total
    body = LiftBody(Truth(M, seed=seed))

    def lever(t):
        a = tilt * min(t / T, 1.0)
        return arm * np.array([0.0, np.sin(a), -np.cos(a)]), M_SPACECRAFT, W_hat

    def point(t):
        D, m_r, W = lever(t)
        return body.measure() + m_r * D * (1 / M - 1 / W)

    kf = MassKF(PRIOR, G_SITE, OMEGA_SITE, np.zeros(3), with_bias=False, sigma_k=0.0, sigma_p0=0.01)
    kf.start_at_point(point(0.0), None, lever(0.0))
    prof = weighing_profile("one", M_UP * G, F_MAX, T)
    t = 0.0
    while t < T - 1e-9:
        F = np.array([*hold_lateral(kf.x[0:3], kf.x[3:6], M_UP), prof(t)])
        body.step(F, dt)
        t += dt
        kf.predict(F, dt)
        kf.update(point(t), lever(t) if use_lever else None)
    return kf, M


def test_lever_of_the_measured_point_is_modeled():
    """The center of mass computed with the scan's mass slides about the true one when the assembly tilts. Read as
    a constant offset it biases the mass beyond the filter's sigma (MuJoCo: NEES 1.9); modeled, it is consistent."""
    runs = 12
    naive = [_weigh_lever(s, False) for s in range(runs)]
    model = [_weigh_lever(s, True) for s in range(runs)]
    nees_naive = np.mean([kf.nees_mass(m) for kf, m in naive])
    nees_model = np.mean([kf.nees_mass(m) for kf, m in model])
    lo, hi = chi2_bounds(1, runs, p=0.99)
    assert nees_naive > hi
    assert lo < nees_model < hi


def test_hold_mass_tracks_position_only():
    """While the boulder touches the ground the weighing holds the mass, thrust scale and bias (their gain rows are
    zero) but still tracks position and velocity; the covariance stays symmetric and positive."""
    kf, _ = _weigh(1, lambda b: MassKF(PRIOR, G_SITE, OMEGA_SITE, b.p))
    held = kf.x[6:].copy()
    p = kf.x[0:3].copy()
    for _ in range(50):  # the ground pushes: the measured point sits 5 cm above where free flight puts it
        kf.predict(np.array([0.0, 0.0, 2.0]), 0.1, sigma_extra=3e-4)
        kf.update(kf.x[0:3] + [0.0, 0.0, 0.05], hold_mass=True)
    assert kf.x[6] == held[0] and kf.x[kf.IK] == held[-1]  # s and k untouched
    assert np.allclose(kf.x[7:10], held[1:4] * np.exp(-5.0 / kf.tau_bias), rtol=1e-9)  # b: only its own decay
    assert kf.x[2] > p[2] + 0.02  # it followed the measurements
    assert np.allclose(kf.P, kf.P.T)
    assert np.all(np.linalg.eigvalsh(kf.P) > -1e-15)


def test_hover_first_cuts_the_correction_not_the_hover():
    """Stow after the operator's flight: when the thrusters cannot give hover + correction, the correction is cut
    (scaling the whole vector cut the hover too, and the boulder sank)."""
    from core.pickup.pickup import hover_first

    F_hover = np.array([0.0, 0.0, 2.0])
    F, sat = hover_first(F_hover, np.array([0.5, 0.0, 0.2]), 3.0)
    assert not sat and np.allclose(F, [0.5, 0.0, 2.2])  # fits: unchanged
    pull = np.array([-80.0, 10.0, 0.0])  # a sideways return, far over the limit
    F, sat = hover_first(F_hover, pull, 3.0)
    assert sat and np.isclose(np.linalg.norm(F), 3.0) and np.isclose(F[2], 2.0)  # at the limit, all the hover kept
    naive = (F_hover + pull) * 3.0 / np.linalg.norm(F_hover + pull)
    assert naive[2] < 0.1  # what the plain scaling gave: almost no hover, so it sank
    F, sat = hover_first(np.array([0.0, 0.0, 4.0]), np.array([1.0, 0.0, 0.0]), 3.0)  # cannot even hover
    assert sat and np.allclose(F, [0.0, 0.0, 3.0])
