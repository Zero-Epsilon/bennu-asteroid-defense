"""Operator override with a safety filter (Project 2, innovation 2).

The operator flies the bus (keys give a velocity command, turned into a force F_op by the bus law) and presses
Grip and Lift. Every force command, the operator's or the autonomy's, passes through

    F = argmin ||F - F_op||^2   subject to   ||F|| <= F_max                      (thrusters)
                                             F_z >= F_lo                          (descent barrier, below)
                                             F_z <= F_hi                          (gating, below)

which is the projection of F_op onto a ball cut by a horizontal slab, solved in closed form
(`project_ball_slab`: the optimum is one of five KKT candidates).

Descent barrier. The proposal's barrier h' >= -k (h - h_min) bounds the descent RATE, but thrust changes the
acceleration, so h has relative degree 2 in F and a rate bound can demand more braking than the thrusters have
(on Bennu the spare acceleration at the upper mass bound is ~0.3 g = 2e-5 m/s^2: stopping 1 cm/s takes 4 minutes).
So the barrier used is the braking-distance form for a double integrator with bounded deceleration:

    B = h - h_min - max(0, -h')^2 / (2 a_brake),    a_brake = beta (F_max / m_up - |g|)

"the descent speed is one the thrusters can still stop before h_min, even if the boulder is as heavy as m + 2 sigma".
The thrust is held for a control step dt, so the filter enforces the discrete-time condition
B(x_{k+1}) >= (1 - alpha dt) B(x_k), which bounds the vertical acceleration from below in closed form
(`a_required`: a linear or a quadratic root), with h'' = theta F_z + g_z + b_z - 2 (w x v)_z, theta = k / m,
and theta is only known to lie in [theta_lo, theta_hi] (from the mass filter), so F_z is bounded for the worst
theta. With beta < 1 the bound is always reachable (feasible by construction), and as the mass filter converges
theta_lo rises, a_brake grows and the filter lets the operator descend faster: the two innovations meet here.

Gating. Lift is refused until the grip holds; once the boulder is held and until the mass filter has converged,
the vertical force is capped at the weighing maneuver's (`F_hi`): the operator can hold back the lift, not rush it.
"""

from dataclasses import dataclass

import numpy as np


def project_ball_slab(u0, r, lo=-np.inf, hi=np.inf):
    """argmin ||u - u0|| over {||u|| <= r, lo <= u_z <= hi} in closed form. Returns (u, feasible).

    The set is convex, so the minimizer is the best FEASIBLE point among the KKT candidates: u0 itself; u0 pulled
    onto the sphere; u0 clamped onto either plane; u0's horizontal direction on either circle where a plane cuts
    the sphere. If the slab misses the ball, the thrust limit wins (it is physical) and the point of the ball
    nearest the slab is returned with feasible=False."""
    u0 = np.asarray(u0, float)
    lo, hi = float(lo), float(hi)
    if lo > hi:
        lo = hi = lo  # the barrier (lo) wins over the gate (hi)
    tol = 1e-9 * max(r, 1.0)

    def ok(u):
        return np.linalg.norm(u) <= r + tol and lo - tol <= u[2] <= hi + tol

    if lo > r or hi < -r:
        z = r if lo > r else -r
        return np.array([0.0, 0.0, z]), False
    cands = [u0]
    n = np.linalg.norm(u0)
    if n > r:
        cands.append(u0 * (r / n))
    cands.append(np.array([u0[0], u0[1], np.clip(u0[2], lo, hi)]))
    hx = np.array([u0[0], u0[1]])
    nh = np.linalg.norm(hx)
    d = hx / nh if nh > 0 else np.array([1.0, 0.0])
    for z in (lo, hi):
        if np.isfinite(z) and abs(z) <= r:
            rho = np.sqrt(max(r * r - z * z, 0.0))
            cands.append(np.array([rho * d[0], rho * d[1], z]))
    feas = [c for c in cands if ok(c)]
    best = min(feas, key=lambda c: np.linalg.norm(c - u0))
    return best, True


@dataclass
class SafetyParams:
    F_max: float  # N, thruster limit (total)
    h_min: float = 0.0  # m, keep-out height for h (see SafetyFilter.filter)
    beta: float = 0.5  # fraction of the worst-case braking authority the barrier may plan on
    alpha: float = 1.0 / 60.0  # 1/s, barrier rate
    margin: float = 0.02  # fraction of |F| kept for the thrusters' execution error


class SafetyFilter:
    def __init__(self, p: SafetyParams):
        self.p = p

    def a_brake(self, theta_lo, g_z, L=1.0):
        """Braking acceleration of h the barrier plans on: a fraction of what the thrusters give at the upper
        mass bound, after gravity. On a slope h'' = n_raw . a with n_raw = (-grad T, 1), |n_raw| = L >= 1."""
        return self.p.beta * max(self.p.F_max * (1 - self.p.margin) * theta_lo * L + g_z, 0.0)  # g_z < 0

    def barrier(self, h, hdot, theta_lo, g_z, L=1.0):
        a = self.a_brake(theta_lo, g_z, L)
        brake = (max(0.0, -hdot) ** 2) / (2 * a) if a > 0 else (np.inf if hdot < 0 else 0.0)
        return h - self.p.h_min - brake

    def a_required(self, h, hdot, a_brake, dt):
        """Smallest vertical acceleration a, held for the control step dt, with B(x_{k+1}) >= (1 - alpha dt) B(x_k):
        the discrete-time barrier condition. (A continuous-time condition let one full-thrust push down through
        each time h' crossed 0, and those 0.1 s pushes walked the boulder 2 cm below h_min in an hour.)
        h1(a) = h + h' dt + a dt^2 / 2, v1(a) = h' + a dt; B1 = h1 - h_min - max(0, -v1)^2 / (2 a_brake).
        B1 increases with a, so the bound is a root: linear where v1 >= 0, quadratic where v1 < 0."""
        p = self.p
        if a_brake <= 0.0:
            return np.inf
        B0 = h - p.h_min - max(0.0, -hdot) ** 2 / (2 * a_brake)
        T = p.h_min + (1.0 - p.alpha * dt) * B0  # h1 - brake1 must reach this
        a0 = -hdot / dt  # the acceleration that just stops the descent within the step (v1 = 0)
        h1_at_a0 = h + hdot * dt + 0.5 * a0 * dt * dt
        if h1_at_a0 < T:  # even stopping is not enough: climb, B1 = h1 - h_min (linear)
            return max(a0, (T - h - hdot * dt) / (0.5 * dt * dt))
        # v1 < 0 region: f(a) = h + h' dt + a dt^2/2 - (h' + a dt)^2 / (2 a_brake) - T, increasing for a < a0
        A = -(dt * dt) / (2 * a_brake)
        Bq = 0.5 * dt * dt - hdot * dt / a_brake
        C = h + hdot * dt - hdot * hdot / (2 * a_brake) - T
        disc = Bq * Bq - 4 * A * C
        if disc < 0:  # f < 0 everywhere left of a0 cannot happen when f(a0) >= 0; guard rounding
            return a0
        r1, r2 = (-Bq + np.sqrt(disc)) / (2 * A), (-Bq - np.sqrt(disc)) / (2 * A)
        return min(min(r1, r2), a0)  # A < 0: the left root is where f turns positive

    def f_lo(self, h, hdot, theta_lo, theta_hi, accel_other_z, g_z, dt=0.1, L=1.0):
        """Lowest force along the barrier normal (n . F) meeting the barrier for every theta in [theta_lo, theta_hi].
        accel_other_z: the rest of h'' (n_raw . (gravity + estimated bias - Coriolis)), m/s^2; g_z = n_raw . g."""
        a = self.a_brake(theta_lo, g_z, L)
        if a <= 0.0:
            return np.inf  # no braking authority at the upper mass bound: only a climb is safe
        need = self.a_required(h, hdot, a, dt) - accel_other_z  # = theta n_raw . F = theta L (n . F)
        return need / (theta_lo * L) if need >= 0 else need / (theta_hi * L)

    def lateral_speed_limit(self, theta_lo, g_abs, reach):
        """Sideways speed whose stopping distance (planning on beta of the thrust left after hovering, at the upper
        mass bound) fits within `reach`, the radius over which the terrain envelope looks ahead. Above it, rough
        ground the envelope has not seen can arrive faster than the thrusters can climb."""
        a_lat = np.sqrt(max((self.p.F_max * (1 - self.p.margin) * theta_lo) ** 2 - g_abs**2, 0.0))
        return float(np.sqrt(2.0 * self.p.beta * a_lat * reach))

    def filter(self, F_op, h, hdot, theta_lo, theta_hi, accel_other_z, g_z, F_hi=np.inf, dt=0.1, slope=(0.0, 0.0),
               normal="vertical"):
        """Safe force closest to F_op. h, h': clearance of the boulder's lowest point above the terrain (envelope)
        and its rate.
        normal = "vertical" (the design): the barrier bounds F_z only; the caller puts the slope and curvature terms
        of h'' into accel_other_z (h'' = a_z - grad T . a_xy - v_xy' H v_xy) and limits the operator's sideways
        speed (`lateral_speed_limit`). normal = "terrain": the barrier acts along n_raw = (-slope, 1), so lateral
        thrust also brakes a sideways approach (accel_other_z, g_z then along n_raw). It was tried and dropped:
        the projection turned a "go down" command into a downhill slide that the thrusters could not stop.
        Closed form either way: rotate n to the z axis, project onto the ball cut by the slab, rotate back.
        Returns (F, info)."""
        r = self.p.F_max * (1 - self.p.margin)
        F_op = np.asarray(F_op, float)
        n_raw = np.array([-slope[0], -slope[1], 1.0])
        if np.isfinite(F_hi) or normal == "vertical":
            n_raw = np.array([0.0, 0.0, 1.0])
        L = float(np.linalg.norm(n_raw))
        n = n_raw / L
        lo = self.f_lo(h, hdot, theta_lo, theta_hi, accel_other_z, g_z, dt, L)
        saturated = lo > r
        if saturated:  # the barrier asks for more than the thrusters have (B < 0 by noise, h' -> 0): brake fully
            lo = r
        Rt = _frame_with_z(n)  # rows: e1, e2, n
        u, feasible = project_ball_slab(Rt @ F_op, r, lo, F_hi)
        F = Rt.T @ u
        info = {
            "changed": float(np.linalg.norm(F - F_op)),
            "raw_over_limit": bool(np.linalg.norm(F_op) > self.p.F_max),
            "barrier": self.barrier(h, hdot, theta_lo, g_z, L),
            "f_lo": lo, "f_hi": F_hi, "feasible": feasible, "barrier_saturated": saturated,
            "barrier_active": bool(np.isfinite(lo) and u[2] <= lo + 1e-9 * r),
            "gate_active": bool(np.isfinite(F_hi) and u[2] >= F_hi - 1e-9 * r),
        }
        return F, info


def _frame_with_z(n):
    """Rotation whose third row is the unit vector n (rows: an orthonormal basis e1, e2, n)."""
    n = np.asarray(n, float)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, n)
    e1 /= np.linalg.norm(e1)
    return np.vstack([e1, np.cross(n, e1), n])


class Gate:
    """When the operator's Lift is allowed, and the vertical force cap while the boulder is being weighed."""

    def __init__(self):
        self.lift_requested = False

    def request_lift(self, grip_holds):
        if not grip_holds:
            return False  # refused: the claws do not hold the boulder yet
        self.lift_requested = True
        return True

    @staticmethod
    def vertical_cap(attached, mass_converged, F_weigh):
        """While the boulder is held and not yet weighed, the operator may not command more than the weighing
        maneuver's thrust; afterwards (or before the grip) no cap."""
        return F_weigh if (attached and not mass_converged) else np.inf
