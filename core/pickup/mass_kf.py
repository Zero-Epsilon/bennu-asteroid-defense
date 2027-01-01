"""Weighing the boulder in closed loop: a Kalman filter on the commanded thrust and the measured bus position.

Once the claws hold the boulder, the spacecraft, the arm (held stiff) and the boulder move as one rigid body of
unknown total mass m. In the site frame (rotating with Bennu) its center obeys

    p' = v
    v' = s F / m_ref + g + b - 2 w x v        s = k m_ref / m   (the thrust-to-mass ratio, scaled to ~1)
    s' = 0,  k' = 0                            k = 1 + kappa     (the thrusters' true/commanded scale)
    b' = -b / tau + noise                      unmodeled acceleration: gravity-model error, plume/contact forces
                                               (first-order Gauss-Markov, as in Project 1's navigation filter)

F is the commanded thrust (known), g the effective gravity (polyhedron + centrifugal), w Bennu's spin, m_ref the
prior total mass. For a known F the model is LINEAR in x = [p, v, s, b, k] (F only enters the matrix), so the
Kalman filter is the exact Bayesian filter for it (lecture: the Kalman filter is the Bayes filter of a
linear-Gaussian model). Each predict step uses the exact zero-order-hold transition over the step (matrix
exponential; Van Loan for the process noise). The mass is read out at the end, m = m_ref k / s, with the delta
method on the joint covariance of (s, k).

What is observable. The motion depends on s only: the mass is known only as well as the thrust scale k, and a
constant thrust gives one acceleration for the two unknowns s and b. Hence:

Tare, then weigh. Before the reach, the bus ALONE (known mass m_sc, from propellant accounting) flies a short
pulsed hover. Then s = k exactly (the prior makes them one quantity), so the filter learns the thrust scale k and
the site's unmodeled acceleration b, with their correlation. The bus alone has ~4.7x its weight in thrust, so the
pulses separate them well. The weighing filter then starts from that posterior (`MassKF.from_tare`), like zeroing
a scale before putting the load on it, and the correlation of k and b is carried over in the covariance.

Measurement. Navigation gives the center of mass computed with the scan's boulder mass; its offset from the true
center depends on the mass and turns with the assembly, so the update models it (`_lever_terms`), linearized in (s, k):
an extended Kalman update on top of the exact linear prediction. While the boulder touches the ground the update can
hold the mass states (`hold_mass`): the ground's push is not in the model.

Scaling: 1/m is ~3e-5 1/kg, so the filter carries s ~ 1 instead.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

IP, IV, IS = slice(0, 3), slice(3, 6), 6  # state layout; then b (3, optional), then k (last)


def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


@dataclass
class MassPrior:
    """What the scan says before the grip: boulder mass and its 1-sigma (density unknown to +-15 %)."""
    m_boulder: float  # kg, scan estimate
    sigma_boulder: float  # kg, 1-sigma
    m_known: float  # kg, spacecraft + arm (known)

    @property
    def m_total(self):
        return self.m_known + self.m_boulder


class MassKF:
    """x = [p (3), v (3), s, b (3, if with_bias), k]."""

    def __init__(self, prior: MassPrior, g, omega, p0, v0=None, sigma_p0=0.01, sigma_v0=1e-4,
                 sigma_pos=0.01, thrust_noise=0.01, sigma_accel=2e-8, with_bias=True, sigma_bias=1.5e-6,
                 tau_bias=1e5, k0=1.0, sigma_k=0.02, gate_chi2=None):
        """
        g, omega      effective gravity and Bennu's spin in the site frame (m/s^2, rad/s)
        p0, v0        bus position / velocity estimate at the start (from navigation)
        sigma_pos     position measurement noise, 1-sigma per axis (m)
        thrust_noise  thruster execution error, 1-sigma, fraction of |F| (re-drawn every control step)
        sigma_accel   other white acceleration noise (continuous PSD square root)
        sigma_bias    1-sigma of the unmodeled acceleration (m/s^2), default 2 % of |g|; tau_bias its correlation
                      time (s). The gravity-model error is a property of the site and the bus moves only metres,
                      so it is effectively constant (1e5 s). A 1-hour tau let it drift in the filter and made the
                      mass sigma 2x too pessimistic (NEES 0.2 over 20 runs, below the 95 % band).
        k0, sigma_k   thrust scale prior (1 + kappa); sigma_k = 0 means "thrust exactly as commanded"
        gate_chi2     reject measurements whose innovation NIS exceeds this (None: keep all)
        """
        self.prior = prior
        self.m_ref = prior.m_total
        self.m_known = prior.m_known
        self.g = np.asarray(g, float)
        self.omega = np.asarray(omega, float)
        self.with_bias = with_bias
        self.n = 11 if with_bias else 8
        self.IB = slice(7, 10) if with_bias else None
        self.IK = self.n - 1
        self.sigma_pos, self.thrust_noise, self.sigma_accel = sigma_pos, thrust_noise, sigma_accel
        self.sigma_bias, self.tau_bias = sigma_bias, tau_bias
        self.gate_chi2 = gate_chi2
        x = np.zeros(self.n)
        x[IP] = p0
        x[IV] = np.zeros(3) if v0 is None else v0
        x[IS] = k0  # s = k m_ref / m at the prior mean
        x[self.IK] = k0
        P = np.zeros((self.n, self.n))
        P[IP, IP] = sigma_p0**2 * np.eye(3)
        P[IV, IV] = sigma_v0**2 * np.eye(3)
        rel_m = prior.sigma_boulder / prior.m_total  # sigma_m / m
        P[IS, IS] = sigma_k**2 + (k0 * rel_m) ** 2  # s = k m_ref / m: linearized about the prior means
        P[IS, self.IK] = P[self.IK, IS] = sigma_k**2
        P[self.IK, self.IK] = sigma_k**2
        if with_bias:
            P[self.IB, self.IB] = sigma_bias**2 * np.eye(3)
        self.x, self.P = x, P
        self.H = np.zeros((3, self.n))
        self.H[:, IP] = np.eye(3)
        self.R = sigma_pos**2 * np.eye(3)
        self.t = 0.0
        self.rejected = 0
        self.nis = []
        self._dt_ctrl = 0.1

    # ------------------------------------------------------------------ model
    def _continuous(self, F, sigma_extra=0.0):
        n = self.n
        F = np.asarray(F, float)
        A = np.zeros((n, n))
        A[IP, IV] = np.eye(3)
        A[IV, IV] = -2.0 * skew(self.omega)
        A[IV, IS] = F / self.m_ref
        if self.with_bias:
            A[IV, self.IB] = np.eye(3)
            A[self.IB, self.IB] = -np.eye(3) / self.tau_bias
        c = np.zeros(n)
        c[IV] = self.g
        # process noise PSD: thrust execution error (an acceleration ~ eps |F| / m, re-drawn every control step,
        # so its PSD is (eps |F| / m)^2 dt), other accelerations, and the Gauss-Markov drive
        Qc = np.zeros((n, n))
        a_thr = self.thrust_noise * np.linalg.norm(F) / self.m_ref
        Qc[IV, IV] = (a_thr**2 * self._dt_ctrl + self.sigma_accel**2 + sigma_extra**2) * np.eye(3)
        if self.with_bias:
            Qc[self.IB, self.IB] = 2.0 * self.sigma_bias**2 / self.tau_bias * np.eye(3)
        return A, c, Qc

    def _discretize(self, F, dt, sigma_extra=0.0):
        """Exact zero-order-hold transition Phi, input term u (from g) and process noise Qd (Van Loan)."""
        n = self.n
        A, c, Qc = self._continuous(F, sigma_extra)
        M = np.zeros((n + 1, n + 1))
        M[:n, :n], M[:n, n] = A, c
        E = expm(M * dt)
        Phi, u = E[:n, :n], E[:n, n]
        V = np.zeros((2 * n, 2 * n))
        V[:n, :n], V[:n, n:], V[n:, n:] = -A, Qc, A.T
        EV = expm(V * dt)
        Qd = Phi @ EV[:n, n:]
        return Phi, u, 0.5 * (Qd + Qd.T)

    # ------------------------------------------------------------------ filter
    def predict(self, F, dt, sigma_extra=0.0):
        """Propagate over dt with the commanded thrust F held constant (as the thrusters do). sigma_extra: an
        acceleration the model does not have, as white noise (m/s^2/sqrt(Hz)), e.g. the ground pushing back."""
        self._dt_ctrl = dt
        Phi, u, Qd = self._discretize(F, dt, sigma_extra)
        self.x = Phi @ self.x + u
        self.P = Phi @ self.P @ Phi.T + Qd
        self.t += dt

    def _lever_terms(self, lever):
        """The measured point's offset from the true center of mass, and its Jacobian in (s, k).

        Navigation computes the center of mass from the bus pose, the joint angles and the grasp, with the scan's
        boulder mass m_hat (it cannot use the unknown one). With m_rest the known mass of spacecraft + arm, W_hat =
        m_rest + m_hat and D the boulder's center minus the rest's (from the same kinematics), that point is
            z = p + m_rest D (1/M - 1/W_hat),   1/M = s / (k m_ref)
        (p the true center of mass, M the true total mass). The offset is constant while the assembly keeps its
        attitude, but it turns with it: during the lift the assembly tilts a few degrees and, for a boulder 20 %
        off its scan, the point slides ~3 cm about the true center. Modeled as a constant, that slide read as an
        acceleration and walked the mass ~1 % (NEES 1.9 in MuJoCo). Here it is modeled exactly; linearizing in
        (s, k) about the estimate makes the update an extended Kalman step (the dynamics stay linear)."""
        D, m_rest, W_hat = lever
        D = np.asarray(D, float)
        s, k = self.x[IS], self.x[self.IK]
        inv_M = s / (k * self.m_ref)
        off = m_rest * D * (inv_M - 1.0 / W_hat)
        c = m_rest * D / (k * self.m_ref)  # d off / d s
        return off, c, -c * s / k  # (offset, d/ds, d/dk)

    def update(self, z, lever=None, hold_mass=False):
        """Position measurement (site frame, m). Joseph form. Returns False if gated out.
        lever = (D, m_rest, W_hat) when z is the center of mass computed with the scan's mass (see _lever_terms).
        hold_mass: track position and velocity only, leaving s, b and k where they are (their gain rows zero; the
        Joseph form keeps the covariance right for that gain). For when the boulder touches the ground: the
        ground's push is not in the model, and weighing through it reads it as mass."""
        H = self.H.copy()
        z_hat = self.H @ self.x
        if lever is not None:
            off, ds, dk = self._lever_terms(lever)
            z_hat = z_hat + off
            H[:, IS] = ds
            H[:, self.IK] = dk
        y = np.asarray(z, float) - z_hat
        S = H @ self.P @ H.T + self.R
        nis = float(y @ np.linalg.solve(S, y))
        self.nis.append(nis)
        if self.gate_chi2 is not None and nis > self.gate_chi2:
            self.rejected += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        if hold_mass:
            K[IS:, :] = 0.0  # s, b, k (everything after p and v)
        self.x = self.x + K @ y
        IKH = np.eye(self.n) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        return True

    # ------------------------------------------------------------------ tare (bus alone, known mass)
    @classmethod
    def tare(cls, m_known, g, omega, p0, v0=None, sigma_k=0.02, **kw):
        """Filter for the bus alone (mass known exactly): s = k, so it learns the thrust scale and the bias."""
        return cls(MassPrior(0.0, 0.0, m_known), g, omega, p0, v0, with_bias=True, sigma_k=sigma_k, **kw)

    @classmethod
    def from_tare(cls, tare, prior: MassPrior, p0, v0=None, lever=None, lever_rate=None, **kw):
        """Weighing filter that starts from a tare's posterior of (k, b) with their correlation. The bias is the
        same site's, so it carries over; s gets the boulder's mass uncertainty on top:
            s = k m_ref / m  ->  var s = var k + (k sigma_m / m)^2,  cov(s, k) = var k,  cov(s, b) = cov(k, b).
        With `lever` (p0 the point computed with the scan's mass, see _lever_terms) the true center of mass is
        p = p0 - offset(s, k): its uncertainty then includes the mass's, through that offset. With `lever_rate`
        (dD/dt; v0 that point's velocity) the same holds for the velocity: the assembly may still swing at the start
        (a few mm/s at the center of mass), and v = v0 - m_rest dD/dt (1/M - 1/W_hat)."""
        for name in ("sigma_pos", "thrust_noise", "sigma_accel", "sigma_bias", "tau_bias"):
            kw.setdefault(name, getattr(tare, name))
        f = cls(prior, tare.g, tare.omega, p0, v0, with_bias=True, k0=tare.x[tare.IK], sigma_k=0.0, **kw)
        kb = [tare.IK, 7, 8, 9]  # (k, b) block of the tare
        C = tare.P[np.ix_(kb, kb)]
        k = tare.x[tare.IK]
        rel_m = prior.sigma_boulder / prior.m_total
        idx = [IS, 7, 8, 9, f.IK]
        B = np.zeros((5, 5))
        B[0, 0] = C[0, 0] + (k * rel_m) ** 2
        B[0, 1:4] = B[1:4, 0] = C[0, 1:4]
        B[0, 4] = B[4, 0] = C[0, 0]
        B[1:4, 1:4] = C[1:4, 1:4]
        B[1:4, 4] = B[4, 1:4] = C[0, 1:4]
        B[4, 4] = C[0, 0]
        f.P[np.ix_(idx, idx)] = B
        f.x[7:10] = tare.x[7:10]
        if lever is not None:
            f.start_at_point(p0, v0, lever, lever_rate)
        return f

    def start_at_point(self, p0, v0, lever, lever_rate=None):
        """The start (p0, v0) was the point computed with the scan's mass (and its velocity): move the position
        and velocity states to the true center of mass, p = p0 - offset(s, k) (v likewise with dD/dt), so that
        their uncertainty includes the mass's through the offset (zero at the prior mean, where m_ref = W_hat)."""
        off, ds, dk = self._lever_terms(lever)
        self.x[IP] = np.asarray(p0, float) - off
        A = np.eye(self.n)
        A[IP, IS] = -ds
        A[IP, self.IK] = -dk
        if lever_rate is not None and v0 is not None:
            off_v, ds_v, dk_v = self._lever_terms((lever_rate, lever[1], lever[2]))
            self.x[IV] = np.asarray(v0, float) - off_v
            A[IV, IS] = -ds_v
            A[IV, self.IK] = -dk_v
        self.P = A @ self.P @ A.T

    @property
    def k_est(self):
        return float(self.x[self.IK])

    @property
    def sigma_k_est(self):
        return float(np.sqrt(self.P[self.IK, self.IK]))

    # ------------------------------------------------------------------ outputs
    @property
    def m_total(self):
        return self.m_ref * self.x[self.IK] / self.x[IS]

    @property
    def sigma_total(self):
        """Delta method on m = m_ref k / s with the joint covariance of (s, k)."""
        s, k = self.x[IS], self.x[self.IK]
        J = np.array([-self.m_ref * k / s**2, self.m_ref / s])
        idx = [IS, self.IK]
        return float(np.sqrt(max(J @ self.P[np.ix_(idx, idx)] @ J, 0.0)))

    @property
    def m_boulder(self):
        return self.m_total - self.m_known

    @property
    def sigma_boulder(self):
        return self.sigma_total

    def relative_sigma(self):
        """sigma of the boulder mass over its estimate: the convergence test uses this (< 3 %)."""
        return self.sigma_boulder / max(self.m_boulder, 1.0)

    def converged(self, tol=0.03):
        return self.relative_sigma() < tol

    def upper_mass(self, k=2.0):
        """Total mass upper bound m + k sigma (what the safety filter and a conservative plan use)."""
        return self.m_total + k * self.sigma_total

    def lower_mass(self, k=2.0):
        return max(self.m_known, self.m_total - k * self.sigma_total)

    def thrust_to_mass(self):
        """What the controller needs: s / m_ref = k / m (1/kg), i.e. acceleration per newton commanded."""
        return self.x[IS] / self.m_ref

    def nees_mass(self, m_total_true):
        """Normalized estimation error squared of the total mass (1 degree of freedom)."""
        e = self.m_total - m_total_true
        return float(e * e / self.sigma_total**2)


def chi2_bounds(dof, runs, p=0.95):
    """Two-sided p bounds for the average NEES of `runs` independent runs with `dof` degrees of freedom."""
    from scipy.stats import chi2

    a = (1 - p) / 2
    return chi2.ppf(a, dof * runs) / runs, chi2.ppf(1 - a, dof * runs) / runs
