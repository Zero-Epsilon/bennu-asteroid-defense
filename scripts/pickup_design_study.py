"""Design study for the weighing (Project 2): which mass filter, which maneuver, which sensor.

    uv run python -m scripts.pickup_design_study            # ~3 min on 2 cores -> outs/pickup/
    uv run python -m scripts.pickup_design_study --runs 10  # quicker

Rigid-body lift model (core/pickup/pointmass.py), not MuJoCo, so it isolates the estimation question. Every run
draws a boulder (scan 20 t, density +-15 % 1-sigma), a gravity-model error (2 % of |g| per axis, 1-sigma) and a
thrust-scale error (2 %, 1-sigma); thrusters also have 1 % / 0.3 deg execution noise per 0.1 s control step;
the bus position is measured at 10 Hz. Four filters weigh the same boulders:

    naive      p, v, s only: thrust and gravity taken as exact            (the proposal's filter as written)
    bias       + unmodeled acceleration b and thrust scale k, one thrust level while loaded
    bias, 2    the same with two thrust levels while loaded (1.0 and 1.3 x the upper-bound weight)
    tare       a 6-minute pulsed hover of the bus alone first (known mass, gentle height hold), then one level loaded

Outputs: weigh_one_run.png, weigh_monte_carlo.png, weigh_sensor.png and design_study.json.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from core.constants import ROOT
from core.pickup.mass_kf import MassKF, MassPrior, chi2_bounds
from core.pickup.pointmass import (G_SITE, M_SPACECRAFT, OMEGA_SITE, LiftBody, Truth, hold_lateral, tare_thrust_z,
                                   weighing_profile)

OUT = ROOT / "outs" / "pickup"
G = float(np.linalg.norm(G_SITE))
DT = 0.1
M_HAT, REL_SIGMA = 20_000.0, 0.15
SIGMA_B_TRUE, SIGMA_K_TRUE = 1.5e-6, 0.02  # the filters' priors match these (consistency is then testable)
METHODS = ["naive", "bias", "bias2", "tare"]
LABEL = {"naive": "naive (thrust, gravity exact)", "bias": "bias + thrust scale, 1 level",
         "bias2": "bias + thrust scale, 2 levels", "tare": "tare, then weigh"}


def _fly(body, kf, prof, T, m_plan, hist=None, m_true=None):
    """prof(t, z_err, vz) -> vertical thrust; lateral hold over the start point."""
    t = 0.0
    z_hold = body.p[2]
    while t < T - 1e-9:
        F = np.zeros(3)
        F[:2] = hold_lateral(kf.x[0:3] - np.array([0.0, 0.0, kf.x[2]]), kf.x[3:6], m_plan)
        F[2] = prof(t, z_hold - kf.x[2], kf.x[5])
        body.step(F, DT)
        kf.predict(F, DT)
        t += DT
        kf.update(body.measure())
        if hist is not None:
            hist.append((t, kf.m_boulder, kf.sigma_boulder, kf.nees_mass(m_true)))
    return z_hold


def run(seed, method, sigma_pos=0.01, T_tare=360.0, T_weigh=240.0):
    """One boulder, one filter. Returns the truth and the history (t, m_boulder, sigma, NEES)."""
    rng = np.random.default_rng(7000 + seed)  # the same boulder and errors for every method
    m_b = M_HAT * (1.0 + REL_SIGMA * rng.standard_normal())
    dg = SIGMA_B_TRUE * rng.standard_normal(3)
    kappa = SIGMA_K_TRUE * rng.standard_normal()
    prior = MassPrior(M_HAT, REL_SIGMA * M_HAT, M_SPACECRAFT)
    m_up = prior.m_total + 2 * prior.sigma_boulder
    W_up, F_max = m_up * G, 1.3 * m_up * G  # thrust sized at 1.3 x the upper-bound weight (as Project 1's scan)
    kw = dict(sigma_pos=sigma_pos, sigma_bias=SIGMA_B_TRUE)
    out = {"m_b": m_b, "dg": dg.tolist(), "kappa": kappa}
    if method == "tare":
        bus = LiftBody(Truth(M_SPACECRAFT, dg=dg, kappa=kappa, sigma_pos=sigma_pos, seed=seed + 50_000),
                       p0=(0.0, 0.0, 3.0), on_ground=False)
        tk = MassKF.tare(M_SPACECRAFT, G_SITE, OMEGA_SITE, bus.p, sigma_k=SIGMA_K_TRUE, **kw)
        _fly(bus, tk, lambda t, ez, vz: tare_thrust_z(t, ez, vz, M_SPACECRAFT, F_max), T_tare, M_SPACECRAFT)
        out["tare"] = {"k_err": tk.k_est - (1 + kappa), "sigma_k": tk.sigma_k_est,
                       "b_err": (tk.x[7:10] - dg).tolist()}
    tr = Truth(M_SPACECRAFT + m_b, dg=dg, kappa=kappa, sigma_pos=sigma_pos, seed=seed)
    body = LiftBody(tr)
    if method == "naive":
        kf = MassKF(prior, G_SITE, OMEGA_SITE, body.p, with_bias=False, sigma_k=0.0, **kw)
    elif method == "tare":
        kf = MassKF.from_tare(tk, prior, body.p)
    else:
        kf = MassKF(prior, G_SITE, OMEGA_SITE, body.p, with_bias=True, sigma_k=SIGMA_K_TRUE, **kw)
    hist = []
    level = weighing_profile("two" if method == "bias2" else "one", W_up, F_max, T_weigh)
    _fly(body, kf, lambda t, ez, vz: level(t), T_weigh, m_up, hist, tr.m_total)
    h = np.array(hist)
    out["hist"] = h
    out["rise_m"] = float(body.p[2])
    return out


def _job(args):
    seed, method, sp = args
    r = run(seed, method, sigma_pos=sp)
    h = r.pop("hist")
    rel = h[:, 2] / h[:, 1]
    hit = np.nonzero(rel < 0.03)[0]
    r.update(err=float((h[-1, 1] - r["m_b"]) / r["m_b"]), sigma_rel=float(rel[-1]), nees=float(h[-1, 3]),
             t3=float(h[hit[0], 0]) if len(hit) else None)
    return seed, method, sp, r


def summarize(results, runs):
    lo, hi = chi2_bounds(1, runs)
    out = {"nees_band_95": [lo, hi], "runs": runs}
    for m in METHODS:
        rs = [r for (_, mm, _, r) in results if mm == m]
        if not rs:
            continue
        err = np.array([r["err"] for r in rs])
        t3 = [r["t3"] for r in rs]
        out[m] = {"rms_err": float(np.sqrt(np.mean(err**2))), "mean_err": float(err.mean()),
                  "claimed_sigma": float(np.mean([r["sigma_rel"] for r in rs])),
                  "nees_avg": float(np.mean([r["nees"] for r in rs])),
                  "t3_median": float(np.median([t for t in t3 if t is not None])) if any(t is not None for t in t3) else None,
                  "never_3pct": int(sum(t is None for t in t3))}
    return out


def fig_one_run(seed=3):
    from core import plotstyle as ps

    fig, axes = ps.figure(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, m, c in zip(axes, METHODS, ps.SERIES):
        r = run(seed, m)
        h = r["hist"]
        t, mb, sg = h[:, 0], h[:, 1] / 1e3, h[:, 2] / 1e3
        ax.fill_between(t, mb - 2 * sg, mb + 2 * sg, color=c, alpha=0.18, lw=0)
        ax.plot(t, mb, color=c)
        ax.axhline(r["m_b"] / 1e3, color=ps.INK, lw=1.0, ls=(0, (4, 3)))
        ax.set_title(LABEL[m], fontsize=10)
        ax.set_xlabel("time since lift-off (s)")
        ax.set_ylim(15, 25)
        ps.end_label(ax, t[-1], r["m_b"] / 1e3, "true", dx=-30, dy=-8)
    axes[0].set_ylabel("boulder mass estimate (t), ±2σ")
    fig.suptitle(f"One boulder, four filters (2 % gravity and thrust-scale errors, 1 cm ranging)", x=0.01,
                 ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(OUT / "weigh_one_run.png")


def fig_monte_carlo(summary):
    from core import plotstyle as ps

    fig, (a1, a2) = ps.figure(1, 2, figsize=(11, 3.6))
    x = np.arange(len(METHODS))
    rms = [summary[m]["rms_err"] * 100 for m in METHODS]
    cl = [summary[m]["claimed_sigma"] * 100 for m in METHODS]
    a1.bar(x - 0.18, rms, 0.34, color=ps.SERIES[0], label="actual error (RMS)")
    a1.bar(x + 0.18, cl, 0.34, color=ps.SERIES[1], label="filter's own 1σ (mean)")
    for i, (r, c) in enumerate(zip(rms, cl)):
        a1.text(i - 0.18, r + 0.05, f"{r:.2f}", ha="center", va="bottom", fontsize=8, color=ps.INK2)
        a1.text(i + 0.18, c + 0.05, f"{c:.2f}", ha="center", va="bottom", fontsize=8, color=ps.INK2)
    a1.set_xticks(x, [LABEL[m].replace(", ", ",\n") for m in METHODS], fontsize=8)
    a1.set_ylabel("boulder mass, % of true")
    a1.set_title(f"Accuracy after 4 min of lift ({summary['runs']} boulders)")
    a1.set_ylim(0, 1.35 * max(rms + cl))  # headroom: the legend sits above the bars, clear of their labels
    a1.legend(loc="upper center", ncols=2)
    lo, hi = summary["nees_band_95"]
    nees = [summary[m]["nees_avg"] for m in METHODS]
    a2.axhspan(lo, hi, color=ps.GRID, alpha=0.9, lw=0)
    a2.text(len(METHODS) - 0.5, hi * 1.15, "consistent (χ² 95 %)", ha="right", fontsize=8, color=ps.INK2)
    a2.scatter(x, nees, s=60, color=ps.SERIES[0], zorder=3, edgecolors=ps.SURFACE, linewidths=2)
    for i, v in enumerate(nees):
        a2.text(i + 0.08, v, f"{v:.2f}", va="center", fontsize=8, color=ps.INK2)
    a2.set_yscale("log")
    a2.set_xticks(x, [LABEL[m].replace(", ", ",\n") for m in METHODS], fontsize=8)
    a2.set_xlim(-0.5, len(METHODS) - 0.5)
    a2.set_ylabel("average NEES of the mass")
    a2.set_title("Does the filter know how wrong it is?")
    fig.tight_layout()
    fig.savefig(OUT / "weigh_monte_carlo.png")


def fig_sensor(sens):
    from core import plotstyle as ps

    fig, (a1, a2) = ps.figure(1, 2, figsize=(10, 3.3))
    sp = np.array(sorted(sens))
    a1.plot(sp * 1e3, [sens[s]["rms_err"] * 100 for s in sp], marker="o", color=ps.SERIES[2])
    a1.set_xlabel("position measurement noise, 1σ (mm)")
    a1.set_ylabel("RMS mass error (%)")
    a1.set_title("Tare, then weigh: accuracy after 4 min")
    a2.plot(sp * 1e3, [sens[s]["t3_median"] or np.nan for s in sp], marker="o", color=ps.SERIES[2])
    a2.set_xlabel("position measurement noise, 1σ (mm)")
    a2.set_ylabel("median time to σ < 3 % (s)")
    a2.set_title("Time until the lift can be re-planned")
    for ax in (a1, a2):
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(OUT / "weigh_sensor.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true", help="re-draw from outs/pickup/design_study.json")
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        summary = json.loads((OUT / "design_study.json").read_text(encoding="utf-8"))
        fig_monte_carlo(summary)
        fig_sensor({float(k.split()[0]) / 1e3: v for k, v in summary["sensor_tare"].items()})
        fig_one_run()
        return
    sensors = [0.002, 0.005, 0.01, 0.02]
    jobs = [(s, m, 0.01) for m in METHODS for s in range(args.runs)]
    jobs += [(s, "tare", sp) for sp in sensors if sp != 0.01 for s in range(min(args.runs, 20))]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as ex:
        results = list(ex.map(_job, jobs, chunksize=2))
    main_res = [r for r in results if r[2] == 0.01]
    summary = summarize(main_res, args.runs)
    sens = {}
    for sp in sensors:
        rs = [r for r in results if r[1] == "tare" and r[2] == sp]
        sens[sp] = summarize(rs, len(rs))["tare"]
    summary["sensor_tare"] = {f"{sp * 1e3:g} mm": v for sp, v in sens.items()}
    tares = [r for (_, m, sp, r) in main_res if m == "tare"]
    summary["tare_k_rms"] = float(np.sqrt(np.mean([t["tare"]["k_err"] ** 2 for t in tares])))
    summary["tare_b_rms"] = float(np.sqrt(np.mean([np.sum(np.square(t["tare"]["b_err"])) / 3 for t in tares])))
    summary["lift_rise_m"] = float(np.mean([r["rise_m"] for (_, m, sp, r) in main_res if m == "naive"]))
    (OUT / "design_study.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lo, hi = summary["nees_band_95"]
    print(f"{args.runs} boulders; NEES 95 % band [{lo:.2f}, {hi:.2f}]")
    for m in METHODS:
        s = summary[m]
        print(f"  {LABEL[m]:32s} RMS error {s['rms_err']:.2%}  claimed {s['claimed_sigma']:.2%}  NEES {s['nees_avg']:8.2f}"
              f"  t(3 %) {s['t3_median'] if s['t3_median'] is None else round(s['t3_median'])} s"
              f"  (never: {s['never_3pct']})")
    print(f"  tare: thrust scale to {summary['tare_k_rms']:.3%} RMS, bias to {summary['tare_b_rms']:.2e} m/s^2 RMS")
    for k, v in summary["sensor_tare"].items():
        print(f"  tare with {k:6s}: RMS {v['rms_err']:.2%}, t(3 %) {v['t3_median']} s")
    fig_one_run()
    fig_monte_carlo(summary)
    fig_sensor(sens)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
