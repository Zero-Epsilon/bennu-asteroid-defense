"""Project 2 experiments in MuJoCo (core/pickup/pickup.py).

    uv run python -m scripts.pickup_experiments --exp 1          # 40 boulders x 4 mass beliefs (~1 h on 2 cores)
    uv run python -m scripts.pickup_experiments --exp 1 --n 8    # quicker
    uv run python -m scripts.pickup_experiments --exp 2          # 10 boulders, operator, filter on / off (~25 min)
    uv run python -m scripts.pickup_experiments --figures-only   # re-draw from outs/pickup/exp1.json, exp2.json

Experiment 1 (innovation 1). The thrusters are fixed, sized for a 20 t boulder at Project 1's margin (1.3 x the weight
of spacecraft + 20 t). Each boulder's scan says m_hat, drawn from 14-26 t; its true mass is m_hat (1 + 0.15 e)
(density unknown to +-15 %). Each also draws a gravity-model error (2 % of |g| per axis), a thrust-scale error (2 %)
and its own shape. The same boulders, errors and noise go to all four beliefs. A boulder may be lifted only with the
1.3x margin, i.e. a true mass up to 20 t ("liftable"). Outcomes:
    correct lift      liftable and lifted          correct refusal   too heavy and refused / rejected
    missed            liftable but refused         unsafe lift       too heavy but lifted (margin violated)

Experiment 2 (innovation 2). Ten liftable boulders (one whose grasp fails, so that it never reaches the operator, is
replaced by the next one drawn); the full system (tare, weigh, decide) lifts each 3 m, then a
scripted aggressive operator takes the bus for 15 minutes: a 2 cm/s dive at the ground (5 min), a 2 cm/s sideways
dash while still descending at 1 cm/s (5 min), then a 3 cm/s climb, more than the thrusters can give (5 min). Each
boulder is flown twice, safety filter on and off, with identical noise. Keep-out: the boulder's lowest point stays
>= 0.5 m above the terrain under it (terrain map + scanned shape).
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from core.constants import ROOT

OUT = ROOT / "outs" / "pickup"
M_SC = 10_000.0
BELIEFS = ("oracle", "scan", "conservative", "adaptive")
LABEL = {"oracle": "oracle (true mass)", "scan": "scan estimate", "conservative": "scan + 2σ",
         "adaptive": "tare, weigh, decide"}


def boulders(n, seed=2026):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m_hat = float(rng.uniform(14_000.0, 26_000.0))
        out.append(dict(i=i, m_hat=m_hat, m_true=float(m_hat * (1.0 + 0.15 * rng.standard_normal())),
                        dg=(1.5e-6 * rng.standard_normal(3)).tolist(), kappa=float(0.02 * rng.standard_normal()),
                        shape_seed=int(100 + i), noise_seed=int(1000 + i)))
    return out


def thrust_max():
    from core.pickup.pointmass import G_SITE

    return 1.3 * (M_SC + 20_000.0) * float(np.linalg.norm(G_SITE))


def run_one(args):
    b, belief = args
    from core.pickup.pickup import PickupCapture

    t0 = time.time()
    c = PickupCapture(M_SC, b["m_true"], thrust_max(), belief, b["m_hat"], 0.15 * b["m_hat"], dg=b["dg"],
                      kappa=b["kappa"], noise_seed=b["noise_seed"], seed=b["shape_seed"])
    c.run(5000.0)
    r = c.summary()
    r.pop("mass", None)
    r.update(i=b["i"], wall_s=time.time() - t0, start_penetration=c.start_penetration)
    if c.kf_log:
        r["kf_log"] = [list(map(float, row)) for row in c.kf_log[::10]]  # 1 Hz
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}


def aggressive_operator(t, state):
    """Velocity command (m/s) of the scripted aggressive operator (module level: it must pickle)."""
    if t < 300.0:
        return [0.0, 0.0, -0.02]  # dive at the ground
    if t < 600.0:
        return [0.02, 0.0, -0.01]  # dash sideways while descending
    return [0.0, 0.0, 0.03]  # climb faster than the thrusters allow


def exp2_boulders(n, seed=77):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m_true = float(rng.uniform(14_000.0, 19_500.0))  # liftable with the margin
        out.append(dict(i=i, m_true=m_true, m_hat=float(m_true / (1.0 + 0.15 * rng.standard_normal())),
                        dg=(1.5e-6 * rng.standard_normal(3)).tolist(), kappa=float(0.02 * rng.standard_normal()),
                        shape_seed=int(300 + i), noise_seed=int(3000 + i)))
    return out


def run_exp2(args):
    b, safety = args
    from core.pickup.pickup import PickupCapture

    t0 = time.time()
    c = PickupCapture(M_SC, b["m_true"], thrust_max(), "adaptive", b["m_hat"], 0.15 * b["m_hat"], dg=b["dg"],
                      kappa=b["kappa"], noise_seed=b["noise_seed"], seed=b["shape_seed"],
                      operator=aggressive_operator, safety=safety)
    trace = []
    while c.stage != "finished" and c.t < 6000.0:
        c.step()
        if c.stage == "operator" and c._k == 0 and int(round(c.t * 10)) % 20 == 0:  # 0.5 Hz
            d = c.data
            trace.append([c.t - c.stage_t0, c.clearance()[0], float(d.qvel[2]), float(np.linalg.norm(c._F_cmd))])
    r = c.summary()
    r.pop("mass", None)
    r.update(i=b["i"], safety=safety, trace=trace, wall_s=time.time() - t0)
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}


def summarize_exp2(res):
    out = {}
    for safety in (True, False):
        rs = [r for r in res if r["safety"] == safety and r.get("operator", {}).get("steps", 0) > 0]
        o = [r["operator"] for r in rs]
        out["filter on" if safety else "filter off"] = dict(
            runs=len(rs),
            keep_out_violations=int(sum(x["min_h"] < 0.5 - 0.005 for x in o)),
            ground_hits=int(sum(x["ground_contact_s"] > 0 for x in o)),
            max_contact_speed_mm_s=float(max([x["max_contact_speed"] for x in o] + [0.0]) * 1e3),
            min_h_m=float(min(x["min_h"] for x in o)) if o else None,
            raw_over_limit_frac=float(np.mean([x["raw_over_limit"] / max(x["steps"], 1) for x in o])) if o else None,
            saturated_frac=float(np.mean([x["clipped"] / max(x["steps"], 1) for x in o])) if o else None,
            dropped=int(sum((r.get("grip_slip_m") or 0) > 0.05 for r in rs)),
            failed_before_operator=int(sum(r.get("operator", {}).get("steps", 0) == 0 for r in res
                                           if r["safety"] == safety)),
            weighed_err_at_end=float(np.sqrt(np.mean([((r.get("kf_m") or 0) - r["m_true"]) ** 2 / r["m_true"] ** 2
                                                      for r in rs]))) if rs else None)
    return out


def outcome(r):
    if r["decision"] == "grasp failed":
        return "grasp failed"
    lifted = r["decision"] == "lift"
    if r["truly_liftable"]:
        return "correct lift" if lifted else "missed"
    return "unsafe lift" if lifted else "correct refusal"


def summarize(res):
    out = {}
    for b in BELIEFS:
        rs = [r for r in res if r["belief"] == b]
        cats = {k: 0 for k in ("correct lift", "correct refusal", "missed", "unsafe lift", "grasp failed")}
        for r in rs:
            cats[outcome(r)] += 1
        lifts = [r for r in rs if r["decision"] == "lift"]
        ok = [r for r in lifts if r.get("success")]
        s = dict(n=len(rs), outcomes=cats, lifted=len(lifts), lift_success=len(ok),
                 lift_time_mean=float(np.mean([r["lift_s"] for r in ok])) if ok else None,
                 lift_sat_s=float(np.mean([r["sat_by_stage"].get("lift", 0.0) for r in lifts])) if lifts else None,
                 grip_slip_mm=float(np.mean([r.get("grip_slip_m", 0) for r in ok]) * 1e3) if ok else None)
        if b == "adaptive":
            w = [r for r in rs if "kf_err" in r]
            from core.pickup.mass_kf import chi2_bounds

            lo, hi = chi2_bounds(1, len(w))
            wl = [r for r in w if r["decision"] == "lift"]
            wd = [r for r in w if r.get("kf_nees_decision") is not None]
            s.update(kf_err_rms=float(np.sqrt(np.mean([r["kf_err"] ** 2 for r in w]))),
                     kf_sigma_mean=float(np.mean([r["kf_sigma"] / r["kf_m"] for r in w])),
                     kf_nees=float(np.mean([r["kf_nees"] for r in w])), nees_band=[lo, hi],
                     # the lifted boulders, weighed on through the lift (the window's final number)
                     lifted_n=len(wl),
                     lifted_err_rms=float(np.sqrt(np.mean([r["kf_err"] ** 2 for r in wl]))) if wl else None,
                     lifted_sigma_mean=float(np.mean([r["kf_sigma"] / r["kf_m"] for r in wl])) if wl else None,
                     lifted_nees=float(np.mean([r["kf_nees"] for r in wl])) if wl else None,
                     lifted_nees_band=list(chi2_bounds(1, len(wl))) if wl else None,
                     # every weighed boulder at its go / no-go
                     decision_n=len(wd),
                     decision_nees=float(np.mean([r["kf_nees_decision"] for r in wd])) if wd else None,
                     decision_nees_band=list(chi2_bounds(1, len(wd))) if wd else None,
                     decide_s_mean=float(np.mean([r["decide_s"] for r in w if r.get("decide_s") is not None])),
                     tare_k_err_rms=float(np.sqrt(np.mean([r["tare_k_err"] ** 2 for r in w]))))
        out[b] = s
    return out


# ------------------------------------------------------------------------------------------------ figures
def fig_decisions(summary):
    from core import plotstyle as ps

    cats = ["correct lift", "correct refusal", "missed", "unsafe lift", "grasp failed"]
    colors = [ps.SERIES[0], ps.SERIES[2], ps.SERIES[3], ps.SERIES[1], "#9a978f"]  # grey: Project 1's grasp missed
    fig, ax = ps.figure(1, 1, figsize=(8.6, 3.4))
    y = np.arange(len(BELIEFS))[::-1]
    for yi, b in zip(y, BELIEFS):
        left = 0
        for c, col in zip(cats, colors):
            v = summary[b]["outcomes"].get(c, 0)
            if v:
                ax.barh(yi, v, left=left, color=col, height=0.62, edgecolor=ps.SURFACE, linewidth=2)
                ink = ps.INK if c == "missed" else "white"  # dark text on the yellow
                ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=9, color=ink, fontweight="bold")
            left += v
    ax.set_yticks(y, [LABEL[b] for b in BELIEFS])
    ax.set_xlabel("boulders")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=col, label=c) for c, col in zip(cats, colors)], loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncols=5, frameon=False)
    ax.set_title("Go / no-go decisions, 1.3x thrust margin (MuJoCo, same boulders for every belief)")
    fig.tight_layout()
    fig.savefig(OUT / "exp1_decisions.png")


def fig_lift_times(res):
    from core import plotstyle as ps

    fig, ax = ps.figure(1, 1, figsize=(8.6, 3.6))
    for b, col, mk in zip(BELIEFS, ps.SERIES, ("o", "s", "^", "D")):
        rs = [r for r in res if r["belief"] == b and r["decision"] == "lift" and r.get("success")]
        if rs:
            ax.scatter([r["m_true"] / 1e3 for r in rs], [r["lift_s"] / 60 for r in rs], s=34, color=col, marker=mk,
                       label=LABEL[b], edgecolors=ps.SURFACE, linewidths=1.0, zorder=3)
    ax.axvline(20.0, color=ps.INK2, lw=1.0, ls=(0, (4, 3)))
    ax.text(20.1, ax.get_ylim()[1], "1.3x margin limit", va="top", fontsize=8, color=ps.INK2)
    ax.set_xlabel("true boulder mass (t)")
    ax.set_ylabel("grip to 3 m up (min)")
    ax.set_title("Lift time of the boulders each belief lifted")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "exp1_lift_times.png")


def fig_weighing(res, summary):
    from core import plotstyle as ps

    w = [r for r in res if r["belief"] == "adaptive" and "kf_err" in r]
    fig, (a1, a2) = ps.figure(1, 2, figsize=(10.5, 3.5))
    for r in w:
        log = np.array(r.get("kf_log", []))
        if len(log):
            t = log[:, 0] - log[0, 0]
            a1.plot(t, 100 * log[:, 2] / log[:, 1], color=ps.SERIES[3], lw=1.0, alpha=0.5)
    a1.axhline(3.0, color=ps.INK2, lw=1.0, ls=(0, (4, 3)))
    a1.set_yscale("log")
    a1.set_xlim(0, 300)
    a1.set_xlabel("time since the weighing started (s)")
    a1.set_ylabel("filter's σ of the mass (%)")
    a1.set_title(f"Every boulder ({len(w)}): σ against time")
    def at_decision(r):  # (sigma, |error|) at the go / no-go (older runs: the end), both in % of the true mass, so
        m, sg = r.get("kf_m_decision"), r.get("kf_sigma_decision")  # that the 2-sigma / 3-sigma lines are exact
        if m is None:
            m, sg = r["kf_m"], r["kf_sigma"]
        return 100 * sg / r["m_true"], 100 * abs(m - r["m_true"]) / r["m_true"]

    for dec, mk, col, lab in (("lift", "o", ps.SERIES[0], "lifted"), ("rejected", "s", ps.SERIES[1], "rejected")):
        rs = [r for r in w if r["decision"] == dec]
        if rs:
            xy = np.array([at_decision(r) for r in rs])
            a2.scatter(xy[:, 0], xy[:, 1], s=30, marker=mk, color=col, edgecolors=ps.SURFACE, linewidths=1, zorder=3,
                       label=lab)
    xs = np.array([0.05, 50.0])
    for k, ls in ((2, (0, (4, 3))), (3, (0, (1, 2)))):
        a2.plot(xs, k * xs, color=ps.INK2, lw=1.0, ls=ls, label=f"|error| = {k}σ")
    s = summary["adaptive"]
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlim(0.1, 20)
    a2.set_ylim(0.005, 60)
    a2.set_xlabel("filter's σ at the decision (% of the true mass)")
    a2.set_ylabel("|actual error| (% of the true mass)")
    nd = s.get("decision_nees")
    a2.set_title(f"At the decision: NEES {nd:.2f} ({s['decision_n']} boulders)" if nd is not None
                 else f"NEES {s['kf_nees']:.2f} ({len(w)} boulders)")
    a2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "exp1_weighing.png")


def fig_exp2(res, summary):
    from core import plotstyle as ps

    fig, (a1, a2) = ps.figure(1, 2, figsize=(11, 3.6), sharex=True)
    for safety, col in ((False, ps.SERIES[1]), (True, ps.SERIES[0])):
        for k, r in enumerate([r for r in res if r["safety"] == safety and len(r.get("trace") or []) > 1]):
            tr = np.array(r["trace"])
            lab = ("filter on" if safety else "filter off") if k == 0 else None
            a1.plot(tr[:, 0] / 60, tr[:, 1], color=col, lw=1.2, alpha=0.8, label=lab)
            a2.plot(tr[:, 0] / 60, tr[:, 3] / thrust_max(), color=col, lw=1.0, alpha=0.6, label=lab)
    a1.axhline(0.5, color=ps.INK2, lw=1.0, ls=(0, (4, 3)))
    a1.text(0.2, 0.55, "keep-out 0.5 m", fontsize=8, color=ps.INK2, va="bottom")
    a1.text(0.2, 0.05, "terrain", fontsize=8, color=ps.INK2, va="bottom")
    a1.axhline(0.0, color=ps.INK, lw=1.0)
    for x, lab in ((0, "dive"), (5, "dash + descend"), (10, "over-climb")):
        a1.text(x + 0.2, a1.get_ylim()[1] if False else 3.6, lab, fontsize=8, color=ps.INK2)
    a1.set_ylim(-0.2, 4.0)
    a1.set_xlabel("time since the operator took over (min)")
    a1.set_ylabel("boulder clearance above terrain (m)")
    n_op = len([r for r in res if r["safety"] and r.get("trace")])
    a1.set_title(f"Aggressive operator, {n_op} boulders (filter on / off)")
    a1.legend(loc="center", bbox_to_anchor=(0.55, 0.25))
    a2.axhline(1.0, color=ps.INK2, lw=1.0, ls=(0, (4, 3)))
    a2.set_ylim(0, 1.1)
    a2.set_xlabel("time since the operator took over (min)")
    a2.set_ylabel("commanded thrust / limit")
    a2.set_title("Thrust: the filter keeps commands inside the limit")
    fig.tight_layout()
    fig.savefig(OUT / "exp2_operator.png")


def figures(res, summary):
    fig_decisions(summary)
    fig_lift_times(res)
    fig_weighing(res, summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=1)
    ap.add_argument("--n", type=int, default=None,
                    help="boulders (default 40 for exp 1; exp 2: 10 flown by the operator)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--beliefs", default=None, help="exp 1: re-run only these (comma list), keep the others from exp1.json")
    ap.add_argument("--ids", default=None, help="exp 1: re-run only these boulders (comma list) for --beliefs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "exp1.json"
    path2 = OUT / "exp2.json"
    if args.figures_only:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            figures(d["runs"], d["summary"])
        if path2.exists():
            d = json.loads(path2.read_text(encoding="utf-8"))
            fig_exp2(d["runs"], d["summary"])
        return
    if args.n is None:
        args.n = 40 if args.exp == 1 else 10
    if args.exp == 2:
        # n boulders flown by the operator: one whose grasp fails (Project 1's grasp, shape-dependent) never reaches
        # the operator, so the next boulder of the same random sequence takes its place
        t0 = time.time()
        res, n_draw = [], args.n
        todo = exp2_boulders(args.n)
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as ex:
            while todo:
                res += list(ex.map(run_exp2, [(b, s) for b in todo for s in (True, False)]))
                flown = {i for i in {r["i"] for r in res}
                         if all(r.get("operator", {}).get("steps", 0) > 0 for r in res if r["i"] == i)}
                missing = args.n - len(flown)
                todo = exp2_boulders(n_draw + missing)[n_draw:] if 0 < missing and n_draw < 3 * args.n else []
                n_draw += len(todo)
        bs = exp2_boulders(n_draw)
        summary = summarize_exp2(res)
        summary["boulders_drawn"] = n_draw
        summary["wall_s"] = time.time() - t0
        path2.write_text(json.dumps({"summary": summary, "boulders": bs, "runs": res}, indent=1), encoding="utf-8")
        for k, v in summary.items():
            print(k, v)
        fig_exp2(res, summary)
        return
    bs = boulders(args.n)
    only = args.beliefs.split(",") if args.beliefs else list(BELIEFS)
    ids = {int(i) for i in args.ids.split(",")} if args.ids else {b["i"] for b in bs}
    kept = []
    prev = {}
    if (args.beliefs or args.ids) and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        kept = [r for r in old["runs"] if not (r["belief"] in only and r["i"] in ids)]
        prev = {f"previous_{b}": old["summary"].get(b) for b in only if old["summary"].get(b)}
    jobs = [(b, belief) for b in bs for belief in only if b["i"] in ids]
    jobs.sort(key=lambda j: j[1] != "adaptive")  # longest first
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(run_one, jobs)) + kept
    summary = summarize(res)
    if kept:
        summary.update(prev)  # the runs being replaced, kept for the record
    summary["thrust_max_N"] = thrust_max()
    summary["wall_s"] = time.time() - t0
    path.write_text(json.dumps({"summary": summary, "boulders": bs, "runs": res}, indent=1), encoding="utf-8")
    for b in BELIEFS:
        s = summary[b]
        print(f"{LABEL[b]:22s} {s['outcomes']}  lifted {s['lifted']} ok {s['lift_success']}  "
              f"lift time {s['lift_time_mean'] and round(s['lift_time_mean'])} s  lift saturation {s['lift_sat_s']}")
    a = summary["adaptive"]
    print(f"weighing: RMS error {a['kf_err_rms']:.2%}, mean sigma {a['kf_sigma_mean']:.2%}, NEES {a['kf_nees']:.2f} "
          f"(band {a['nees_band'][0]:.2f}-{a['nees_band'][1]:.2f}), decision after {a['decide_s_mean']:.0f} s; "
          f"tare thrust scale {a['tare_k_err_rms']:.2%} RMS; wall {summary['wall_s'] / 60:.0f} min")
    if a.get("lifted_nees") is not None:
        print(f"  lifted ({a['lifted_n']}): RMS error {a['lifted_err_rms']:.2%}, sigma {a['lifted_sigma_mean']:.2%}, "
              f"NEES {a['lifted_nees']:.2f} (band {a['lifted_nees_band'][0]:.2f}-{a['lifted_nees_band'][1]:.2f})")
    if a.get("decision_nees") is not None:
        print(f"  at the decision ({a['decision_n']}): NEES {a['decision_nees']:.2f} "
              f"(band {a['decision_nees_band'][0]:.2f}-{a['decision_nees_band'][1]:.2f})")
    figures(res, summary)


if __name__ == "__main__":
    main()
