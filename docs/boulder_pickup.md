# Boulder pickup: weigh, then lift

[Back to the main page](../README.md)

ROB-GY 6403 Autonomous Space Robots, Fall 2026. "Project 1" below is the full mission simulator and "Project 2" is this pickup.

Project 1's MuJoCo pickup gave its controllers the boulder's **true mass**, in three places: the bus thrust, the arm's
merged-mass model and the lift timing. A real spacecraft knows only the scan's estimate (density unknown to ±15 %).
Project 2 (1) weighs the gripped boulder in closed loop before committing to the lift, and decides go / no-go from the
weighed mass, and (2) lets an operator fly the pickup through a safety filter that keeps the thrust inside its limit
and the boulder off the ground whatever the operator commands.

| | |
|---|---|
| Code | `core/pickup/` (`mass_kf.py`, `safety.py`, `pickup.py`, `pointmass.py`), `app/pickup.py` (the window) |
| Experiments | `scripts/pickup_design_study.py` (rigid body), `scripts/pickup_experiments.py` (MuJoCo, experiments 1 and 2) |
| Tests | `tests/test_pickup.py` (18, no MuJoCo), `tests/test_pickup_mujoco.py` (7): `uv run pytest tests/test_pickup*.py` |
| Window | `uv run python -m app.pickup` (Windows: `run_pickup_windows.bat`); needs only `uv sync`, not `data/` |
| Results | figures in [images](images), raw data in [results](results); re-running writes to `outs/pickup/` |

## 1. Weigh, then lift

**Model.** Once gripped, spacecraft + arm (held stiff) + boulder move as one rigid body of unknown mass m. In the site
frame (rotating with Bennu):

    p' = v,   v' = s F / m_ref + g + b - 2 w x v,   s = k m_ref / m,   s' = k' = 0,   b' = -b / tau + noise

F is the commanded thrust (known, held for each 0.1 s control step), g the polyhedron + centrifugal gravity, b an
unmodeled acceleration (gravity-model error, plume / contact forces), k = 1 + kappa the thrusters' scale. For known F
the model is **linear** in x = [p, v, s, b, k], so the Kalman filter is the exact Bayes filter for it; each predict step
is the exact zero-order-hold transition (matrix exponential, Van Loan for Q). The mass is read out as m = m_ref k / s
(delta method on the joint covariance of s and k).

**Measurement.** Navigation gives the center of mass from the bus pose, the joint angles and the grasp pose, but it can
only use the scan's boulder mass m_hat. That point sits off the true center by m_rest D (1/M − 1/W_hat) (m_rest the
spacecraft + arm, D the boulder's center minus theirs, W_hat = m_rest + m_hat, M the true total mass), and the offset
turns with the assembly. The filter models it: z = p + m_rest D (s / (k m_ref) − 1/W_hat), with D from the same
kinematics, linearized in (s, k) about the estimate (an extended Kalman update; the dynamics stay linear and exact). It
starts from the same point's velocity (bus velocity and spin, joint rates), not the bus's.

**Ground contact.** The model is free flight. While the boulder touches the ground (checked at every physics step: the
arm's wrist load would show the ground's push), the update holds s, b and k and tracks only p and v, with an extra
3e-4 m/s²/√Hz of process noise for the unknown push; the go / no-go waits. With the safety filter on, the boulder
never touches; without it, an operator can hold it on the ground for minutes.

**Observability, and why the proposal's filter was changed.** Only the product s ~ k/m enters the motion: the mass is
known only as well as the thrust scale, and with one thrust level an acceleration bias is indistinguishable from mass.
The proposal's filter (p, v, 1/m; thrust and gravity exact) is 3.7 % wrong with 2 % gravity and thrust errors while
claiming 0.15 % (NEES 677). Two thrust levels while loaded do not help: the loaded craft has only 0.3 g of spare
acceleration.

**Tare, then weigh.** Before the reach, the bus alone (known mass) flies a 6-minute pulsed hover: full thrust for a
fraction W/F_max of each 120 s, then none, plus a gentle height hold (the bus stays within ~15 cm). The bus alone has
4.7 g of thrust, so the pulses separate the thrust scale from the bias. The weighing filter then starts from that
posterior (k, b and their correlation), like zeroing a scale before putting the load on.

**Decision.** After the grip and a 15 s settle, one thrust level (1.15 x the upper-bound weight) lifts the boulder off
while the filter weighs it. Go / no-go is a sequential test: lift once even m + 3σ has the 1.3x thrust margin, reject
once even m − 3σ lacks it, otherwise keep weighing (at most 5 min, then reject: the safe answer). The lift is then
re-planned from the current state (a quintic that continues the motion) with the weighed mass.

## 2. Operator override with a safety filter

The operator gives a velocity command (keys); the bus law turns it into F_op with the believed mass. Every force passes
through

    F = argmin ||F - F_op||^2   s.t.   ||F|| <= F_max (thrusters),   F_z >= F_lo (barrier),   F_z <= F_hi (gate)

the projection onto a ball cut by a slab, solved in closed form (best of five KKT candidates; equals SLSQP on 300
random problems).

**Barrier.** The proposal's h' >= −k (h − h_min) bounds the descent rate, but thrust changes the acceleration (h has
relative degree 2), and on Bennu the spare acceleration is ~2e-5 m/s²: stopping 1 cm/s takes 4 minutes. The barrier is
the braking-distance form for bounded deceleration, B = h − h_min − max(0, −h')² / (2 a_brake), with
a_brake = 0.5 (F_max / m_up − |g|) at the **upper mass bound**, enforced in discrete time
B(x_{k+1}) >= (1 − α dt) B(x_k) (a closed-form root in the vertical acceleration), robust over θ ∈ [1/m_up, 1/m_lo].
As the weighing shrinks m_up, a_brake grows and the operator may descend faster: the two innovations meet here.

**Terrain.** h is the clearance of the boulder's lowest point (scanned shape at the grasp pose) above a terrain
**envelope** (the shape model's heightfield, each point raised to the highest ground within 3 m, then smoothed). The
barrier's prediction of h'' includes the envelope's slope and curvature (h'' = a_z − ∇T·a_xy − v'Hv), and the operator's
sideways speed is limited to what the thrusters can stop within the envelope's 3 m (~1.3 cm/s).

**Gate.** Lift is refused until the claws hold the boulder; while it is being weighed the vertical force is capped at
the weighing maneuver's.

## The window and the video

The Boulder Pickup window (`app/pickup.py`) shows the sequence as a strip (Tare › Reach › Grip › Weigh › Decide ›
Lift › Fly), the mass decision as a card (NOT WEIGHED YET, WEIGHING, LIFT ✓, NOT LIFTED ✗), the mass with its ±2σ
band, the thrust and the boulder's clearance, and a 3D view in two looks (`app/scenes/pickup_scene.py`): detailed
(the real 5 cm Nightingale shape model, which agrees with the 10 cm physics heightfield within 10 cm for 94 % of the
points near the boulder; sunlight with the craft's and the boulder's shadows projected along the sun; plumes whose
length follows the commanded thrust; the boulder's trail; the keep-out layer 0.5 m above the ground once it is
lifted) or plain (MuJoCo's geoms). Only the drawing differs between them.
`scripts/pickup_video.py` renders a captioned one-minute presentation video from the same window
(`outs/pickup/presentation.mp4`): a 21 t boulder refused after weighing, a 17 t one lifted and flown by an
aggressive operator with the safety filter, the same dive without it, and the results below.

## 3. Results

**Design study** (rigid body, 40 boulders; 2 % gravity and thrust-scale errors, 1 cm ranging; [weigh_monte_carlo.png](images/weigh_monte_carlo.png)):

| Filter | RMS mass error | filter's own σ | avg NEES (95 % band 0.61–1.48) | median time to σ < 3 % |
|---|---|---|---|---|
| naive (proposal as written) | 3.67% | 0.15% | 677 | 63 s |
| + bias and thrust scale, 1 level | 3.58% | 3.64% | 0.96 | never |
| + bias and thrust scale, 2 levels | 3.80% | 3.40% | 1.21 | never |
| **tare, then weigh** | **0.28%** | **0.30%** | **0.88** | **63 s** |

The tare finds the thrust scale to 0.43% RMS. Ranging noise from 2 to 20 mm moves the error from
0.12% to 0.50% ([weigh_sensor.png](images/weigh_sensor.png)).

**Experiment 1** (MuJoCo, 40 boulders, scan 14–26 t, true = scan (1 ± 15 %); thrusters fixed for a 20 t boulder at the 1.3x
margin; the same boulders, errors and noise for every belief; [exp1_decisions.png](images/exp1_decisions.png), [exp1_lift_times.png](images/exp1_lift_times.png), [exp1_weighing.png](images/exp1_weighing.png)):

| Belief | correct lift | correct refusal | missed | unsafe lift | grasp failed | lift time (min) | thrust saturated in the lift (s) |
|---|---|---|---|---|---|---|---|
| oracle (true mass) | 22 | 17 | 0 | 0 | 1 | 17.2 | 64 |
| scan estimate | 18 | 14 | 4 | 3 | 1 | 17.7 | 141 |
| scan + 2σ (Project 1's rule) | 4 | 17 | 18 | 0 | 1 | 20.0 | 76 |
| **tare, weigh, decide** | 21 | 18 | 1 | 0 | 0 | 17.3 | 40 |

The other metrics of the proposal, for the boulders each belief lifted (the lift is the same law for all four, so they
barely differ; the weighing's cost shows in the time at the thrust limit above):

| Belief | peak arm tracking error | thrust impulse, whole run | grip slip |
|---|---|---|---|
| oracle (true mass) | 0.32 mrad | 2,908 N·s | 0.56 mm |
| scan estimate | 0.32 mrad | 3,050 N·s | 0.54 mm |
| scan + 2σ | 0.32 mrad | 3,228 N·s | 0.52 mm |
| **tare, weigh, decide** | 0.33 mrad | 3,291 N·s (with the 6-minute tare) | 0.58 mm |

**The weighing is consistent.** At the go / no-go, over all 40 boulders: NEES 1.06 (95 % band 0.61–1.48). The 21 it
lifted, weighed on through the lift: RMS error 0.23 %, filter σ 0.23 %, NEES 0.97 (band 0.49–1.69), decided after 53 s
on average. The 19 it rejected: σ ≈ 4.6 % at the decision (NEES 0.91), after 86 s on average (one used the full 5
minutes). Before the measurement's offset was modeled (section 4) the lifted ones were overconfident: RMS error
0.35 %, σ 0.25 %, NEES 1.89, one boulder 1.1 % off at 4σ. The decisions did not change. Its one miss is a 19.86 t boulder (0.7 % under the 20 t limit),
weighed to ±56 kg but not provably under the limit at 3σ within the 5-minute weighing: the safe default. With ±2σ decisions (first run) it also missed one, a 17.7 t boulder rejected after 24 s on a 2.5σ excursion. The tare found the thrust scale to 0.57% RMS in MuJoCo. Boulder 2
(too heavy) defeated Project 1's grasp for the three beliefs without a tare; Project 2 now aborts instead of attaching.

**Experiment 2** (MuJoCo, aggressive operator, 10 liftable boulders flown, filter on / off with identical noise;
[exp2_operator.png](images/exp2_operator.png)). 11 boulders were drawn: the grasp of one failed (both its runs aborted before the operator), so
the next one of the same random sequence took its place.

| | keep-out violations | ground hits | lowest clearance | thrust saturated | weighed mass at the end |
|---|---|---|---|---|---|
| filter on | 0 / 10 | 0 | 1.54 m | 0% of the time | 0.15% RMS error |
| filter off | 10 / 10 | 10 (up to 20 mm/s) | on the ground | 88% | 0.43% (weighing paused on the ground) |

The operator's raw commands exceeded the thrust limit 100% of the time; with the filter none were
sent. **Momentum** (thrusters, gravity, Coriolis, terrain off; the arm swinging out): RK4 conserves linear and angular
momentum to ~1e-11 of the arm's momentum; implicitfast drifts 4e-5 in 60 s, first order in dt.

## 4. Findings and fixes (what went wrong on the way, and why)

| Finding | Fix |
|---|---|
| The proposal's filter (thrust, gravity exact) is badly overconfident with 2 % model errors (NEES 677). | Bias and thrust-scale states; tare with the bus alone first. |
| Dropping the tare's k–b correlation (−0.9) when starting the weighing made σ 2–3x too pessimistic. | Carry the joint covariance into the weighing filter. |
| A 1-hour correlation time for the gravity error let it drift in the filter; σ 2x too pessimistic. | The error belongs to the site: effectively constant (1e5 s). |
| Project 1's palm–boulder weld (time constant 0.2 s) kept stretching for ~20 s after the grip (48 mm): MuJoCo scales a constraint's softness by the light body it joins (the palm). The weighing saw a "heavier" boulder. | Weld time constant 0.02 s: settles to 0.5 mm, then holds (Project 2's model only). |
| The palm's push lifts the bus ~1 cm/s at the grip; Project 1 planned the lift from that speed, and its bus fell 78 cm behind with the thrust saturated for 449 s. | 15 s settle after the grip for every belief; plan from the settled state (lift saturation 449 s → 0). |
| Weighing on the bus position: 9.5 % error, NEES 8.4 (the boulder hangs 5 m below; a 0.5° wobble moves the bus 3 cm about the center of mass). | Measure the center of mass from bus pose, joint angles and grasp, with the scan's mass (1.8 % → 0.3 %, consistent). |
| Using the controller's changing belief in that center of mass made it jump at the decision, and the outlier gate then rejected every measurement. | Fixed mass in the measurement; no gate (the innovations are consistent: mean NIS 3.0). |
| The pulsed tare with a 600 s height hold wandered 2 m and the stowed arm hit a large boulder. | 300 s hold: within 15 cm, thrust scale still to 0.3 %. |
| Project 1 placed boulders from 20 t up a few mm inside the terrain (the terrain pokes between hull vertices); MuJoCo launched them (10 cm/s at 30 t). | Raise the boulder until nothing penetrates (Project 2's model only). |
| Deciding at σ < 3 % rejected a liftable 19 t boulder (its +2σ bound was 20.5 t). | Sequential go / no-go. |
| Testing at ±2σ at every measurement was crossed by chance: a 17.7 t boulder rejected 24 s in, its estimate 2.5σ high. | ±3σ and at least 20 s of weighing. |
| The continuous-time barrier let 0.1 s pushes walk the boulder 2 cm below h_min. | Discrete-time barrier condition (holds at 0.5000 m). |
| A barrier along the terrain normal turned a "dive" into a downhill slide the thrusters could not stop; on the true rough terrain the local slope showed rocks too late. | Vertical barrier on a 3 m terrain envelope with slope and curvature terms; sideways speed limit. |
| Project 1 attaches after its last reach retry even without contact; the weld then yanked the boulder to a palm metres away. | Abort: "grasp failed" (no contact, or the bus pushed > 2 m off its hover point). |
| After the 6-minute tare the deploy aimed where the boulder had been (it creeps ~0.3 mm/s down the slope). | Recompute the pre-grasp pose after the tare. |
| The bus law switched to the weighed mass only once σ < 3 %; when the 3σ go came first it fed forward the worst case through the whole lift (seen in the window's "planned with" line). | Every controller switches at the go / no-go (regression test). |
| Momentum: MuJoCo's implicitfast integrator drifts 4e-5 (relative) in 60 s; RK4 holds it to 1e-11. | The model conserves momentum; the drift is the integrator's, first order in dt (a test checks both). |
| The lifted boulders' weighing was overconfident in MuJoCo (NEES 1.89; one boulder 1.1 % off at 4σ). The dynamics were exact (unmodeled acceleration 0.3 nm/s², 0.1 % of a 1 % mass error's): the measured point, the center of mass with the scan's mass, sits ~0.3 m off the true one for a boulder 26 % off its scan, and the assembly tilts a few degrees in the lift, so the point slid 35 mm about the true center. | Model the offset (z = p + m_rest D (1/M − 1/W_hat), an extended Kalman update): NEES 0.97 for the lifted, 1.06 at the decision. A test shows the bias without it. |
| Without the safety filter the operator holds the boulder on the ground for minutes, and it slides in contacts shorter than a control step. The filter read the ground's push as mass and bias: −5 t, or 27 t, at the end (the earlier filter: 8 to 21.5 t for true 14 to 18 t). | Pause the weighing (hold s, b, k; track p, v) whenever the boulder touched the ground during the control step; checking only at the 10 Hz control instants missed most sliding contacts. |
| Stow after the operator's flight sank the boulder to the ground: Project 1's stow holds the bus at the lift's end point, metres away by then, and the return saturated the thrusters; scaling the whole thrust vector to the limit cut the hover too (bus 6.4 m back, 5.5 m down). | Stow where the operator left it, and while braking keep the hover first (cut the correction, not the hover): the boulder stays ≥ 4.4 m up, the bus moves 0.3 m. Project 1's stow after a planned lift (Experiment 1) is unchanged. |
| With that model the position's uncertainty includes the mass's, and the start velocity mattered: it was the bus's, 8 mm/s off the center of mass's while the assembly still swung after the settle (σ 1 mm/s). One boulder weighed 45 % light for a few seconds (NEES 29 at its decision). | Start from the measured point's velocity (bus velocity and spin, joint rates) with the same offset model. |

## 5. Assumptions and limits

- Navigation gives the system's center of mass to 1 cm (1σ per axis) at 10 Hz and the bus velocity to 0.1 mm/s.
- Gravity-model error 2 % of |g| per axis and thrust-scale error 2 % (1σ); thruster execution noise 1 % / 0.3° per step.
- The arm is held stiff during the weighing; the boulder's shape is known from the scan (its density is not).
- Project 1's grasp is shape-dependent and occasionally misses; Project 2 detects that and aborts but does not fix it.
- Simulation fidelity: rigid bodies, MuJoCo soft contacts, implicitfast integration at 10 ms.
- A contact sense (the arm's wrist load) tells when the boulder touches the ground.
- Navigation computes the center of mass and its velocity from the bus pose and rates, the joint angles and rates
  and the grasp pose (the controller's model of the arm), with the scan's boulder mass; the filter models the offset
  this leaves (section 1).
