# Bennu Asteroid Defense: Autonomous Boulder Pickup

A spacecraft with a robotic arm picks up a boulder of about 20 tonnes from asteroid Bennu **without knowing its real mass**. It weighs the boulder, decides whether lifting is safe, and stops a human operator from flying it into the ground.

![A 21 t boulder is weighed and refused, then a 17 t boulder is lifted and flown](docs/images/demo.gif)

*Sped up from the [full demo video](docs/boulder_pickup_demo.mp4). First, a 21 t boulder is weighed and refused. Then a 17 t boulder is lifted and flown.*

## The problem

A gravity tractor is a spacecraft that slowly pulls an asteroid off course using its own gravity. Carrying a boulder makes it heavier, so it pulls harder.

Lifting that boulder is risky:

- A laser scan gives its mass only to about ±15%.
- The thrusters have only a 1.3x margin when lifting the spacecraft and a 20 t boulder.
- Bennu is too far away for live control from Earth.

## How it works

![Reach, weigh, lift and fly](docs/images/conops.jpg)

1. **Tare:** the spacecraft hovers alone and pulses its thrusters to learn how strong they really are.
2. **Reach and grip:** a 4-joint arm places a 3-claw gripper on the boulder.
3. **Weigh:** one steady push lifts the boulder slowly while a Kalman filter estimates its mass.
4. **Decide:** it lifts only if the boulder is under the limit at 3 sigma, and refuses if it is over. If it is still unsure after 5 minutes, it refuses.
5. **Lift:** a 3 m lift, planned with the weighed mass.
6. **Fly:** an operator can fly the boulder, and a safety filter corrects any command that would hit the ground or exceed the thrust limit.

The arm, contacts and spacecraft run in MuJoCo, on terrain built from NASA's shape model of the real OSIRIS-REx sample site.

## Results

**Lift decisions.** The same 40 boulders, with four ways of knowing the mass:

| Mass used | Unsafe lifts | Safe boulders refused | Failed grasps |
|---|---|---|---|
| Scan only | 3 | 4 | 1 |
| Scan plus a 2 sigma margin | 0 | 18 | 1 |
| **Weigh, then decide** | **0** | **1** | **0** |
| True mass (not available in reality) | 0 | 0 | 1 |

For the 21 boulders it lifted, the weighed mass had an RMS error of 0.23%.

**Safety filter.** An aggressive scripted operator flew 10 boulders, with and without the filter:

| | Hit the ground | Lowest clearance |
|---|---|---|
| Filter off | 10 of 10 | 0 m |
| **Filter on** | **0 of 10** | **1.54 m** |

![Boulder height and thrust with the filter on and off](docs/images/exp2_operator.png)

The full method, more results and what went wrong along the way are in [docs/boulder_pickup.md](docs/boulder_pickup.md).

## The full mission simulator

The pickup is one step of a larger simulator, which covers the whole mission: a spacecraft first hits Bennu to change its orbit, then the gravity tractor fine-tunes it.

![Mission control window](docs/images/mission_control.jpg)

It includes orbits from NASA JPL data, transfer planning, navigation filters, LQR and MPC control near the asteroid, and the change in Bennu's 2135 flyby of Earth. In the scenario shown, the planner predicts that the flyby moves from 186,945 km to 480,959 km.

**The impact scenario is made up for this project.** It is not a forecast for the real Bennu. Details are in [docs/mission_simulator.md](docs/mission_simulator.md).

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the packages.

```bash
uv sync
uv run python -m app.pickup            # boulder pickup window
uv run python -m app.pickup --demo     # the same, flown automatically
uv run pytest tests/test_pickup.py tests/test_pickup_mujoco.py
```

On Windows you can double-click `run_pickup_windows.bat` instead.

The full mission simulator also needs about 190 MB of orbit data, which it downloads and builds once. See the [setup steps](docs/mission_simulator.md#setup).

## Known limits

- Simulation only. Nothing here has run on hardware.
- Navigation is assumed to be accurate to 1 cm.
- The grip is treated as rigid, and gravity as constant over the site.

## Code

| Folder | Contents |
|---|---|
| `core/pickup/` | Mass filter, safety filter and pickup sequence |
| `core/` | Physics, guidance, control and mission planning |
| `app/` | The two windows and their 3D views |
| `scripts/` | Experiments, data download and figures |
| `tests/` | Automated tests |
| `docs/` | Details, results and [references](docs/references.md) |

## Team

Built by **Rishabh Malhotra** and **Ritesh Doijode**, who contributed equally, for Autonomous Space Robotics (Prof. Benjamin Riviere), NYU Tandon, Fall 2026. The code was developed with Claude (AI).

Two control functions in `core/control/dare.py` come from the course repository. Asteroid, spacecraft and sky data come from NASA and JPL, and the star catalogue from d3-celestial.

Licensed under [Apache 2.0](LICENSE).
