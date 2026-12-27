# SUMO junctions with protected turns

When a car approaches a crossroads, it occupies one incoming lane, waits at a stop line for a green indication and travels across an internal path to an outgoing arm. `JunctionEnv` models five isolated, right-hand-traffic junctions where those paths are built and checked inside SUMO. Each action asks the signal for a green **stage**, meaning a group of compatible vehicle movements that can run at the same time. The third layout, `protected_cross`, provides eight stages and serves as the starting point for the [first practical exercise](first-run.md). The two larger layouts introduce additional overlap stages so compatible turns can proceed alongside other movements without crossing or merging into an occupied lane.

![Five junction plans drawn from SUMO lane geometry at the same scale, with north up and each arm labelled by incoming and outgoing lane count.](results/junctions.svg)

| Layout | Arms | Incoming lanes | Controlled lane connections | Selectable green stages |
| --- | ---: | ---: | ---: | ---: |
| `urban_t` | 3 | 5 | 6 | 3 |
| `arterial_cross` | 4 | 8 | 14 | 4 |
| `protected_cross` | 4 | 14 | 14 | 8 |
| `skewed_arterial` | 4 | 18 | 18 | 10 |
| `five_leg` | 5 | 18 | 22 | 12 |

## Run one junction

Start from the checkout with your Python environment active and the Gymnasium extra installed through `python -m pip install -e ".[gymnasium]"`. On Windows, JunctionRL defaults to in-process `libsumo`, and you can also set the backend explicitly before running Python.

```powershell
$env:RL_TSC_BACKEND = "libsumo"
```

```python
from junctionrl.junction_env import JunctionEnv

with JunctionEnv("protected_cross", duration=900) as env:
    observation, info = env.reset(options={"sumo_seed": 1001})
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.baseline("fixed")
        observation, reward, terminated, truncated, info = env.step(action)
    print(info["traffic_metrics"])
```

The `with` block guarantees that SUMO shuts down cleanly even when an exception interrupts the loop. That matters on Windows because `libsumo` allows only one active simulation inside a Python process at a time, and forgetting to close an environment leaves the next `reset` raising a runtime error. Passing an unknown layout name fails immediately in the constructor with a `ValueError` listing the five valid keys.

At every step, the observation begins with one halting count per incoming lane, listed in the exact order stored in `env.network.lanes`. Five signal-clock entries follow those lane counts. Each decision holds the requested action for up to three simulated seconds by default (`decision_s=3`), shortening only the final step when fewer than three seconds remain in the episode. Read `env.stage_names` to match integer actions to plain-language stage labels. Passing `stage_indices` selects and reorders a subset of stages, provided every controlled lane connection receives green in at least one selected stage. For repeatable comparisons across controllers and seeds, see the [experiment runner](experiments-runner.md).

## Read an approach from entry to departure

To picture what a junction file describes before running a simulation, trace one vehicle on the north approach of `arterial_cross`. The road begins 220 m north of the signal at `(0, 220)` and runs south at 50 km/h along edge `iN`. That incoming edge carries three lanes numbered from zero on the kerbside (rightmost) edge to two beside the centre line. In the table below, the lane notation `[W/S] [S] [E]` maps directly onto those three lanes. A driver in lane 0 may turn right to `oW` or travel straight to `oS`, a driver in lane 1 continues straight to `oS` and a driver in lane 2 enters an exclusive left-turn lane bound for `oE`. Two outgoing lanes on `oS` receive the straight movements from lanes 0 and 1 separately so drivers do not fight for one exit lane inside the junction.

The table records every arm endpoint in metres east and north of the junction centre at `(0, 0)`. SUMO places each stop line where the incoming edge meets the intersection box.

| Layout | Arm | Endpoint in m | Speed in km/h | Destinations by incoming lane | Outgoing lanes |
| --- | --- | --- | ---: | --- | ---: |
| `urban_t` | E | (150, 0) | 40 | `[W] [S]` | 1 |
| | S | (0, −125) | 30 | `[E] [W]` | 1 |
| | W | (−160, 0) | 40 | `[S/E]` | 1 |
| `arterial_cross` | N | (0, 220) | 50 | `[W/S] [S] [E]` | 2 |
| | E | (155, 0) | 30 | `[N/W/S]` | 1 |
| | S | (0, −200) | 50 | `[E/N] [N] [W]` | 2 |
| | W | (−145, 0) | 30 | `[S/E/N]` | 1 |
| `protected_cross` | N | (0, 220) | 40 | `[W] [S] [S] [E]` | 2 |
| | E | (180, 0) | 40 | `[N] [W] [S]` | 1 |
| | S | (0, −200) | 40 | `[E] [N] [N] [W]` | 2 |
| | W | (−185, 0) | 40 | `[S] [E] [N]` | 1 |
| `skewed_arterial` | N | (52, 260) | 50 | `[W] [S] [S] [E] [E]` | 2 |
| | E | (240, 80) | 40 | `[N] [W] [W] [S]` | 2 |
| | S | (−50, −250) | 50 | `[E] [N] [N] [W] [W]` | 2 |
| | W | (−225, −75) | 40 | `[S] [E] [E] [N]` | 2 |
| `five_leg` | N | (0, 230) | 40 | `[W] [S] [S] [E]` | 2 |
| | E | (250, −46) | 50 | `[NE/N] [W] [W] [S]` | 2 |
| | S | (−24, −225) | 40 | `[E/NE] [N] [N] [W]` | 2 |
| | W | (−225, 41) | 50 | `[S] [E] [E] [NE/N]` | 2 |
| | NE | (120, 100) | 30 | `[N/W] [S]` | 1 |

Each layout isolates a different geometric challenge. `urban_t` gives the east approach an exclusive left-turn lane into the side street while separating left and right movements on the south stem. `arterial_cross` introduces a two-lane arterial with protected left turns, leaving the east and west side streets on single shared lanes served by split phasing so through and turning traffic can leave without opposing conflicts. `protected_cross` separates left, through and right turns on all four approaches, enabling both paired opposing phases and single-approach split stages. `skewed_arterial` shifts the crossing angle to roughly 60 degrees and provides dual north and south left-turn lanes feeding distinct receiving lanes. `five_leg` adds a northeast spur reachable from E, S and W with exits toward N, W and S while prohibiting tighter movements into or out of that spur. The stage definitions follow the protected-only left-turn and split-phasing conventions described in the [FHWA Traffic Signal Timing Manual](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter4.htm).

## Demand and turn probabilities

Knowing which movements exist is only half of reading a junction. You also need to know where arriving vehicles want to go, because a heavy protected left turn alters stage demand far differently from a steady through stream. The table lists conditional destination probabilities given a scheduled arrival on each approach. Only legal outgoing arms appear, and every row sums to 100 per cent.

| Layout | N | E | S | W | NE |
| --- | --- | --- | --- | --- | --- |
| `urban_t` | | W 82, S 18 | E 58, W 42 | S 16, E 84 | |
| `arterial_cross` | W 12, S 68, E 20 | N 32, W 34, S 34 | E 10, N 74, W 16 | S 30, E 42, N 28 | |
| `protected_cross` | W 12, S 65, E 23 | N 17, W 61, S 22 | E 16, N 65, W 19 | S 16, E 62, N 22 | |
| `skewed_arterial` | W 12, S 54, E 34 | N 17, W 62, S 21 | E 13, N 57, W 30 | S 16, E 61, N 23 | |
| `five_leg` | W 12, S 63, E 25 | NE 13, N 12, W 55, S 20 | E 14, NE 9, N 59, W 18 | S 13, E 63, NE 10, N 14 | N 30, W 52, S 18 |

The cardinal arms draw departure times from the chosen `DemandProfile` using one seeded Bernoulli trial per second and approach. `urban_t` omits the missing north arm while keeping the remaining streams aligned to the same seed. On `five_leg`, the northeast spur generates its own seeded arrival stream at an hourly rate in each bin equal to 45 per cent of the mean of the east and west hourly rates. Each approach selects vehicle destinations from its own seeded random stream so changes on one leg leave the others undisturbed.

When SUMO inserts a vehicle, `departLane="best"` places it in an available lane that minimises future lane changes toward its assigned exit. See [SUMO vehicle and route definitions](https://sumo.dlr.de/docs/Definition_of_Vehicles,_Vehicle_Types,_and_Routes.html#departlane) for lane-choice rules. All five layouts rely on synthetic geometry, speeds, turn shares and signal timing. Dedicated turn lanes run the full length of each modelled approach, and by default the fleet contains motor vehicles entering and leaving isolated terminal edges. To introduce walkers or mixed vehicle classes, see [pedestrians and vehicle composition](pedestrians.md).

## Signal stages and fixed cycles

Stage indices are zero-based positions in each layout's full catalogue. Both the fallback signal programme written into the SUMO network XML and `env.baseline("fixed")` cycle through the sequences below. Under default timing, each stage receives 24 seconds of green followed by 3 seconds of amber and 3 seconds of all-red, producing the cycle lengths listed in the final column. Responsive controllers may choose any stage in the full catalogue, including overlap and split stages absent from the default fixed cycle. Whenever the stage changes, every movement leaving green shows amber before the all-red interval.

| Layout | Fixed cycle by stage index | Sequence | Cycle in seconds |
| --- | --- | --- | ---: |
| `urban_t` | 0, 1, 2 | E–W main street, E split, S split | 90 |
| `arterial_cross` | 0, 1, 2, 3 | N–S through and right, N–S protected left, E split, W split | 120 |
| `protected_cross` | 2, 0, 3, 1 | N–S protected left, N–S through and right, E–W protected left, E–W through and right | 120 |
| `skewed_arterial` | 2, 0, 3, 1 | N–S dual left with side-street rights, N–S through and right, E–W protected left with outer rights, E–W through and right | 120 |
| `five_leg` | 0, 1, 2, 3, 4 | N, E, S, W and NE split in turn, each with compatible perimeter turns | 150 |

Before a junction reaches the simulator, `build_network` runs `netconvert` to generate the internal lane geometry and conflict matrix. The builder maps every controlled traffic-light link back to that matrix, checks both directions of every pair of links given green together and rejects any stage containing a crossing or merging conflict. It also checks that the default fixed cycle gives green to every legal connection. Green indications use SUMO's priority `G` so protected drivers enter without yielding inside the box, while all remaining links display red `r`. On shared lanes such as `[W/S]` on `arterial_cross`, a single lane-level queue count hides whether the front vehicle intends to turn or continue straight. For that reason, `env.baseline("queue")` credits a lane to a stage only when every legal connection leaving that lane is green. See [SUMO road networks](https://sumo.dlr.de/docs/Networks/SUMO_Road_Networks.html#requests) and [SUMO traffic lights](https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html) for the underlying XML format.

## Import a single signalised SUMO junction

Choose **Import SUMO junction** in the [Workbench](gui.md#import-a-single-signalised-sumo-junction) or use the commands below. Bring a UTF-8 `.net.xml` and, if you have scheduled departures, a `.rou.xml`. You can also open a portable junction JSON file on its own.

### Which networks work?

Use a vehicle-only network with **one signalised intersection**, one controller and one static programme starting at phase zero with zero offset. Road endpoints and unambiguous exit continuations are allowed. Each controlled movement needs its own signal index. The importer reads the geometry, controlled links, programme and conflicts with [sumolib](https://eclipse.dev/sumo/docs/Tools/Sumolib.html).

- Use at least two distinct protected green stages covering all controlled movements. Each [SUMO phase](https://eclipse.dev/sumo/docs/Simulation/Traffic_Lights.html) must have a positive whole-second duration. Follow each green (`G` or `r` for each link) with matching amber (every `G` becomes `y`) and then all red. Use the same amber duration throughout and the same all-red duration throughout. These clearance phases are locked.
- JunctionRL checks the network's [conflict matrix](https://eclipse.dev/sumo/docs/Networks/SUMO_Road_Networks.html#requests) and rejects conflicting greens and protected movements merging into the same lane. This assumes SUMO's conflict data describe the junction correctly. Review the movements yourself, especially after manual XML edits. A successful import does not certify the geometry or establish safe timings for real traffic.
- Select at least two stages in source order, keeping every movement covered. Controller timing is separate from the programme's green durations. Defaults are 6 s minimum, 45 s maximum and a 24 s fixed reference threshold. Set positive whole seconds with the threshold between the bounds. The fixed controller checks the threshold at decision boundaries, so actual green duration can differ.

### Portable worked examples (both demand paths)

Start in the extracted source archive with [SUMO support](install.md) installed. The original synthetic files under `examples/junctions/` use the project's MIT licence. Try the three-arm example below, or replace both XML filenames with `skewed-four.net.xml` and `skewed-four.rou.xml` for a four-arm junction with an exit bend.

**Fixed departures.** Inspect the movements and demand before saving. The supplied file lists eight vehicles, with the last departure at 39 seconds.

```sh
junctionrl junction review --network examples/junctions/three.net.xml --routes examples/junctions/three.rou.xml
junctionrl junction save --workspace my-study --name "Three-arm fixed" --network examples/junctions/three.net.xml --routes examples/junctions/three.rou.xml
```

Use explicit passenger vehicles in departure order with nonnegative times in seconds, down to millisecond precision. Each [vehicle](https://eclipse.dev/sumo/docs/Definition_of_Vehicles,_Vehicle_Types,_and_Routes.html) needs one inline route or a route defined earlier. Start with an incoming edge and a reachable outgoing edge. Further edges must follow unambiguous exits. Automatic or manual seeds can change while the supplied departures repeat across training, validation and evaluation. Treat these as repeated use of the same traffic schedule. Departures at or beyond the episode horizon fall outside the run.

**Generated demand.** Leave out the route file. Review the approach volumes and turning fractions in `three-generated.json`. For example, `quartz.in` has an expected 400 vehicles per hour, with 25% going to `birch+out` and 75% to `ceramic-out`.

```sh
junctionrl junction review --network examples/junctions/three.net.xml --settings examples/junctions/three-generated.json
junctionrl junction save --workspace my-study --name "Three-arm generated" --network examples/junctions/three.net.xml --settings examples/junctions/three-generated.json
```

Each approach has one arrival trial per second, with probability equal to the hourly rate divided by 3,600. The traffic seed drives arrivals and turns. To change timing or select stages, add `timing` or `stage_indices` to the settings JSON. Stage indices start at zero. The timing keys are `minimum_green_s`, `fixed_green_s` and `maximum_green_s`.

**Move the junction to a second workspace.** Run `junctionrl junction list --workspace my-study`. Copy the full 64-character `sha256` for one saved name. In a POSIX shell, run `read -r digest`, paste the digest and press Enter. In PowerShell, run `$digest = Read-Host 'Junction SHA-256'` instead. Choose a new output filename to avoid overwriting an earlier export.

```sh
junctionrl junction export --workspace my-study --sha256 "$digest" --output three-bundle.json
junctionrl junction import --workspace clean-workspace --bundle three-bundle.json
junctionrl junction config --workspace clean-workspace --sha256 "$digest"
```

Review reads the files locally. Saving a new revision checks 30 simulated seconds in SUMO using seed 42, with a 20-second process timeout. Import into a fresh workspace verifies the digest, reconstructs the review and runs that local check. A workspace can reuse the check for an identical revision. The final command prints a starter configuration. It does not start training.

### Study settings and limitations

- **Use in Designer** and `junctionrl junction config` start from the short PPO demo with `queue_sum`, 108 s episodes and decisions every 9 s. For a research study, choose the horizon, learning settings, reward, traffic schedule, validation frequency and recording profile explicitly.
- Imported studies use `environment.kind = junction`, `scenario = imported` and `demand = imported`. The version 1 `junctionrl.sumo-junction` bundle in `environment.imported` contains the original XML, settings, reviewed lane and stage order and a SHA-256 digest. Change timing, demand and stage selection through review, then save a new revision.
- Use the fixed and queue baselines. For an import, the queue baseline counts a lane once if any of its movements has green in that stage. The first vehicle in a shared lane may be waiting for a different movement. Extra reference controllers, detector dropout, pedestrians and custom fleet composition are unavailable. Both raw and `traffic_v1` inputs and the minimal, research and diagnostic recording profiles are supported. Exact replay, counterfactual branching, observation projection and offline batch learning are unavailable.
- Start with `queue_sum` or `queue_squared`. The `total_delay` reward and rewards requiring pedestrian data or built-in demand normalisation are unavailable. Downstream rewards require mapped outgoing lanes. These restrictions also apply to individual terms in a reward combination.
- **Before sharing**, check the name and both XML files for sensitive data. Comments can contain absolute paths from `netconvert`. The bundle preserves these comments. Clean the source and save a fresh revision before sharing. Each [Batch submission or retry](cloud-budget.md) requires separate permission to transfer the reviewed bundle.

### NetEdit remedies for rejected imports

| Problem | What to change |
| --- | --- |
| Multiple controllers, forks or a nonzero offset | In NetEdit, isolate one intersection and export a single static programme starting at zero. |
| Permissive `g`, shared signal indices or conflicting greens | Review the TLS connections in NetEdit. Give each movement a separate index and separate conflicting movements into protected stages. |
| Missing clearance or an uncovered movement | Restore the matching amber and all-red phases after each green. Select a stage that serves the missing link. |
| Unknown route, `vType` or external include | Supply explicit vehicles and self-contained routes. Check that the route's first turn exists and that each subsequent edge follows an unambiguous exit. |
| Zero traffic or invalid splits | Set each approach to 0–3,600 vehicles per hour, with at least one positive rate. Include every reachable exit and give its fraction between 0 and 1. Each approach's fractions must sum to 1. |
| Files too large | The two XML files together may occupy 2 MiB and the canonical bundle 3 MiB. Remove unused geometry or define a repeated route once and refer to it by name. |

Next, work through [stage requests and clearance](stages.md) to trace how the one-second clock turns stage choices into driver indications, or visit [layouts](layouts.md) to see how changing approach length, lane counts and shared turns alters controller behaviour.
