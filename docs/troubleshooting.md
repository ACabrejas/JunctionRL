# Diagnose setup, training, evaluation and replay errors

When a simulation or training run stops unexpectedly, begin with the first error message and confirm which Python interpreter and checkout are active. Guessing at a fix often hides the original cause or risks overwriting evidence you still need. Keep the existing run directory intact, avoid bypassing integrity checks and work through the section below that matches what you saw.

## Command missing or pointing at the wrong checkout

A shell can have more than one Python installation on its search path, so running `junctionrl` may invoke an older environment or fail to locate the command altogether. From the directory containing `pyproject.toml`, print both the interpreter path and the imported package location.

```sh
python -c "import sys, junctionrl; print(sys.executable, junctionrl.__file__)"
python -m pip show junctionrl
```

Both outputs should point inside the virtual environment and checkout you intend to use. Whenever the shell selects another Python, call the environment's executable directly (for example `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux). After switching to a newer checkout or editing extras, reinstall the matching extra in that same environment before re-running your command.

## SUMO opens a window or asks for network access

JunctionRL selects `libsumo` on Windows and `traci` on Linux by default. The `RL_TSC_BACKEND` environment variable controls this choice. Other operating systems also default to `traci`. We have no release checks for macOS. Because `traci` launches SUMO as a separate process communicating over a local socket, firewall software sometimes raises a network prompt. Keep firewall protections enabled. On Windows, headless runs avoid that separate socket process by using in-process `libsumo`. In PowerShell, set the backend explicitly before invoking Python.

```powershell
$env:RL_TSC_BACKEND = 'libsumo'
```

If a visual window opens when you expected headless execution, verify that the command omits `--gui`, because `junctionrl.watch --gui` explicitly switches to `sumo-gui` over `traci` regardless of `RL_TSC_BACKEND`. When running multiple headless simulations in parallel under `libsumo`, give each simulation its own Python process. `src/junctionrl/sumo.py` checks `libsumo.isLoaded()` and raises a `RuntimeError` if a second simulation attempts to open inside the same process.

## Import error for an optional learning library

Core dataset inspection works with the base `junctionrl` package, while simulator and learning features live in optional extras declared in `pyproject.toml`. Missing `gymnasium`, `numpy`, `stable_baselines3`, `torch`, `yaml` or `tensorboard` usually means the environment lacks `.[experiment]`. The four SB3-Contrib providers (`trpo`, `recurrent_ppo`, `maskable_ppo` and `qrdqn`) require `.[advanced]`. PyTorch offline training methods require `.[batch]`, and the default repository `Dockerfile` omits all three of those extras beyond `.[experiment]`.

Running `junctionrl algorithms` reads registry metadata from `src/junctionrl/experiments/algorithms.py` and `src/junctionrl/online_registry.py` without importing PyTorch or SB3-Contrib. Seeing a method listed there therefore confirms that the name is registered, while loading or training it still requires the matching optional extra. Run `python -m pip check` to catch broken dependency versions, and restart any running Jupyter kernel after installing or upgrading packages so Python loads the fresh modules.

## Simulator rejects a stage, mask or loaded model

Before loading a saved model into an environment, compare `manifest.json` against the target environment's action space, stage order, observation length and signal timing. Two layouts can assign different physical movements to the same numeric stage index, so running a checkpoint trained on one layout inside another produces nonsensical switching even when the vector lengths happen to match.

Action spaces also restrict which learners can train on a given layout. Two-stage crossroads and generated junctions accept a single discrete stage request. Corridors expose a joint discrete vector with one integer per traffic light. Single-signal learners such as `dqn`, `qrdqn`, `double_dqn`, `dueling_dqn`, `double_dueling_dqn`, `c51`, `rainbow` and `discrete_sac` raise a validation error during configuration normalisation if paired with a `corridor` environment. Request masks carry their own boundary. Selecting `maskable_ppo` alongside a positive `pedestrians` rate fails validation because pedestrian calls can pause the vehicle clock during a hold. For recurrent or masked checkpoint playback, always use the runner's inference path documented in [watching a SUMO controller](watch.md).

## Reward calculation fails or misses inputs

When rescoring recorded data with `junctionrl.reward_catalog`, check every field name and parameter against the [reward reference](reward-reference.md). Catalogue equations can require pedestrian counts, downstream lane readings or values from the preceding interval, along with strictly positive denominators and explicit reward parameters. Missing sensor columns cannot be reconstructed afterwards from a scalar reward value. Keeping the original compressed experience dataset lets you test alternative definitions whenever the required measurements were captured during collection.

## Training stopped or left a locked directory

Start by inspecting `manifest.json` and `policies/<seed>/latest.json` inside the run directory. The commands `train`, `resume`, `evaluate`, `report` and `sweep` acquire an operating-system lock file named `.lock` using `msvcrt` on Windows or `fcntl` on POSIX (`src/junctionrl/experiments/storage.py`). If another command is still active on that directory, wait for it to finish and release the lock. An interrupted process releases its OS lock automatically.

For a stopped training run, continue with the exact matching checkout and dependency versions.

```sh
junctionrl resume --run RUN
```

Review [runner recovery details](runner-reference.md) before judging the resulting curve. An unfinished episode starts again with the same traffic seed. Its earlier decisions do not count towards a completed episode or a published trajectory. Their number appears in `discarded_decisions_on_resume`. An off-policy learner retains those transitions in replay and marks the interruption as a boundary. It can therefore sample the early part of that traffic sequence more often. Restoring the model also reseeds the learner, so keep the interruption record when comparing runs. Uncommitted episode blocks remain in `experience/.pending/` until the next checkpoint commits, and abandoned blocks are renamed with a `.discarded` suffix that still counts towards the dataset `byte_limit`. If `diagnostics.jsonl` is shorter than the committed `diagnostic_bytes` offset in `state.json`, or if committed and pending shards disagree with the saved episode prefix, recovery halts deliberately. Treat a failed SHA-256 checksum or metadata mismatch as evidence of a damaged or partial copy, and inspect the archive or original producer. Never bypass an integrity check.

For an interrupted standalone collection job, repeat the exact same `junctionrl collect` command so it skips committed episode IDs and fills missing sequential seeds. For an interrupted multi-task sweep, repeat `python -m junctionrl.sweep` with the identical plan and root as explained in [local sweeps](sweeps.md).

## Report is missing a curve or shows undefined metrics

Optimisation curves in `policies/<seed>/diagnostics.jsonl` begin only after the learner performs an actual optimiser update. During an off-policy warm-up period before `learning_starts` is reached, zero gradient steps occur and `diagnostics.jsonl` remains empty. Check the training budget against `n_steps` or `learning_starts`, then inspect the JSON lines and recorded keys in `diagnostics.jsonl`. If a provider emits NaN or infinity, `src/junctionrl/experiments/diagnostics.py` withholds that key from `metrics` and lists it under `nonfinite` so every line remains valid JSON. A policy with no retained optimiser history can still report episode metrics.

On the traffic side, `mean_arrival_time_loss_s` and `mean_arrival_wait_s` return `None` when zero vehicles complete their trips before the episode ends, which leaves arrival-based averages undefined. Finally, if `junctionrl report` reports that checkpoints changed, `latest.json` has moved ahead of `evaluation.json`, so run `junctionrl evaluate --run RUN` again before regenerating the report.

## Queues look shorter while fewer vehicles arrive

A falling queue count inside a junction can hide upstream blocking. Recall the fairness check from [foundations](foundations.md) and examine `scheduled`, `inserted` and `arrived` counts together before declaring an improvement. If a controller starves one approach while clearing another, queues can back up to the entry edge and prevent scheduled vehicles from entering the network at all. Inspect waiting time before entry, vehicles remaining at the horizon and per-approach statistics alongside a matched replay before attributing a lower mean queue to better control.

## Replay or counterfactual branch diverges

Verified replay and branching require Windows, in-process `libsumo` 1.29.0, cars only, zero pedestrians, default signal timing and unmodified stage sets. Calling replay functions on Linux `traci` raises a `RuntimeError`. When a qualified Windows replay diverges, compare the simulator version, platform, network and route SHA-256 hashes, demand sequence, controller state and signal timing against the source recipe. Start by inspecting the first divergent second, leaving the final episode score for later, because small insertion shifts propagate rapidly across downstream queues. Whenever the reference continuation fails to reproduce every recorded field, exclude alternative branches built from that fork and follow the verification procedure in [replay and branching](reconstruction.md).

## Workbench operator Q&A (0.6.0)

These questions cover the browser Workbench from 0.6.0 through 0.6.7 (**Home**, **Studies**, **Execution**, **Results**, **Notebook**, and **Settings**). For full walkthroughs, see the [Workbench guide](gui.md), [external-agent study guide](study.md), [notebook guide](research.md), and [cloud spending controls](cloud-budget.md).

### Authoring, presets, seeds, and Review & jobs

#### Why is **Review & jobs →** or **Run locally** blocked, or why is **Study budget** marked stale?
A draft cannot launch while validation errors remain (such as overlapping training, validation, and held-out seeds, duplicate variants, or a non-CPU device). Open the error summary and choose **Go to setting** to expand hidden sections and jump straight to the problem field. If local execution says `Choose CPU in Controller to prepare local execution.`, switch the device to CPU in **Controller**. **Study budget** keeps the last valid estimate visible and marks it stale until you fix the error.

*Limit on inference:* **Study budget** shows planned simulated seconds and explicit recording caps, not wall-clock runtime or total disk space for models, logs, and reports.

#### Why did changing the decision interval (for example from 9 s to 6 s) also change the discount half-life and reference timings?
Keeping the same per-decision discount `gamma` across different intervals changes its physical-time half-life (for example, `gamma = 0.99` is about 621 s at 9 s intervals versus 414 s at 6 s intervals). Reference controllers also switch at the new interval. Check the physical-time link in **Controller** and the exposure recap in **Study review** before launching.

*Limit on inference:* Changing the interval without matching physical-time discounting compares two full timing setups, not learner reaction speed alone.

#### Should I use **More ▾ → Export draft** or **Review & jobs → Export definition**?
Use **Review & jobs → Share or import study definition → Export definition** to save `junctionrl-definition.json` for **Home → Import definition**. It opens as a new independent one-worker draft with its own ID while leaving existing drafts untouched. Use **More ▾ → Export draft** / **Import draft** only for in-progress local edits tied to the same local reference. Invalid or wrong-source imports leave existing drafts intact; **Undo** and **Reset to demonstration** (or **Reset to source**) revert accidental edits.

#### Another tab updated a draft, or a save timed out—how do I avoid losing edits?
Reopening a clean saved draft by link or picker refreshes automatically to the latest workspace revision; if that draft was removed, Workbench shows **Draft unavailable**. If you have unsaved edits or see **Save outcome unknown**, choose **Compare with saved draft** to inspect what changed without overwriting local work, then refresh into an independent copy or save explicitly.

#### Why does `queue_sum` give a different number in native vs. weighted scoring, or differ from `queue_pln`?
Native junction `queue_sum` sums negative lane queues every second across the decision interval (vehicle-seconds, equivalent to `queue_integral`). Weighted or snapshot `queue_sum` evaluates the ending queue at the endpoint only. `queue_pln` divides the negative ending queue by the actual hold duration (vehicles per second). Check **Controller** and the [reward reference](reward-reference.md) before comparing raw reward magnitudes across formulas.

#### Why are PPO updates zero, batch sizes flagged, or controller / detector-dropout options unavailable?
In **Controller**, clear any saved override to restore the algorithm's provider default. Check **Study review** warnings when `n_steps` or `learning_starts` exceeds the training budget. Protocol limits still apply: `maskable_ppo` requires `pedestrians=0`, single-signal learners reject corridors, and extended references (`webster`, `actuated`, `pressure`) plus paired detector dropout require vehicle-only 1 s staged junctions such as the [Tempe i744 benchmark](benchmark-tempe.md).

### Execution, local queue, cancellation, and recovery

#### **Execution** shows `Queued`, `No recent observation`, or live decisions ahead of saved checkpoints—is training stuck?
**Execution** separates live attempt activity from durable committed checkpoints. A `queued` job waits its turn; while `running`, live learner observations can move ahead of the last checkpoint until the next save completes. Check the stage, per-seed episode progress against the target, and the output/error log tail (which scrolls independently).

*Limit on inference:* **Never infer completion, remaining runtime, or failure from silence alone.** Only committed checkpoints survive interruption; unfinished episodes restart from their traffic seed on recovery.

#### Recovery says `Recovery is blocked for this attempt`—how do I continue?
Recovery stops when an explicit recording `byte_limit` cap is exhausted or when a job belongs to an external-agent study:

- **Exhausted recording cap:** Do not retry the blocked attempt. For external studies, run `junctionrl study copy-without-cap` to draft a linked copy for fresh review; in the Workbench, create a new draft with a larger cap or omit `byte_limit` to use per-volume free-space reserves (`JUNCTIONRL_LOCAL_RESERVE_BYTES`, default `512 MiB`, active even when recording is off).
- **External-agent study:** Recover via `junctionrl study` using the approved `studyId` ([study guide](study.md)).
- **Completed variants:** Finished variants remain inspectable via **Open results**.

#### What happens if I close the browser, confirm twice, or click **Cancel**?
Closing the browser leaves the local server and job running; reopen the same workspace and **Execution** to reconnect to the same attempt. Within one local server, simultaneous confirmations for the same draft and definition accept one job and reject the duplicate with HTTP 409 naming the winning job—use **Check job** to open that attempt rather than submitting again. Clicking **Cancel** opens **Cancel this job?**, explains the checkpoint risk, and requires confirming the current job identity before stopping.

### Offline deployment and Google Cloud Batch

#### Why did my offline Batch/Slurm ZIP invalidate, or why is **Review Google Batch** blocked even with credits?
Changing the scheduler target (Batch or Slurm), variant, or worker count invalidates any prepared ZIP so you cannot download a stale bundle; prepare it again after edits.

For Google Cloud Batch, normal Workbench startup stays disconnected with **Settings → Cloud → Allow cloud spending** defaulting to **Saved · Off** and a zero limit, blocking all billable submissions, retries, and credit-funded jobs. Open **Settings → Cloud** to use **Connect Google Cloud** and **Check readiness** with your existing `gcloud` sign-in (or **Change project** / **Disconnect** when switching targets; any connect, check, or disconnect rotates the session and requires a fresh review). Local studies, `--batch-preview`, **Batch history**, and cancellation stay available while spending is off. In `--batch-preview` mode, provider actions stay read-only regardless of workspace settings. See [cloud spending controls](cloud-budget.md), [deployment](deployment.md), and the [user-owned worker image guide](batch-worker.md).

#### A Batch submission timed out, a download failed, or **Batch history** shows `Unknown` generation—what should I do?
Do not resubmit blindly. Open **Execution → Batch history** and use **Reconnect**, **Refresh status**, or **View logs** to check the provider state. **Review Google Batch** shows **Saved settings revision**, **Task limit (seconds)** (`1` to `1,209,600` seconds, separate from total turnaround), **Learner workers**, and **Estimates and free space**, and rejects confirmation if cloud settings, account, target, or resources changed. Use **Reconcile local reservation…** only when the receipt permits local reconciliation (`budget.can_reconcile_locally`). After confirmed cancellation or failure, **Review retry** starts a fresh review with a new estimate and approval (retries do not resume a lost VM).

After scheduler success, use **Find archive** to list candidate archives scoped under the approved attempt, then choose **Retrieve and verify** (or **Retry transfer** without retraining if a download fails; downloads use a `120 + ceil(size / 1,000,000)`-second non-resumable timeout and direct Python `BatchOperator.retrieve()` retries need a fresh empty destination directory). Verification checks archive digests, versioned report summaries, and exact decimal `archive_generation` (`Unknown` appears for legacy or unversioned receipts; changing the object name or generation after a pinned retrieval blocks silent replacement) before **Open verified results** → **Trust and import**. Retrieval can incur transfer charges even when spending is off. Live Batch remains experimental.

#### Why did Batch warn about 64 MiB metadata, off-policy replay storage, or multi-worker timeout risk?
Every retained checkpoint repeats cumulative episode rows in `state.json` (counted cumulatively against the 64 MiB retrieval metadata cap; record size varies by layout), and off-policy algorithms save `replay.pkl.gz` in every checkpoint (which can breach the 1 GB download cap at large buffer or checkpoint counts). In addition, `validate-checkpoints`, `evaluate`, and `report` run serially on 1 vCPU while billing all allocated `workers`, and hitting **Task limit (seconds)** or OOM loses an attempt with no partial archive uploaded. Measure a shorter matching pilot first, raise `checkpoint_every_episodes`, and keep **Saves and validation** set to **Periodic** or **Final only** before approving spend. JunctionRL never changes your settings automatically.

### Results, Inspector, Notebook, and Display

#### Why is a comparison withheld or marked provisional, or why did the difference change?
Check three things before interpreting **Compare** or **Final evaluation**:

1. **Selected draw and reference:** Following **Inspect** from **Compare** carries the selected held-out draw into **Overview → Final evaluation** across reload, and **Back** restores **Compare**'s draw, metric, and reference. Single-draw figures differ from multi-draw averages, and switching between **Fixed** and **Queue** changes signed differences (`Δ = learner − reference`).
2. **Routes and schedules:** Conflicting route digests or missing/differing scheduled vehicle counts withhold pairing (recorded in the exported CSV `route_check` column). Missing route digests permit **provisional** descriptive differences only.
3. **Service counts:** Read **Learner outcomes and service counts** (`scheduled`, `inserted`, `arrived`, unadmitted, and unfinished counts) before judging queue or time-loss reductions.

*Limit on inference:* A single learner seed cannot show cross-seed spread or rank methods (spread is withheld for single or duplicate seeds). On `tempe_i744`, paired detector-dropout deltas apply only to the learner, Queue, and Max-pressure; Fixed, Webster, and Detector-actuated remain clean-only.

#### Why does **Training decisions** show a different episode, block inspection, or ignore arrow keys?
- **Training vs. held-out:** **Training decisions** in **Inspector** always shows recorded training episodes, not held-out evaluation draws.
- **When inspection is unavailable:** Detailed inspection requires a `research` recording with committed episodes and the native observation layout. A custom `observation_profile` blocks decision inspection, while a reviewed `reward_combination` is recalculated automatically in the inspector (exact simulator replay remains unavailable for both). If recording was disabled or non-research, **Results** stays readable without decision inspection.
- **Keyboard & labels:** Focus a decision tile first to step with `ArrowLeft`, `ArrowRight`, `Home`, and `End`. Timelines and citations show time spans first (for example `36–39 s`); zero-based interval indices appear only in raw citation details.

#### How do I correct a **Notebook** entry, export it, or avoid accidental training from **Plan investigation →**?
- **Correct & export:** Open the note and choose **Append entry** (or **Append with selected evidence** when intervals are pinned) to add a correction without erasing prior entries. Use **Export note (JSON) ↓** to save the note with its revision chain and citations.
- **Moved or changed files:** Relocating one intact copy within the same workspace still verifies. Missing, altered, or ambiguous duplicate copies flag the citation and disable **Plan investigation →** until resolved.
- **Proposal vs. execution:** **Propose only** saves an investigation proposal without creating a draft or running training; accepting the proposal creates a draft. **Run and report…** requires explicit confirmation for one local CPU study. If commentary fails after measurements finish, **Retry commentary** reuses the saved evidence with no new training.

#### How do I disable single-key shortcuts or adjust table density?
Open **Settings → Display** to toggle **Single-key shortcuts (`/ for search, ? for help`)** or **Compact rows**. Display changes save immediately in the browser; **Settings → Cloud** changes require **Save changes** (or **Reload** to discard unsaved cloud edits).

### Automatic seeds, validation history, and supplemental scoring

#### Why don't I see seed lists in a new demo, and how do I repeat a fixed set or edit exact seeds?
New generated drafts default **Study → Learners and traffic → Training traffic** to **Vary traffic** so resizing episodes never requires manual seed typing. To cycle a fixed schedule in order, choose **Repeat a fixed set** and set **Repeat every (episodes)** (full cycles and any partial final cycle are shown). To paste or edit exact ordered seeds, open **Advanced seeds** and preview changes before applying. Fixed-window benchmarks (`tempe_i744`) keep their pinned windows, and older drafts without a seed policy reopen with their explicit lists untouched.

#### Why did my demo validate only the final checkpoint, and how do I score earlier saved checkpoints?
New demonstrations default **Study → Saves and validation** to **Final only** to avoid unnecessary intermediate validation. Choose **Periodic** (**Save every (episodes)** and **Validate every (episodes), plus the last**) or **Every saved checkpoint** before launching, and inspect **Review & jobs → Saves and validation workload** (using **Show all … validation episodes** with **Previous** / **Next** on larger plans). After a run finishes, score additional retained checkpoints locally from **Results → Overview → Score saved checkpoints** (**Choose episodes** → **Review saved checkpoints** → check trust → **Approve and score checkpoints**) or via `junctionrl score-checkpoints`. Supplemental results stay separate in **Supplemental scoring result** (`supplemental/<requestId>/scores.json`) and never modify scheduled validation or held-out reports.

#### Why does the preview show fewer extra simulations than checkpoint scores?

Training already scores the final checkpoint. When these results pass verification, JunctionRL reuses them. For example, if you score three checkpoints on two validation draws for one learner, two of the six scores are already available. Only four additional simulations are needed. See the [worked example](runner-reference.md).

#### **Execution** shows **Checkpoint scoring** or **Retry remaining validation**—will retrying retrain my model?
No. **Checkpoint scoring** tracks completed/total validation draws, verified final-score reuse, learner, actual episode, validation seed, and update time separately from durable completion. On a stopped job, **Retry remaining validation** previews scheduled, verified, and remaining draws, preserves saved training checkpoints, and resumes only the unfinished validation pairs.

#### **Controller → Neural network** shows an unsupported or unknown imported `policy_kwargs` structure—did JunctionRL discard my settings?
No. Valid imported custom or legacy `policy_kwargs` structures that fall outside the standard MLP editor remain preserved, inspectable, and exportable without silent conversion, and any unknown default shape or parameter count is labelled honestly. Selecting **Architecture preset → Algorithm default** resets hidden widths (`net_arch`) only, while **Use network defaults** clears all five native architecture fields (`net_arch`, `activation_fn`, `ortho_init`, `lstm_hidden_size`, `n_lstm_layers`) and leaves unrelated options such as `n_quantiles` intact.

#### Why is a **Study → Network architecture** comparison not labelled matched, why did validation reject a huge layer width, or why did checkpoint resume fail after changing layers?
Matched architecture comparisons (`matchedArchitectures`) require every normalised setting outside `net_arch` to be identical, distinct effective shapes, and verified pairs in Results; any other difference (such as activation, reward, inputs, or seed schedule) withholds the matched label. If validation rejects an extreme network size for exceeding representable integer (`2^53 - 1`) or FP32 tensor byte bounds, reduce hidden layer widths, `lstm_hidden_size` / `n_lstm_layers`, or `atoms` / `n_quantiles` until dimensions and tensor sizes fit (your original configuration remains available for inspection and export without silent clipping). Resuming a saved checkpoint with a different network architecture (or incompatible stage order, scenario, observation profile, or categorical support) is rejected before training continues—start a fresh run directory for the new shape, and note that changing network settings also invalidates any prior review approval.

#### Why was my imported SUMO `.net.xml` or `.rou.xml` file rejected?

Check the phase, link or route named in the message. In NetEdit, isolate a single signalised junction with one static protected programme. Give each green a matching amber phase and an all-red phase. For a missing turn, compare the route's first two edges with **All lane connections**. Later edges must follow unambiguous exits. Replace the corrected files and select **Review**. See [NetEdit remedies](junctions.md#netedit-remedies-for-rejected-imports) for timing, demand and size limits.

#### Why does traffic repeat when I change the seeds?

A supplied `.rou.xml` fixes the scheduled departures across training, validation and evaluation. Review shows **Same supplied schedule every episode** and Results flags repeated traffic. Different seed numbers do not give independent evidence of performance on unseen traffic. For new traffic draws, choose **Remove routes**, enter approach volumes and turn fractions, then review and save the generated scenario.

#### What does “Source XML” mean in the comparison table?

The table gives different XML texts different numbers so you can spot a change without scrolling through the files. Check the junction digest and inspect the exported bundle for the full text. The table abbreviates the display only. The original XML, including comments, still travels with the bundle.

#### Why does Batch ask to transfer my junction again?

Each submission or retry needs your permission to send that exact bundle. Inspect the name and original XML, including comments, for private details. If a local path blocks transfer, remove it from a shareable copy and save a new revision. Review the new study and [approve transfer](cloud-budget.md) only when ready.

## Report a problem cleanly

When opening an issue or asking another engineer to reproduce a failure, include a minimal configuration, installed package versions, operating system, Python version, `RL_TSC_BACKEND` value, expected outcome and the very first failing step. Attach the traffic seed and learner seed whenever the behaviour depends on a simulation or rollout. Remove access tokens, machine-specific account paths and private traffic data before sharing any file, following [contributing](../CONTRIBUTING.md). For sizing or platform boundaries behind a failure, revisit [resource planning](performance.md) or [cloud options](cloud.md).
