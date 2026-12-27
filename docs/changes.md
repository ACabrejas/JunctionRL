# Changes and migration

## JunctionRL 0.6.8

This maintenance release reduces repeated work in the test suite. Experiment settings, saved formats and Workbench behaviour are unchanged.

- The [controller tutorial](first-contribution.md) now tests a switching rule on fixed queues before installing SUMO for a traffic comparison. The [test index](coverage.md#choose-the-checks-for-a-change) explains how to select checks for other changes, including [browser interactions](coverage.md#checking-the-workbench-from-the-browser).
- The automated comparison reads all three learner seeds (11, 12, 13) from each example. It trains learners 11 and 13 at both six- and nine-second decision intervals. The checks cover exact scheduled routes, saved model hashes, validation rows and held-out runs against both reference controllers. The [example studies](experiments-runner.md#compare-two-decision-intervals-locally) still train all three learners.
- A single sweep with two workers now checks recovery and opens recordings from both an independent collection and a training run. This removes a second sweep for dataset checks.
- The neural network tests now select representative combinations of layer shapes and activations across five actor–critic learners. They still compare previews with actual model parameters.

### Upgrading

Finish or recover active jobs with their original installation. Existing workspaces need no conversion. After [installing 0.6.8](install.md#check-the-installation), check the package version and path. You can reopen a saved result and compare the learner seeds and held-out traffic with the original report without training again.

## JunctionRL 0.6.7

- Workbench review and results now flag repeated traffic when a junction uses a fixed route file. To vary departures, [import the network without routes](gui.md#compare-networks-on-an-imported-junction) and supply approach volumes and turn fractions.
- The comparison table labels different XML sources instead of printing entire files. [Exported bundles still contain the original XML](troubleshooting.md#why-does-batch-ask-to-transfer-my-junction-again), including comments.
- The neural network preview now explains why it cannot display an out-of-range initial log standard deviation. This fixes a preview failure on very large integers.
- The [runner reference](runner-reference.md) now counts verified final validation scores once. The `research` preset schedules 43,200 simulated seconds of validation across three learners. The scoring schedule itself is unchanged.
- Training recovery and supplemental scoring share the same compatibility check for legacy occupancy measurements. Batch review and approval now use a shared function to verify the plan digest.

### Upgrading

Finish or recover active jobs with the version that started them. Then [install 0.6.7](install.md) in a fresh virtual environment. Existing workspaces and drafts require no conversion. Keep the original installation available for unfinished studies.

## JunctionRL 0.6.6

You can now [import one signalised SUMO junction](gui.md#import-a-single-signalised-sumo-junction), inspect its movements and reuse it in studies. The source archive includes three-arm and skewed four-arm examples under `examples/junctions/`.

- Use a vehicle-only network with a single supported static programme. Choose the controllable greens and their timing. Amber and all-red clearances stay fixed.
- Supply a route file to repeat scheduled departures, or set approach volumes and turning fractions for seeded traffic. Changing seeds does not change a supplied schedule.
- **Save** checks a new junction in local SUMO. **Use in Designer** opens a short demonstration. Review the horizon, traffic and learning settings for your own study.
- [Exchange a portable bundle](junctions.md#portable-worked-examples-both-demand-paths) through Workbench or `junctionrl junction`. The combined XML limit is 2 MiB and the canonical bundle limit is 3 MiB. The bundle retains the original XML, including comments. Inspect these before sharing.
- Reports identify the imported junction. Each Batch submission or retry requires [permission to transfer that exact bundle](cloud-budget.md).

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.6 in a fresh virtual environment. Existing workspaces, built-in scenarios, Tempe, saved drafts, legacy Batch receipts, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.5

JunctionRL 0.6.5 adds shared neural network architecture controls, live parameter previews, and matched `Network architecture` study comparisons across the Workbench, CLI, Python study API, and reports while preserving provider defaults and scientific matching.

### Neural network controls and live parameter preview

- **Shared capability registry and native `policy_kwargs` persistence.** `experiments.architecture` exposes `architecture_capabilities()`, `architecture_settings()`, and `edit_architecture()` across all 13 built-in online learners without importing PyTorch. All 13 learners support hidden widths (`net_arch`, including unequal stacks and empty `[]`) and six allow-listed activation names (`relu`, `leaky_relu`, `tanh`, `elu`, `gelu`, `silu`) mapped safely without code execution. Only `ppo`, `a2c`, `trpo`, `maskable_ppo`, and `recurrent_ppo` allow split `{"pi": [...], "vf": [...]}` widths and `ortho_init`; `recurrent_ppo` additionally exposes `lstm_hidden_size` and `n_lstm_layers`. Overrides persist only under `algorithm.parameters.policy_kwargs`, resets clear only the five architecture fields while preserving unrelated keys, valid unsupported imports stay inspectable and exportable, and incompatible checkpoint resumes are rejected.
- **Core network preview and unique trainable parameter accounting.** `experiments.network_preview.network_preview(config)` computes encoded input size, hidden layers, recurrent/head structure, and unique trainable parameter counts (counting shared parameters once and excluding frozen target copies) without touching RNG or training state, labelling unknown custom structures honestly.
- **Workbench Controller → Neural network editor.** Adds **Architecture preset** (`Algorithm default` resetting widths only, `Small (32 × 32)`, `Medium (64 × 64)`, `Large (128 × 128)`, `Deep (128 × 64 × 32)`, `Custom`), **Customize layers** (add, remove, reorder, resize), **Match hidden widths** / unlink and **Confirm matching widths** for split actor–critic learners, **Activation**, **Advanced network options** (orthogonal initialisation and `recurrent_ppo` hidden state size / recurrent layers), **Use network defaults** (explicit reset of all five architecture fields), and a live diagram with an expandable accessible text equivalent (**Network in words and how parameters are counted**).

### Matched architecture comparisons and reporting

- **Study comparison factor and CLI expansion.** **Study → Compare one factor → Network architecture** (`comparison.path = "algorithm.parameters.policy_kwargs.net_arch"`, with **Compare four shapes with Tanh → Apply four shapes**) and the optional top-level `networkArchitectures` study request key (requiring one base config without `net_arch`; see [examples/configs/networks.json](../examples/configs/networks.json)) expand matched variants before seed resolution. `study.discover()` exposes `networkCapabilities`, preview plans and study results include top-level `networks` (`null` when missing) and `matchedArchitectures` (exact normalised config equality outside `net_arch`, distinct effective shapes, and verified pairs in Results), and study results surface `variants[].training[].trainingElapsedSeconds` and `trainingReturns` (at most 100 evenly spaced unsmoothed samples including endpoints; full curves remain in the dashboard).
- **Report provenance, elapsed training time, and comparison CSV.** `report.json` adds `network` (`total_trainable_parameters`, `summary_text`, `requested`, `effective`), `training_provenance`, and per-policy `training_elapsed_s` from committed checkpoint state, surfaced by `dashboard.read_run` while keeping older records readable. Workbench **Compare → Export CSV ↓** keeps existing columns in order and appends `requested_policy_kwargs_json`, `effective_net_arch_json`, `effective_activation_fn`, `total_trainable_parameters`, and `training_elapsed_s`. Results show parameter count, elapsed training time, physical traffic outcomes, and learning curves together without automatic architecture search or winner promotion.

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.5 in a fresh virtual environment. Existing workspaces, saved drafts, legacy Batch receipts, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.4

JunctionRL 0.6.4 brings user-owned Google Cloud Batch setup, readiness preflight, reviewed duration and worker overrides, scratch and retrieval bounds, and scoped archive discovery into the ordinary Workbench and study CLI while keeping default startup disconnected and cloud spending off.

### User-owned Google Cloud Batch workflow

- **Explicit session opt-in and readiness preflight.** Normal Workbench startup remains disconnected with zero background provider calls. Operators can connect an explicit session from **Settings → Cloud** using existing Google Cloud CLI sign-in, save non-secret target fields (`project`, `region`, `bucket`, `image`, `service_account`), and run readiness checks. The active account stays in memory only, and changing the account or target rotates the session and requires a fresh review.
- **Account-bound review, duration override, and bounded workers.** Live Batch preparation binds the active account (`review.account_sha256`), supports a Batch-only `wall_time_limit_seconds` override (`1` to `1,209,600` seconds, default `900`) and optional bounded CPU learner concurrency (`workers` `1` to `8`, up to policy seed count), and includes `plan.resources.workload` with planned counts, `estimated_scratch_bytes`, and retrieval limits. Slurm exports stay unchanged.
- **Scoped archive discovery and generation-pinned retrieval.** New `archives` action (`junctionrl study batch archives`) lists candidate archives (`archive`, exact decimal `generation`, `size`) under the approved attempt, and `retrieve` accepts an optional `generation` string to enforce pinned verification before trust and import.
- **User-owned worker image build.** [Batch worker guide](batch-worker.md) documents repeatable Linux x86-64 CPU worker image builds (from either a release source archive with explicit `SOURCE_REVISION` or a Git checkout) with `--build-arg JUNCTIONRL_BACKEND=traci|libsumo`. See the GitHub Release notes for release-specific default Linux CPU `traci` worker verification; Artifact Registry push/pull, live Google Cloud training, live Slurm, and optional Linux `libsumo` workers remain unqualified.

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.4 in a fresh virtual environment. Existing workspaces, legacy Batch receipts, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.3

JunctionRL 0.6.3 improves experiment setup reliability, separates checkpoint saving from validation scoring, adds local retrospective checkpoint scoring, and extends unrecorded field-scoped sampling while preserving legacy plans and scientific contracts.

### Automatic seed management

- **Managed seed schedules.** New generated studies resolve deterministic, matched training prefixes across variants with separate learner, validation, and held-out counts through `experiments.seeds.resolve_seeds` and optional `seedPolicy` (`automatic`, `repeat`, or `explicit`). Fixed-window benchmarks such as `tempe_i744` keep their pinned windows, and existing explicit configs and saved studies remain unchanged.

### Independent validation schedules and retrospective scoring

- **Sparse validation history.** Optional `validation.history` (`final`, `periodic` with `every_episodes`, or `all`) separates checkpoint retention from validation scoring using actual completed episode positions and reuses verified final-checkpoint scores. New `demo` presets default to `mode: final`, while omitting `validation.history` keeps legacy all-checkpoint validation unchanged.
- **Local retrospective scoring.** `junctionrl score-checkpoints` previews by default and requires explicit `--approve REQUEST_ID --trust-models` to score additional retained checkpoints locally into `supplemental/<requestId>/scores.json` without modifying original reports or scheduled history. `junctionrl score-progress` reports scheduled and supplemental pair progress.
- **Actionable exposure warnings and live progress.** `exposure(config)` reports scheduled validation counts, final-score reuse, and actionable warnings for short on-policy rollouts or heavy checkpoint/validation schedules. Live training progress adds `meanQueueVehicles` and `episodeReturn` from the latest completed episode.

### Field-scoped unrecorded sampling and citations

- **Field-scoped vehicle sampling.** Unrecorded internal training and evaluation now query only the SUMO vehicle getters required by known vehicle-level rewards and skip non-endpoint reads on fixed-hold junctions when only endpoint snapshots are needed, failing safe to full sampling on unknown fields while keeping public `MeasuredEnv` and all recorded profiles unchanged.
- **Storefront badges and Zenodo Concept DOI.** Added Online Manual, SUMO 1.29.0, Platform, and Zenodo Concept DOI (`10.5281/zenodo.25671365`) badges to `README.md` alongside BibTeX and `CITATION.cff` DOI metadata.

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.3 in a fresh virtual environment. Legacy configurations, saved drafts, explicit seed schedules, recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.2

JunctionRL 0.6.2 is a housekeeping release. It consolidates duplicated test harnesses and maintenance checks while keeping runtime behaviour, scientific contracts, storage formats, and user workflows unchanged.

- **Test and harness cleanup.** Shared browser and Python test helpers reduce duplication across the test suite while preserving behaviour checks, execution guards, and public imports.
- **Documentation alignment.** Version pins, wheel filenames, and release links in the installation and usage guides now point to 0.6.2. Historical benchmark records and the `#workbench-operator-qa-060` troubleshooting anchor remain intact.
- **Upgrading.** Finish or recover active jobs with the package version that started them, then install 0.6.2 in a fresh virtual environment. Existing workspaces, run directories, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.1

JunctionRL 0.6.1 lowers SUMO per-step measurement cost. Scientific contracts, recording formats, seed accounting, rollout rules, and backend defaults stay unchanged.

### Episode performance and measurement sampling

- **Demand-driven internal sampling.** Unrecorded internal training, skipped recording episodes, and evaluation skip per-vehicle loops when the reward or weighted combination needs only known lane, signal, demand, or pedestrian fields. Uncertain or vehicle-dependent objectives fall back to full sampling.
- **Unchanged public contracts.** Public `MeasuredEnv` and `make_environment` info payloads stay intact. All recorded profiles, unsupported-field checks, signal traces, and native per-second scores remain unchanged.
- **Faster full research and diagnostic measurements.** Headless `traci` batches repeated per-vehicle reads through subscriptions with exact same-tick fallback. In-process `libsumo` keeps direct reads and drops redundant intermediate wait queries on fixed-duration junctions. Exact variance, maximums, lane order, multiplicity, clearance, arrivals, and serialization stay identical.
- **Benchmark provenance guard.** The collection comparison helper now rejects runs where only one side records Git revision metadata. This prevents checkout overhead from skewing before-and-after timings.
- **Measured Windows `five_leg` timings.** On Windows with Python 3.11.5, SUMO 1.29.0, matched non-git archives, and identical episode hashes, three cold fresh-process pairs of 3,600 s `five_leg` arterial Queue research collection with writes timed from `collect` moved from 21.024 to 5.966 s on `traci` and from 1.712 to 1.660 s on `libsumo`. Five warm resident `libsumo` pairs moved from 1.168 to 1.124 s.
- **Measured Windows congested timings.** On 3,600 s `protected_cross` `near_saturation` `queue_pln` with 6 s Queue requests on `libsumo`, three alternating pairs moved from 2.997 to 1.747 s without recording and from 2.977 to 2.710 s with research measurements and no dataset writes.
- **Scope limits.** These Queue numbers do not generalise to PPO training, other workloads, or other platforms. See [resource planning and benchmarks](performance.md) for full tables and methodology.

### Platform and backend guidance

- **Explicit defaults.** Windows defaults to in-process `libsumo` with one simulation per process. Linux defaults to `traci` based on historical releases, with no 0.6.1 Linux, Docker, or remote workflow testing.
- **Optional Linux `libsumo` and GUI routing.** Interactive `--gui` always forces `traci`, and verified replay or branching stays guarded to Windows `libsumo`. [Installation](install.md) and [deployment](deployment.md) explain optional Linux headless `libsumo` opt-in where compatible wheels exist, using explicit `RL_TSC_BACKEND` with no silent auto-switch and no new hard dependency.

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.1 in a fresh virtual environment. Existing workspaces, run directories, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.6.0

JunctionRL 0.6.0 refines the local browser Workbench across study authoring, execution monitoring, and evidence analysis while keeping scientific defaults, approvals, and storage rules unchanged.

### Authoring and review

- **Structured forms and section index:** Designer groups settings into semantic sections for **Scenario**, **Controller**, and **Study** (timing, learning, comparison, replication, evaluation, and recording) with a compact section index, local JSON draft import/export, and independent portable `junctionrl-definition.json` imports via **Home → Import definition**.
- **Error summary and stale-revision checks:** Invalid settings appear in a focused summary paired with matching inline messages (**Go to setting**) that open collapsed disclosures and preserve help text, while keeping system failures separate. Reopening a saved draft revalidates against the workspace: clean cached drafts refresh automatically, missing clean drafts show **Draft unavailable**, and dirty conflicts or **Save outcome unknown** offer **Compare with saved draft** to preserve local edits safely.
- **Baseline recap before launch:** **Review & jobs** presents **Study review**'s readable baseline recap with direct edit links alongside resolved JSON, workload budget, capacity checks, source diff, portable definition/plan exports, and explicit local vs. deployment launch handoffs.

### Execution, recovery and Batch review

- **Explicit progress, duplicate protection and states:** **Execution** displays per-seed episode progress against the requested target separately from committed checkpoints, explains `queued`, `waiting`, `stale`, `interrupted`, and `cancelling` states without inferring completion or failure from silence, and provides independent scroll control for output and error log tails. Within one local server, simultaneous confirmations for the same draft/definition accept one job and reject the duplicate with HTTP 409 naming the winning job (**Check job**).
- **Safe cancellation and recovery:** Cancelling a queued or running attempt uses a focus-contained dialog (**Cancel this job?**) showing checkpoint risk and requiring confirmation of the current job identity. Failed jobs link matched causes, logs, and settings; recovery stays limited to unchanged eligible attempts, directs external studies to their own recovery path, and blocks exhausted caps.
- **Offline ZIP and Batch controls:** Changing the scheduler target (Batch or Slurm), variant, or worker settings invalidates any previously prepared offline ZIP. Batch review displays **Saved settings revision** (blocking changed revisions), records exact decimal `archive_generation` strings (`Unknown` for legacy/unversioned receipts) to block silent generation replacement, warns that retrieval can incur transfer charges even with spending off, and keeps local reservation reconciliation, status refresh, cancellation, fresh retry preparation, archive retrieval, verification, trust, and import as distinct actions with **Settings → Cloud → Allow cloud spending** off by default.

### Evidence, curves, inspector and notebook

- **Comparison with configuration context and draw persistence:** **Results** pairs held-out metrics with configuration differences, checks shared traffic and learners, withholds pairing on conflicting digests or scheduled counts (`route_check` in CSV) while allowing provisional differences when digests are absent, preserves the selected held-out draw when following **Inspect** from **Compare** to **Final evaluation**, and retains trade-off axes, filters, coverage checks, and CSV export.
- **Accessible learning curves and decision inspection:** Training vs. validation curves pair charts with textual readings of exact values and spread across narrowed histories; **Inspector** supports keyboard navigation, lane readings, span-first interval citations, automatic `reward_combination` recalculation, and explicit handling of unsupported `observation_profile` or non-research recordings.
- **Provenance-preserving notes:** **Notebook** verifies sources (including single intact copies relocated within the same workspace), reopens cited evidence, appends corrections via **Append entry** / **Append with selected evidence** without erasing prior entries, exports notes via **Export note (JSON) ↓**, and distinguishes storing a proposal (**Propose only**) from creating a draft on acceptance or authorising local work (**Run and report…**).

### Upgrading

Finish or recover active jobs with the package version that started them, then install 0.6.0 in a fresh virtual environment. Existing workspaces, run directories, explicit recording caps, and cloud spending settings remain readable without migration.

## JunctionRL 0.5.0

The Workbench opens on **Home**. Start a demo, choose the research preset, import an experiment definition or continue a saved study. **Studies** includes drafts whose source needs reopening. Existing workspaces and direct links remain usable. No study migration is required.

- Designer takes you from a validation issue to its setting. When comparing decision intervals, check the discount half-life and reference request interval alongside training time.
- Execution separates live activity from saved progress and explains blocked recovery. Results keep the job context and the selected held-out draw across reloads.
- Results separates service and safety readings. Check coverage before comparing learners. Inspector adds keyboard controls and lane readings. Notebook offers ways to recheck citations after moving results.
- Help works by pointer and keyboard. Single-key shortcuts can be disabled under **Settings → Display**.

Follow the [Workbench lesson](gui.md) to practise the end-to-end workflow. Existing job approvals and cloud spending controls still apply.

## JunctionRL 0.4.3

Designer help explains what settings change, including training parameters, traffic seeds, recording and detector dropout. Controller fields distinguish values saved in a draft from algorithm defaults. Clearing an override uses the default again.

Warnings give the affected counts and a next step. For example, a checkpoint warning says how many more decisions must finish before the save and suggests a save interval that lines up with training updates. A repeated-traffic warning says how many distinct seeds to enter to avoid reusing the same arrival schedules. Select **Go to setting** on a warning to edit the relevant field.

## JunctionRL 0.4.2

Batch archive verification now accepts the paired `comparison.csv` when an extended report lists it alongside SVG figures. The archive must include the CSV and its report receipt must contain a matching SHA-256 checksum. Other CSV names and paths in the figure list are rejected.

Workbench import also checks whether each learner can open in the result catalog. Live Batch training verification is pending.

## JunctionRL 0.4.1

### Reference controllers and paired detector dropout

Vehicle-only staged-junction studies with one-second decisions can add Webster, Detector-actuated and Max-pressure references alongside Fixed and Queue. Review the frozen Webster plan and calibration source, actuation gap and detection zone, or pressure movement weights and receiving-lane sensing before running a comparison.

The optional detector-dropout evaluation replaces one incoming-lane queue observation with zero over a repeatable interval. It pairs the learned policy and eligible references with clean runs over the same checkpoint, routes and horizon. Training and checkpoint validation use their ordinary observations.

### Pinned benchmark and offline figure regeneration

The [Sim2Signal Tempe i744 preset](benchmark-tempe.md) provides a bounded example and a 1200-second full-window option. The split uses two training windows, one validation window and three held-out windows from a single authored trace. Its Webster plan was calibrated only on training demand and frozen before evaluation.

With Matplotlib available, `junctionrl report` writes a paired comparison CSV and SVG for the reviewed evaluation protocol. Rebuild them from the saved run evidence and check the report receipt with `junctionrl verify-report`. The Workbench exposes the reviewed settings and matched results for these studies.

### Upgrading an existing workspace

Install 0.4.1 in a fresh environment and finish or recover active jobs with their original installation. Existing study settings retain their Fixed and Queue defaults and existing reports remain readable. The 0.4.0 release had Windows acceptance. Its Linux, Docker and live Batch paths remain unverified.

## JunctionRL 0.4.0

### Compare service alongside congestion

The [report](reports.md#final-policy-on-held-out-traffic) now shows how many vehicles were scheduled, entered and arrived (`scheduled`, `inserted`, `arrived`, `not_inserted`, `inserted_without_arrival`, `admission_fraction`, and `completion_fraction`) for each held-out traffic seed, for the learner and its references, alongside paired entered and arrival SVG plots. A controller can report lower in-network time loss while leaving more vehicles outside the network. Read the service counts before interpreting queue and loss differences. Earlier runs can still be opened; if a measurement was unavailable when the run was recorded, the report leaves it blank.

Checkpoint validation now checks each retained checkpoint against every reserved validation draw. A report with complete local checkpoint history can verify exactly which saved policies contributed to the learning curve. A copy without that history has less evidence, even when its report checksums match.

### Start from a named configuration and preview exposure

`junctionrl preset` lists the `demo` and editable `research` configurations. Export either as YAML (`junctionrl preset demo --output trial.yaml`), edit your settings, and run `junctionrl check-config --config trial.yaml --preview` to inspect effective batch size, rollout overshoot, discount half-life, checkpoint boundaries, and validation/evaluation work before launching SUMO. See the [preset-to-report walkthrough](runner-reference.md#start-from-an-editable-preset-and-preview-the-run). The `demo` preset keeps a small 1 MB recording limit for workflow checks; choose seeds, budget, and outcomes before using `research` for a study.

### Run independent learners concurrently and measure serial parity

`junctionrl train --workers 2` and `junctionrl resume --workers 2` run two independent CPU learners from the same study in separate processes (default `1`). Each learner keeps its own simulator and files, and the worker count does not change how many environments contribute to a learner's updates. Controlled five-pair Windows serial benchmarks on `five_leg` showed comparable serial throughput to 0.3.0 (median wall-time ratio 0.993, range 0.903–1.048); see [resource planning and benchmarking](performance.md#benchmark-one-learner-before-choosing-a-worker-count).

### Six-view Workbench, local queue, storage reserves and Batch safeguards

- **Workbench views & shared preview:** The [graphical workbench](gui.md) organises workflows across **Dashboard**, **Experiment Designer**, **Execution**, **Results**, **Inspector**, and **Settings**, sharing `GET /presets` and `POST /study/preview` with the CLI/Python study interface.
- **Persistent local queue & truthful progress:** Approved local jobs run in queue order, and **Execution** / `junctionrl study status` keep live attempt-scoped learner progress separate from committed checkpoints.
- **Volume reserves & optional recording caps:** New research recordings omitting `training.recording.byte_limit` have no implicit 1 MB ceiling and rely on per-volume free-space checks (`JUNCTIONRL_LOCAL_RESERVE_BYTES`, default 512 MiB on output and temporary volumes, active even with recording off). Existing explicit caps stay intact, and `junctionrl study copy-without-cap` creates a linked copy for fresh review when a saved cap blocks recovery.
- **Reviewed timing & reference overrides:** Protected-junction studies accept opt-in `environment.signal_timing` and `environment.fixed_green_s` under study review (`docs/study.md`).
- **Experimental Batch safeguards:** Batch imports validate versioned report summaries, and local reconciliation is offered only when the current receipt permits (`budget.can_reconcile_locally`), requiring fresh review and approval. Live Batch remains experimental with **Allow cloud spending** off by default.

## JunctionRL 0.3.0

### Working with an external agent

You can give an AI client with terminal or Python access a research question and ask it to prepare a study. The [study interface](study.md) returns the available methods, normalised configurations, workload and an identifier for review. If you change a parameter, ask for a fresh preview. Approve the identifier for the version you intend to run. Your client can follow the job and explain its verified measurements. You choose whether to start another study.

The agent runs in your own client. Give it access only to the files you are willing to share. Keep control of command permissions there, particularly when a client can run arbitrary programs.

### Cloud settings on upgrade

New workspaces and workspaces without a valid setting start with **Allow cloud spending** off. This includes accounts with credits. You can still review a job, check its history or stop a running job. Read [the budget guide](cloud-budget.md) before enabling spending. The experimental Batch operator checks the current setting and the remaining allowance when you submit an approved attempt.

### From a decision to a study

The [workbench notebook](research.md) lets you save a question beside the recorded intervals that prompted it. You can return to the original observations after appending a correction. Its offline comparison helper uses fixed rules to compare decision intervals. It works without an AI client.

**Propose only** is the default. Accepting a proposal saves a new draft and leaves the original intact. **Run and report** authorises a single local CPU investigation. It takes the reviewed settings through training, validation, evaluation and reporting. A further study requires a new instruction. Google Batch and Slurm retain their separate [deployment procedures](deployment.md).

### Bringing earlier work forward

Finish or recover existing jobs with the environment that created them. Install 0.3.0 in a separate environment and open an earlier run in a new workspace. Keep the original folder intact. You need the relevant episode recordings to cite a training decision. An older summary may still be useful for inspection when that evidence is missing. Save the settings you intend to investigate in the new workspace and check the ordered seeds before preparing a proposal.

## JunctionRL 0.2.2

### Upgrading an existing workspace

Finish any local training job with the version that started it. If you need to resume it later, keep that Python environment and the original workspace together. Install 0.2.2 in a separate environment and use a fresh workspace for new studies. You can still [inspect a completed run](gui.md#4-inspect-the-result) from its original directory.

Local workflows keep the same commands. Start the workbench with `--batch-preview` to [review a Google Batch job offline](gui.md#6-preview-one-google-batch-job-offline). Choose one CPU variant, then check the traffic draws, worker resources and storage destination. Reopening the same workspace lets you return to that review. The experimental `--batch-live` option enables provider operations, which can incur charges.

### Recovering a submission or download

The [Python Batch operator](deployment.md) records when it last heard from the scheduler. If the connection drops during submission, keep the original journal and check the recorded attempt before starting another. A lost response can leave a running job behind.

Before downloading, the operator checks the size of the stored archive and identifies the exact version of the object it inspected. The workbench verifies the local archive before making its report and recordings available. Keep the original run if you need to resume training. The inspection copy omits model weights and replay buffers.

### What was verified

The Python `BatchOperator` submitted one collection job to Google Cloud Batch in London (`europe-west2`). The worker collected one episode at `protected_cross`, covering 12 seconds of simulated traffic. The operator retrieved the archive and verified it against the reviewed inputs. This exercise used synthetic traffic and did not train a policy.

The [live browser controls](gui.md#7-use-google-batch-with-explicit-approval) remain experimental. Browser submission was tested with simulated provider responses. See the [deployment guide](deployment.md) for the checks required in your own environment.

## JunctionRL 0.2.1

A comparison can now check whether the controllers received the same scheduled SUMO journeys. Matching traffic seeds alone can hide changes in route generation. Older runs remain readable with less evidence about the traffic they received.

Checkpoint validation now follows the list of checkpoints that training committed. If training stopped between saving a model and publishing its checkpoint, a later validation excludes the abandoned model. Where an older run contains two plausible copies for the same episode, check the original run before removing either copy.

The experimental [Batch operator](deployment.md) introduced a local journal for the reviewed plan and attempt history. Verification in 0.2.1 covered cancellation, uncertain submission and checking returned results through a simulated scheduler.

The [report guide](reports.md) explains how to check a relocated report. New local jobs record the package version used to start them. To resume one after an upgrade, open the workspace with its original package version.

## JunctionRL 0.2.0

The [graphical interface](gui.md) opens in a browser on your own machine. Use it to prepare a study, check the exact training settings, run the variants locally and inspect the recorded results. An existing command-line workflow can continue to use the same YAML files and run directories.

The [deployment guide](deployment.md) explains how to prepare jobs for Google Cloud Batch and Slurm. You can generate the files offline. Submitting them uses your own infrastructure and may incur charges. The 0.2.0 release checks covered plan generation and local execution.

The local execution changes were tested as a 0.1.1 candidate and first published in 0.2.0.

Use [two matched local runs](experiments-runner.md#compare-two-decision-intervals-locally) to check explicit seeds from training through evaluation. The new `junctionrl check-config` command reads training YAML and prints the normalized settings and installed package version before you start a simulator. Count-based sweeps are unchanged.

## JunctionRL 0.1.0

JunctionRL brings the Python tools developed for traffic signal control into a single installable package. The earlier research project was called MLforFlowOptimisation. Its Vissim experiments established the original use case. SUMO now supplies the road models for the worked examples, so you can follow the main route through the manual without a commercial simulator licence.

The release includes thirteen SUMO layouts, pedestrian and vehicle demand, conventional controllers and an experiment runner for discrete signal requests. The runner stores the experiment settings, training histories, checkpoints and evaluation records together. You can also collect decisions under a conventional rule and [inspect them without SUMO](offline.md).

## If you have used the earlier Python package

The distribution was called `rl-tsc` and Python code used `rl_tsc`. The new distribution, import and main command are all `junctionrl`. The public repository starts a new history at version 0.1.0. If you have a checkout of the earlier project, keep it for your existing work and clone the release into a separate directory. Merging the two histories can bring old simulation files back into your working tree.

```sh
git clone https://github.com/ACabrejas/JunctionRL.git JunctionRL-0.2
```

Keep the working environment for your earlier experiments until you have verified the new installation. Installing both distributions into one environment can leave two packages claiming the same import paths and console scripts. Instead, create a fresh virtual environment in the new source directory and follow [the installation steps](first-run.md). If you need to reuse an environment, remove the previous distribution with `python -m pip uninstall rl-tsc` before installing JunctionRL. Check the environment with `python -m pip check`.

| Earlier usage | Use for new work |
| --- | --- |
| `from rl_tsc.dataset import Dataset` | `from junctionrl.dataset import Dataset` |
| `rl-tsc train` | `junctionrl train` |
| `rl-tsc-compare` | `junctionrl-compare` |
| `rl-tsc-corridor` | `junctionrl-corridor` |

Compatibility imports and the three original command names remain available. The earlier two-stage comparison and corridor commands still have their own input formats. A file accepted by one command may describe a different type of experiment from the YAML accepted by `junctionrl train`.

## Check the scale of downstream occupancy

Earlier development builds divided the value returned by SUMO's lane occupancy call by 100. SUMO 1.29 already supplies a fraction. A five-metre car wholly inside a 200-metre lane occupies 0.025 of it. An affected record would show 0.00025. This affects the `downstream_occupancy` reward and downstream measurements saved with the diagnostic profile. Queue lengths and vehicle waiting times use separate measurements.

New collection and training manifests identify the unit with `runtime.lane_occupancy_unit` set to `fraction`. For an earlier local SUMO record without this entry, check the producer version before using occupancy. Keep the original dataset and recompute affected values in a separate analysis. When the old recorder applied the extra division, multiply its stored fractions by 100 and cap them at one before rescoring. A policy trained with the old reward has already learnt at that scale. Start a fresh run to use the corrected measurements. Existing HTML reports and saved records remain readable.

## Reopen a result before repeating it

Start by opening the saved HTML report. Compare the scenario, demand, units and policy identifier with your run manifest. Use `junctionrl inspect --run PATH` on the experience directory to check a dataset. Neither operation requires loading the neural network.

Work on a copy of the run if you need to resume it. Model and replay files can contain executable Python objects, so load only checkpoints from a source you trust. Retain the simulator and learning-library versions from the original run when checking that the same traffic seed gives the same decisions. An import alias can locate a saved Python class but cannot resolve a change in simulator behaviour.

New online configurations default to `algorithm.inputs: traffic_v1`. A new training job started from an old YAML file without this field will pick up that default. To repeat the old input convention set `algorithm.inputs: raw`. Existing policies retain their saved feature extractor. See [the input mapping](inputs.md) for the difference and [checkpoint recovery](runner-reference.md) for the limits of continuation.

## How much support does each workflow have?

A **supported** workflow has a documented route through the release and regression checks. An **experimental** workflow has a narrower evidence base. Recheck its assumptions on your intended layout and simulator version. **Compatibility** means selected components are available to existing users of a different simulator.

| Level | Workflow | Boundary |
| --- | --- | --- |
| Supported | SUMO headless simulation and conventional controllers | Use the declared movement groups, timing rules and vehicle classes. The supplied layouts are synthetic. |
| Supported | PPO, A2C and DQN, training records, evaluation and reports | Check action-space support before moving a policy to a corridor. |
| Supported | Reward calculation, episode recording and offline inspection | Each reward requires its stated measurements. Some records cannot be relabelled. |
| Experimental | Additional online algorithms, batch learners and fitted policy evaluation | Small checks cover training and model storage. Users must establish performance and data coverage for their problem. |
| Experimental | Reconstructing and branching decisions | Use the [verified Windows configuration](reconstruction.md). Check the prefix for every branch. |
| Experimental | Interactive SUMO-GUI playback and cloud recipes | The headless path has broader test coverage. A remote deployment needs its own resource and environment checks. |
| Compatibility | [Vissim](vissim.md) and [UXsim](uxsim.md) | Vissim has mock COM checks. UXsim supplies selected demonstrations of shared interfaces. |

### Platforms and simulator connections

The reference installation uses Python 3.11 with SUMO 1.29.0. On Windows, headless simulation uses libsumo inside the Python process. On Linux the default is TraCI, which communicates with a separate simulator process. The [Windows and Linux test runs](https://github.com/ACabrejas/JunctionRL/actions/workflows/tests.yml?query=branch%3Amain) show which revisions have passed on both platforms. Check the revision you plan to install. The package also has separate Python 3.10 checks for installation and a brief simulation. macOS has no release verification. Interactive SUMO-GUI playback requires its own desktop check.

See [coverage and dependencies](coverage.md) to find the corresponding tests. A successful software test does not establish that a particular controller will perform well under a new traffic pattern.
