# Export a CPU job for Google Batch or Slurm

Start with a small experiment that works locally. You can export a bundle and inspect a proposed job without a simulator, cloud account or scheduler client. The examples below stop at local review. Leave **Settings → Cloud → Allow cloud spending** off.

**Live Google Batch execution is experimental.** In a new workspace, spending is off and the limit is zero. The Workbench, study CLI and Python operator use the same [workspace spending controls](cloud-budget.md). An exported file carries no approval. Direct provider commands and cluster submissions run outside these controls.

## Choose a Workbench workflow

| Goal | How to start | What changes |
| --- | --- | --- |
| Inspect files for Batch or Slurm | In the study review, choose **Export deployment plan**. | Prepare and download a ZIP locally. No scheduler receives a request. |
| Review a Batch attempt offline | Launch with `--batch-preview` and choose **Review Google Batch**. | Save a local receipt. No account connection or submission is possible. |
| Operate an authorised Batch job | Start normally, open **Settings → Cloud** and choose **Connect Google Cloud**. | Check readiness, review one variant and approve each attempt individually. Spending starts off. |

The ordinary Workbench starts disconnected. `--batch-live` remains available for compatibility. The flag alone grants no approval and cannot bind a new job to an account. Choose at most one Batch flag. **Simulation** appears in tests with a substitute provider. For local training from recorded requests, see [offline learning](batch-learning.md).

## Prepare a bundle

For offline export, install `junctionrl[deploy]==0.6.7` in the planning environment. The worker checks the exact release recorded in `plan.json`. Install `junctionrl[experiment]==0.6.7` on the worker for CPU training, or `junctionrl[advanced]==0.6.7` when the plan requires `advanced`. Custom Python registrations must already be available to the worker. The supplied recipes assume built-in methods.

From a source checkout with the installed commands, prepare separate bundles for the two matched variants.

```sh
junctionrl-deploy --config examples/configs/matched-9s.yaml --target batch --out review-nine
junctionrl-deploy --config examples/configs/matched-6s.yaml --target slurm --out review-six
```

Use an unused output directory each time. For a local module invocation use `python -m junctionrl.deployment` with the same arguments. In the Workbench, select the deployment target and study variant, then choose **Prepare ZIP**. Inspect the file list before choosing **Download ZIP**. Changing the target or variant clears the previous download. Prepare a new ZIP and extract it to a fresh directory. Both interfaces use the same Python function.

```python
from pathlib import Path
import yaml
from junctionrl.deployment import build_plan

variant = yaml.safe_load(Path("examples/configs/matched-9s.yaml").read_text(encoding="utf-8"))
files = build_plan(variant, target="slurm")
print(files["plan.json"])
```

One training variant runs train, validate-checkpoints, evaluate and report in order in the same `results` directory. Training defaults to one worker. Batch accepts `--workers N` up to the smaller of eight and the learner count. This parallelises independent learner seeds on one VM. Slurm training stays serial. The matched examples use learner seeds 11, 12 and 13, training traffic 101 through 106, validation 23 and evaluation 24 and 25. Check the ordered lists in both plans and again in the returned manifests.

### Deploy an imported junction

Start with the [saved, checked revision](junctions.md) in the local catalogue. Choose it in the Designer and review the training variant. The Batch and Slurm exports contain the approved `environment.imported` bundle inline. No worker needs access to the original paths or catalogue. Compare `plan.json` → `import_sha256` to the saved revision. Verify the network, demand, approach and lane ordering, selected signal stages and clearance timings before approving the job. Fixed routes repeat the schedule across learner and traffic seeds, including validation and evaluation. For separate seeded draws use reviewed generated traffic.

Allow up to 2 MiB of combined UTF-8 network and route sources and 3 MiB for the canonical reviewed bundle. Workbench ZIP export allows 16 MiB of uncompressed recipe files for imported junctions and 4 MiB for other scenarios. The configuration and plan each contain the source text, which can grow with escaping. If only ZIP export exceeds its limit, use `junctionrl-deploy` with the same reviewed training YAML in a new local directory. For oversized sources, consider named routes instead of repeated inline definitions and review the new revision. Generated demand changes the experiment.

The same configuration checks apply on both targets. Use one reviewed junction revision per recipe. A training sweep can reuse that revision. Export a different revision separately. Collection tasks cannot use imported junctions. The worker checks the installed version, hashes and resolved settings and runs a 30-simulated-second SUMO compatibility check with seed 42 before training. Budget for that check. It exercises the source programme and cannot establish learning performance or all controlled transitions.

**Keep exports private until authorised.** The YAML or sweep, plan, journals and returned evidence can contain original XML, including comments. Inspect identifiers, locations and route data yourself. Deployment rejects obvious paths or URLs in labels and XML comments. If blocked, prepare a shareable copy and review it as a new revision. Never edit the approved bundle in place.

- For Batch, confirm the account, project, bucket, worker, exact junction hash and per-attempt costs. Authorise the original source transfer separately at submission. A retry needs fresh consent. No connection, saved preference or offline export grants transfer authority.
- For manual Slurm, obtain permission for the cluster, shared directory and retention policy **before copying** the recipe. JunctionRL cannot enforce consent on manual copies.

### Export a network comparison

For **Study → Network architecture**, resolve the design once. See the [study guide](study.md) and `examples/configs/networks.json`. Export each selected variant separately for Batch or Slurm. For example, hold Tanh fixed and compare widths `[32, 32]`, `[64, 64]`, `[128, 128]` and `[128, 64, 32]`. The study request's `networkArchitectures` list belongs to study preview. The deployment exporter takes one training configuration at a time. Keep the resolved definition and record the one-based slot with each bundle. Use a fresh output directory for each slot.

Compare the parsed `config.yaml` with `plan.json` → `resolved` and the selected study configuration. Local study YAML and deployment YAML can use different key ordering or wrapping. Verify each file against its own recorded digest. Check the ordered widths in `algorithm.parameters.policy_kwargs.net_arch`, including separate `pi` and `vf` stacks when used. Verify `activation_fn`, initialisation, recurrent settings, encoding, optimiser, seeds and schedules. The explicit training plan's `network` preview describes the selected learner. An omitted width override keeps the provider default. Leave unknown custom settings intact and investigate an unavailable count before estimating costs.

Equal simulated work can require different wall times and checkpoint sizes. Review one gross estimate per Batch attempt. A quote or approval for one shape cannot authorise another. Variants of the same definition share the investigation allowance. Changing the design or re-previewing settings with a new package version changes the definition ID. Reconcile earlier commitments separately and keep the original journals. Use the [matching worker release](batch-worker.md) for new plans.

### Review seeds and scoring work

For a Workbench study, export the reviewed variant after resolving seeds. Check the ordered lists in `plan.json` against the review. Matched variants can carry the same full training list even when the shorter variant uses only a prefix. A deliberate repeat set cycles through its list. Keep validation and held-out traffic separate. Preserve explicit seed lists and fixed source windows when moving an existing study.

Saving a model for recovery and scoring it on validation traffic are separate choices. For a training YAML, `validation.history.mode` can be `final`, `periodic` or `all`. If omitted, the checkpoint stage scores every saved model. For periodic history, `validation.history.every_episodes` must be a multiple of `training.checkpoint_every_episodes`. Check the actual saved episode numbers. A rollout can cross several thresholds before one model is saved. Include the final model once. Held-out evaluation still uses the final model.

As a workload calculation, one learner with 1,500 episodes saved exactly every five episodes retains 300 models. Scoring every 50 episodes on three validation seeds yields 90 model and traffic pairs. Reusing three final validation results leaves 87 additional simulations. Budget time for those simulations, evaluation, reporting and archive publication. Allow storage for **all** retained models and recordings. Shorter validation history does not shrink the checkpoint inventory. Review a fresh gross estimate and approval after changing schedules or seeds.

**Check retrieval feasibility before paying for that workload.** Each checkpoint state repeats earlier episode records. In this example, 5 + 10 + … + 1,500 gives 225,750 records, leaving less than 298 bytes per record within the 64 MiB metadata limit even before reports and other metadata. A successful remote run can exceed the verifier's limits. Measure a comparable run, including the retained state files. Off-policy training can also store a replay buffer at every checkpoint. Shorter validation history alone cannot fix these limits. Review checkpoint spacing, study design or a separately authorised transfer route before submission. Never silently discard evidence.

For a small collection sweep save this as `pair.json`.

```json
{
  "root": "local-example",
  "seed": 1234,
  "tasks": [
    {"id": "first", "kind": "collect", "settings": {"scenario": "protected_cross", "episodes": 1, "duration": 12}},
    {"id": "second", "kind": "collect", "settings": {"scenario": "protected_cross", "episodes": 1, "duration": 12}}
  ]
}
```

```sh
junctionrl-deploy --config pair.json --target batch --workers 2 --out review-pair
```

JSON sweeps use the core sweep planner, including its count-based seed allocation and explicit evaluation dependencies. Only the output root changes to `results`. For a sweep training task, set `config.validation.history` explicitly to request checkpoint scoring. Training and resume must finish that scoring before the task succeeds. Older sweeps without this field keep their original final validation only. Use 1 to 8 workers on a single machine. The exporter bounds expanded seed requests at 100,000 per bundle. Compare actual seed allocations when splitting studies. Independent sweeps must never share a writable root.

## Review before running

- Inspect `plan.json` for the package version, required extra, worker count, input digest and resolved settings. Confirm the expected tasks and resources. Keep `run.sh`, `plan.json` and the selected `config.yaml` or `sweep.json` together with unchanged UTF-8 bytes and LF endings. Regenerate the bundle for scientific changes.
- Review scripts before execution. Their SHA-256 checks detect accidental changes to the plan and input. They cannot authenticate a script from another person. Use trusted inputs and pinned software. Keep passwords, keys and tokens out of all bundle files.
- The worker checks package version, resolved settings, seeds and a fresh output path before it starts. The recipes require CPU settings. The exporter cannot verify scheduler policy, memory sufficiency, model convergence, dependencies, or all simulator-specific settings. Linux sweeps default to headless TraCI. These recipes do not provide Windows-only replay or counterfactual generation.
- The default task limit is 900 seconds. For Batch set `--wall-time-limit-seconds` from 1 to 1,209,600 or pass `wall_time_limit_seconds` to `build_plan`. Slurm keeps 15 minutes. Include every phase through archive publication. Provisioning, queueing, teardown and retention have separate cost and time implications. Check current [Batch limits](https://docs.cloud.google.com/batch/quotas) and local policy.

## Check the worker backend

The worker environment determines how SUMO starts. Exporting a plan on Windows does not carry your local `RL_TSC_BACKEND` into a Linux job. Keep the supplied TraCI defaults for the following workflows.

| Where the job runs | What selects the backend |
| --- | --- |
| Docker | The [worker build guide](batch-worker.md) defaults to `RL_TSC_BACKEND=traci`. The optional `JUNCTIONRL_BACKEND=libsumo` build selects the Linux headless backend. Verify the intended backend in the resulting manifest. |
| Google Cloud Batch | The generated task sets thread limits and a run ID. It leaves backend selection to the image. Check the exact image digest and its environment before approval. |
| Slurm | The supplied script uses `env -i` for the workload. Exporting a variable in the submission shell will not override the Linux default. Review any custom environment with the cluster operator. |
| Colab | The optional [notebook workflow](cloud.md#prepare-the-optional-colab-workflow) explicitly passes `traci` to the training subprocess. Leave installation and execution disabled for offline review. |

For a separate Linux headless trial, follow the [libsumo installation check](install.md#optional-headless-libsumo-on-linux) on the intended worker. Installing the wheel alone leaves TraCI selected. A custom image or scheduler script must supply both the compatible library and `RL_TSC_BACKEND=libsumo` to the workload. Test it separately with one active simulation per process. Keep the original reviewed files intact and obtain fresh approval for a changed deployment. Verified replay and branching remain Windows-only.

For training, retain `manifest.json` with the plan and worker environment. Check `runtime.sumo_backend`, `runtime.python`, `runtime.platform` and `runtime.packages` against the intended setup. Record the source revision, image digest or environment lock, worker count and scheduler ID separately. Check the environment again on resume. Compare timing and results on the same scenario, demand, seeds, controller and recording profile before drawing conclusions across hosts.

Hosted Colab remains unverified. [Runtime availability and lifetime vary](https://research.google.com/colaboratory/faq.html). Use short, authorised CPU checks with synthetic inputs and preserve completed results outside temporary storage before disconnecting. The Batch spending controls do not govern Colab or direct scheduler use.

## Google Cloud Batch

### What has been tested

The 0.6.7 deployment checks run offline. They cover recipe generation and simulated provider responses. The [Linux worker check](batch-worker.md#build-from-a-release) covered the 0.6.4 TraCI image with the experiment extra. An earlier Windows build (`856dc61`) used Python to collect four transitions in 12 simulated seconds in London and verified the archive after reconnecting. The 0.6.7 image, private registry handoff, live Batch training, live browser submission, performance and charges remain unverified.

### Choose the operating mode

Install the GUI extra and open a trusted, private workspace. This command starts disconnected with setup and offline export available.

```sh
junctionrl-gui --workspace my-study
```

Choose **Export deployment plan** to inspect a ZIP. To exercise a job review with all provider calls disabled, launch with `--batch-preview` in a separate session. A local preview cannot become a live approval. The journal stays under the workspace's `batch` directory. The [Python example](#track-a-single-batch-job-from-python) prepares a separate 12-second collection.

For the offline exercise, stop here. The remaining operator instructions apply to separately authorised deployments.

### Approve a live attempt

Before connecting, check [project access](#check-your-access-before-staging-files), build and verify the [CPU worker](batch-worker.md), and confirm who pays for the project and related storage. Use a trusted machine and keep the loopback server private.

1. In **Settings → Cloud**, enter the project ID, region, bare bucket name, VM service account email and full Artifact Registry image reference ending in `@sha256:` plus 64 lowercase hex digits. **Connect Google Cloud** uses the server's existing CLI sign-in. Check the displayed account and project. Run **Check readiness** and resolve blockers. **Change project** or **Disconnect** leaves remote jobs intact.
2. In **Review & jobs**, choose **Review Google Batch** for one variant. **Set up Cloud** returns you to the draft if needed. Check ordered seeds and schedules. Use **Edit resources** to set workers, task limit, estimates and scratch reserve. Choose **Prepare review**. Inspect `plan.json` → `resources.workload` for training, checkpoint validation and held-out work. Simulated seconds cannot predict elapsed time. Include scratch for inputs, retained output and a simultaneous compressed copy, plus space at the destination. Free-space checks cannot guarantee completion.
3. Use **Update estimate** for the whole attempt before credits. Follow the [spending controls](cloud-budget.md) to set the workspace allowance and enable spending only with authority. Choose **Review submission** and recheck the account, image, resources, attempt ID, prior commitments and remaining allowance. Use **Back to review** to change anything. Give fresh consent for this exact attempt before **Confirm and submit**. The operator checks readiness for the requested allocation before reserving the estimate and checks permission again before submission.
4. After a disconnect, open **Batch history** in the same workspace. **Reconnect** with the original account and target. Match the attempt ID and last provider observation, then **Refresh status**. **View logs** opens Google Cloud separately. Resolve an uncertain reply against the original ID.

Turning spending off blocks submissions and retries. Existing jobs and storage can still incur charges. To stop active work choose **Cancel job**, confirm its ID and refresh until terminal. Cancellation can lose scratch data. **Review retry** prepares a successor. It starts from the beginning only after a new estimate and explicit submission approval. Before replacing any interrupted upload, check for an active writer and staged objects. See [recovery by receipt state](cloud-budget.md#approval-and-recovery).

After `SUCCEEDED`, choose **Find archive**. Only the approved attempt prefix is searched. If nothing matches, inspect the logs and permissions. For multiple matches, select the exact object after checking its identity. Review the size, generation, storage and network charges before **Retrieve and verify**. **Retry transfer** uses the same attempt after interruption. Check the receipt digest before **Open verified results**. Save your draft and grant explicit trust only for a known source. Import leaves models unopened. Check collection sweeps separately using the [cleanup checklist](#clean-up-one-attempt).

### Check your access before staging files

For a real deployment, install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and open a fresh terminal. On Windows, ensure `gcloud.cmd` is on PATH. Keep account credentials out of forms, bundles and journals.

Check the active identity with `gcloud auth list --filter=status:ACTIVE`. Use the site's sign-in procedure for a single active email account. Remove token, credential file and impersonation overrides before connecting. If the [CLI configuration lookup](https://docs.cloud.google.com/sdk/gcloud/reference/config/get) cannot verify that `auth/credential_file_override` is unset, connection is blocked. The application binds a digest of the active identity to the review and pins the account and project on the corresponding provider commands. For legacy unbound receipts, verify the active CLI identity before recovery. A new submission needs a fresh account-bound review.

Readiness uses read-only CLI metadata. The operator needs visibility of billing linkage, enabled APIs, worker identity, bucket metadata, image digest, Compute region and project quotas. If service listing or image inspection fails, check Service Usage and Container Analysis access too. A failed or unknown required check blocks submission. A missing global CPU limit in otherwise valid quota data does not establish unlimited capacity. The initial check uses the default allocation. Submission rechecks the selected VM size. Resolve advisory unknowns separately with the project administrator, including effective IAM, object access, network, disk, scheduling capacity, image compatibility, credits and rates. Billing linkage cannot establish credit eligibility, expiry or available balance.

### Prepare the project and worker

Use your own authorised project with billing and the Batch, Compute Engine, Logging, Cloud Storage and Artifact Registry APIs enabled. Prepare a private Cloud Storage bucket, supported region and Linux AMD64 CPU image. Follow the [worker guide](batch-worker.md) from matching release source through private registry digest handoff. Provisioning and pushing require separate permission and may incur charges. Use a VM environment supporting Docker and Cloud Storage FUSE. Personal Drive storage cannot serve as the staging bucket.

Keep the registry publisher separate from the operator and worker. Use a dedicated VM service account with Batch Agent Reporter and Logs Writer on the project, the required object read, list and write access scoped to the bucket, and Artifact Registry Reader on the image repository. The operator needs Batch create, describe and cancel access, permission to act as that worker, object staging, listing and retrieval rights, and log viewer access to inspect logs. Check [Batch prerequisites](https://docs.cloud.google.com/batch/docs/get-started) and [storage mounts](https://docs.cloud.google.com/batch/docs/create-run-job-storage) against local policy.

The template requests a standard E2 VM with 2, 4 or 8 vCPUs and allocates one CPU and 3 GiB per worker. Automatic task retries are disabled. Check the single task's `maxRunDuration` and allow for startup, teardown and storage. Cancellation, timeout or VM loss can destroy scratch data before upload. Only training uses the parallel learner setting. Budget for the whole VM during sequential validation, evaluation, reporting and upload as well.

The recipe leaves boot disk sizing to the provider. The 100 GB job storage ceiling is a write limit. Actual disk space can be much smaller. Confirm usable scratch after the OS and image. Allow for unpacked results, a simultaneous archive, temporary files and possible mount buffering. Check the much smaller [retrieval limits](#check-the-downloaded-results-before-cleanup) independently.

### Track a single Batch job from Python

The experimental Python operator stages files, submits a job and tracks an attempt in a local journal. It does not provision the project, approve spending, continuously monitor the job or remove cloud resources.

This offline example prepares a single synthetic collection in a new local workspace. The names and image digest are fictional. No credentials are needed. The journal records the attempt and the budget view explains why submission is blocked.

```python
import json
from pathlib import Path
from junctionrl.deployment.operator import BatchOperator

workspace = Path("batch-lesson")
workspace.mkdir()
operator = BatchOperator(workspace / "trial.sqlite", workspace=workspace)

study = {"root": "local", "seed": 1234, "tasks": [
    {"id": "check", "kind": "collect", "settings": {
        "scenario": "protected_cross", "duration": 12, "episodes": 1
    }}
]}
receipt = operator.prepare(
    study, project="example-study", region="europe-west2",
    bucket="example-study-results",
    image="europe-west2-docker.pkg.dev/example-study/cpu/junctionrl@sha256:" + "a" * 64,
    service_account="worker@example-study.iam.gserviceaccount.com"
)
print(json.dumps(receipt, indent=2))
print(operator.budget())
```

Check the package version, files, target, worker limits and maximum duration. In the fresh workspace, `operator.budget()` reports `enabled=False`, `allowed=False` and `approval=None`. Stop here for the tutorial. Reopen the existing journal to inspect it again.

### Use the Python operator for an authorised deployment

Use the same workspace for every variant and keep a separate journal for each logical job. If you omit `workspace`, the journal's parent directory holds the ledger. For multi-variant training, supply the shared `definition_id` and one-based `variant` to `prepare`. Without this reference, commitments are grouped by job ID including retries. The study interface selects a variant from a validated definition.

For a new live review, import `readiness` from `junctionrl.deployment`. Use `report = readiness.check(target, workers=workers)` with the five target fields from the example. Stop unless `report['ready']` is true and all advisory risks have been reviewed. In a fresh journal use `receipt = operator.prepare(study, **target, account=report['account'], workers=workers, resources={'wall_time_limit_seconds': 900})` with the agreed task limit. An offline journal cannot substitute for this review.

1. Follow the [spending controls](cloud-budget.md) to record the gross estimate and assumptions for `receipt["review_sha256"]`. This digest covers the operator binding, target, files and attempt.
2. Read `allowance = operator.budget()`. If `allowed` is false, inspect `reason`. Otherwise show the operator the review and the full allowance, including prior commitments. The approval digest is `allowance["approval"]`. It also covers the estimate and current settings.
3. After explicit approval of that exact attempt, pass the saved approval digest to `operator.submit(approved_sha256=approved_digest)`. For an imported junction, obtain separate consent and also pass `transfer_sha256` equal to the exact `receipt["review"]["import_sha256"]`. The study Batch submit request uses the same field. Omit it for built-ins. Do not infer consent from knowing the hash. This action can incur charges. The review digest alone is insufficient. If approval has expired, present the current review and allowance again.

### Reconnect and recover

| Question | Operator action |
| --- | --- |
| What happened before I closed Python? | Reopen `BatchOperator(workspace / "trial.sqlite", workspace=workspace)` and call `current()` for the last stored state and UTC timestamp. Use `history()` to inspect prior attempts. Both read local records only. |
| Did a timed-out submission start? | Call `refresh()` to query the recorded project, region and attempt. A failed query leaves the last observation unchanged. If `SUBMISSION_UNKNOWN` persists, reconcile with the operator of the project before taking any other action. |
| Can I stop the current task? | Check the latest state and call `cancel(attempt)` with the reviewed attempt ID. Poll until the scheduler confirms the outcome. Cancellation may destroy checkpoints on scratch storage. |
| Can I repeat an interrupted job? | After failure, cancellation or interrupted staging, `retry(attempt)` prepares a successor if spending is enabled, the remaining allowance is positive and prior commitments are known. It needs a fresh estimate and approval and starts from the beginning. For checkpoint recovery use the downloaded training directory as described below. |
| How do I retrieve a successful result? | Call `operator.archives(attempt)` and inspect each `archive`, `size` and `generation`. For a chosen row use `operator.retrieve(attempt, row['archive'], destination, generation=row['generation'])` with a new directory. Legacy callers can supply an exact basename from the logs. The real transport checks current metadata and pins the generation before copying. |

Here `attempt` is the value of `receipt["review"]["attempt"]`. On Windows, make sure `gcloud.cmd` is on PATH. Keep the journal with the operator. Duplicate prevention applies within that journal. Starting a new journal or copying an earlier version of one can bypass those checks. A successful scheduler state alone gives no assurance about scientific completeness.

If an upload fails, check for staged objects before approving a fresh attempt. Once the submit command has started, even a CLI rejection can leave the receipt at `SUBMISSION_UNKNOWN`. A missing job in a single query could reflect propagation delay or the wrong permissions. Verify the exact project, region, job ID and audit history with an authorised administrator. If they confirm a permanent rejection with no job created, retain the journal, reconcile any staged files and obtain fresh approval for a replacement journal. Never reset the old receipt. The same caution applies to an unresolved cancellation. A running status returned immediately after cancellation may be stale. Continue polling and check the actual job with the administrator if cancellation remains pending.

If the cancellation command fails, `CANCEL_FAILED` records the client error. A timeout can leave `CANCEL_UNCERTAIN`. Run `refresh()` to obtain the scheduler state. If the scheduler still shows active work after reconciliation, the operator can explicitly retry cancellation of the same attempt. Once the service accepts a cancellation request, the journal keeps it pending until the service confirms the outcome.

### Distinguish a local action from a scheduler observation

Opening the journal shows the last saved receipt. It makes no network request. To see when Batch last supplied a valid status, read `provider_state` and `provider_observed_at`. The local `updated` timestamp can change when you request cancellation even if the scheduler has yet to respond. If the observation is missing, the scheduler status is unknown. Use an explicit refresh to reconcile that attempt before deciding what to do next.

Keep one journal per logical job on a local disk. A second operator can read a journal while a command is running. A concurrent command on that journal is refused. Wait for the original action to finish and inspect the stored attempt before trying again. A staging record can survive a closed process, so check for uploaded objects even if the scheduler never received a job.

### Check the downloaded results before cleanup

A complete report can still be missing the model required to reproduce it. The operator checks each learner’s checkpoint pointer and requires a model and state for every retained checkpoint. When a state records `model_sha256`, verification hashes the archived model bytes without loading the model. Older states can lack this digest. A matching hash cannot establish that the source is trustworthy. If you requested training recordings, it also checks for the expected recording files. For a sweep, the operator checks the plan, task receipts, collection episodes and evaluation reports. For a single training job it checks the validation files and report checksums, compares the manifest with the reviewed configuration and checks the held-out learners, reference controllers, traffic seed order and scheduled demand.

After verification, match the bucket, attempt, `archive`, `archive_size` in bytes, `archive_generation` and `archive_sha256`. Keep the generation as a decimal string with every digit. Older receipts may omit size or generation. An absent or null generation means unknown. A digest alone cannot identify which version supplied the bytes. Once recorded, changing the object or generation is blocked.

Discovery accepts at most 100 matching objects. The operator checks known size, generation, free space and received length. The download timeout is 120 seconds plus one second per started decimal MB, up to 1,120 seconds. A full 1 GB needs over 7.1 Mbit/s sustained, plus margin for overhead. Allow further time for verification. An interrupted transfer restarts from the beginning and can incur repeat charges. For each direct Python retry, use the same attempt and generation with a new destination path under an existing local directory. Let the operator create the destination. Preserve the previous directory even if it appears empty. Limits per archive are 1 GB compressed, 4 GB expanded including tar headers and padding, 100,000 members and 64 MiB of parsed result metadata. Track aggregate storage separately. For larger studies, plan a split before submission or arrange a separate reviewed transfer.

Keep the remote copy until you have checked a trusted local copy. File presence alone cannot establish that an episode is readable or that a model loads. Open the report, run [the report check](reports.md) and [inspect the recorded episodes](collection.md). If you need to reuse a model, check it in a compatible environment with the original package version. Only load models from a source you trust.

For a network comparison, check the reported shape and trainable count against the selected slot. The verifier checks declared checkpoint architecture and report network fields against the reviewed configuration. It also checks reported training time against the evaluated checkpoint. Older archives can omit these fields. Training time excludes other billable phases, so use the provider record for cost reconciliation.

For a training archive with explicit validation history, verify `checkpoint-validation.json` against the selected checkpoints and validation seeds. Keep the original archive. Workbench imports evidence without the executable models. Retrospective scoring needs a separate trusted local run with its saved models and explicit approval. Supplemental scores do not replace the approved report.

### Bound an initial deployment

Record source revision, base image, installed dependencies, local image ID and pushed registry digest separately as described in the [worker guide](batch-worker.md). The registry digest pins the build even if dependencies change later.

For the synthetic job above, allow one E2 standard VM with two vCPUs, a single worker requesting one CPU and 3 GiB, one 12-second simulated episode, no task retries and a 900-second task limit. The task limit excludes provisioning, retention and cleanup time. Before authorising any upload, estimate the cost of the VM, boot disk, image storage, bucket operations, retained output, logs and network transfers in the chosen region. Establish the applicable credits, expiry, maximum allowed charges and the person responsible for cleanup. Where spending is prohibited, stay with the offline preview even if you have credits.

[Batch](https://cloud.google.com/batch/pricing) adds no scheduling fee. The underlying resources can still incur charges. Check regional rates and [credit scope and expiry](https://docs.cloud.google.com/billing/docs/how-to/resolve-issues) on the linked account. Include registry storage from the time of upload, any image scans, external addresses, FUSE requests and downloads. Record the approved gross amount and a wall-clock stop time. A [budget alert](https://docs.cloud.google.com/billing/docs/how-to/budgets) cannot stop a job. Each extra attempt or cancellation exercise needs its own allowance.

### Clean up one attempt

1. Record the project, region, attempt ID and exact object prefix before staging. On failure, check for partial uploads even if no job was created. If submission or cancellation is uncertain, reconcile that ID before deleting anything. Verify the job is terminal and check that its VM and disks have been released.
2. Preserve the journal and archive digest. For the one-episode example, check `results/summary.json`, `results/task-check/result.json` and the dataset under `results/task-check/data/`. Confirm exactly one complete episode with the reviewed seed and 12 simulated seconds. Collection produces no learner checkpoint. Stop on missing or inconsistent evidence.
3. Inventory objects under `runs/<attempt-id>/` in the approved bucket. Match each staged input and returned archive to the attempt. Remove only explicitly authorised objects by exact name and generation. Avoid recursive deletion. Escalate unexpected objects or shared resources. Keep the bucket, registry, images, service accounts, permissions and logs unless their removal has separate approval.
4. Verify what remains, including object versions, [soft-deleted data](https://docs.cloud.google.com/storage/docs/soft-delete), logs and registry layers. Assign responsibility for retained costs. Reconcile gross usage, credits and net charges in [Billing reports](https://docs.cloud.google.com/billing/docs/how-to/reports) after usage posts. Check the project and individual services because job labels can miss costs.

## Slurm

Use a Linux cluster with a durable shared directory, a matching installed virtual environment visible on the compute node, and site-approved allocation settings. Review `job.sbatch` for one node, one task, one CPU per worker, 4 GiB per worker and the wall limit. Set `RUN_DIR` and `VENV` to absolute Linux paths. Provide site account, partition and QoS flags when required. The script uses the virtual environment's Python directly and clears inherited environment variables before running the workload. Sites requiring environment modules or special Slurm configuration should review this with their administrator.

These are manual scheduler operations. Keep the same extracted bundle in a fresh directory on shared storage. Use a clean submission environment. Submit once and record the returned job ID.

```sh
set -eu
: "${RUN_DIR:?}" "${VENV:?}"
SBATCH=$(command -v sbatch)
env -i PATH=/usr/bin:/bin JUNCTIONRL_ALLOW_SLURM=1 "$SBATCH" --export=ALL \
  --chdir="$RUN_DIR" "$RUN_DIR/job.sbatch" "$VENV"
```

For a separate accounting check, set `JOB_ID` to the recorded number. If the submission reply was lost, check the scheduler for the original job before considering another submission.

```sh
sacct -j "${JOB_ID:?}" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Check `slurm-<job-id>.out` in that directory and retain the whole results tree. The script requests no requeue and claims the directory once. If the scheduler forces a requeue, the claim prevents a second attempt. See the [Slurm submission reference](https://slurm.schedmd.com/sbatch.html).

## Inspect and recover

If a client disconnects, query the recorded job first. A lost connection says nothing about completion. Check scheduler state, process exit, result files, held-out coverage and receipts. Open a training run at `results/` or a sweep training run at `results/task-<id>/run/`. Sweep summaries and per-task receipts belong with their datasets. Preserve revision, image digest or environment record alongside the plan and scheduler ID.

The wrappers refuse to overwrite results. For an interrupted trusted training run, first confirm there is no writer and preserve a copy. On a compatible installation with a valid checkpoint, use `junctionrl resume --run results`, followed by `junctionrl validate-checkpoints --run results`, `junctionrl evaluate --run results` and `junctionrl report --run results`. For a sweep, keep its saved plan and receipts and use the original sweep command on a working copy with its original relative layout. A new scheduler attempt requires a new directory or run ID. Confirm retrieval and retention requirements before cleaning up temporary resources.
