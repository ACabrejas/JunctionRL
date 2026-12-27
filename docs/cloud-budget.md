# Cloud spending controls

**Settings → Cloud → Allow cloud spending** is off in a new Workbench workspace. The maximum cloud spend per investigation starts at zero. Both controls apply to the experimental Google Batch operator, including jobs paid for with credits. You can run local studies, export Batch or Slurm bundles and review a Batch plan offline with spending off.

Turning the switch on does not submit a job. Turning it off blocks new staging, submissions and retries. It leaves existing jobs running. You can still inspect history and, in a live session, check status or request cancellation. A live session can also retrieve a successful archive while spending is off. Check transfer charges before requesting it. Cancellation can take time. Check the provider for retained objects, logs and continuing charges.

## Inspect a workspace without spending

Open the ordinary Workbench in your private workspace. A new workspace starts disconnected from Google Cloud with zero background provider calls and **Allow cloud spending** off. Under **Settings → Cloud**, you can connect a user-owned Google Cloud Batch session explicitly using your existing Google Cloud CLI sign-in, save non-secret target fields (`project`, `region`, `bucket`, `image`, `service_account`), and run an explicit readiness check. The active account stays in memory only; disconnecting or changing the account or target rotates the session and requires a fresh Batch review before submission.

To configure the workspace cap without connecting or spending, choose **Currency**, enter **Limit** under **Maximum cloud spend per investigation** and choose **Save changes**. If another session changed the settings, choose **Reload** and check the saved values before editing again. You can save a positive amount while leaving spending off. Reopen the same workspace to see the saved choice. An explicitly preview-only session (`--batch-preview`) stays offline even if spending is enabled.

Check the same setting from the [study interface](study.md).

~~~sh
junctionrl study batch budget --workspace my-workspace
~~~

~~~python
from pathlib import Path
from junctionrl import study

workspace = Path("my-workspace")
print(study.batch(workspace, "budget"))
~~~

A new workspace reports enabled false, limit "0", currency "EUR" and revision 0. Missing or unreadable settings disable spending. If you expected another value, check your workspace and ledger before proceeding. Keep the workspace's cloud-budget.sqlite file together with its batch directory and local journals.

The operator can also save settings directly in trusted Python. This example **keeps spending off** and demonstrates a stale-edit check.

~~~python
from junctionrl.deployment import budget

saved = budget.read(workspace)
budget.configure(workspace, enabled=False, currency="EUR", limit="5.00",
                 expected_revision=saved["revision"])
~~~

Use decimal strings in EUR, GBP or USD with at most six fractional digits. Negative amounts, floating-point inputs and non-finite values are rejected. The ledger uses integer millionths and performs no currency conversion.

## Review the gross estimate

Prepare one CPU variant at a time using [Batch review](deployment.md) and a digest-pinned image built per the [user-owned worker image guide](batch-worker.md). The remote container runs the headless worker only (no GUI dependencies), while setup, review, approval, and inspection stay on your local operator machine. Check the configuration, ordered seeds, validation history, project, region, bucket, service account, and digest-pinned image. By default, a Batch review uses one CPU worker, one task, a 900-second task timeout (`wall_time_limit_seconds`, configurable from `1` to `1,209,600` seconds for Batch only, matching Batch's 14-day running-job limit; Slurm stays unchanged), optional bounded learner concurrency (`workers` `1` to `8`, up to the learner seed count), and no automatic scheduler retries. `plan.resources.workload` summarizes planned training/validation/evaluation counts, `estimated_scratch_bytes`, and retrieval bounds (`max_download_bytes`, `max_expanded_bytes`, `max_members`, `max_metadata_bytes`) before approval.

Keep four operational limits in mind before approving spend:
- **Serial post-training phases and all-or-nothing timeout:** Only `train` parallelizes across `workers`; `validate-checkpoints`, `evaluate`, and `report` run serially on 1 vCPU while billing all allocated vCPUs. Use `periodic` or `final` `validation.history` when running multiple workers. Because Batch runs with zero automatic retries and `/tmp`-only checkpoints, hitting `wall_time_limit_seconds` or OOM loses the attempt with no partial archive uploaded. Distinguish the task timeout from total job turnaround (provisioning, image pull, upload, logs, and transfer).
- **64 MiB metadata sensitivity and off-policy replays:** Every saved checkpoint repeats cumulative episode rows in `state.json` (counted cumulatively against the 64 MiB metadata cap on retrieval; record size varies by layout), and off-policy algorithms save `replay.pkl.gz` in every checkpoint (which can breach the 1 GB download cap at large buffer or checkpoint counts) while frequent updates inflate `diagnostics.jsonl` and `report.html`. Measure a shorter matching pilot and review `checkpoint_every_episodes` before spending; JunctionRL surfaces warnings without changing your settings automatically.
- **Non-resumable transfers:** Archive retrieval uses a `120 + ceil(size / 1,000,000)`-second timeout (~18.7 min at 1 GB; requires roughly 7 Mbps sustained on near-1 GB archives) and discards partial bytes on timeout. Retry via **Retry transfer** in the Workbench or pass a fresh empty destination directory to direct Python `BatchOperator.retrieve()`.

The operator supplies an estimate for this exact attempt. **No automatic pricing lookup runs.** Include compute, disk, object storage and operations, image storage, logging and data transfers including retrieval. State rates, region, expected duration, retention, volumes and uncertainty. Use a conservative gross amount before credits or discounts. If exposure is unknown, leave the estimate blank. Submission stays blocked.

In a prepared Batch review choose **Add estimate…**, enter the gross amount and assumptions, then choose **Save estimate**. Use **Edit estimate…** to revise it. You can do this in offline preview. Alternatively a trusted Python operator can record the estimate against the prepared receipt. The following amount is illustrative only and does not reflect provider pricing.

~~~python
# receipt is the result of preparing the exact attempt in this workspace.
budget.quote(workspace, review_sha256=receipt["review_sha256"],
             currency="EUR", amount="1.25",
             assumptions="Synthetic example only. Compute 0.90, storage 0.15, logs and transfers 0.20.")
job = {"jobId": receipt["review"]["job_id"]}
reviewed = study.batch(workspace, "current", job)
print(reviewed["budget"])
~~~

For a standalone Python journal use the same workspace when constructing BatchOperator and call operator.budget() instead of looking up a Workbench job. The journal's parent is the default workspace for standalone jobs.

Check estimated, committed, remaining, limit and currency before deciding. For example, under a EUR 5 cap an earlier EUR 3.75 commitment leaves EUR 1.25. A EUR 1.25 estimate fits exactly. A EUR 1.26 estimate is refused. A zero cap, unknown or nonpositive estimate, currency mismatch or unverifiable prior exposure blocks submission.

The workspace groups variants and retries by the reviewed definition ID, including different Batch targets. Standalone jobs without a definition ID use the logical job ID. Reuse one definition for all variants of an investigation. Separate workspaces and unrelated definitions do not share a global cap.

## Approval and recovery

Only approve after reviewing the exact attempt and its allowance. Use the current budget approval digest for `approved_sha256`. The raw review digest identifies the recipe alone. Saving settings, changing the estimate, or changing the connected account, target, duration override, or worker count invalidates pending approval. Other commitments can also require a fresh review. Each attempt needs its own estimate and explicit approval.

The study client accepts the following Batch actions (`BATCH_ACTIONS`). Use the same action names in Python and after `junctionrl study batch` on the CLI. Pass a JSON object through `--request` for actions with fields.

| Action | Request fields | Effect |
| --- | --- | --- |
| `budget`, `list` | None | Read local settings or job receipts |
| `prepare` | `definition`, `variant`, `target`, optional `resources`, optional `live` | Review one variant numbered from 1 using the definition from study preview. `target` contains `project`, `region`, `bucket`, `image`, and `service_account`. Optional `resources` accepts `wall_time_limit_seconds` (`1..1209600`), `workers` (`1..8`), `estimated_wall_seconds`, `estimated_output_bytes`, and `minimum_free_bytes`. Pass `live: true` to bind the active CLI account (`review.account_sha256`) before real submission; offline preview stays credential-free. |
| `current`, `history` | `jobId` | Reopen local receipts without polling |
| `submit` | `jobId`, `attemptId`, `approved_sha256`, `live` | Stage and submit the approved, account-bound attempt |
| `refresh`, `cancel` | `jobId`, `attemptId`, `live` | Poll or request cancellation (available while spending is off when connected to the matching target) |
| `archives` | `jobId`, `attemptId`, `live` | Discover candidate archives (`archive`, exact decimal `generation` string, `size`) scoped under the approved attempt |
| `reconcile` | `jobId`, `attemptId` | Release a reservation for the current `PREPARED` attempt when `budget.can_reconcile_locally` is true. Runs offline. |
| `retry` | `jobId`, `attemptId` | Prepare a successor after failed or cancelled work or interrupted staging. Submission requires approval. |
| `retrieve` | `jobId`, `attemptId`, `archive`, optional `generation`, `live` | Verify and store the successful attempt's archive under `batch/downloads` in the workspace, enforcing exact decimal `generation` pinning when supplied |

Use `review.job_id` and `review.attempt` from the receipt. Provider actions require the JSON Boolean `live` set to `true`. This flag selects a transport and grants no spending authority. Use `archives` to discover candidate archives under the approved attempt instead of copying filenames from logs, then pass the exact archive basename (and `generation` string when present) to `retrieve`. Check `local_verified`, `archive_generation`, and `archive_sha256`. See [deployment](deployment.md) for archive bounds, user-owned worker image builds, and provider setup.

The ledger reserves the full estimate before upload. Concurrent attempts recheck available funds. Submitted, failed, cancelled and uncertain attempts retain their commitments. After an interruption, reopen the current receipt. If it is `PREPARED` and `budget.can_reconcile_locally` is true, the ledger can prove that staging never started. Use `reconcile` without a `live` flag, or choose **Reconcile local reservation…** in Batch history. This works with spending off. Reopen the receipt afterward. The estimate carries forward and the quote changes, so you must review and approve the new quote before staging.

If submission is `SUBMISSION_UNKNOWN`, refresh the original attempt and resolve any uncertainty with the project operator before further work. A repeated accepted submission returns the recorded state. If cancellation is pending or uncertain, refresh until the provider confirms the outcome. A local timestamp alone cannot confirm a stop.

For `STAGING`, check whether the uploader is still active and inspect any partial uploads with the project operator. Keep the commitment. Only after confirming interruption should an operator consider the study or Python retry action. The Workbench offers **Prepare retry** for `FAILED` or `CANCELLED` attempts with a storage guard, spending enabled and positive remaining allowance. A retry prepares a new review from the beginning. It reserves additional allowance when submitted. If a legacy recipe is rejected because it lacks the storage guard, use **Prepare review** for a fresh guarded recipe. Keep the original receipt and resolve any existing provider work and costs first.

**Imported SUMO junctions stay local by default.** When a Google Batch plan contains an imported SUMO junction (`scenario: "imported"`), the Batch review records `review.import_sha256` equal to the validated bundle's `sha256`. Submitting that attempt requires a separate explicit `transfer_sha256` matching `review.import_sha256` in addition to `approved_sha256` (unchecked explicit disclosure in Workbench confirmation, or `transfer_sha256` on `junctionrl study batch submit` / `BatchOperator.submit()`). This transfer permission resets on every confirmation or retry, is never stored inside imported YAML, and is never triggered by offline export. Deployment checks also reject obvious absolute local file paths in imported labels or XML comments (such as `netconvert` provenance comments) and ask for a shareable source and fresh review.

**This is a preflight limit on estimated commitments.** Actual invoices can differ. Lowering a limit does not undo charges. Protect the workspace and credentials with host permissions. The study client cannot edit settings or quotes, and an external agent host must obtain the user's explicit approval before conveying the exact `approved_sha256` digest—a readable hash only detects changes, not human consent. A client with unrestricted shell, Python, filesystem or provider access could bypass those boundaries. Require human approval at the host and restrict direct provider tools. Offline exports executed independently also fall outside the ledger.

See [deployment and cleanup](deployment.md#clean-up-one-attempt) for the resources to check after each attempt. Deleting a local receipt cannot stop a provider job or release its resources.
