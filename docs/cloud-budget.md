# Cloud spending controls

**Settings → Cloud → Allow cloud spending** is off in a new Workbench workspace. The maximum cloud spend per investigation starts at zero. Both controls apply to the experimental Google Batch operator, including jobs paid for with credits. You can run local studies, export Batch or Slurm bundles and review a Batch plan offline with spending off.

Turning the switch on does not submit a job. Turning it off blocks new staging, submissions and retries. It leaves existing jobs running. You can still inspect history and, in a live session, check status or request cancellation. A live session can also retrieve a successful archive while spending is off. Check transfer charges before requesting it. Cancellation can take time. Check the provider for retained objects, logs and continuing charges.

## Inspect a workspace without spending

The ordinary Workbench starts disconnected. **Settings → Cloud** lets you save a target and connect using an existing Google Cloud CLI sign-in. Run **Check readiness** explicitly. The active account stays in memory and the review records its digest. Reconnecting or changing the account or target requires fresh confirmation.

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

Prepare one CPU variant using [Batch review](deployment.md) and a [digest-pinned worker image](batch-worker.md). Match the configuration, ordered seeds, validation history and target to the plan. In `plan.json`, check `resources.workload` for training, validation, evaluation, scratch and retrieval estimates.

Check these costs before approving an attempt.
- **Time on the whole VM.** One task runs with a 900-second default limit and no automatic retries. Up to eight workers can train separate learner seeds, limited by the learner count. Validation, evaluation and reporting follow sequentially. Allow time for archive publication. A timeout or exhausted memory can leave no usable result. Provisioning and retained resources can incur costs outside the task limit.
- **Retained output.** Checkpoints repeat prior episode records. Off-policy methods also save replay buffers. Measure a comparable pilot and check the [archive and metadata limits](deployment.md#check-the-downloaded-results-before-cleanup) before choosing a save interval. Reducing validation frequency alone leaves the saved files intact.
- **Transfers.** Include storage operations and repeat downloads. **Retry transfer** restarts the download for the same attempt. For direct Python retrieval, pass a new destination path each time and let the operator create it.

The operator supplies an estimate for this exact attempt. **No automatic pricing lookup runs.** Include compute, disk, object storage and operations, image storage, logging and data transfers including retrieval. State rates, region, expected duration, retention, volumes and uncertainty. Use a conservative gross amount before credits or discounts. If exposure is unknown, leave the estimate blank. Submission stays blocked.

Choose **Update estimate** in a prepared Batch review. Enter the gross amount and assumptions, then choose **Save estimate**. Use the same controls to revise the estimate. An estimate saved in offline preview stays with that preview. A trusted Python operator can record an estimate for a prepared attempt as shown below. The amounts are illustrative.

~~~python
# receipt is the result of preparing the exact attempt in this workspace.
budget.quote(workspace, review_sha256=receipt["review_sha256"],
             currency="EUR", amount="1.25",
             assumptions="Synthetic example only. Compute 0.90, storage 0.15, logs and transfers 0.20.")
job = {"jobId": receipt["review"]["job_id"]}
reviewed = study.batch(workspace, "current", job)
print(reviewed["budget"])
~~~

For a standalone Python journal, construct `BatchOperator` with the same workspace and use `operator.budget()` in place of the Workbench lookup. The journal's parent directory is the default workspace for standalone jobs.

Check estimated, committed, remaining, limit and currency before deciding. For example, under a EUR 5 cap an earlier EUR 3.75 commitment leaves EUR 1.25. A EUR 1.25 estimate fits exactly. A EUR 1.26 estimate is refused. A zero cap, unknown or nonpositive estimate, currency mismatch or unverifiable prior exposure blocks submission.

The workspace groups variants and retries by the reviewed definition ID, including different Batch targets. Standalone jobs without a definition ID use the logical job ID. Reuse one definition for all variants of an investigation. Separate workspaces and unrelated definitions do not share a global cap.

## Approval and recovery

Review the exact attempt and its allowance. Supply the current budget approval as `approved_sha256`. The review digest identifies the reviewed inputs and attempt. Saving settings or revising the estimate invalidates pending approval. Changing the account, target, resources or study requires a matching review. Other commitments can also change the available allowance.

The study client accepts the following Batch actions (`BATCH_ACTIONS`). Use the same action names in Python and after `junctionrl study batch` on the CLI. Pass a JSON object through `--request` for actions with fields.

| Action | Request fields | Effect |
| --- | --- | --- |
| `budget`, `list` | None | Read local settings or job receipts |
| `prepare` | `definition`, `variant`, `target`, optional `resources`, optional `live` | Select one variant numbered from 1. Supply `project`, `region`, `bucket`, `image` and `service_account` in `target`. Set `live: true` to bind the active CLI account before real submission. Offline preparation requires no credentials. |
| `current`, `history` | `jobId` | Reopen local receipts without polling |
| `submit` | `jobId`, `attemptId`, `approved_sha256`, `live`, plus `transfer_sha256` for imported junctions | Stage and submit the approved, account-bound attempt. |
| `refresh`, `cancel` | `jobId`, `attemptId`, `live` | Poll or request cancellation (available while spending is off when connected to the matching target) |
| `archives` | `jobId`, `attemptId`, `live` | Discover candidate archives (`archive`, exact decimal `generation` string, `size`) scoped under the approved attempt |
| `reconcile` | `jobId`, `attemptId` | Release a reservation for the current `PREPARED` attempt when `budget.can_reconcile_locally` is true. Runs offline. |
| `retry` | `jobId`, `attemptId` | Prepare a successor after failed or cancelled work or interrupted staging. Submission requires approval. |
| `retrieve` | `jobId`, `attemptId`, `archive`, optional `generation`, `live` | Verify and store the successful attempt's archive under `batch/downloads` in the workspace, enforcing exact decimal `generation` pinning when supplied |

Use `review.job_id` and `review.attempt` from the receipt. Provider actions require the JSON Boolean `live` set to `true`. This selects the transport and grants no spending authority. Discover candidates with `archives`, then pass the exact basename and decimal generation string to `retrieve`. Check `local_verified`, `archive_generation` and `archive_sha256`.

The optional `resources` object accepts `workers`, `wall_time_limit_seconds` (1 to 1,209,600), `estimated_wall_seconds`, `estimated_output_bytes` and `minimum_free_bytes`. Include the compatibility check for imported junctions in your time estimate.

The ledger reserves the full estimate before upload. Concurrent attempts recheck available funds. Submitted, failed, cancelled and uncertain attempts retain their commitments. After an interruption, reopen the current receipt. If it is `PREPARED` and `budget.can_reconcile_locally` is true, the ledger can prove that staging never started. Use `reconcile` without a `live` flag, or choose **Reconcile local reservation…** in Batch history. This works with spending off. Reopen the receipt afterward. The estimate carries forward and the quote changes, so you must review and approve the new quote before staging.

If submission is `SUBMISSION_UNKNOWN`, refresh the original attempt and resolve any uncertainty with the project operator before further work. A repeated accepted submission returns the recorded state. If cancellation is pending or uncertain, refresh until the provider confirms the outcome. A local timestamp alone cannot confirm a stop.

For `STAGING`, check whether the uploader is still active. Keep the commitment and inspect partial uploads with the project operator. After confirmed interruption, failure or cancellation, **Review retry** can prepare a new attempt from the beginning. This requires a guarded recipe, spending enabled and a positive verified balance. A retry needs its own estimate and approval. If an older recipe lacks the storage guard, resolve outstanding work and costs before preparing a fresh review. Preserve the original receipt.

**Imported SUMO junctions stay local by default.** Authorise source transfer separately for each submission. After consent, supply `review.import_sha256` as `transfer_sha256` in the study request or Python operator call. See [imported junctions](deployment.md#deploy-an-imported-junction) for disclosure and manual transfer safeguards.

**The cap applies to estimated commitments.** Actual invoices can differ. Lowering a limit leaves earlier charges intact. The study client cannot edit settings or quotes. Require the agent host to collect explicit operator consent before forwarding any approval or transfer digest. A readable hash cannot prove human consent. Restrict direct access to the workspace, credentials and provider tools. Manual scheduler commands bypass these controls.

See [deployment and cleanup](deployment.md#clean-up-one-attempt) for the resources to check after each attempt. Deleting a local receipt cannot stop a provider job or release its resources.
