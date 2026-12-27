# JunctionRL graphical workbench

Prepare a matched traffic experiment, run it locally and inspect the recorded evidence. The workbench opens in a browser on the same machine. This tutorial starts with a six-episode CPU study. Its results are useful for checking the software. One learner seed cannot establish a method ranking.

## Open a workspace

If this is your first experiment, start with the short lesson below. If you already have a study, choose where to enter.

| Goal | Where to go | What to check |
|---|---|---|
| Resume edits | **Studies** → search for the draft → **Edit draft** | Name, source and saved revision |
| Check someone else's design | **Home → Import definition** | Package version, differences and ordered seeds |
| Find an approved job | **Execution** → search for its ID | Attempt number, stage and last saved checkpoint |
| Explain a reported score | **Results** → open a learner | Held-out draw, reference and number of completed trips |
| Explain a signal | **Training decisions** → **Cite interval** | Request, actual colour and time span |
| Test a detector outage | [Tempe i744 recipe](benchmark-tempe.md#run-the-editable-preset) | Same checkpoint and traffic with and without the outage |

The local **Field guide** explains the view you are using. For blocked actions, see [operator questions and recovery steps](troubleshooting.md).

With JunctionRL installed, use the experiment extra and the SUMO setup for your platform to train. For example, from an activated environment in a source checkout, run

```sh
python -m pip install ".[experiment]"
junctionrl-gui --workspace my-study
```

The terminal prints the local URL. Use `--no-browser` to open it yourself. Without `--workspace`, drafts and jobs go under `JunctionRL` in your home directory. Choose a trusted, private workspace. Keep that directory and its job records when you reconnect. The server listens only on the IPv4 loopback interface. Other local processes may have access.

To inspect a completed run without training, give its folder as an argument. Keep each run directory intact when moving between machines. For example, after completing the [matched training example](experiments-runner.md#compare-two-decision-intervals-locally), open both runs together.

```sh
junctionrl-gui runs/matched-9s runs/matched-6s
```

No running simulator or model loading is needed for inspection. The optional folder pickers `--choose` and `--collection` use Tk. The collection picker looks for immediate child directories with a manifest. Explicit paths work without Tk.

## 1. Design a short experiment

On **Home**, choose **Start with demo**. This opens an editable example without starting a job. The question for this lesson is whether requesting a signal change more often improves traffic flow over the same 108 seconds.

![Earlier Home screen with starting points, recent studies and execution status, before the SUMO import option was added](gui/home.png)

**First study walkthrough** gives you the steps before you start. Both Home and Studies offer the demo, a research preset, the Tempe public benchmark, **Import SUMO junction**, and definition import. On a return visit, **Studies** lists your drafts first. **New study…** jumps to the starting points. **Designer**, **Compare** and **Inspector** also have shortcuts in the sidebar. On smaller screens, open the menu at the top left.

### Import a single signalised SUMO junction

On **Home** or **Studies**, choose **Import SUMO junction**. To try the wizard, open the source archive's `examples/junctions/` folder. The examples below use synthetic networks.

1. **Choose files** or drop `three.net.xml` and `three.rou.xml` together. The combined XML limit is 2 MiB. Select **Review**.
2. Select **Stage 2**. The arrows show the two movements with green signals, links 2 and 3. The controller requests action 1 for this stage. SUMO calls it phase 3 because its programme also counts clearance phases. **All lane connections** lists the movements. The map follows the lane centre lines near the junction and sketches the turns.
3. Check **Controllable stages** and **Green timing**. Keep at least two stages and cover every movement. Set the fixed reference threshold between the minimum and maximum green. Amber and all-red durations come from the file. Confirm the selected stages and movements before saving.

![Stage 2 serves links 2 and 3 on the three-arm network with eight scheduled vehicles](gui/junction-review.png)

See [Stage 3 on a narrow screen](gui/junction-mobile.png) and [at 200% zoom](gui/junction-zoom200.png). These views show links 4 and 5.

**Choose how traffic varies.** A route file repeats the same scheduled departures in training, validation and evaluation. Automatic seeds cannot turn these into independent traffic samples. Only departures before the episode ends can enter.

For a second example, load `skewed-four.net.xml` alone. Under **Generated traffic**, give each approach an expected hourly rate from 0 to 3,600. At least one rate must be positive. Enter fractions totalling 1 for each approach. A single exit gets 1. For two exits, 0.6 and 0.4 give a 60/40 split. Choose automatic or explicit seeds in **Study**.

![Four approaches with one exit each and an edited fixed reference threshold of 18 seconds](gui/junction-generated.png)

The 18 s threshold in this example is checked at decision boundaries. Actual green duration can differ.

**Save and reuse.** Enter a name and choose **Save**. A new scenario requires a local SUMO check covering 30 simulated seconds. Saving an identical copy reuses its check. **Use in Designer** opens a short demo with 108 s episodes and a decision every 9 s. Review your research settings before launching. **Export bundle** writes a portable JSON file. To reopen it, select that file alone in the wizard.

![A saved junction with Use in Designer and Export bundle controls](gui/junction-saved.png)

This illustration uses a simulated check result. Review and save keep the files local. Inspect the original XML for private data before sharing a bundle. A Batch submission needs [separate permission to transfer the files](cloud-budget.md).

**Fix a rejected route.** Here the exit `missing-exit` does not exist. Compare the route with **All lane connections**, correct the file and choose **Choose replacement files**. To generate new traffic instead, choose **Remove routes**. See the [compatibility guide and NetEdit remedies](junctions.md#import-a-single-signalised-sumo-junction).

![The route error identifies the incoming edge and missing exit, with both filenames retained](gui/junction-error.png)

### Set the episode length and traffic

An **episode** is one simulated traffic period. At the protected crossing, keep arterial demand, 108 seconds per episode and a request every nine seconds. The controller can ask for a stage 12 times. Minimum green and clearance rules decide when the signal can change.

In **Study → Learners and traffic**, new generated drafts default **Training traffic** to **Vary traffic** so each requested episode gets a fresh matched seed across variants without manual seed lists. Choose **Repeat a fixed set** with **Repeat every (episodes)** to cycle a fixed schedule in order (showing full cycles and any partial final cycle), or open **Advanced seeds** to inspect, paste, or edit exact ordered seeds (for example learner 11, training 101–106, validation 23, held-out 24–25) with a preview before applying. Fixed-window benchmarks such as `tempe_i744` preserve their pinned windows, and older drafts saved without a seed policy reopen with their explicit lists intact. Keep research recording for the Inspector. New research drafts omit the demonstration's 1 MB recording cap and rely on per-volume free-space checks (`JUNCTIONRL_LOCAL_RESERVE_BYTES`, default 512 MiB) unless you set an explicit limit.

In **Study → Saves and validation** and **Planned validation history**, choose how saved checkpoints are scored: **Final only** (the new demonstration default, skipping intermediate scoring), **Periodic** (set **Save every (episodes)** and **Validate every (episodes), plus the last** to inspect actual rollout-adjusted validation episodes), or **Every saved checkpoint** (the legacy schedule).

![Historical 0.6.0 Designer capture showing signal stages, timing and starter budget; in 0.6.3, Study adds Learners and traffic (Vary traffic, Repeat a fixed set, Advanced seeds) and Saves and validation (Final only, Periodic, Every saved checkpoint)](gui/designer.png)

*Historical 0.6.0 screenshot. In 0.6.3, **Study** replaces raw seed lists on new drafts with **Learners and traffic** (**Vary traffic** by default, **Repeat a fixed set**, and **Advanced seeds**) and adds **Saves and validation** (**Final only**, **Periodic**, or **Every saved checkpoint**).*

Hover over a **?** or move keyboard focus to it for help. Activate it to keep the text open. Press Escape to dismiss it. The **Field guide** includes metric definitions. When runs are loaded, press `/` outside a form to search them. To disable single-key shortcuts, open **Settings → Display**. In **Controller**, a policy maps observations to stage requests. The input profile determines what the policy can observe. The reward determines what it learns to optimise. Keep these fixed for the timing comparison. Inspect the profile's feature order and units before changing it. A higher reward under a different formula need not mean better service. For example, the demonstration uses native `queue_sum`. It adds the negative queue counts each second. The five-leg example below uses `queue_pln`. It divides the negative final queue by the actual decision duration. The same ending queue can therefore produce different rewards. See the [catalogue formulas](reward-reference.md) for the separate snapshot and interval scores.

In **Controller → Advanced parameters**, the box shows the value saved in this draft. Clear it to restore the algorithm default. The quick demo uses six rollout decisions and a batch size of six, while JunctionRL defaults for PPO are 128 and 32. In **Study budget**, **Go to setting** opens the field mentioned in a warning.

### Design a neural network and compare architectures

Open **Controller → Neural network** to inspect or edit the policy network without writing YAML. Every draft starts on **Algorithm default** with a live diagram and an expandable accessible text equivalent (**Network in words and how parameters are counted**) showing the encoded input width, hidden layers, recurrent memory or specialised heads where supported, fixed action outputs, and the total unique trainable parameter count (counting shared parameters once and excluding frozen target copies). Previewing never touches seeds or training state.

![Workbench Controller → Neural network showing Algorithm default for PPO on protected_cross (33 encoded inputs, 64 → 64 Actor and Value branches, 13,257 trainable parameters, Provider default · Tanh, and Customize layers / Advanced network options / Use network defaults)](gui/network-default.png)

- **Architecture preset.** Choose **Algorithm default**, **Small (32 × 32)**, **Medium (64 × 64)**, **Large (128 × 128)**, **Deep (128 × 64 × 32)**, or **Custom**. Presets change hidden widths (`net_arch`) only and make no claim about control performance. Selecting **Algorithm default** resets hidden widths only; editing any layer switches the preset to **Custom**.
- **Customize layers.** Edit positive integer **Units** per hidden layer in input-to-output order with **Add layer**, **Move up**, **Move down**, and **Remove**, or leave an empty stack `[]` where desired. Input and output sizes follow from the observation encoder and junction/corridor controller and stay separate from hidden widths.
- **Actor and value branches.** For the five on-policy actor–critic learners (`ppo`, `a2c`, `trpo`, `maskable_ppo`, `recurrent_ppo`), **Match hidden widths** edits equal **Actor · chooses actions** and **Value · estimates future return** widths without implying shared weights. Unchecking it reveals independent **Actor** and **Value** lists; relinking unequal lists prompts **Confirm matching widths** so you choose which list to copy. All other learners (including `discrete_sac`, whose actor and twin critics keep independent weights) use a single hidden-width list.

![Workbench Controller → Neural network with Match hidden widths unchecked, showing independent Actor (128 → 64) and Value (96 → 128) layer editors and 28,937 trainable parameters](gui/network-split.png)

- **Activation and Advanced network options.** Choose **Activation** (`Provider default`, `ReLU`, `Leaky ReLU`, `Tanh`, `ELU`, `GELU`, `SiLU`) for dense hidden layers (output heads and recurrent gates stay fixed). Open **Advanced network options** to set **Orthogonal initialisation** (`ortho_init`) on the five on-policy learners, and **Hidden state size** (`lstm_hidden_size`) and **Recurrent layers** (`n_lstm_layers`) on `recurrent_ppo` separately from dense layers. **Use network defaults** explicitly clears all five architecture fields (`net_arch`, `activation_fn`, `ortho_init`, `lstm_hidden_size`, `n_lstm_layers`) while preserving unrelated `policy_kwargs` such as `n_quantiles`. Valid imported custom structures outside the standard MLP form stay inspectable and exportable without silent conversion, with unknown defaults or counts labelled honestly.

![Workbench Controller → Neural network with Advanced network options open for a recurrent learner, showing Orthogonal initialisation, Hidden state size, Recurrent layers, and Use network defaults](gui/network-recurrent.png)

On narrow viewports (down to 320 CSS px) and at 200% zoom, the live diagram stacks vertically without horizontal overflow while keeping **Network in words and how parameters are counted** directly accessible:

![Narrow-viewport stacked neural network preview showing 25,801 trainable parameters for 128 → 64 Actor and Value branches and expandable text summary](gui/network-mobile.png)

- **Matched comparisons via Study → Network architecture.** Open **Study → Compare one factor**, set **Setting to compare** to **Network architecture**, and either add shapes manually (**Add shape** / **Add actor and value shape**) or select **Compare four shapes with Tanh → Apply four shapes** to set `32 → 32`, `64 → 64`, `128 → 128`, and `128 → 64 → 32` with `Tanh` held constant (matching [examples/configs/networks.json](../examples/configs/networks.json)). On `protected_cross` with `traffic_v1` (33 encoded inputs, 8 actions), the verified unique trainable parameter counts are **4,585**, **13,257**, **42,889**, and **29,673** respectively.

![Workbench Study → Compare one factor set to Network architecture with Compare four shapes with Tanh, showing 32 → 32 (4,585), 64 → 64 (13,257), 128 → 128 (42,889), and 128 → 64 → 32 (29,673) trainable parameters](gui/network-study.png)

**Review & jobs** displays the exact per-variant shapes, differences, and unique trainable parameter counts alongside the shared scenario, controller, and seed schedule before approval. A common learner seed keeps seed ordering matched across variants without producing identical initial weights for different shapes.

![Workbench Review & jobs for the four-shape Tanh PPO study showing per-variant trainable parameter cards, matched table, and local/export actions](gui/network-review.png)

In **Results**, JunctionRL displays trainable parameter count, elapsed training time, held-out physical traffic outcomes, and learning curves together while keeping multi-seed variability separate from single-learner views. The three captures below illustrate a separate three-episode interface check on `protected_cross` with learner seeds 11 and 12 and two held-out draws. The downloadable `networks.json` example runs six episodes. Neither exercise establishes an algorithm ranking.

- **All learners (two seeds per shape, showing observed ranges):** Opening the full eight-run matched study in **Results** shows the mean and observed range across learner seeds `11, 12` for elapsed training time, time loss, arrivals, admissions, and scheduled vehicles alongside each shape's unique trainable parameter count.

![Workbench Results showing all eight learners (two seeds 11 and 12 per shape) from a bounded three-episode synthetic matched four-shape Tanh PPO study, displaying trainable parameters, elapsed training time, held-out time loss, arrivals, admissions, scheduled vehicles, and observed ranges](gui/network-results.png)

- **One illustrative learner per shape with learning curves:** Selecting one learner per shape (`Learner seeds · 12`) in **Compare** pairs the four shapes with **Learning curves** (`Training` / `Validation`, `Raw values`). As the footer notes, one learner per setting is descriptive only and cannot establish training variability.

![Workbench Compare showing one illustrative learner per shape (seed 12) from the bounded three-episode synthetic study paired with raw training learning curves](gui/network-compare.png)

- **Single run inspection:** Opening one run (`32 → 32`, `Learner seed 12`) shows the saved network summary (`4,585 trainable parameters`, `1.27 s elapsed training`) under **Training evidence** above **Final evaluation** (matched against Fixed and Queue baselines), **Unfinished trips and safety**, and **Score saved checkpoints**.

![Workbench Results single-run view for one 32 → 32 PPO learner (seed 12) from the bounded three-episode synthetic study, showing Training evidence network summary, elapsed time, Final evaluation, Unfinished trips and safety, and Score saved checkpoints](gui/network-learner.png)

When exporting held-out comparisons with **Export CSV ↓**, JunctionRL keeps all existing columns in order and appends five network-provenance and timing columns (`requested_policy_kwargs_json`, `effective_net_arch_json`, `effective_activation_fn`, `total_trainable_parameters`, `training_elapsed_s`) so exported tables preserve architecture identity beyond transient `Config A`–`Config D` labels.

### Compare networks on an imported junction

Start a separate draft for this exercise. Keep the decision interval fixed throughout.

1. [Import](#import-a-single-signalised-sumo-junction) `three.net.xml` **without** the route file. Set approach volumes and turn fractions under **Generated traffic**. Review the movements, save the junction and select **Use in Designer**.
2. Keep PPO. Under **Study → Learners and traffic**, choose **Vary traffic**. Under **Compare one factor**, choose **Network architecture**, then **Compare four shapes with Tanh → Apply four shapes**.
3. In **Saves and validation**, choose **Final only** for a short check. In **Review & jobs**, confirm that all four shapes use the same junction, timing and seed lists. Check the parameter counts shown for this junction. The input and output dimensions can differ from those on `protected_cross`.
4. Stop at review, or [preview one variant offline](#6-preview-one-google-batch-job-offline). Previewing a variant submits no jobs. For a local comparison, approve the whole study and check arrivals and time loss together in **Results**.

### Return to the timing comparison

Reopen the original `protected_cross` demo. In **Study**, enter 6 as the alternative decision interval. At the same horizon, the two intervals schedule 12 and 18 requests per episode. To repeat the study with more learners enter 11, 12, 13. Name the draft and choose **Save draft**. Return through **Studies → Edit draft** in the same workspace. If the link has no matching source, reopen the original results. The Workbench will ask you to choose explicitly if the draft is unavailable. Accepting a proposed edit updates the draft only.

## 2. Verify the inputs and start

Choose **Review study** at the end of Study. You can also use **Review & jobs**. Proposal is optional.

In **Study → Learners and traffic → Advanced seeds**, try setting validation traffic to 101 (matching a training seed). When review is blocked, select the conflict to return to the field and replace 101 with 23. Evaluating checkpoints on traffic already used for training would weaken the validation check.

Designer uses the same shared study preview (`POST /study/preview`) as the CLI and Python interface, showing ordered seeds, effective learning settings, worker limits, and any reviewed `signal_timing` or `fixed_green_s` overrides. In **Review & jobs**, **Saves and validation workload** shows scheduled scores, verified final-score reuse, additional simulations, actual validation episodes, and direct edit links; larger schedules open **Show all … validation episodes** with **Previous** and **Next** paging (`POST /validation-page`). Six 108-second episodes give 648 simulated training seconds per learner. Checkpoint scoring, final validation and held-out evaluation add work. Allow disk space for checkpoints, diagnostics and logs beyond any explicit recording limit.

The example uses a discount of 0.99 per decision. At nine seconds between requests, a reward about 621 seconds in the future carries half its weight. At six seconds this falls to about 414 seconds. The reference controllers also receive more frequent requests. Keep these differences in mind when interpreting any change in performance.

![Historical 0.6.0 Review capture with two decision intervals, discount half-lives and local launch controls; in 0.6.3, Review & jobs adds Saves and validation workload with verified final-score reuse and Show all validation episodes paging](gui/review.png)

*Historical 0.6.0 screenshot. In 0.6.3, **Review & jobs** also displays **Saves and validation workload** (scheduled scores, verified final-score reuse, additional simulations, actual rollout-adjusted validation episodes, and **Show all … validation episodes** paging).*

Choose **Run locally**, inspect the per-variant YAML and destination, then choose **Confirm and run**. If someone saves a newer revision before confirmation, reopen it in Studies and review it again. If two tabs of the same Workbench confirm the same saved version and configuration, check the first job before preparing a deliberate repeat. A lost reply can leave work running. Open the job ID shown in Execution before trying again.

Approved jobs enter the workspace's persistent local queue and process CPU variants in sequence, running independent learners up to the approved worker limit. Each variant gets a fresh run folder and completes training, checkpoint validation, held-out evaluation and reporting. If a dependency is missing, install the required extras in the environment that launches the workbench. Some algorithms require the advanced extra.

### Before scaling up

For a long study, start from **Research preset** or review the recording limit explicitly. A demonstration cap can stop training even with ample free disk space. This larger example exercises the workflow with one learner. It is deliberately demanding and provides no estimate of the performance of PPO across independent learners.

| Setting | Five-leg example |
|---|---|
| Scenario | Five-leg junction, arterial demand, 3,600 seconds, 6-second decision interval |
| Controller | PPO on CPU, `traffic_v1` inputs, `queue_pln` reward |
| Advanced parameters | `n_steps = 6`, requested `batch_size = 32` |
| Training | 1,500 episodes, checkpoint every 5, learner 11, one worker |
| Traffic | Choose **Repeat a fixed set** every 6 episodes. Under **Advanced seeds**, check training 101–106 in order, validation 23, evaluation 24 and 25. |
| Recording | Research every episode, no explicit cap |
| Comparison | Baseline only, no alternative interval |

Those six schedules repeat 250 times each. For a different draw every episode, choose **Vary traffic** and check the generated lists. Either way, this schedules 600 decisions per episode and 900,000 across training. A PPO rollout contains six decisions in this example. The requested batch of 32 cannot fit. The learner uses the six available samples for a minibatch. This is a stress case, not a tuning recommendation. Adding workers will not split the single learner. With five episodes between checkpoints, the first recoverable save is at 3,000 decisions. With **Every saved checkpoint**, one validation draw per checkpoint gives 300 scores. The verified final score leaves 299 additional simulations. For fewer simulations, choose **Final only** or a longer **Periodic** interval. You can still use **Score saved checkpoints** locally later. These counts describe the workload, not elapsed time or total disk usage.

## 3. Follow a job and recover an interruption

**Execution** lists the jobs in the current workspace. Open the matching job ID. The attempt identifies one try at that job. A queued job may be waiting for another run. An active attempt shows its current stage.

- **Recent activity** can move between checkpoints (including latest completed episode queue and return). It tells you that the learner has been working on this attempt.
- **Last saved checkpoint** is the recovery boundary. If activity reaches episode 11 and only 10 are saved, recovery may repeat episode 11.
- **Checkpoint scoring** tracks scheduled validation progress (completed/total draws, verified final-score reuse, learner, actual episode, validation seed, and update time) separately from durable completion. On a stopped job, **Retry remaining validation** shows scheduled, verified, and remaining draws while keeping saved training and resuming at scoring.
- **Possible stall** means the Workbench has observed no new learner decisions for at least 30 seconds. A slow save can also cause this. Check the last observation time and **Output** and **Errors**. If the connection breaks, reconnect and refresh before you act. A missing update alone cannot establish failure.
 Closing a browser tab leaves queued or running work active. Reopen the GUI against the same workspace and select the existing job. Starting another study from Experiment Designer queues a separate job.

For a local job created by an [external study client](study.md), select **Inspect study** in **Execution**. Match the approved study ID, question and ordered seeds with the original preview. Choose a held-out metric to see its unit, learner range and coverage. Expand the evidence for file paths and SHA-256 digests. Paired differences are right minus left. An incomplete study withholds comparisons. Reopen the snapshot after more variants finish. Use the external client's recovery command with the approved study ID and current attempt to recover that job.

![Historical 0.6.0 Execution capture with stage history, process logs and Open results; in 0.6.3, Execution adds Checkpoint scoring progress and Retry remaining validation](gui/jobs.png)

*Historical 0.6.0 screenshot. In 0.6.3, **Execution** also displays **Checkpoint scoring** (completed/total draws, verified final-score reuse, learner, actual episode, validation seed, and update time) and **Retry remaining validation** for interrupted scoring.*

Use **Cancel job** and confirm to stop the selected attempt. After it stops, inspect **Errors** and **Job IDs, timestamps and exit code**. For ordinary Workbench jobs, **Recover** starts a new attempt for the same job. Training resumes from its saved manifest and committed checkpoints where available. If a recording cap is exhausted, repeating the unchanged attempt can hit the same limit. Choose **Open Studies**, open your saved draft, duplicate it, revise the recording allowance under Study and review the new job. For an external study use the [linked copy procedure](study.md). A free-space warning requires a different remedy. Check both the job output and temporary drives before recovery. A failed post-training stage retries directly, and completed variants are retained. If the observer is interrupted, verify the process has stopped before recovery. Only recover jobs you created and trust. Never replace saved YAML or checkpoints to change a study in place.

## 4. Inspect the result

In **Execution**, choose **Open results** to add a completed job to **Results**, then select the learner. Validation scores show how the scheduled checkpoints performed on the validation traffic. The ordinary local workflow evaluates the final checkpoint on separate held-out traffic. It does not automatically promote the lowest point on the validation curve. Expand **Recorded software and source** for saved runtime versions, source revision and checkpoint. An unknown value means the evidence was unavailable.

To score additional retained checkpoints locally after a run finishes (for example on a **Final only** or **Periodic** run), open **Results → Overview → Score saved checkpoints**. Under **Choose episodes**, select **Latest saved checkpoint**, **List of saved episodes**, or **Range of saved episodes** (where stride counts saved checkpoints within the inclusive episode window). Inspect **Review saved checkpoints** (selected and available counts, original validation seeds, verified and remaining draw counts, exact request ID, and any file or runtime blockers), check the model-source trust statement, and choose **Approve and score checkpoints**. On interruption, use **Reconnect** for the same request or **Review remaining validation** for a fresh explicit approval. Completed scores appear in **Supplemental scoring result** with a separate actual-episode curve and **Export scoring evidence**, leaving scheduled validation and held-out tables unchanged.

Choose one held-out traffic seed to inspect a specific draw. Check the seed shown by the export button before saving JSON. The overview URL retains that selection on reload. Opening a learner from a single-draw comparison carries the draw into Final evaluation. Compare scheduled, admitted and completed trips before reading time loss. A controller can appear faster by admitting fewer vehicles. For multiple draws, the percentages average the rate on each draw with equal weight.

![Historical 0.6.0 Overview capture with training history, validation checkpoints and held-out traffic outcomes; in 0.6.3, Overview adds Score saved checkpoints and Supplemental scoring result](gui/overview.png)

*Historical 0.6.0 screenshot. In 0.6.3, **Results → Overview** also provides **Score saved checkpoints** (**Choose episodes** → **Review saved checkpoints** → **Approve and score checkpoints**) and a separate **Supplemental scoring result** curve with **Export scoring evidence**.*

Open **Inspector** or select **Training decisions** from a learner. Read the episode number and its training traffic seed. A held-out traffic seed in Overview is a different observation. Compare the requested stage with the intervals that actually ran. Minimum green, amber and all red can delay a request. Select an approach to inspect individual lane changes. The queue bars are recorded boundary snapshots. The movement arrows and destinations use catalogue geometry. Inspect **Policy inputs** for reconstructed features and **Measurements** for the reward evidence.

![Recorded decision comparing a requested stage with the stage that ran](gui/decisions.png)

### Compare the two intervals

In **Results → Run library**, select two to six learners and choose **Compare**. When you first open two folders containing three learners each, the workbench selects all six. Open **Coverage & source reports** and check that each learner has results for both traffic seeds 24 and 25. If a draw is missing, select the remaining draw to inspect its measurements. The workbench withholds paired averages until coverage is complete.

**Matched routes** means the saved route digests agree across learners, Fixed and Queue for each held-out traffic seed. Older results may show **Seeds and counts only**. The same number of scheduled vehicles can follow different routes, so treat those comparisons as provisional. A conflicting digest blocks pairing. **Export CSV** includes the route digest and pairing status for each learner and draw.

Choose **Time loss** and compare the arrivals and admissions alongside it. A controller that admits fewer vehicles can accumulate less time loss. Switch the reference from Fixed to Queue and look for a change of sign. Each difference subtracts the reference from the learner on the same traffic draw.

Even on identical routes, Fixed and Queue can produce different results for each interval. At Protected Cross the Fixed rule checks its green threshold at the next decision. A controller deciding every six seconds can request a change at 24 seconds. With nine-second decisions the same rule can request it at 18 seconds because the next decision would fall at 27. Compare each learner with the references recorded for its own interval.

On a long series, narrow the visible range first. A trailing mean reduces the influence of individual peaks. Read the raw observation as well. A missing episode interrupts the line and restarts the mean. The line may show fewer points than the source. Choose **CSV** on the chart for the observations in view. The separate comparison CSV contains evaluation results.

To investigate a point on a training curve, focus the chart, use the arrow keys to select an episode and press Enter. Choose **Decisions** beside the learner of interest. This link requires a recording of that episode. **Return to chart** restores the selection. These recordings show training traffic. A held-out score alone cannot tell you which signal changes produced it.

### Follow up a recorded decision

If you spot a request that waited through several signal changes, keep both ends of the wait in **Notebook**. The [investigation lesson](research.md) shows how to cite the intervals, save a hypothesis and compare two decision intervals with the same traffic. The offline comparison helper uses fixed rules. **Propose only** lets you review the changes without starting a worker. An external AI client can plan, correct and interpret studies through the study interface. The Notebook has no embedded model. **Run and report** authorises one local study and returns a report to the note. You can keep using the ordinary **Run locally** workflow independently.

## 5. Transfer settings or prepare an offline deployment

Use the file that matches your purpose.

| What you want to keep | What to save |
|---|---|
| Edits you may undo or continue | **Save draft** in this workspace or **More → Export draft** for a file |
| A design to share | **Review & jobs → Share or import study definition → Export definition** |
| A record of the expected workload | The resolved plan |
| An offline deployment recipe | **Export deployment plan**, once per variant |
| Measured evidence for inspection | The intact completed run directory |

**Export definition** saves a portable planning file. On another installation with the same package version choose **Home → Import definition → Check definition file**, inspect any differences and choose **Open as new draft**. The new draft starts with one local worker. Changing the worker count preserves the definition ID. Reordering the seeds changes the ID because the order can affect training. The resolved plan documents the workload. Keep the explicit seed lists when reproducing a study. A count-based sweep generates new seeds. To share measured evidence, separately copy the completed run directory.

![Earlier offline deployment dialog for one explicit training variant](gui/offline.png)

Choose **Export deployment plan**, select Google Cloud Batch or Slurm and a variant, then choose **Prepare ZIP** and download the archive. Repeat for each variant. Inspect the explicit YAML and recipe before use. No credentials are required and nothing is submitted. Resource choices and deployment instructions are covered in the [deployment guide](deployment.md).

## 6. Preview one Google Batch job offline

The Workbench can show the exact plan for one CPU training variant. You can check the traffic and policy seeds, machine size and destination before asking for access to a cloud project. Preview works without a Google login. Without a Batch option, the Workbench keeps the local controls and offline ZIP export available.

Start the workbench with the preview option enabled.

```sh
junctionrl-gui --workspace my-study --batch-preview
```

1. Open the starter study in **Designer**. Keep the nine-second interval for the first variant and add a second with a six-second interval. Go to review and choose **Review Google Batch**.
2. Select the second option, **Variant 1**, and confirm the interval reads **6 s**. The first option is **Baseline**, so the receipt counts your selection as variant 2. Use the fictional identifiers below for this exercise. Keep passwords, tokens and key files out of the form.
3. Choose **Prepare review**. Expand **Reviewed YAML and deployment files**. Compare the ordered seed lists with `config.yaml`. Inspect `job.json` for the worker resources, time limit and destination. This step writes a journal under the workspace's `batch` directory. It never uploads the files.
4. Close the browser, reopen the same workspace with the preview option and find **Batch history** under **Execution**. An unchanged review reuses its job identifier. A change of variant or target requires a separate review.

| Field | Example for local review only |
| --- | --- |
| Project ID | `trial-local` |
| Region | `us-central1` |
| Bucket name | `trial-local-directory` |
| Service account email | `worker@trial-local.iam.gserviceaccount.com` |
| Container image | Copy the complete image reference below. |

```text
us-central1-docker.pkg.dev/trial-local/repo/demo@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
```

Preview does not check project permissions, credits, prices or whether the named image exists. See the [deployment guide](deployment.md) before considering a real job.

## 7. Use Google Batch with explicit approval

**Live mode can incur charges.** The experimental browser controls were verified with simulated offline provider responses (no live Google Cloud training, billing, or remote scheduler execution was performed for 0.6.4). Review the [deployment guide](deployment.md) and the [user-owned worker image guide](batch-worker.md) first. Use a trusted private workspace and a configured local Google Cloud CLI with an authorised account. Keep the fictional preview values out of live jobs. The Workbench checks operator estimates against a [workspace spending limit](cloud-budget.md). Actual charges can exceed estimates.

### Connect Google Cloud and set the workspace policy

Normal Workbench startup stays disconnected from Google Cloud with zero background provider calls. Open **Settings → Cloud** in the ordinary Workbench (or choose **Set up Cloud** from **Review & jobs**):

1. Enter your non-secret target fields (`project`, `region`, `bucket`, digest-pinned `image`, `service_account`) and choose **Connect Google Cloud**. The Workbench binds your existing local `gcloud` sign-in in memory only (no credentials are saved in workspace preferences).
2. Choose **Check readiness** to inspect billing, APIs, effective account, IAM, regional quota, storage, and worker image compatibility, including any `unknown` items and remedies. Use **Change project** or **Disconnect** when switching targets; any connect, check, or disconnect rotates the session and requires a fresh review before submission.
3. **Allow cloud spending** starts off and blocks new submissions and retries, including credit-funded work. Local studies, offline preview (`--batch-preview`), history, and monitoring/cancellation of running jobs remain available. Choose **Currency**, enter **Maximum cloud spend per investigation**, and select **Save changes**. Only an authorised operator should turn **Allow cloud spending** on and save again.

![Fictional offline 0.6.4 fixture showing Settings → Cloud connected state, readiness checks, and saved spending controls](gui/cloud-readiness.png)

*Fictional offline 0.6.4 simulated-provider fixture (real `readiness.check` with mocked transport; no live cloud account, project, or billing proof).*

The Workbench, CLI and Python share the same spending setting for this workspace. Study clients can read it, and an external agent host must obtain explicit human approval before conveying any exact approval digest (a readable hash only detects changes).

### Review one attempt, track progress, and import results

From the ordinary connected Workbench (you no longer need a separate `--batch-live` launch for interactive setup; `--batch-preview` still forces offline-only mode):

1. In **Review & jobs**, choose **Review Google Batch**. Select **Study variant**, **Learner workers** (`1` to `8`, bounded by learner count), **Task limit (seconds)** (`1` to `1,209,600` seconds, default `900`, matching Batch's 14-day running-job limit—separate from total turnaround including provisioning, upload, and transfer), and **Estimates and free space**, then choose **Prepare review**. Use **Edit resources** to adjust settings; changing resources, account, or target invalidates pending approval.
2. Inspect the reviewed YAML, ordered seeds, validation schedule, scratch and retrieval limits, and gross cost inputs. Choose **Update estimate** (or **Add estimate**), enter a conservative gross cost before credits with written assumptions, and choose **Save estimate**.

![Fictional offline 0.6.4 fixture showing Review Google Batch with Study variant, Learner workers, Task limit (seconds), Estimates and free space, and gross quote controls](gui/cloud-resources.png)

*Fictional offline 0.6.4 simulated-provider fixture (actual `deployment.build_plan` with worker reserve; illustrative settings and zero live cost proof).*

3. Choose **Review submission**, verify the target, account, duration, workers, gross estimate, and remaining allowance, then choose **Back to review** or **Confirm and submit**.
4. Open **Execution → Batch history** to follow the attempt. Closing the browser leaves the remote job running; use **Reconnect**, **Refresh status**, and **View logs** (console link) to check provider state. If an interruption left an unstaged reservation and `budget.can_reconcile_locally` is true, **Reconcile local reservation…** releases it offline (even with spending off).
5. To stop active work, choose **Cancel job**, confirm the attempt identity, and refresh until the provider confirms the outcome. After confirmed failure or cancellation with spending enabled, **Review retry** prepares a fresh review requiring a new estimate and approval (a retry starts over and does not resume a lost VM).
6. After scheduler success, choose **Find archive** to discover candidate archives scoped under the approved attempt (showing basename, size, and exact decimal storage generation—no copying filenames from logs). Select the candidate and choose **Retrieve and verify** (or **Retry transfer** without retraining if a download fails; downloads can incur transfer charges even while spending is off). Inspect the SHA-256 and exact generation, then choose **Open verified results** → **Trust and import** to load verified evidence into **Results** while leaving model weights unopened.

![Fictional offline 0.6.4 fixture showing Execution → Batch history with Find archive, Retrieve and verify, exact generation text, and Trust and import controls](gui/cloud-archives.png)

*Fictional offline 0.6.4 simulated-provider fixture (successful recovery branch; no live storage transfer or remote job execution).*

#### Additional fictional offline 0.6.4 fixture captures (all distinct controls)

All captures below come from fictional offline 0.6.4 simulated-provider fixtures (`readiness.check` + `deployment.build_plan` with mocked transport; no live cloud account, billing, or remote execution). The **successful completion & recovery branch** and the **cancellation & retry branch** are separate simulated runs with independent IDs:

| Branch / step | Captured screens |
| --- | --- |
| Setup, worker, spending & mobile | [Connect setup](gui/cloud-setup.png) · [Worker guidance](gui/cloud-worker.png) · [Readiness and permissions](gui/cloud-permission.png) · [Allowance](gui/cloud-allowance.png) · [Narrow layout](gui/cloud-mobile.png) |
| Review, quote & confirmation | [Prepared review](gui/cloud-review.png) · [Gross estimate](gui/cloud-estimate.png) · [Review submission](gui/cloud-confirm.png) |
| Successful completion & recovery branch | [Running attempt](gui/cloud-running.png) · [Reconnect](gui/cloud-reconnect.png) · [Archive transfer](gui/cloud-transfer.png) · [Trust and import](gui/cloud-trust.png) · [Verified receipt](gui/cloud-verified.png) · [Imported results](gui/cloud-results.png) |
| Separate cancellation & retry branch | [Cancel job](gui/cloud-cancel.png) · [Review retry](gui/cloud-retry.png) |

#### Resource, timeout, and transfer caveats

- **Headless worker vs. operator:** The remote Linux container runs the headless worker only (no GUI dependencies); setup, review, approval, and inspection stay in your local operator Workbench or CLI.
- **Serial post-training phases & all-or-nothing timeout:** `train` uses up to **Learner workers** (`1` to `8` vCPUs), whereas checkpoint validation, evaluation, and reporting run serially on 1 vCPU while billing all allocated vCPUs. Keep **Saves and validation** set to **Periodic** or **Final only** when scaling workers. Because Batch runs with `maxRetryCount: 0` and `/tmp`-only checkpoints, hitting **Task limit (seconds)** or memory limits loses the attempt with no partial archive uploaded—test a shorter matching pilot first.
- **64 MiB metadata, scratch & off-policy replay caps:** Each saved checkpoint repeats cumulative episode rows in `state.json` (flagged with an illustrative 2,500 B/record sensitivity estimate against the 64 MiB metadata cap on retrieval; actual size varies by layout), scratch estimates account for `2×` (or up to `3×` staged) output plus at least the 512 MiB default worker reserve, and off-policy algorithms save `replay.pkl.gz` in every checkpoint (which can exceed the 1 GB download cap at large buffer or checkpoint counts). Review save frequency (`checkpoint_every_episodes`) and warnings before spending; JunctionRL never changes your settings automatically.
- **Transfer timeout & retries:** Downloads scale to `120 + ceil(size / 1,000,000)` seconds (non-resumable; near-1 GB archives need roughly 7 Mbps sustained). Use **Retry transfer** in **Batch history** (or a fresh nonexistent destination directory under an existing local parent in direct Python `BatchOperator.retrieve()`) without retraining.

If an action fails, reopen **Batch history** before acting again. Do not reset or copy an uncertain journal to force a retry. Slurm remains available through offline ZIP export.
