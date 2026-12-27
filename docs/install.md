# Install JunctionRL

JunctionRL is a Python toolkit for traffic signal control. You can compare signal plans on the same traffic, train a reinforcement learning policy in SUMO and examine the decisions it made. The core package also reads recorded experience on a machine without a simulator.

Choose the smallest installation that will let you complete your first task. A **wheel** installs the library and its commands. The **source archive** also contains the example networks, configurations, notebooks and tests used in the [software manual](https://github.com/ACabrejas/JunctionRL/blob/main/docs/index.md). If you are new to traffic simulation, begin with the source archive so the files used in the lessons are ready to hand.

## Prepare Python

Use Python 3.11 for the lessons. Start in a short, writable directory. If you are working from the [source](https://github.com/ACabrejas/JunctionRL/archive/refs/tags/v0.6.8.zip), extract it first and open a terminal beside `pyproject.toml`. Close any environment from the former `rl-tsc` package before you begin. The two distributions provide some of the same commands.

In Windows PowerShell, run the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

In a Linux shell, use the following commands.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

The virtual environment keeps this project's libraries together. When you return to the project in a new terminal, repeat the activation command. You only need to create the environment once.

## Install from PyPI

Choose one of the following commands in the activated environment. To design experiments in a browser, compare saved runs and export deployment plans, install the small graphical interface.

```sh
python -m pip install "junctionrl[gui]==0.6.8"
junctionrl-gui --workspace my-study
```

To run the experiments here too, include the training libraries. This option installs SUMO and PyTorch. Allow more time for the download.

```sh
python -m pip install "junctionrl[gui,experiment]==0.6.8"
junctionrl-gui --workspace my-study
```

On a machine used only to prepare Google Cloud Batch or Slurm jobs, use the deployment extra. It lets you read a training file and prepare a job without installing a simulator or signing in to a cloud account.

```sh
python -m pip install "junctionrl[deploy]==0.6.8"
junctionrl-deploy --help
```

For offline dataset inspection from Python, install `junctionrl==0.6.8` without extras. The [manual](https://acabrejas.github.io/JunctionRL/) includes the browser and command-line workflows. Use a separate environment for the release if you also maintain a development checkout. Note that `[gui]` and `[deploy]` include `sumolib==1.29.0` for read-only SUMO junction inspection; saving a validated imported junction or running simulations requires SUMO (`[sumo]` or `[experiment]`).

## Investigate a recorded decision

The [notebook lesson](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/research.md) follows a decision from the signal trace to a cited report. The GUI extra lets you save evidence and review a proposal using the offline comparison helper. Add the experiment extra to train and evaluate the approved variants on your CPU. The helper uses local rules. You supply your own client if you want an external AI agent to operate JunctionRL.

## Review a Batch job without a cloud account

The browser installation includes the offline review tools. Stop the local workbench server, then reopen the same workspace with the preview option.

```sh
junctionrl-gui --workspace my-study --batch-preview
```

In **Review & jobs**, choose **Review Google Batch**. The [workbench lesson](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/gui.md#6-preview-one-google-batch-job-offline) includes fictional project and storage identifiers, so you can practise checking a job without giving the workbench credentials. Preview saves the plan locally. You can find it again under **Execution → Batch history**.

Leave **Settings → Cloud → Allow cloud spending** off for these lessons. A new workspace starts with spending off and a limit of zero. The preview session stays offline even if another operator changes those settings.

Live Google Batch execution is experimental. The current spending controls have been exercised with simulated provider responses. An earlier Python build completed one live synthetic collection. Before considering a live session, read the [deployment guide](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/deployment.md) and the [operator's spending controls](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/cloud-budget.md).

## Install from source

For the complete introductory lesson, run the command below. An editable installation makes changes in this source directory visible the next time Python starts.

```sh
python -m pip install -e ".[experiment]"
```

The word inside the brackets selects optional libraries. You can replace `experiment` with `gymnasium` if you want to simulate a junction without training, or omit the brackets and use `python -m pip install -e .` for offline inspection alone.

## Install from a wheel

If you already have the wheel, choose one of the commands below instead. Run it from the directory containing the wheel, or give the path to the file. The first command is enough to inspect a dataset. The second includes SUMO and the training libraries.

```sh
python -m pip install junctionrl-0.6.8-py3-none-any.whl
```

```sh
python -m pip install "junctionrl-0.6.8-py3-none-any.whl[experiment]"
```

The training installation downloads PyTorch and can take considerably longer. The example runs on a CPU. To follow a lesson or build a user-owned Batch worker image without a Git checkout, install the wheel and extract the matching `junctionrl-0.6.8.tar.gz` source archive (from PyPI or the GitHub release) beside `pyproject.toml`. Skip the editable installation in the lesson so Python stays pointed at the installed wheel. Because an extracted release archive has no `.git` metadata (`git rev-parse HEAD` is unavailable), pass `--build-arg SOURCE_REVISION=<full-40-char-commit-sha>` explicitly as documented in the [Batch worker guide](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/batch-worker.md).

## Choose the SUMO backend

Headless runs default to **libsumo on Windows** and **TraCI on Linux**. The `sumo` extra and the extras that include it pin SUMO, its data and TraCI to 1.29.0. They add libsumo 1.29.0 automatically only on Windows. Installing libsumo separately on Linux leaves the default unchanged.

Set `RL_TSC_BACKEND` to `traci` or `libsumo` before launching the headless process. In PowerShell, for example, use `$env:RL_TSC_BACKEND = "traci"` and later `Remove-Item Env:RL_TSC_BACKEND` to restore the platform default. The visible SUMO window requested by `python -m junctionrl.watch --gui` always uses TraCI. Opening the browser Workbench alone does not request that window.

### Optional headless libsumo on Linux

Start with the `experiment` installation above in an isolated Linux environment. Check the [libsumo 1.29.0 wheels](https://pypi.org/project/libsumo/1.29.0/#files) for your Python, architecture and C library. One example is CPython 3.12 on x86-64 Linux with glibc 2.28 or newer. Use a matching binary wheel and check that the native library loads.

```sh
python -m pip install --only-binary=:all: "libsumo==1.29.0"
python -m pip check
python -c "import libsumo; from importlib.metadata import version; print(version('libsumo'))"
RL_TSC_BACKEND=libsumo python -m junctionrl.watch --scenario protected_cross --duration 72 --seed 7 --headless
```

The prefix selects libsumo for one command. If pip finds no compatible wheel, a shared library fails to load or the simulation fails, select TraCI explicitly for the same check. JunctionRL does not automatically switch after an error.

```sh
RL_TSC_BACKEND=traci python -m junctionrl.watch --scenario protected_cross --duration 72 --seed 7 --headless
```

[Libsumo](https://eclipse.dev/sumo/docs/Libsumo.html) runs in the Python process and avoids socket traffic. Only one libsumo simulation can be active per process. Use separate worker processes for concurrent simulations. A successful short run establishes compatibility for that case. Measure your own workload before assuming a speedup.

Verified replay and counterfactual branching still require Windows, in-process libsumo 1.29.0 and a compatible Windows recording. Linux opt-in does not enable those features. See the [deployment guide](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/deployment.md) for worker settings and provenance.

## Check the installation

```sh
python -m pip check
python -c "from importlib.metadata import version; import junctionrl; print(version('junctionrl'), junctionrl.__file__)"
junctionrl algorithms
```

The first command checks the installed dependencies. The second should print `0.6.8` and the path to the package. Look for the source checkout after an editable install or the environment's `site-packages` directory after a wheel install. The final command lists the learning methods the toolkit knows about. It can list a method even when its optional training library is absent.

For a Workbench-only installation, open the demo in **Designer** and check that **Review & jobs** shows the expected settings. You can stop there without approving a run.

If you installed `gymnasium` or `experiment` to simulate traffic, try a short run before starting training.

```sh
python -m junctionrl.watch --scenario protected_cross --duration 72 --headless
```

A successful run prints traffic counts and closes the simulator. No window opens. If Python cannot find the command or module, compare the path above with `python -m pip show junctionrl` in the same terminal. Then open the [Workbench guide](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/gui.md) or follow the [first experiment](https://github.com/ACabrejas/JunctionRL/blob/v0.6.8/docs/first-run.md) to find out what happened at the signals.
