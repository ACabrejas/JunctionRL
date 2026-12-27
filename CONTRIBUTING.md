# Contributing to JunctionRL

If you have a change in mind, begin by describing what someone should observe at the junction. For example, a controller with a two-vehicle switching margin should keep the current green when the opposing queue is only one vehicle longer. That statement gives you a test you can write before editing the controller. [Work through this example](docs/first-contribution.md) to see how the test and the simulation fit together.

## Set up a working copy

Create and activate a Python 3.11 virtual environment. From the checkout directory containing `pyproject.toml`, install the test extra. For a change to signal timing, start with the stage clock.

```sh
python -m pip install -e ".[test]"
python -m pytest -q -rs tests/test_stages.py
```

This checks the sequence of green, amber and all-red indications without starting SUMO. For a different change, pick the relevant row in the [source and test index](docs/coverage.md#choose-the-checks-for-a-change). The `-rs` option explains skips. If a skipped case covers the behaviour you changed, install its prerequisites or report the gap.

## Choose a focused check

| Change | First check | When to go further |
| --- | --- | --- |
| Controller decision | `python -m pytest -q -rs tests/test_custom_controller.py -k threshold_policy` checks switching and invalid inputs. | To see how decisions affect traffic, install `.[sumo,test]` and run the [matched example](docs/first-contribution.md#measure-the-effect). |
| Vehicles counted at the cutoff | `python -m pytest -q -rs tests/test_traffic_accounting04.py` checks small route and trip records. | If the simulator writes different records, also check a short run with a vehicle still waiting to enter. |
| Manual navigation or source index | `python -m pytest -q -rs tests/test_manual_index.py tests/test_coverage.py` checks the guide against the source tree. | Install `.[docs,test]` and run `python examples/build_docs.py` to inspect the affected pages and links. |
| Workbench interaction | Choose a [browser check](#workbench-release-checks) for the affected action. | For an approval change, also check the server refuses a stale request. A disabled button alone cannot protect the server. |

Small saved inputs often suffice to check file handling or a calculation. Keep an actual simulator, worker process or training step when the failure depends on one. For example, a short history of saved scores is enough to check a learning curve. Recovery also needs evidence that training resumed from the right state. When combining checks, name the failure each one detected and where it is still caught.

The [component guide](docs/project-guide.md#choose-an-installation-extra) lists optional dependencies. Close SUMO environments in a `finally` block and put concurrent libsumo simulations in separate processes. Vissim checks use simulated COM objects. The [live checklist](docs/vissim.md) requires a compatible installation, licence and network.

## Prepare a change for review

Include the smallest example that shows the problem, the expected and observed behaviour, and the tests you ran. For a simulator issue, include versions, scenario, seed and signal timings. For a new junction, show which turning movements may share green and check their signal groups against the generated network.

Update the relevant manual chapter with any change to observation fields, reward units, action mapping or checkpoint format. If a saved policy could encounter different inputs after the change, include a migration example and a test using an earlier file. When you share [policy performance](docs/agents.md#report-learned-controller-performance), explain which traffic was used to select the policy and which traffic was reserved for the comparison. The short experiments in the test suite check software behaviour.

Check the staged files before opening a pull request. Keep trained models, event logs, run directories and licensed simulator assets local. Review [LICENSE](LICENSE) and [NOTICE](NOTICE) before including third-party material. To check a packaging change, run `python -m pip install build`, then `python -m build` and `python examples/check_distribution.py`. Install the wheel in a fresh environment and try the documented command outside the checkout. This catches resources that were available only in the source tree.

## Workbench release checks

For ordinary changes, use the [browser suite map](docs/coverage.md#checking-the-workbench-from-the-browser) to choose the interaction you changed. For example, if an edit to a traffic seed disappears after reopening a draft, run the authoring checks.

Use a disposable workspace. The checks need Node.js, Playwright with its test assertions, and Edge on Windows or Chromium elsewhere. Set `PYTHON` to the interpreter with the required extras. For a checkout set `JUNCTIONRL_GUI_SOURCE=1`. For a release, set `JUNCTIONRL_GUI_INSTALLED` instead to the absolute directory containing the installed package and its metadata. Choose one mode and run the selected browser files serially.

```sh
node --test --test-concurrency=1 tests/gui-authoring.cjs
```

The Python suite already invokes `gui-evidence.cjs` through `tests/test_gui_evidence.py` when Node.js 18 or newer is available. Check its result there. Browser journeys exercise different behaviour, including the ability to reach a field from an error message and recover without losing other edits.

For an affected screen, check keyboard navigation, focus after closing dialogs, accessible names, chart alternatives and legible warnings at narrow widths and 200% zoom. Inspect the rendered result as well as the automated checks. Use simulated responses for cloud actions and failures such as a lost reply. Never repeat a live submission to test recovery.

### Workbench release checklist

1. Build from the committed tree. Check the distributions and install the wheel outside the checkout. Run the integrated Python suite once against the source tests with the required optional dependencies. Use `python -m pytest -q -rs` and verify that Python imports the installed package. Assign each affected browser journey once.
2. Have an independent reviewer challenge the affected outcomes. For example, try a conflicting edit in a second tab or a changed configuration after approval. Check the proposed remedy, preserved values and accessible feedback. Combine visual inspection with an accessibility scan for affected screens.
3. Keep the candidate revision, wheel digest, commands, outcomes and limits together in a private release record. Reuse results for the same candidate and inputs. After a correction, record the original failure, what changed and the affected checks repeated. Resolve material gaps with the reviewer and release lead before publication.
4. Check the installed guide, examples, screenshots, website and PDF against the verified workflows. After publication, verify public downloads and checksums, then confirm the published installation and the affected workflows. Keep study data, local paths and machine identifiers private.

For compatibility work, use an existing disposable study when available. Preserve the original and compare the reopened settings and ordered results. If a historical input is unavailable, report that limit. The 1,500-episode study used for 0.6.0 was specific to that release.
