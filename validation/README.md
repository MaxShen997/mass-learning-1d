# Validation

From the repository root, activate the environment and install the package using the main README.

| Check | Command | Expected evidence |
|---|---|---|
| Task state and absolute deadline | `python -m unittest discover -s tests -p test_push_task.py -v` | Separated, coasting and split force/motion events fail. One observed transition with all three margins releases the task. |
| Independent smooth model, derivatives and enclosures | `python -m unittest discover -s tests -p test_reference_cases.py -v` | Root-solved outputs and finite-difference Jacobians for negative, zero and positive clearances; shallow Jacobian and all Hessian entries within the test tolerances; shallow and crossing bounds match saved endpoints' magnitudes within 1e-10. The crossing case uses 384 cells. |
| Posterior gates | `python -m unittest discover -s tests -p test_estimator.py -v` | The saved command-6 update and command-7 rejection reproduce the mass center and both generators to 1e-10. |
| Objective and retained trajectory | Included in `test_reference_cases.py` | Three IPOPT objectives match the independent validator and weight-dependent formula on an informative candidate. The stored full fixed sequence compares exactly; the 1% comparison is reconstructed from separate planner and SLS arrays. |
| Runtime origin | [imports.json](imports.json) | Non-editable package wheel and upstream modules loaded inside an isolated prefix with user site and PYTHONPATH disabled. |
| Measured episode | `python experiments/audit_run.py runs/mass_105/weight_0.03` | Independent physical cost, accepted policies, forecast and measured push conditions, gate/center/generator recurrence, true mass and tube containment, feedback action, fixed-command equality and both SLS insertion indices. |

The initial tests ran on a Linux CPU with a separate offline conda clone of the reference numerical environment. We rebuilt and installed ordinary wheels from private copies of the pinned MuJoDiCo and patched Adaptive SLS checkouts, then installed this package as a wheel. Tests use the installed package. A second installation resolved the environment from conda-forge and PyPI in an empty prefix, installed the declared checkouts, and exercised the model and bounds. This uncovered an undeclared IMMrax dependency, linrax, now pinned in the environment file. The default notebook executed in a fresh kernel.

The measured-episode audit command reads a local run and writes its `audit.json`. On a new checkout, run and audit an episode in your own output directory using the main README. For read-only review, open the saved command tables and plots under [results/](../results/).

Each run directory contains its own configuration, controller hash, execution records, relative policy paths, decisions, IPOPT and SLS arrays and checkpoint. Git ignores local execution directories under `runs/`. The executed demo notebook is an explicit exception. The six readable run logs are stored alongside their plots under `results/`. Only an accepted plan may contribute a measured transition. A stopped run can be audited through its completed prefix. The [two-mass comparison](../README.md) links to the command records for all six fresh episodes.

Sampled simulator checks and these tested episodes do not certify containment for every floating-point input. Supported real-equation branches, sampled simulator agreement and observed closed-loop outcomes have different scopes.

The estimator fixtures use commands 6 and 7 of the fresh 0.95 kg, weight 0.03 episode. The objective and fixed-command recovery fixtures use the first accepted plan of the fresh 1.05 kg, weight 0.03 episode and its preceding retained proposal. The test recomputes the maximum relative discrepancy before and after recovery using the separately saved planner and SLS schedules. The model and bound fixtures are independent numerical test inputs.

## Contact smoothing check

The main model uses `DELTA = 1e-5` m. The standard tests in `tests/` use the main package and baseline fixtures. To run just the two-box check in the installed environment:

```sh
python validation/check_smoothing.py
```

At the default setting, the shallow active box (64 cells) has a pusher-velocity allowance of 0.00046708 m/s. The onset-crossing box (384 cells) has an allowance of 0.23381976 m/s. Both include measurement uncertainty once. The check compares the predictor with an independent smooth reference and checks signed residual containment on sampled nonsmooth steps.

The [1e-4 reference folder](smoothing_1e-4/README.md) holds the alternate source, fixtures, results, logs, and its own rerun instructions. The ordinary test and demo workflows are independent of that folder.
