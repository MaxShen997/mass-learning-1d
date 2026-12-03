# Can a pusher learn mass while paying for its motion?

This controller plans a short push, checks whether uncertainty leaves it feasible, executes **one** command in nonsmooth MuJoDiCo, and updates its mass belief before planning again. An information reward changes which feasible trajectories it prefers.

![Object displacement, mass interval radius and cumulative physical cost for the two hidden masses](results/two_mass_comparison.png)

All six fresh episodes began at rest with a 10 mm gap and a mass belief of 1.00 ± 0.10 kg. Each completed eight 20 ms commands. A measured push required at least 20 µm of incoming penetration, 1 mN of compressive force, and 20 µm of forward object motion during the same command.

| Hidden mass (kg) | Information weight | First measured push | Accepted update commands | Final mass radius (kg) | Realized physical cost |
|---:|---:|---:|:---|---:|---:|
| 0.95 | [0](results/mass_095/weight_0/commands.csv) | 8 | 8 | 0.03337224 | 0.000125141023 |
| 0.95 | [0.03](results/mass_095/weight_0.03/commands.csv) | 6 | 6 | 0.01473606 | 0.000521897373 |
| 0.95 | [0.1](results/mass_095/weight_0.1/commands.csv) | 5 | 5, 7 | 0.00877882 | 0.002207107040 |
| 1.05 | [0](results/mass_105/weight_0/commands.csv) | 8 | 8 | 0.03337225 | 0.000125140812 |
| 1.05 | [0.03](results/mass_105/weight_0.03/commands.csv) | 7 | 7 | 0.01116845 | 0.000435533499 |
| 1.05 | [0.1](results/mass_105/weight_0.1/commands.csv) | 5 | 5, 7 | 0.00979269 | 0.002204021656 |

All six episodes retained the hidden mass throughout execution. At both masses, weight 0 learned on command 8 and incurred the lowest physical cost. Weight 0.1 learned on commands 5 and 7 and incurred the highest cost. Weight 0.03 learned on command 6 at 0.95 kg and command 7 at 1.05 kg. Physical cost excludes the information reward.

## View the results

Open the [demo notebook](notebooks/mass_learning_demo.ipynb). Under **Compare both masses at one weight**, expand a weight to view four pairs of saved plots, with 0.95 kg on the left and 1.05 kg on the right. Under **Compare all weights at one mass**, expand 0.95 kg or 1.05 kg to see weights 0, 0.03, and 0.1 in three columns. No cells need to run. The [executed copy](runs/demo_executed.ipynb) also includes the rendered cross-run comparison. The [0.95 kg results](results/mass_095) and [1.05 kg results](results/mass_105) each contain three weight folders. Each folder has the eight-command CSV, one readable log, and plots of states and tubes, applied command and contact, mass interval, and physical cost.

The 1.05 kg, weight 0.03 episode resumed from its own checkpoint after command 4. Its eight-command record includes each execution once. The demo loads saved data by default. After installation, open it with `python -m jupyterlab notebooks/mass_learning_demo.ipynb`.

## Project layout

| Folder | Contents |
|---|---|
| [notebooks/](notebooks/) | Source demo with both saved-plot pickers. |
| [results/](results/) | Six readable eight-command records, logs, and plots grouped by hidden mass and weight. |
| [runs/](runs/) | Local execution records, accepted plans and checkpoints, plus the executed demo. |
| [src/pusher_learning/](src/pusher_learning/) and [experiments/](experiments/) | Controller implementation and scripts for running, auditing, comparing, and plotting episodes. |
| [tests/](tests/) and [validation/](validation/README.md) | Standard controller tests, numerical fixtures, and dependency setup. |
| [docs/](docs/) | Method and implementation notes. |

The planner and bounds use the same contact smoothing distance, **δ = 1e-5 m (10 µm)**. All six saved episodes used this setting. The execution simulator uses nonsmooth contact. The separate smoothing study is retained under validation for reference. [Model setting](src/pusher_learning/dynamics.py) · [Validation guide](validation/README.md)

## Install and run

Use Linux, Git, a C compiler and a conda-forge environment. Start at the repository root. The CPU configuration uses double precision. Git access is needed to fetch the pinned research dependencies.

```sh
conda env create -f environment.yml
conda activate pusher-learning
sh validation/install_sls.sh
python -m pip install --no-deps --no-build-isolation .
python -m unittest discover -v -s tests
python experiments/run_push.py --weight 0.03 --output runs/new_episode/weight_0.03
python experiments/audit_run.py runs/new_episode/weight_0.03
```

The example starts a fresh **0.95 kg** episode with the planner’s initial belief at **1.00 ± 0.10 kg**. The same command accepts `--weight 0` and `--weight 0.1`. To run a fresh **1.05 kg** episode, set `Config.true_mass` to `1.05` in [the source configuration](src/pusher_learning/_config.py) and repeat the package installation command above. The CLI reads the installed package. To check which copy and hidden mass it will use, run:

```sh
python -c 'from pusher_learning import _config; print(_config.__file__, _config.Config().true_mass)'
```

Use a new output directory for each mass and weight. To resume, repeat the original command with `--resume` and the same output directory. The saved configuration and controller source hash must both match. The checkpoint and per-step execution records preserve the measured prefix. Incomplete planning attempts remain on disk. Compilation and tube reconciliation make a full episode a long CPU job. Set `JAX_COMPILATION_CACHE_DIR` to a writable path to reuse compiler output.

```sh
python experiments/compare_weights.py --help
python experiments/compare_weights.py --runs runs/mass_105/weight_0 runs/mass_105/weight_0.03 runs/mass_105/weight_0.1 --output runs/new_comparison
```

The package in `src/pusher_learning/` implements the model, bounds, estimator, task, planner, SLS and execution. [Method](docs/method.md) explains the controller. [Development and dependencies](docs/development.md) lists tested dependencies and explains the numerical checks. For per-command regression data and verification commands, see [Validation](validation/README.md). Detailed local episode records live under `runs/`. The saved command tables, readable logs, and plots live under `results/` and can be opened directly.
