# Contact smoothing at δ = 1e-4 m

This folder preserves the source, fixtures, and tests used for the 0.1 mm smoothing check. The tested source differs from the main predictor by one assignment in [dynamics.py](src/pusher_learning/dynamics.py). The main repository default is 1e-5 m.

## Saved evidence

| Box | Cells | Samples passing containment | Raw pusher-velocity allowance |
|---|---:|---:|---:|
| Shallow active contact | 64 | 129/129 | 0.004416885956415599 m/s |
| Crossing contact onset | 384 | 174/174, including 3 at exact touching | 0.2338622397969489 m/s |

The allowances include measurement uncertainty once. These checks cover two boxes and sampled simulator transitions. Episode feasibility and learning at this smoothing distance remain unevaluated.

- [Full numerical results](validation/smoothing_1e-4.json) include signed-enclosure check outcomes, counts and the four raw allowances.
- Original console logs cover the [two-box calculation](logs/alternate.log), [allowance regression](logs/final_alternate.log) and [derivative checks](logs/derivatives.log). Paths in these original logs identify the temporary working directory used at the time.
- [SHA-256 checksums](SHA256SUMS) cover the tested source, tests, fixtures, numerical results and original logs.

## Rerun just these checks

From the standalone repository root, run:

```sh
sh validation/smoothing_1e-4/rerun.sh
```

The script uses the existing verification Python environment and imports the controller from this folder. It checks the import path and δ before testing both boxes, the shallow Jacobian and Hessian, and the independent root-solve Jacobian. It prints results to the terminal and leaves the saved evidence in place. It starts no episode or planner solve.

On another machine with the repository dependencies installed, choose that environment's interpreter:

```sh
PYTHON="$(command -v python)" sh validation/smoothing_1e-4/rerun.sh
```

To check the preserved files themselves, run `sha256sum -c SHA256SUMS` inside this folder.
