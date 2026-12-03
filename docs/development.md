# Development and numerical dependencies

## Three milestones

1. **A differentiable prediction model.** The execution model is MuJoDiCo's original nonsmooth sphere pusher. The controller's aligned smooth model follows the same impedance, reference acceleration and implicit velocity update, with a smoothed activation and force; its nominal contact transition can differ materially at exact touching. The independent scalar root evaluation in the fixtures and the analytic predictor provide two ways to check the predicted next state. The equivalent shallow-contact form permits native IMMrax differentiation.
2. **Useful bounds through onset.** The bound provider splits at contact onset and impedance boundaries, proves force conditions per cell, and bounds the inactive free-motion residual directly. The crossing-box regression checks the four state allowances on 384 cells. Exact touching still has a measured smooth–nonsmooth discrepancy.
3. **Planning and measuring one command at a time.** The controller reconciles the nominal trajectory and stage allowances, runs the gated update, and uses the measured state and posterior for the next replan. In the fresh 1.05 kg, weight 0.03 episode, the controller resumed after four commands, accepted a mass update on command 7, and replanned command 8 using that posterior. [Eight-command record](../results/mass_105/weight_0.03/commands.csv)

## Software lineage

| Layer | Implementation and tested revision |
|---|---|
| Execution & nominal NLP | MuJoDiCo, Wei-Chen Li and contributors, commit `7f903ae973a07b34c73d1d995f9a3da497e679b8`. Install the checkout as a wheel, version 3.15.0. MuJoCo 3.17.0. The sphere model XML is taken from `mujodico/examples/tasks/push_sphere_1d.py`. Upstream declares Apache-2.0. |
| Bounds | IMMrax 0.3.6, `keyis2/immrax` commit `17098034e8343bfc9f008c4988fa1c85433a8990`. The package calls its native inclusion rules. No added primitives. |
| Estimator and feedback | Adaptive SLS, Jeffrey Fang and contributors, `trustworthyrobotics/adaptive_sls` commit `3df1ca509d9b5684f31edc911ac07fabe0c737ee`. The fixed-plan wrapper uses its search direction, ADMM and posterior-factor functions. The triangular feedback reconstruction and measurement update follow its car experiment. The only upstream diff in the tested checkout casts the worst-constraint flat index to int32 in `gpu_admm.py`. The setup script applies that diff in a private clone and installs a non-editable wheel. |
| Planner and numeric stack | Python 3.12.16, JAX/JAXlib 0.8.1 in x64 CPU mode, IPOPT 3.14.20, cyipopt 1.7.0, NumPy 2.3.5, SciPy 1.16.3. The upstream SLS JAX search-direction signature and MuJoDiCo NLP callbacks are revision-specific. |
| This repository | The aligned predictor and algebraic residual enclosures, stagewise allowance adapter, mass-learning objective, push timing search, asymmetric tightening, recovery, execution, checkpoint and audit logic. |

See [installed module hashes](../validation/imports.json) and [verification](../validation/README.md). Upstream repositories remain external dependencies; this repository does not redistribute their solvers. Version pins and the ADMM patch are needed for the reported tests. The Adaptive SLS wheel is installed with `--no-deps` because its upstream metadata also requests CUDA and optional examples unrelated to this CPU task.

On the minimal CPU installation, `pip check` reports three unused Adaptive SLS example dependencies: `gym-quadruped`, `mujoco-mjx` and `sympy`. They were absent during the clean-prefix tests, including the independently checked fixed-plan solve. The execution engine here is MuJoDiCo MJX. Other Adaptive SLS examples may require additional packages.
