#!/bin/sh
set -eu
cd "$(dirname "$0")"
archive=$(pwd -P)
python_bin=${PYTHON:-"$archive/../../runs/.verification_runtime/env/bin/python"}
export PYTHONPATH="$archive/src:$archive/tests" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" -c 'from pathlib import Path; from pusher_learning import dynamics as d; assert Path(d.__file__).resolve() == Path.cwd() / "src/pusher_learning/dynamics.py" and d.DELTA == 1e-4; print(f"Testing {d.__file__} at delta={d.DELTA:g} m", flush=True)'
exec "$python_bin" -m unittest -v \
  test_reference_cases.ReferenceCases.test_bounds \
  test_reference_cases.ReferenceCases.test_model \
  test_reference_cases.ReferenceCases.test_root_jacobian
