#!/usr/bin/env bash
# Enable ./setup_venv.sh run and install dependecies: `chmod +x setup_venv.sh && ./setup_venv.sh`
# Activate: `source .venv/bin/activate`
# Deactivate active venv: `deactivate`

set -euo pipefail

PYTHON=${PYTHON_BIN:-python3.10}
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    PYTHON=${PYTHON_BIN_FALLBACK:-python3}
fi
echo "[setup] Using Python: $($PYTHON --version)"

if ! command -v poetry &>/dev/null; then
    echo "[setup] Installing Poetry..."
    curl -sSL https://install.python-poetry.org | $PYTHON -
    export PATH="$HOME/.local/bin:$PATH"
fi

poetry env use "$PYTHON"
# dev      -> pytest / ruff / black
# analysis -> tslearn / similaritymeasures / hmmlearn (offline replay + similarity)
# notebook -> jupyterlab / ipykernel (playground/*.ipynb)
poetry install --with dev,analysis,notebook

echo "[setup] Registering Jupyter kernel 'compass'..."
poetry run python -m ipykernel install --user --name compass \
    --display-name "Python (compass)" >/dev/null

echo "[setup] Verifying core imports..."
poetry run python -c "
import sys, time
failures = []
for name, imp in [
    ('pettingzoo', 'import pettingzoo'),
    ('numpy',      'import numpy'),
    ('scipy',      'import scipy'),
    ('pandas',     'import pandas'),
    ('torch',      'import torch'),
    ('tensorboard','import tensorboard'),
    ('space-time-astar', 'import stastar'),
    ('cbs-mapf', 'import cbs_mapf'),
    ('tslearn',    'import tslearn'),
    ('similaritymeasures', 'import similaritymeasures'),
    ('hmmlearn',   'import hmmlearn'),
    ('jupyterlab', 'import jupyterlab'),
    ('ipykernel',  'import ipykernel'),
    ('nbclient',   'import nbclient'),
    ('analysis.replay',     'import analysis.replay'),
    ('analysis.similarity', 'import analysis.similarity'),
]:
    try:
        exec(imp); print(f'[OK] {name}')
    except ImportError as e:
        failures.append(f'{name}: {e}')

# Verify time.perf_counter is available (M17)
t = time.perf_counter(); assert isinstance(t, float)
print('[OK] time.perf_counter')

if failures:
    print('[WARN] Some imports failed:')
    for f in failures: print(' ', f)
    sys.exit(1)
print('[setup] All imports verified.')
"
echo "[setup] Done."
echo "  - Run a notebook:   poetry run jupyter lab"
echo "  - Activate shell:   poetry shell"
echo "  - Kernel name:      compass (select in Jupyter)"
