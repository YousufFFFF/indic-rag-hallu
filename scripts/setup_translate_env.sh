#!/usr/bin/env bash
# The IndicTrans2 side environment for baseline B5 (DECISIONS D-036).
#
#   bash scripts/setup_translate_env.sh [venv_dir (default .venv-it2)]
#
# A virtual environment on top of the platform's Python packages (torch included), with the
# transformers 4.x pins of envs/indictrans2.txt shadowing the main environment's
# transformers 5. Idempotent: an existing environment is only re-checked.
#
# Created --without-pip: some platform Pythons (Kaggle's) ship without ensurepip, so a normal
# venv fails. The platform's pip, visible through --system-site-packages, installs into the
# environment instead (pip installs into the prefix of the interpreter that runs it).
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${1:-.venv-it2}"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || PY=python
# (Re)configure unless a complete environment exists. A venv whose ensurepip step failed
# keeps bin/python but has include-system-site-packages = false in pyvenv.cfg (the flag is
# written only after ensurepip succeeds), so it cannot see the platform's pip: rewrite its
# configuration in place; packages already installed are kept.
if [ ! -x "$VENV/bin/python" ] \
  || ! grep -qiE '^include-system-site-packages *= *true' "$VENV/pyvenv.cfg" 2>/dev/null; then
  "$PY" -m venv --without-pip --system-site-packages "$VENV"
fi
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "no pip reachable from $VENV: install pip for $PY first" >&2
  exit 1
fi
"$VENV/bin/python" -m pip install -q -r envs/indictrans2.txt
"$VENV/bin/python" - <<'CHECK'
import sys

prefix = sys.prefix
import transformers

assert transformers.__file__.startswith(prefix), f"transformers not from {prefix}"
CHECK
"$VENV/bin/python" - <<'PY'
import transformers
from IndicTransToolkit.processor import IndicProcessor

assert transformers.__version__.startswith("4."), transformers.__version__
IndicProcessor(inference=True)
print("translate env ready: transformers", transformers.__version__)
PY
