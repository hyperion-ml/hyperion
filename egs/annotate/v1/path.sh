# Source from the recipe directory, as in the other Hyperion recipes.
export HYP_ROOT=$(readlink -f "$(pwd -P)/../../..")
export TOOLS_ROOT="$HYP_ROOT/tools"

if [ -f "$TOOLS_ROOT/path.sh" ]; then
  . "$TOOLS_ROOT/path.sh"
fi

export PATH="$HYP_ROOT/hyp_utils:$PATH"
export PYTHONPATH="$HYP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ -x "$HYP_ROOT/.venv/bin/python" ]; then
  export PATH="$HYP_ROOT/.venv/bin:$PATH"
fi

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib:$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
