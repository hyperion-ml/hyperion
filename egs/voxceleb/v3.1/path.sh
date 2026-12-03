# Run from the recipe directory with Hyperion installed in the active environment.
export HYP_ROOT
HYP_ROOT=$(cd ../../.. && pwd -P)
export TOOLS_ROOT="$HYP_ROOT/tools"

if [[ -f "$TOOLS_ROOT/path.sh" ]]; then
    . "$TOOLS_ROOT/path.sh"
fi
export PATH="$HYP_ROOT/hyp_utils:$PATH"
