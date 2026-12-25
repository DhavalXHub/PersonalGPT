# Git Bash twin of env.ps1: `. scripts/env.sh` from the repository root before running anything,
# so temporary files and every cache go to D:\PersonalGpt\.cache instead of drive C:, and library
# offline modes are on. It changes this shell only, never a user or system variable.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache="$root/.cache"
mkdir -p "$cache/tmp"
win() { cygpath -w "$1"; }

export PERSONALGPT_ROOT="$(win "$root")"
export UV_CACHE_DIR="$(win "$cache/uv")" UV_PYTHON_INSTALL_DIR="$(win "$cache/python")"
export UV_TOOL_DIR="$(win "$cache/uv-tools")" PIP_CACHE_DIR="$(win "$cache/pip")"
export HF_HOME="$(win "$cache/huggingface")" TORCH_HOME="$(win "$cache/torch")"
export CUDA_CACHE_PATH="$(win "$cache/cuda")" TRITON_CACHE_DIR="$(win "$cache/triton")"
export XDG_CACHE_HOME="$(win "$cache/xdg")" npm_config_cache="$(win "$cache/npm")"
export PLAYWRIGHT_BROWSERS_PATH="$(win "$cache/ms-playwright")" PRE_COMMIT_HOME="$(win "$cache/pre-commit")"
export TMP="$(win "$cache/tmp")" TEMP="$(win "$cache/tmp")" TMPDIR="$cache/tmp"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1

export HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=NO DO_NOT_TRACK=1
export npm_config_update_notifier=false npm_config_fund=false UV_NO_PROGRESS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_OFFLINE=1 PERSONALGPT_OFFLINE=1
unset root cache
unset -f win
