# Dot-source this from every script. It points every cache at D:\PersonalGpt\.cache for this
# process only (never as a user or system variable) and turns on library offline modes unless
# -Online is passed (setup and downloads only).
param([switch]$Online)

$ErrorActionPreference = 'Stop'
$script:Root = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $script:Root '.cache'
$tmp = Join-Path $cache 'tmp'
New-Item -ItemType Directory -Force -Path $cache, $tmp | Out-Null

$env:PERSONALGPT_ROOT = $script:Root
$env:UV_CACHE_DIR = Join-Path $cache 'uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $cache 'python'
$env:UV_TOOL_DIR = Join-Path $cache 'uv-tools'
$env:PIP_CACHE_DIR = Join-Path $cache 'pip'
$env:HF_HOME = Join-Path $cache 'huggingface'
$env:TORCH_HOME = Join-Path $cache 'torch'
$env:CUDA_CACHE_PATH = Join-Path $cache 'cuda'
$env:TRITON_CACHE_DIR = Join-Path $cache 'triton'
$env:XDG_CACHE_HOME = Join-Path $cache 'xdg'
$env:npm_config_cache = Join-Path $cache 'npm'
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $cache 'ms-playwright'
$env:PRE_COMMIT_HOME = Join-Path $cache 'pre-commit'
$env:TMP = $tmp
$env:TEMP = $tmp
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

# No telemetry, update checks or nags from any tool.
$env:HF_HUB_DISABLE_TELEMETRY = '1'
# transformers would otherwise fetch and run "hub kernels" (code from the Hub) when it loads a model.
$env:USE_HUB_KERNELS = 'NO'
$env:DO_NOT_TRACK = '1'
$env:npm_config_update_notifier = 'false'
$env:npm_config_fund = 'false'
$env:UV_NO_PROGRESS = '1'

if ($Online) {
    Remove-Item Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE, Env:HF_DATASETS_OFFLINE, Env:PERSONALGPT_OFFLINE -ErrorAction SilentlyContinue
} else {
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:HF_DATASETS_OFFLINE = '1'
    $env:UV_OFFLINE = '1'
    $env:PERSONALGPT_OFFLINE = '1'
}

function Invoke-Checked {
    param([Parameter(Mandatory)][string]$Exe, [string[]]$Arguments = @())
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}
